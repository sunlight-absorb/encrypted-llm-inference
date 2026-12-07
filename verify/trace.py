"""Layer-wise forward-hook error tracing (propagated and isolated modes)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn

from model.encrypted_linear import EncryptedLinear


@dataclass(frozen=True)
class LayerError:
    layer: str
    d_out: int
    d_in: int
    method: str
    max_abs_err: float
    mean_abs_err: float
    l2_rel_err: float
    max_ref_abs: float


@dataclass(frozen=True)
class LayerTraceReport:
    prompt: str
    prompt_token_ids: list[int]
    propagated: list[LayerError]
    isolated: list[LayerError]
    propagated_seconds: float
    isolated_seconds: float
    max_propagated_err: float
    max_isolated_err: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _layer_metrics(
    name: str,
    enc_module: EncryptedLinear,
    ref_out: np.ndarray,
    enc_out: np.ndarray,
) -> LayerError:
    spec = enc_module.spec
    if not (np.isfinite(ref_out).all() and np.isfinite(enc_out).all()):
        return LayerError(
            layer=name,
            d_out=spec.d_out,
            d_in=spec.d_in,
            method=spec.method,
            max_abs_err=float("inf"),
            mean_abs_err=float("inf"),
            l2_rel_err=float("inf"),
            max_ref_abs=float(np.max(np.abs(ref_out))) if np.isfinite(ref_out).all() else float("inf"),
        )
    diff = enc_out - ref_out
    abs_diff = np.abs(diff)
    ref_norm = float(np.linalg.norm(ref_out))
    diff_norm = float(np.linalg.norm(diff))
    l2_rel = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
    return LayerError(
        layer=name,
        d_out=spec.d_out,
        d_in=spec.d_in,
        method=spec.method,
        max_abs_err=float(np.max(abs_diff)),
        mean_abs_err=float(np.mean(abs_diff)),
        l2_rel_err=float(l2_rel),
        max_ref_abs=float(np.max(np.abs(ref_out))),
    )


def trace_layers(
    reference: nn.Module,
    encrypted: nn.Module,
    tokenizer: Any,
    prompt: str,
) -> LayerTraceReport:
    """Record per-layer propagated and isolated error across all encrypted linear layers."""
    ref_linears = [(n, m) for n, m in reference.named_modules() if isinstance(m, nn.Linear)]
    enc_linears = {n: m for n, m in encrypted.named_modules() if isinstance(m, EncryptedLinear)}
    ref_names = [n for n, _ in ref_linears]
    if set(ref_names) != set(enc_linears):
        raise RuntimeError(
            f"Layer mismatch between reference ({len(ref_names)}) and encrypted ({len(enc_linears)})"
        )

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].cpu()
    if input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("prompt must tokenize to one non-empty sequence")
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).cpu()
    prompt_ids = [int(t) for t in input_ids[0].tolist()]

    # Capture reference inputs and outputs in execution order.
    ref_inputs: dict[str, torch.Tensor] = {}
    ref_outputs: dict[str, np.ndarray] = {}
    exec_order: list[str] = []

    ref_hooks = []
    for name, module in ref_linears:
        def _make_ref_hook(layer_name: str):
            def _hook(_mod: nn.Module, mod_inputs: tuple[Any, ...], mod_output: torch.Tensor) -> None:
                exec_order.append(layer_name)
                ref_inputs[layer_name] = mod_inputs[0].detach().cpu().clone()
                ref_outputs[layer_name] = mod_output.detach().cpu().to(torch.float64).numpy()
            return _hook

        ref_hooks.append(module.register_forward_hook(_make_ref_hook(name)))

    try:
        with torch.inference_mode():
            reference(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in ref_hooks:
            h.remove()

    # Mode (a): propagated — full forward pass through encrypted model.
    prop_outputs: dict[str, np.ndarray] = {}
    enc_hooks = []
    for name in exec_order:
        module = enc_linears[name]

        def _make_enc_hook(layer_name: str):
            def _hook(_mod: nn.Module, _mod_inputs: tuple[Any, ...], mod_output: torch.Tensor) -> None:
                prop_outputs[layer_name] = mod_output.detach().cpu().to(torch.float64).numpy()
            return _hook

        enc_hooks.append(module.register_forward_hook(_make_enc_hook(name)))

    start_prop = perf_counter()
    try:
        with torch.inference_mode():
            encrypted(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in enc_hooks:
            h.remove()
    propagated_seconds = perf_counter() - start_prop

    propagated = [
        _layer_metrics(name, enc_linears[name], ref_outputs[name], prop_outputs[name])
        for name in exec_order
    ]

    # Mode (b): isolated — exact reference input fed directly into each EncryptedLinear.
    isolated: list[LayerError] = []
    start_iso = perf_counter()
    with torch.inference_mode():
        for name in exec_order:
            enc_mod = enc_linears[name]
            enc_out = enc_mod(ref_inputs[name]).detach().cpu().to(torch.float64).numpy()
            isolated.append(_layer_metrics(name, enc_mod, ref_outputs[name], enc_out))
    isolated_seconds = perf_counter() - start_iso

    return LayerTraceReport(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        propagated=propagated,
        isolated=isolated,
        propagated_seconds=propagated_seconds,
        isolated_seconds=isolated_seconds,
        max_propagated_err=max((e.max_abs_err for e in propagated), default=0.0),
        max_isolated_err=max((e.max_abs_err for e in isolated), default=0.0),
    )


def format_trace_markdown(report: LayerTraceReport) -> str:
    """Format side-by-side propagated vs isolated layer-error table."""
    lines = [
        f"Trace prompt: `{report.prompt}` ({len(report.prompt_token_ids)} tokens)",
        f"- Propagated forward time: {report.propagated_seconds:.3f} s; max abs error: `{report.max_propagated_err:.6g}`",
        f"- Isolated forward time: {report.isolated_seconds:.3f} s; max abs error: `{report.max_isolated_err:.6g}`",
        "",
        "| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: |",
    ]
    for prop, iso in zip(report.propagated, report.isolated):
        lines.append(
            f"| `{prop.layer}` | {prop.d_out}×{prop.d_in} | {prop.method} "
            f"| {iso.max_abs_err:.3e} | {iso.l2_rel_err:.3e} "
            f"| {prop.max_abs_err:.3e} | {prop.l2_rel_err:.3e} |"
        )
    return "\n".join(lines)
