"""Three-way verification comparing HF generate, NumPy float64 reference, and encrypted pipeline."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from statistics import mean
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from model.encrypted_linear import EncryptedLinear
from model.runtime import Runtime, build_runtime
from model.streaming import stream_tokens
from .reference_gptneo import NumPyGPTNeo


DEFAULT_PROMPTS: tuple[str, ...] = (
    "Once upon a time",
    "The little dog",
    "Lily wanted to",
    "One day, Ben found",
    "Mom smiled and said,",
)


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """SHA-256 hex digest of comma-separated decimal token IDs."""
    payload = ",".join(str(int(tok)) for tok in token_ids).encode("utf-8")
    return sha256(payload).hexdigest()


def _first_divergence(a: Sequence[int], b: Sequence[int]) -> int | None:
    for idx, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return idx
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def _max_abs_error(a: np.ndarray, b: np.ndarray) -> float:
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _top1_top2_gap(logits: np.ndarray) -> float:
    if logits.size < 2 or not np.isfinite(logits).all():
        return float("nan")
    idx = np.argpartition(logits, -2)[-2:]
    vals = np.sort(logits[idx])
    return float(vals[1] - vals[0])


def _topk_ordered(logits: np.ndarray, k: int = 5) -> list[int]:
    if not np.isfinite(logits).all():
        return []
    k = min(k, logits.size)
    idx = np.argpartition(logits, -k)[-k:]
    # Sort descending by value, breaking ties by lower token ID (matching argmax/topk).
    ordered = sorted(idx.tolist(), key=lambda i: (-float(logits[i]), int(i)))
    return ordered


def verify_model_swap(runtime: Runtime) -> tuple[int, dict[str, int]]:
    """Confirm every nn.Linear in the reference was replaced by EncryptedLinear."""
    if runtime.reference is None:
        raise ValueError("runtime must be built with include_reference=True")
    originals = {n for n, m in runtime.reference.named_modules() if isinstance(m, nn.Linear)}
    swapped = {n for n, m in runtime.model.named_modules() if isinstance(m, EncryptedLinear)}
    leftover = [n for n, m in runtime.model.named_modules() if isinstance(m, nn.Linear)]
    if (
        "lm_head" not in originals
        or swapped != originals
        or set(runtime.server.layers) != originals
        or leftover
    ):
        raise RuntimeError(
            f"Encrypted layer swap incomplete: originals={len(originals)}, "
            f"swapped={len(swapped)}, server={len(runtime.server.layers)}, leftover={leftover}"
        )
    methods = Counter(layer.spec.method for layer in runtime.server.layers.values())
    return len(swapped), {"A": int(methods["A"]), "B": int(methods["B"])}


@dataclass(frozen=True)
class StepComparison:
    step: int
    same_prefix: bool
    hf_token_id: int
    numpy_token_id: int
    encrypted_token_id: int
    max_abs_err_enc_vs_numpy: float | None
    max_abs_err_enc_vs_hf: float | None
    max_abs_err_numpy_vs_hf: float | None
    ref_top1_top2_gap: float | None
    hf_top1_top2_gap: float | None
    margin_ratio: float | None
    certified: bool
    near_tie: bool
    top5_exact_match: bool
    top5_overlap: int
    encrypted_seconds: float


@dataclass(frozen=True)
class PromptVerification:
    prompt: str
    prompt_token_ids: list[int]
    n_tokens: int
    hf_token_ids: list[int]
    numpy_token_ids: list[int]
    encrypted_token_ids: list[int]
    hf_sha256: str
    numpy_sha256: str
    encrypted_sha256: str
    hf_text: str
    encrypted_text: str
    tokens_identical_all_three: bool
    first_divergence_hf_vs_numpy: int | None
    first_divergence_hf_vs_encrypted: int | None
    first_divergence_numpy_vs_encrypted: int | None
    max_abs_err_enc_vs_numpy: float
    max_abs_err_enc_vs_hf: float
    max_abs_err_numpy_vs_hf: float
    min_ref_gap: float
    max_margin_ratio: float
    all_steps_certified: bool
    near_tie_steps: list[int]
    top5_exact_matches: int
    prefill_seconds: float
    warm_mean_seconds: float | None
    total_encrypted_seconds: float
    encrypted_calls: int
    expected_encrypted_calls: int
    steps: list[StepComparison]
    passed: bool
    failure_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SuiteVerification:
    backend: str
    model_id: str
    n_tokens: int
    n_encrypted_layers: int
    layout_counts: dict[str, int]
    keygen_seconds: float
    encoding_seconds: float
    encoded_plaintexts: int
    logit_err_tol: float
    numpy_hf_tol: float
    near_tie_gap: float
    prompts: list[PromptVerification]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_hf_generate(
    reference: nn.Module,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    n_tokens: int,
) -> tuple[list[int], list[np.ndarray]]:
    if n_tokens == 0:
        return [], []
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    with torch.inference_mode():
        gen = reference.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=n_tokens,
            min_new_tokens=n_tokens,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    prompt_len = input_ids.shape[1]
    token_ids = [int(t) for t in gen.sequences[0, prompt_len:].tolist()]
    step_logits = [
        score[0].detach().cpu().to(torch.float64).numpy() for score in gen.scores
    ]
    return token_ids, step_logits


def verify_prompt(
    runtime: Runtime,
    numpy_ref: NumPyGPTNeo,
    prompt: str,
    n_tokens: int,
    *,
    logit_err_tol: float = 1e-3,
    numpy_hf_tol: float = 1e-4,
    near_tie_gap: float = 0.05,
) -> PromptVerification:
    if n_tokens < 0:
        raise ValueError("n_tokens must be non-negative")
    if runtime.reference is None:
        raise ValueError("runtime must be built with include_reference=True")

    n_layers = sum(1 for m in runtime.model.modules() if isinstance(m, EncryptedLinear))
    inputs = runtime.tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].cpu()
    if input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("prompt must tokenize to one non-empty sequence")
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).cpu()
    prompt_ids = [int(t) for t in input_ids[0].tolist()]

    # (i) Hugging Face generate(do_sample=False)
    hf_ids, hf_logits = _run_hf_generate(
        runtime.reference, runtime.tokenizer, input_ids, attention_mask, n_tokens
    )

    # (ii) Independent NumPy float64 reference
    numpy_ids, numpy_logits = numpy_ref.generate_greedy(prompt_ids, n_tokens)

    # (iii) Encrypted pipeline via model.streaming.stream_tokens, capturing lm_head logits via hook
    enc_logits: list[np.ndarray] = []

    def _capture_lm_head(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        enc_logits.append(output[0, -1, :].detach().cpu().to(torch.float64).numpy())

    before_encrypts = runtime.backend.counters["encrypt"]
    hook = runtime.model.lm_head.register_forward_hook(_capture_lm_head)
    try:
        streamed = list(stream_tokens(runtime.model, runtime.tokenizer, prompt, n_tokens))
    finally:
        hook.remove()
    encrypted_calls = runtime.backend.counters["encrypt"] - before_encrypts

    enc_ids = [step.token_id for step in streamed]
    step_times = [step.seconds for step in streamed]
    if len(enc_logits) != n_tokens or len(enc_ids) != n_tokens:
        raise RuntimeError(
            f"expected {n_tokens} encrypted steps/logits, got {len(enc_ids)} steps and {len(enc_logits)} logits"
        )

    prompt_positions = len(prompt_ids)
    # stream_tokens projects only the last position onto the vocabulary, so lm_head runs once per step.
    expected_calls = n_layers * (prompt_positions + n_tokens - 1) - (prompt_positions - 1) if n_tokens > 0 else 0

    steps: list[StepComparison] = []
    same_prefix = True
    max_enc_vs_numpy = 0.0
    max_enc_vs_hf = 0.0
    max_numpy_vs_hf = 0.0
    min_ref_gap = float("inf")
    max_margin_ratio = 0.0
    all_certified = True
    near_tie_steps: list[int] = []
    top5_exact_matches = 0
    all_finite = True

    for t in range(n_tokens):
        hf_t, np_t, enc_t = hf_ids[t], numpy_ids[t], enc_ids[t]
        if same_prefix:
            err_en = _max_abs_error(enc_logits[t], numpy_logits[t])
            err_eh = _max_abs_error(enc_logits[t], hf_logits[t])
            err_nh = _max_abs_error(numpy_logits[t], hf_logits[t])
            ref_gap = _top1_top2_gap(numpy_logits[t])
            hf_gap = _top1_top2_gap(hf_logits[t])

            finite = (
                np.isfinite(err_en)
                and np.isfinite(err_eh)
                and np.isfinite(err_nh)
                and np.isfinite(ref_gap)
                and np.isfinite(hf_gap)
            )
            all_finite = all_finite and finite

            max_enc_vs_numpy = max(max_enc_vs_numpy, err_en)
            max_enc_vs_hf = max(max_enc_vs_hf, err_eh)
            max_numpy_vs_hf = max(max_numpy_vs_hf, err_nh)
            if np.isfinite(ref_gap):
                min_ref_gap = min(min_ref_gap, ref_gap)

            half_ref_gap = ref_gap / 2.0
            half_hf_gap = hf_gap / 2.0
            if finite and half_ref_gap > 0.0:
                ratio = err_en / half_ref_gap
            else:
                ratio = float("inf")
            max_margin_ratio = max(max_margin_ratio, ratio)

            certified = bool(finite and err_en < half_ref_gap and err_eh < half_hf_gap)
            all_certified = all_certified and certified
            near_tie = bool((not certified) or (not np.isfinite(ref_gap)) or (ref_gap < near_tie_gap))
            if near_tie:
                near_tie_steps.append(t)

            top5_enc = _topk_ordered(enc_logits[t], 5)
            top5_ref = _topk_ordered(numpy_logits[t], 5)
            top5_exact = bool(top5_enc and top5_enc == top5_ref)
            top5_ov = len(set(top5_enc) & set(top5_ref))
            if top5_exact:
                top5_exact_matches += 1
        else:
            err_en = err_eh = err_nh = None
            ref_gap = hf_gap = ratio = None
            certified = False
            all_certified = False
            near_tie = False
            top5_exact = False
            top5_ov = 0

        steps.append(
            StepComparison(
                step=t,
                same_prefix=same_prefix,
                hf_token_id=hf_t,
                numpy_token_id=np_t,
                encrypted_token_id=enc_t,
                max_abs_err_enc_vs_numpy=err_en,
                max_abs_err_enc_vs_hf=err_eh,
                max_abs_err_numpy_vs_hf=err_nh,
                ref_top1_top2_gap=ref_gap,
                hf_top1_top2_gap=hf_gap,
                margin_ratio=ratio,
                certified=certified,
                near_tie=near_tie,
                top5_exact_match=top5_exact,
                top5_overlap=top5_ov,
                encrypted_seconds=step_times[t],
            )
        )
        if not (hf_t == np_t == enc_t):
            same_prefix = False

    div_hf_np = _first_divergence(hf_ids, numpy_ids)
    div_hf_enc = _first_divergence(hf_ids, enc_ids)
    div_np_enc = _first_divergence(numpy_ids, enc_ids)
    identical_all = div_hf_np is None and div_hf_enc is None and div_np_enc is None

    hf_sha = token_ids_sha256(hf_ids)
    np_sha = token_ids_sha256(numpy_ids)
    enc_sha = token_ids_sha256(enc_ids)

    hf_text = runtime.tokenizer.decode(hf_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    enc_text = runtime.tokenizer.decode(enc_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    prefill_seconds = step_times[0] if step_times else 0.0
    warm_mean = mean(step_times[1:]) if len(step_times) > 1 else None
    total_seconds = sum(step_times)

    failure_reasons: list[str] = []
    if not all_finite:
        failure_reasons.append("non-finite logits observed")
    if not identical_all:
        failure_reasons.append(
            f"token divergence (hf_vs_numpy={div_hf_np}, hf_vs_enc={div_hf_enc}, numpy_vs_enc={div_np_enc})"
        )
    if not all_certified:
        failure_reasons.append(
            f"margin check not certified on all steps (max_margin_ratio={max_margin_ratio:.6g})"
        )
    if max_enc_vs_numpy >= logit_err_tol:
        failure_reasons.append(
            f"max |enc - numpy| logit error {max_enc_vs_numpy:.6g} >= {logit_err_tol:.6g}"
        )
    if max_enc_vs_hf >= logit_err_tol:
        failure_reasons.append(
            f"max |enc - hf| logit error {max_enc_vs_hf:.6g} >= {logit_err_tol:.6g}"
        )
    if max_numpy_vs_hf >= numpy_hf_tol:
        failure_reasons.append(
            f"max |numpy - hf| logit error {max_numpy_vs_hf:.6g} >= {numpy_hf_tol:.6g}"
        )
    if encrypted_calls != expected_calls:
        failure_reasons.append(
            f"encrypted call count {encrypted_calls} != expected {expected_calls}"
        )

    return PromptVerification(
        prompt=prompt,
        prompt_token_ids=prompt_ids,
        n_tokens=n_tokens,
        hf_token_ids=hf_ids,
        numpy_token_ids=numpy_ids,
        encrypted_token_ids=enc_ids,
        hf_sha256=hf_sha,
        numpy_sha256=np_sha,
        encrypted_sha256=enc_sha,
        hf_text=hf_text,
        encrypted_text=enc_text,
        tokens_identical_all_three=identical_all,
        first_divergence_hf_vs_numpy=div_hf_np,
        first_divergence_hf_vs_encrypted=div_hf_enc,
        first_divergence_numpy_vs_encrypted=div_np_enc,
        max_abs_err_enc_vs_numpy=max_enc_vs_numpy,
        max_abs_err_enc_vs_hf=max_enc_vs_hf,
        max_abs_err_numpy_vs_hf=max_numpy_vs_hf,
        min_ref_gap=0.0 if n_tokens == 0 else min_ref_gap,
        max_margin_ratio=max_margin_ratio,
        all_steps_certified=all_certified,
        near_tie_steps=near_tie_steps,
        top5_exact_matches=top5_exact_matches,
        prefill_seconds=prefill_seconds,
        warm_mean_seconds=warm_mean,
        total_encrypted_seconds=total_seconds,
        encrypted_calls=encrypted_calls,
        expected_encrypted_calls=expected_calls,
        steps=steps,
        passed=len(failure_reasons) == 0,
        failure_reasons=failure_reasons,
    )


def verify_suite(
    backend_name: str,
    model_id: str,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    n_tokens: int = 20,
    *,
    runtime: Runtime | None = None,
    numpy_ref: NumPyGPTNeo | None = None,
    logit_err_tol: float = 1e-3,
    numpy_hf_tol: float = 1e-4,
    near_tie_gap: float = 0.05,
) -> SuiteVerification:
    if runtime is None:
        runtime = build_runtime(backend_name, model_id, include_reference=True)
    n_layers, layout_counts = verify_model_swap(runtime)
    if numpy_ref is None:
        assert runtime.reference is not None
        numpy_ref = NumPyGPTNeo.from_state_dict(
            runtime.reference.config, runtime.reference.state_dict()
        )

    results = [
        verify_prompt(
            runtime,
            numpy_ref,
            prompt,
            n_tokens,
            logit_err_tol=logit_err_tol,
            numpy_hf_tol=numpy_hf_tol,
            near_tie_gap=near_tie_gap,
        )
        for prompt in prompts
    ]
    return SuiteVerification(
        backend=backend_name,
        model_id=model_id,
        n_tokens=n_tokens,
        n_encrypted_layers=n_layers,
        layout_counts=layout_counts,
        keygen_seconds=runtime.keygen_seconds,
        encoding_seconds=runtime.encoding_seconds,
        encoded_plaintexts=runtime.encoded_plaintexts,
        logit_err_tol=logit_err_tol,
        numpy_hf_tol=numpy_hf_tol,
        near_tie_gap=near_tie_gap,
        prompts=results,
        passed=all(r.passed for r in results),
    )
