"""CLI verification runner for encrypted TinyStories inference."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import sys
from typing import Any

# Avoid shadowing the top-level `verify` package when executed as `python scripts/verify.py`.
_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != _SCRIPTS_DIR]

from fhe.context import configure_threads
from verify.compare import DEFAULT_PROMPTS, SuiteVerification, verify_suite
from verify.reference_gptneo import NumPyGPTNeo
from verify.trace import LayerTraceReport, format_trace_markdown, trace_layers


def _model_short(model_id: str) -> str:
    match = re.search(r"TinyStories-([A-Za-z0-9._-]+)$", model_id)
    if match:
        return match.group(1)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.rsplit("/", 1)[-1])


def _load_prompts(prompts_file: str | None, max_prompts: int | None) -> list[str]:
    if prompts_file is None:
        prompts = list(DEFAULT_PROMPTS)
    else:
        path = Path(prompts_file)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            data = json.loads(text)
            if not isinstance(data, list) or not all(isinstance(p, str) and p for p in data):
                raise ValueError("--prompts-file JSON must be a list of non-empty strings")
            prompts = data
        else:
            prompts = [
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
    if max_prompts is not None:
        if max_prompts <= 0:
            raise ValueError("--max-prompts must be positive")
        prompts = prompts[:max_prompts]
    if not prompts:
        raise ValueError("no prompts selected")
    return prompts


def _out_paths(out_arg: str | None, backend: str, model_id: str) -> tuple[Path, Path]:
    if out_arg is None:
        prefix = Path("results") / f"verification_{backend}_{_model_short(model_id)}"
    else:
        raw = Path(out_arg)
        if raw.suffix in (".md", ".json"):
            prefix = raw.with_suffix("")
        else:
            prefix = raw
    return prefix.with_suffix(".md"), prefix.with_suffix(".json")


def _format_markdown(
    suite: SuiteVerification,
    trace: LayerTraceReport | None,
    command: str,
    timestamp_utc: str,
    overall_passed: bool,
) -> str:
    lines = [
        f"# Verification Report: `{suite.backend}` on `{suite.model_id}`",
        "",
        f"- **Status:** {'PASS' if overall_passed else 'FAIL'}",
        f"- **Timestamp (UTC):** {timestamp_utc}",
        f"- **Command:** `{command}`",
        f"- **Host:** {platform.node()} ({platform.machine()}, Python {platform.python_version()})",
        f"- **Encrypted layers:** {suite.n_encrypted_layers} (Method A={suite.layout_counts['A']}, Method B={suite.layout_counts['B']})",
        f"- **Setup:** keygen {suite.keygen_seconds:.3f} s, weight encoding {suite.encoding_seconds:.3f} s ({suite.encoded_plaintexts} plaintexts)",
        f"- **Tolerances:** encrypted vs reference logit tol `< {suite.logit_err_tol:g}`, NumPy vs HF tol `< {suite.numpy_hf_tol:g}`, near-tie gap threshold `< {suite.near_tie_gap:g}`",
        f"- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.",
        "",
        "## Three-Way Prompt Comparison",
        "",
        "Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. "
        "A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.",
        "",
        "| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |",
        "| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |",
    ]
    for p in suite.prompts:
        warm = "n/a" if p.warm_mean_seconds is None else f"{p.warm_mean_seconds:.3f}"
        near = "none" if not p.near_tie_steps else ",".join(str(i) for i in p.near_tie_steps)
        lines.append(
            f"| `{p.prompt}` | {p.n_tokens} | {'yes' if p.tokens_identical_all_three else 'NO'} "
            f"| {'yes' if p.all_steps_certified else 'NO'} "
            f"| {p.max_abs_err_enc_vs_numpy:.3e} | {p.max_abs_err_enc_vs_hf:.3e} "
            f"| {p.max_abs_err_numpy_vs_hf:.3e} | {p.min_ref_gap:.3e} | {p.max_margin_ratio:.3e} "
            f"| {p.top5_exact_matches}/{p.n_tokens} | {near} "
            f"| {p.prefill_seconds:.3f} | {warm} | {'PASS' if p.passed else 'FAIL'} |"
        )

    lines.extend(["", "### Token Sequence SHA-256 Digests and Continuations", ""])
    lines.append("SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).")
    lines.append("")
    for p in suite.prompts:
        lines.append(f"#### Prompt: `{p.prompt}`")
        lines.append(f"- Continuation (encrypted): `{json.dumps(p.encrypted_text)}`")
        if p.hf_text != p.encrypted_text:
            lines.append(f"- Continuation (HF): `{json.dumps(p.hf_text)}`")
        lines.append(f"- HF SHA-256: `{p.hf_sha256}`")
        lines.append(f"- NumPy SHA-256: `{p.numpy_sha256}`")
        lines.append(f"- Encrypted SHA-256: `{p.encrypted_sha256}`")
        lines.append(
            f"- Encrypted calls: {p.encrypted_calls}/{p.expected_encrypted_calls}; "
            f"first divergences: hf_vs_np={p.first_divergence_hf_vs_numpy}, "
            f"hf_vs_enc={p.first_divergence_hf_vs_encrypted}, "
            f"np_vs_enc={p.first_divergence_numpy_vs_encrypted}"
        )
        if p.failure_reasons:
            lines.append(f"- Failure reasons: {'; '.join(p.failure_reasons)}")
        lines.append("")

    if trace is not None:
        lines.extend([
            "## Layer-Wise Error Trace",
            "",
            format_trace_markdown(trace),
            "",
        ])

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mock", "openfhe", "gpu", "gpu-desilo"], required=True)
    parser.add_argument("--model", default="roneneldan/TinyStories-1M")
    parser.add_argument("--tokens", type=int, default=20)
    parser.add_argument("--prompts-file", default=None)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--trace-prompt", default=None)
    parser.add_argument("--skip-trace", action="store_true")
    parser.add_argument("--logit-tol", type=float, default=1e-3)
    parser.add_argument("--numpy-hf-tol", type=float, default=1e-4)
    parser.add_argument("--near-tie-gap", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    configure_threads()
    from model.runtime import build_runtime

    prompts = _load_prompts(args.prompts_file, args.max_prompts)
    md_path, json_path = _out_paths(args.out, args.backend, args.model)

    runtime = build_runtime(args.backend, args.model, include_reference=True)
    assert runtime.reference is not None
    numpy_ref = NumPyGPTNeo.from_state_dict(
        runtime.reference.config, runtime.reference.state_dict()
    )

    suite = verify_suite(
        args.backend,
        args.model,
        prompts=prompts,
        n_tokens=args.tokens,
        runtime=runtime,
        numpy_ref=numpy_ref,
        logit_err_tol=args.logit_tol,
        numpy_hf_tol=args.numpy_hf_tol,
        near_tie_gap=args.near_tie_gap,
    )

    trace: LayerTraceReport | None = None
    trace_passed = True
    if not args.skip_trace:
        trace_prompt = args.trace_prompt or prompts[0]
        trace = trace_layers(runtime.reference, runtime.model, runtime.tokenizer, trace_prompt)
        trace_passed = (
            trace.max_propagated_err < args.logit_tol
            and trace.max_isolated_err < args.logit_tol
        )

    overall_passed = suite.passed and trace_passed
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd_parts = [
        "uv run --locked python scripts/verify.py",
        f"--backend {args.backend}",
        f"--model {args.model}",
        f"--tokens {args.tokens}",
    ]
    if args.prompts_file:
        cmd_parts.append(f"--prompts-file {args.prompts_file}")
    if args.max_prompts is not None:
        cmd_parts.append(f"--max-prompts {args.max_prompts}")
    if args.trace_prompt is not None:
        cmd_parts.append(f"--trace-prompt {json.dumps(args.trace_prompt)}")
    if args.out:
        cmd_parts.append(f"--out {args.out}")
    command = " ".join(cmd_parts)

    payload: dict[str, Any] = {
        "timestamp_utc": timestamp_utc,
        "command": command,
        "overall_passed": overall_passed,
        "trace_passed": trace_passed,
        "suite": suite.to_dict(),
        "trace": None if trace is None else trace.to_dict(),
    }

    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(
        _format_markdown(suite, trace, command, timestamp_utc, overall_passed),
        encoding="utf-8",
    )

    print(
        f"[{'PASS' if overall_passed else 'FAIL'}] {args.backend} | {args.model} | "
        f"{len(prompts)} prompts x {args.tokens} tokens | "
        f"wrote {md_path} and {json_path}",
        flush=True,
    )
    for p in suite.prompts:
        print(
            f"  {p.prompt!r}: identical={p.tokens_identical_all_three} "
            f"certified={p.all_steps_certified} "
            f"max_err_np={p.max_abs_err_enc_vs_numpy:.3e} "
            f"min_gap={p.min_ref_gap:.3e} "
            f"top5={p.top5_exact_matches}/{p.n_tokens} "
            f"status={'PASS' if p.passed else 'FAIL'}",
            flush=True,
        )
        for reason in p.failure_reasons:
            print(f"    reason: {reason}", flush=True)
    if trace is not None:
        print(
            f"  trace ({trace.prompt!r}): max_isolated={trace.max_isolated_err:.3e}, "
            f"max_propagated={trace.max_propagated_err:.3e}, "
            f"status={'PASS' if trace_passed else 'FAIL'}",
            flush=True,
        )

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
