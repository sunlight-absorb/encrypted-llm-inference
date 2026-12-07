"""CLI entry point for standalone server-side non-linear CKKS experiments.

Example:
    uv run --locked python -m experiments.server_nonlinear --exp gelu
    uv run --locked python -m experiments.server_nonlinear --exp all --repeats 3
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .attention import (
    diagnose_hard_block_softmax,
    run_attention_scores_experiment,
    run_softmax_experiment,
)
from .capture import (
    LONG_PROMPT,
    SHORT_PROMPT,
    capture_block,
    capture_global_ranges,
    load_tinystories_1m,
    tokenize_prefix,
)
from .context import clear_openfhe_caches
from .gelu import run_gelu_experiment
from .layernorm import run_layernorm_experiment
from .mlp import run_fused_mlp_experiment


def _mb(n_bytes: int) -> float:
    return n_bytes / 1_000_000.0


def _print_gelu(results):
    print("\n=== Experiment 1: Server-side GELU (gelu_new, Chebyshev) ===")
    print(
        f"{'Deg':>4} {'Depth':>5} {'Used':>4} {'RingDim':>7} {'KeyGen(s)':>9} {'EvalKeys(MB)':>12} "
        f"{'Srv(ms)':>8} {'MaxErr':>10} {'MeanErr':>10} {'Match':>6} {'MaxLogitDiff':>12}"
    )
    for r in results:
        ci = r.context_info
        tc = r.token_check
        print(
            f"{r.degree:4d} {ci.depth:5d} {r.levels_consumed:4d} {ci.ring_dim:7d} "
            f"{ci.keygen_seconds:9.3f} {_mb(ci.total_eval_key_bytes):12.2f} "
            f"{r.server_seconds * 1e3:8.1f} {r.max_abs_error:10.3e} {r.mean_abs_error:10.3e} "
            f"{str(tc.greedy_match):>6} {tc.max_abs_logit_diff:12.3e}"
        )
        oob_parts = []
        for o in r.out_of_interval:
            val_str = f"ERR({o['status'].split(': ')[-1]})" if o["status"] != "ok" else f"{o['abs_error']:.2e}"
            oob_parts.append(f"x={o['x']:+.1f}:{val_str}")
        print(f"     OOB [{r.interval[0]}, {r.interval[1]}]: {', '.join(oob_parts)}")


def _print_mlp(baseline, fused):
    print("\n=== Experiment 2: Fused Server MLP vs Two-Round-Trip Baseline ===")
    print(
        f"Baseline (2 RTT, N={baseline.ring_dim}, depth={baseline.depth}): "
        f"total={baseline.total_seconds * 1e3:.1f} ms "
        f"(enc={baseline.encrypt_seconds * 1e3:.1f}, srv={baseline.server_seconds * 1e3:.1f}, "
        f"dec={baseline.decrypt_seconds * 1e3:.1f}, gelu={baseline.client_gelu_seconds * 1e3:.3f}), "
        f"wire={_mb(baseline.wire_bytes):.2f} MB, "
        f"rots={baseline.rotations}, mults={baseline.plain_mults}, "
        f"max_err={baseline.max_abs_error:.3e}, match={baseline.token_check.greedy_match}"
    )
    print(
        f"{'Deg':>4} {'Depth':>5} {'Used':>4} {'RingDim':>7} {'KeyGen(s)':>9} {'EvalKeys(MB)':>12} "
        f"{'Wire(MB)':>8} {'Total(ms)':>9} {'Srv(ms)':>8} {'Slowdown':>8} {'MaxErr':>10} {'Match':>6} {'MaxLogitDiff':>12}"
    )
    for r in fused:
        ci = r.context_info
        tc = r.token_check
        ratio = r.total_seconds / baseline.total_seconds
        print(
            f"{r.gelu_degree:4d} {ci.depth:5d} {r.levels_consumed:4d} {ci.ring_dim:7d} "
            f"{ci.keygen_seconds:9.3f} {_mb(ci.total_eval_key_bytes):12.2f} "
            f"{_mb(r.wire_bytes):8.2f} {r.total_seconds * 1e3:9.1f} {r.server_seconds * 1e3:8.1f} {ratio:7.2f}x "
            f"{r.max_abs_error:10.3e} {str(tc.greedy_match):>6} {tc.max_abs_logit_diff:12.3e}"
        )


def _print_attn(results):
    print("\n=== Experiment 3a: Attention Scores q.K^T (ct x ct, 1 head) ===")
    print(
        f"{'T':>4} {'Packing':<18} {'Depth':>5} {'RingDim':>7} {'KeyGen(s)':>9} {'EvalKeys(MB)':>12} "
        f"{'ct*ct':>5} {'Rots':>5} {'Srv(ms)':>8} {'MaxErr':>10} {'Match':>6}"
    )
    for r in results:
        ci = r.context_info
        print(
            f"{r.context_len:4d} {r.packing:<18} {ci.depth:5d} {ci.ring_dim:7d} "
            f"{ci.keygen_seconds:9.3f} {_mb(ci.total_eval_key_bytes):12.2f} "
            f"{r.ct_ct_mults:5d} {r.rotations:5d} {r.server_seconds * 1e3:8.1f} "
            f"{r.max_abs_error:10.3e} {str(r.token_check.greedy_match):>6}"
        )


def _print_softmax(results):
    print("\n=== Experiment 3b: Server-side Softmax (Chebyshev exp + Goldschmidt 1/Z) ===")
    print(
        f"{'T':>4} {'Depth':>5} {'Used':>4} {'RingDim':>7} {'KeyGen(s)':>9} {'EvalKeys(MB)':>12} "
        f"{'Srv(ms)':>8} {'MaxErr':>10} {'ProbSum':>8} {'Match':>6} {'MaxLogitDiff':>12}"
    )
    for r in results:
        ci = r.context_info
        tc = r.token_check
        print(
            f"{r.context_len:4d} {ci.depth:5d} {r.levels_consumed:4d} {ci.ring_dim:7d} "
            f"{ci.keygen_seconds:9.3f} {_mb(ci.total_eval_key_bytes):12.2f} "
            f"{r.server_seconds * 1e3:8.1f} {r.max_abs_error:10.3e} {r.prob_sum:8.5f} "
            f"{str(tc.greedy_match):>6} {tc.max_abs_logit_diff:12.3e}"
        )


def _print_layernorm(results):
    print("\n=== Experiment 4: Server-side LayerNorm ===")
    print(
        f"{'Variant':<28} {'Depth':>5} {'Used':>4} {'RingDim':>7} {'KeyGen(s)':>9} {'EvalKeys(MB)':>12} "
        f"{'Srv(ms)':>8} {'MaxErr':>10} {'MeanErr':>10} {'Match':>6} {'MaxLogitDiff':>12}"
    )
    for r in results:
        ci = r.context_info
        tc = r.token_check
        print(
            f"{r.label:<28} {ci.depth:5d} {r.levels_consumed:4d} {ci.ring_dim:7d} "
            f"{ci.keygen_seconds:9.3f} {_mb(ci.total_eval_key_bytes):12.2f} "
            f"{r.server_seconds * 1e3:8.1f} {r.max_abs_error:10.3e} {r.mean_abs_error:10.3e} "
            f"{str(tc.greedy_match):>6} {tc.max_abs_logit_diff:12.3e}"
        )


def main():
    parser = argparse.ArgumentParser(description="Server-side non-linear CKKS experiments on TinyStories-1M")
    parser.add_argument(
        "--exp",
        choices=("all", "gelu", "mlp", "attention", "softmax", "layernorm"),
        default="all",
        help="Which experiment to run",
    )
    parser.add_argument("--block", type=int, default=0, help="Transformer block index (default: 0)")
    parser.add_argument("--head", type=int, default=0, help="Attention head index (default: 0)")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per measurement")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    model, tokenizer = load_tinystories_1m()
    short_ids = tokenize_prefix(tokenizer, SHORT_PROMPT)
    long_ids = tokenize_prefix(tokenizer, LONG_PROMPT, max_tokens=64)
    captured = capture_block(model, short_ids, block_idx=args.block, position=-1)
    ranges = capture_global_ranges(model, long_ids)

    print(
        f"Model: roneneldan/TinyStories-1M | hidden={model.config.hidden_size} "
        f"heads={model.config.num_heads} head_dim={model.config.hidden_size // model.config.num_heads} "
        f"layers={model.config.num_layers}"
    )
    print(f"Short prompt: {SHORT_PROMPT!r} ({short_ids.shape[1]} tokens), position={captured.position}")
    print(f"Observed global GELU input range (64 tokens, all 8 blocks): {ranges['gelu_input']}")
    print(f"Observed global LayerNorm var range (64 tokens, all 8 blocks): {ranges['ln_var_global']}")

    payload = {"ranges": ranges}

    if args.exp in ("all", "gelu"):
        gelu_res = run_gelu_experiment(model, tokenizer, short_ids, captured, repeats=args.repeats)
        _print_gelu(gelu_res)
        payload["gelu"] = [asdict(r) for r in gelu_res]
        clear_openfhe_caches()

    if args.exp in ("all", "mlp"):
        base, fused = run_fused_mlp_experiment(model, tokenizer, short_ids, captured, repeats=args.repeats)
        _print_mlp(base, fused)
        payload["mlp"] = {"baseline": asdict(base), "fused": [asdict(r) for r in fused]}
        clear_openfhe_caches()

    if args.exp in ("all", "attention"):
        attn_res = run_attention_scores_experiment(
            model, tokenizer, LONG_PROMPT, block_idx=args.block, head_idx=args.head, repeats=args.repeats
        )
        _print_attn(attn_res)
        payload["attention_scores"] = [asdict(r) for r in attn_res]
        clear_openfhe_caches()

    if args.exp in ("all", "softmax"):
        sm_res = run_softmax_experiment(
            model, tokenizer, LONG_PROMPT, block_idx=args.block, head_idx=args.head, repeats=args.repeats
        )
        _print_softmax(sm_res)
        hard_diag = diagnose_hard_block_softmax(model, tokenizer, LONG_PROMPT, block_idx=2, head_idx=0, seq_len=16)
        print(
            f"Hard-block diagnostic (block {hard_diag.block_idx} head {hard_diag.head_idx}, T={hard_diag.context_len}): "
            f"head scores={hard_diag.head_score_range[0]:.2f}..{hard_diag.head_score_range[1]:.2f}, "
            f"block scores={hard_diag.block_score_range[0]:.2f}..{hard_diag.block_score_range[1]:.2f}, "
            f"exp domain={hard_diag.exp_domain_used}, deg={hard_diag.exp_degree}, "
            f"true_max_exp={hard_diag.true_shifted_exp_max:.3e}, "
            f"cheb_err={hard_diag.cheb_exp_max_abs_error:.3e} "
            f"(approx range [{hard_diag.cheb_exp_min_val:.3e}, {hard_diag.cheb_exp_max_val:.3e}])"
        )
        payload["softmax"] = [asdict(r) for r in sm_res]
        payload["softmax_hard_block"] = asdict(hard_diag)
        clear_openfhe_caches()

    if args.exp in ("all", "layernorm"):
        ln_res = run_layernorm_experiment(model, tokenizer, short_ids, captured, repeats=args.repeats)
        _print_layernorm(ln_res)
        payload["layernorm"] = [asdict(r) for r in ln_res]
        clear_openfhe_caches()

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote JSON results to {args.json}")


if __name__ == "__main__":
    main()
