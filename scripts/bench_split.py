"""Benchmark client/server split policies and QKV fusion on TinyStories."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np
from torch import nn

from fhe.context import configure_threads
from model.encrypted_linear import EncryptedLinear
from model.runtime import build_runtime
from model.split import SplitPolicy, parse_split_policy
from model.streaming import stream_tokens


DEFAULT_POLICIES = (
    "all,none,attention,mlp,lm_head,no_lm_head,first:2,last:2,all+fuse_qkv,attention+fuse_qkv"
)

NETWORK_PROFILES = (
    ("localhost", 0.0, float("inf")),
    ("lan", 0.0005, 1e9 / 8.0),
    ("wan", 0.030, 100e6 / 8.0),
)


@dataclass(frozen=True)
class CiphertextSizes:
    input_bytes: int
    output_bytes_by_method: dict[str, int]
    source: str


def short_model_name(model_id: str) -> str:
    tail = model_id.rstrip("/").rsplit("/", 1)[-1]
    match = re.fullmatch(r"TinyStories-(.+)", tail)
    raw = match.group(1) if match is not None else tail
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw)


def parse_policy_list(raw: str, *, fuse_qkv: bool = False) -> list[SplitPolicy]:
    sep = ";" if ";" in raw else ","
    specs = [item.strip() for item in raw.split(sep) if item.strip()]
    if not specs:
        raise ValueError("at least one policy must be provided")
    override = True if fuse_qkv else None
    return [parse_split_policy(spec, fuse_qkv=override) for spec in specs]


def _serialize_openfhe_size(ct) -> int | None:
    try:
        from openfhe import BINARY, Serialize
    except ImportError:
        return None
    try:
        return len(Serialize(ct, BINARY))
    except TypeError:
        return None


def _probe_openfhe_ct_sizes(compact: bool = False) -> CiphertextSizes:
    from fhe.backend import OpenFHEBackend
    from fhe.matvec import pack_input
    from fhe.parties import Server

    backend, keys = OpenFHEBackend.create(compact_outputs=compact)
    server = Server(backend, compact_outputs=compact)
    rng = np.random.default_rng(0)
    spec_a = server.register_linear("probe_a", rng.standard_normal((4, 4)) * 0.1, method="A")
    spec_b = server.register_linear("probe_b", rng.standard_normal((4, 4)) * 0.1, method="B")
    x = rng.standard_normal(4) * 0.1
    ct_in = keys.encrypt(pack_input(spec_a, x, backend.slots))
    out_a = server.linear("probe_a", ct_in)
    out_b = server.linear("probe_b", ct_in)

    in_bytes = _serialize_openfhe_size(ct_in)
    a_bytes = _serialize_openfhe_size(out_a[0])
    b_bytes = _serialize_openfhe_size(out_b[0])
    if in_bytes is None or a_bytes is None or b_bytes is None:
        raise RuntimeError("failed to serialize OpenFHE probe ciphertexts")
    return CiphertextSizes(
        input_bytes=in_bytes,
        output_bytes_by_method={"A": a_bytes, "B": b_bytes},
        source="estimated_from_openfhe_ct_size",
    )


class _CiphertextSampler:
    """Capture one sample input/output ciphertext per method without serializing inside timed calls."""

    def __init__(self, server):
        self.server = server
        self.compact = server.compact_outputs
        self.sample_in = None
        self.sample_out_by_method: dict[str, object] = {}
        self.out_cts_by_method: dict[str, int] = {"A": 0, "B": 0}
        self._orig_linear = server.linear
        self._orig_linear_many = server.linear_many

    def _record(self, names, ct_x, grouped_outputs):
        if self.sample_in is None:
            self.sample_in = ct_x
        for name, outputs in zip(names, grouped_outputs):
            method = self.server.layers[name].spec.method
            self.out_cts_by_method[method] = self.out_cts_by_method.get(method, 0) + len(outputs)
            if method not in self.sample_out_by_method and outputs:
                self.sample_out_by_method[method] = outputs[0]

    def _wrapped_linear(self, name, ct_x):
        outputs = self._orig_linear(name, ct_x)
        self._record((name,), ct_x, (outputs,))
        return outputs

    def _wrapped_linear_many(self, names, ct_x):
        grouped = self._orig_linear_many(names, ct_x)
        self._record(names, ct_x, grouped)
        return grouped

    def __enter__(self):
        self.server.linear = self._wrapped_linear
        self.server.linear_many = self._wrapped_linear_many
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.linear = self._orig_linear
        self.server.linear_many = self._orig_linear_many

    def measure_sizes(self, fallback_probe: list[CiphertextSizes | None]) -> CiphertextSizes:
        if self.sample_in is None:
            return CiphertextSizes(0, {"A": 0, "B": 0}, "zero_traffic")
        in_bytes = _serialize_openfhe_size(self.sample_in)
        out_by_method = {}
        for method, ct in self.sample_out_by_method.items():
            size = _serialize_openfhe_size(ct)
            if size is not None:
                out_by_method[method] = size
        if in_bytes is not None and len(out_by_method) == len(self.sample_out_by_method):
            return CiphertextSizes(in_bytes, out_by_method, "measured_openfhe_serialize")
        if fallback_probe[0] is None:
            fallback_probe[0] = _probe_openfhe_ct_sizes(self.compact)
        return fallback_probe[0]


def _client_linear_stats(model: nn.Module) -> tuple[int, int, int]:
    """Return (plaintext_linear_count, flops_per_token, param_count) for nn.Linear layers on the client."""
    count = 0
    flops = 0
    params = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            count += 1
            bias_ops = module.out_features if module.bias is not None else 0
            flops += 2 * module.out_features * module.in_features + bias_ops
            params += module.out_features * module.in_features + bias_ops
    return count, flops, params


def _model_network_latency(compute_s: float, round_trips: float, total_bytes: float) -> dict[str, float]:
    modeled = {}
    for name, rtt_s, bw_bps in NETWORK_PROFILES:
        tx_s = 0.0 if math.isinf(bw_bps) else total_bytes / bw_bps
        modeled[name] = compute_s + round_trips * rtt_s + tx_s
    return modeled


def _mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def benchmark_policy(
    backend_name: str,
    model_id: str,
    policy: SplitPolicy,
    prompt: str,
    tokens: int,
    reference_ids: list[int] | None,
    fallback_probe: list[CiphertextSizes | None],
    compact: bool = False,
):
    need_ref = reference_ids is None
    runtime = build_runtime(backend_name, model_id, include_reference=need_ref, split=policy,
                             compact_outputs=compact)

    reference_result = None
    if need_ref:
        ref_steps = list(stream_tokens(runtime.reference, runtime.tokenizer, prompt, tokens))
        reference_ids = [step.token_id for step in ref_steps]
        ref_warm = [step.seconds for step in ref_steps[1:]]
        total_linear_layers, total_linear_flops, total_linear_params = _client_linear_stats(runtime.reference)
        prompt_tokens = int(runtime.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1])
        reference_result = {
            "prompt_tokens": prompt_tokens,
            "token_ids": reference_ids,
            "continuation": "".join(step.text for step in ref_steps),
            "prefill_s": ref_steps[0].seconds if ref_steps else 0.0,
            "warm_s_per_token": _mean_or_none(ref_warm),
            "total_linear_layers": total_linear_layers,
            "total_linear_flops_per_token": total_linear_flops,
            "total_linear_params": total_linear_params,
        }

    encrypted_layers = sum(1 for m in runtime.model.modules() if isinstance(m, EncryptedLinear))
    client_layers, client_flops, client_params = _client_linear_stats(runtime.model)

    step_records = []
    with _CiphertextSampler(runtime.server) as sampler:
        iterator = iter(stream_tokens(runtime.model, runtime.tokenizer, prompt, tokens))
        for _ in range(tokens):
            timings_before = dict(runtime.client.timings)
            counters_before = dict(runtime.backend.counters)
            stats_before = dict(runtime.server.stats)
            methods_before = dict(sampler.out_cts_by_method)
            try:
                step = next(iterator)
            except StopIteration:
                break
            encrypt_s = runtime.client.timings["encrypt"] - timings_before["encrypt"]
            server_s = runtime.client.timings["server"] - timings_before["server"]
            decrypt_s = runtime.client.timings["decrypt"] - timings_before["decrypt"]
            client_other_s = step.seconds - (encrypt_s + server_s + decrypt_s)
            step_records.append({
                "index": step.index,
                "token_id": step.token_id,
                "text": step.text,
                "seconds": step.seconds,
                "server_s": server_s,
                "encrypt_s": encrypt_s,
                "decrypt_s": decrypt_s,
                "client_other_s": client_other_s,
                "layer_calls": runtime.server.stats["layer_calls"] - stats_before["layer_calls"],
                "round_trips": runtime.server.stats["round_trips"] - stats_before["round_trips"],
                "uploaded_cts": runtime.server.stats["uploaded_cts"] - stats_before["uploaded_cts"],
                "downloaded_cts": runtime.server.stats["downloaded_cts"] - stats_before["downloaded_cts"],
                "out_cts_by_method": {
                    m: sampler.out_cts_by_method.get(m, 0) - methods_before.get(m, 0)
                    for m in ("A", "B")
                },
                "rotate": runtime.backend.counters["rotate"] - counters_before["rotate"],
                "mul_plain": runtime.backend.counters["mul_plain"] - counters_before["mul_plain"],
                "encrypt": runtime.backend.counters["encrypt"] - counters_before["encrypt"],
                "decrypt": runtime.backend.counters["decrypt"] - counters_before["decrypt"],
            })

    ct_sizes = sampler.measure_sizes(fallback_probe)

    for rec in step_records:
        rec["bytes_up"] = rec["uploaded_cts"] * ct_sizes.input_bytes
        rec["bytes_down"] = sum(
            count * ct_sizes.output_bytes_by_method.get(method, 0)
            for method, count in rec["out_cts_by_method"].items()
        )

    warm_records = step_records[1:] if len(step_records) > 1 else step_records
    warm_s = _mean_or_none([r["seconds"] for r in warm_records]) or 0.0
    warm_server_s = _mean_or_none([r["server_s"] for r in warm_records]) or 0.0
    warm_encrypt_s = _mean_or_none([r["encrypt_s"] for r in warm_records]) or 0.0
    warm_decrypt_s = _mean_or_none([r["decrypt_s"] for r in warm_records]) or 0.0
    warm_client_other_s = _mean_or_none([r["client_other_s"] for r in warm_records]) or 0.0

    calls_per_token = _mean_or_none([r["layer_calls"] for r in warm_records]) or 0.0
    round_trips_per_token = _mean_or_none([r["round_trips"] for r in warm_records]) or 0.0
    rotations_per_token = _mean_or_none([r["rotate"] for r in warm_records]) or 0.0
    mul_plain_per_token = _mean_or_none([r["mul_plain"] for r in warm_records]) or 0.0
    encryptions_per_token = _mean_or_none([r["encrypt"] for r in warm_records]) or 0.0
    decryptions_per_token = _mean_or_none([r["decrypt"] for r in warm_records]) or 0.0
    bytes_up_per_token = _mean_or_none([r["bytes_up"] for r in warm_records]) or 0.0
    bytes_down_per_token = _mean_or_none([r["bytes_down"] for r in warm_records]) or 0.0
    total_bytes_per_token = bytes_up_per_token + bytes_down_per_token

    token_ids = [r["token_id"] for r in step_records]
    matched_ids = sum(a == b for a, b in zip(token_ids, reference_ids))

    result = {
        "policy": policy.label + ("+compact" if compact else ""),
        "base_policy": policy.name,
        "compact": compact,
        "fuse_qkv": policy.fuse_qkv,
        "encrypted_layers": encrypted_layers,
        "client_linear_layers": client_layers,
        "setup_keygen_s": runtime.keygen_seconds,
        "setup_encoding_s": runtime.encoding_seconds,
        "setup_encoded_plaintexts": runtime.encoded_plaintexts,
        "calls_per_token": calls_per_token,
        "round_trips_per_token": round_trips_per_token,
        "rotations_per_token": rotations_per_token,
        "plain_mults_per_token": mul_plain_per_token,
        "encryptions_per_token": encryptions_per_token,
        "decryptions_per_token": decryptions_per_token,
        "prefill_s": step_records[0]["seconds"] if step_records else 0.0,
        "warm_emissions": len(step_records) - 1 if len(step_records) > 1 else 0,
        "warm_s": warm_s,
        "warm_server_s": warm_server_s,
        "warm_encrypt_s": warm_encrypt_s,
        "warm_decrypt_s": warm_decrypt_s,
        "warm_client_other_s": warm_client_other_s,
        "bytes_up_per_token": bytes_up_per_token,
        "bytes_down_per_token": bytes_down_per_token,
        "total_bytes_per_token": total_bytes_per_token,
        "traffic_source": ct_sizes.source,
        "ciphertext_sizes_bytes": asdict(ct_sizes),
        "modeled_latency_s": _model_network_latency(warm_s, round_trips_per_token, total_bytes_per_token),
        "client_linear_flops_per_token": client_flops,
        "client_linear_params": client_params,
        "greedy_matches": matched_ids,
        "tokens_requested": tokens,
        "greedy_match_all": matched_ids == tokens and len(token_ids) == tokens,
        "token_ids": token_ids,
        "continuation": "".join(r["text"] for r in step_records),
    }
    return result, reference_result


def _fmt_int_or_float(value: float) -> str:
    return f"{int(round(value)):,}" if abs(value - round(value)) < 1e-6 else f"{value:,.2f}"


def _fmt_mb(n_bytes: float) -> str:
    return f"{n_bytes / 1e6:.2f}"


def _fmt_mflops(flops: int) -> str:
    return f"{flops / 1e6:.3f}"


def render_markdown(payload: dict) -> str:
    meta = payload["metadata"]
    ref = payload["reference"]
    rows = payload["policies"]
    total_params = ref["total_linear_params"]
    total_flops = ref["total_linear_flops_per_token"]

    traffic_sources = sorted({r["traffic_source"] for r in rows if r["traffic_source"] != "zero_traffic"})
    if "measured_openfhe_serialize" in traffic_sources:
        traffic_note = (
            "Ciphertext sizes measured directly with `openfhe.Serialize(..., BINARY)` on ciphertexts "
            "produced during the run."
        )
    elif "estimated_from_openfhe_ct_size" in traffic_sources:
        traffic_note = (
            "Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS "
            "serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext)."
        )
        if meta["backend"] == "mock":
            traffic_note = "Compute timings are from the `mock` backend (NumPy, NOT encrypted). " + traffic_note
    else:
        traffic_note = "Zero encrypted ciphertexts transferred."

    lines = [
        f"# Split Policy Benchmark: `{meta['backend']}` on `{meta['model']}`",
        "",
        f"Command: `{meta['command']}`",
        "",
        f"- Backend: `{meta['backend']}` | Model: `{meta['model']}`",
        f"- Prompt: {json.dumps(meta['prompt'])} ({ref['prompt_tokens']} prompt tokens) | Generated tokens: {meta['tokens']} (1 prefill + {max(meta['tokens'] - 1, 0)} warm cached decode)",
        f"- Plaintext reference: prefill {ref['prefill_s']:.4f} s, warm {ref['warm_s_per_token'] or 0.0:.4f} s/token, continuation {json.dumps(ref['continuation'])}",
        f"- Total linear layers: {ref['total_linear_layers']} ({total_flops / 1e6:.3f} MFLOPs/token, {total_params:,} linear params)",
        f"- Traffic note: {traffic_note}",
        "- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.",
        "- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.",
        "",
        "## Compute, Counters, and Client Work (per warm token)",
        "",
        "| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in rows:
        pct_weights = (100.0 * r["client_linear_params"] / total_params) if total_params else 0.0
        lines.append(
            f"| `{r['policy']}` | {r['encrypted_layers']} | {_fmt_int_or_float(r['calls_per_token'])} "
            f"| {_fmt_int_or_float(r['round_trips_per_token'])} | {_fmt_int_or_float(r['rotations_per_token'])} "
            f"| {_fmt_int_or_float(r['plain_mults_per_token'])} | {_fmt_int_or_float(r['encryptions_per_token'])} "
            f"| {_fmt_int_or_float(r['decryptions_per_token'])} | {r['prefill_s']:.3f} | {r['warm_s']:.3f} "
            f"| {r['warm_server_s']:.3f} | {r['warm_encrypt_s']:.3f} | {r['warm_decrypt_s']:.3f} "
            f"| {r['warm_client_other_s']:.3f} | {_fmt_mflops(r['client_linear_flops_per_token'])} "
            f"| {pct_weights:.1f}% | {r['greedy_matches']}/{r['tokens_requested']} |"
        )

    lines.extend([
        "",
        "## Traffic and Modeled End-to-End Latency (per warm token)",
        "",
        "Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.",
        "Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).",
        "",
        "| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for r in rows:
        lat = r["modeled_latency_s"]
        lines.append(
            f"| `{r['policy']}` | {_fmt_int_or_float(r['round_trips_per_token'])} "
            f"| {_fmt_mb(r['bytes_up_per_token'])} | {_fmt_mb(r['bytes_down_per_token'])} "
            f"| {_fmt_mb(r['total_bytes_per_token'])} | {lat['localhost']:.3f} "
            f"| {lat['lan']:.3f} | {lat['wan']:.3f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="mock", help="backend name passed to build_runtime (e.g. mock, openfhe, gpu)")
    parser.add_argument("--model", default="roneneldan/TinyStories-1M", help="Hugging Face TinyStories model ID")
    parser.add_argument("--policies", default=DEFAULT_POLICIES,
                        help="comma-separated (or ';'-separated) split policies")
    parser.add_argument("--fuse-qkv", action="store_true", help="enable QKV fusion for all listed policies")
    parser.add_argument("--tokens", type=int, default=5, help="number of tokens to generate per policy")
    parser.add_argument("--compact", action="store_true",
                        help="compact method A outputs on the server (policy labels get a +compact suffix)")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.tokens <= 0:
        parser.error("--tokens must be positive")

    policies = parse_policy_list(args.policies, fuse_qkv=args.fuse_qkv)
    configure_threads()

    command = (
        f"uv run --locked python scripts/bench_split.py --backend {args.backend} "
        f"--model {args.model} --policies {args.policies} --tokens {args.tokens} "
        f"--prompt {json.dumps(args.prompt)}"
    )
    if args.fuse_qkv:
        command += " --fuse-qkv"
    if args.compact:
        command += " --compact"

    reference = None
    reference_ids = None
    results = []
    fallback_probe: list[CiphertextSizes | None] = [None]

    for policy in policies:
        print(f"Running [{args.backend}] {args.model} split={policy.label} ...", flush=True)
        row, maybe_ref = benchmark_policy(
            args.backend, args.model, policy, args.prompt, args.tokens, reference_ids, fallback_probe,
            compact=args.compact,
        )
        if maybe_ref is not None:
            reference = maybe_ref
            reference_ids = maybe_ref["token_ids"]
        results.append(row)
        print(
            f"  done: prefill={row['prefill_s']:.3f}s warm={row['warm_s']:.3f}s/tok "
            f"calls={int(row['calls_per_token'])} rts={int(row['round_trips_per_token'])} "
            f"traffic={row['total_bytes_per_token'] / 1e6:.2f}MB "
            f"match={row['greedy_matches']}/{row['tokens_requested']}",
            flush=True,
        )

    payload = {
        "metadata": {
            "backend": args.backend,
            "model": args.model,
            "model_short": short_model_name(args.model),
            "prompt": args.prompt,
            "tokens": args.tokens,
            "policies": [p.label for p in policies],
            "command": command,
            "network_profiles": {
                name: {"rtt_s": rtt_s, "bandwidth_bytes_per_s": None if math.isinf(bw) else bw}
                for name, rtt_s, bw in NETWORK_PROFILES
            },
        },
        "reference": reference,
        "policies": results,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"split_{args.backend}_{short_model_name(args.model)}" + ("_compact" if args.compact else "")
    md_path = args.out_dir / f"{stem}.md"
    json_path = args.out_dir / f"{stem}.json"
    md_path.write_text(render_markdown(payload))
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {md_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
