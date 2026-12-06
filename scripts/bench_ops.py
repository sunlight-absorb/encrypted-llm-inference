"""Measure OpenFHE primitives and select a TinyStories model for Phase 0."""

import os
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from results import RESULTS, write_section

from fhe.context import (
    DEPTH,
    FIRST_MOD_BITS,
    RING_DIM,
    SCALE_BITS,
    SLOTS,
    configure_threads,
    make_context,
)

configure_threads()

import numpy as np
import psutil
from fhe.matvec import MEMORY_CAP, OperationCosts, layer_choices


HEADING = "## Phase 0 calibration"
MODELS = (("1M", 64), ("3M", 128), ("8M", 256))


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _gpu_name():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return ", ".join(result.stdout.strip().splitlines()) or "none detected"
    except (OSError, subprocess.SubprocessError):
        return "not detected (nvidia-smi unavailable or failed)"


def _median_ms(operation):
    for _ in range(5):
        operation()
    samples = []
    for _ in range(50):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def _plaintext_bytes(cc, values):
    # Keep a batch alive so RSS growth includes the native allocations owned by
    # encoded plaintexts rather than just the size of a Python wrapper.
    process = psutil.Process()
    baseline = process.memory_info().rss
    plaintexts = [cc.MakeCKKSPackedPlaintext(values) for _ in range(128)]
    growth = process.memory_info().rss - baseline
    if growth <= 0:
        raise RuntimeError("Could not measure encoded plaintext memory from RSS")
    return growth / len(plaintexts)


def calibrate() -> str:
    """Measure this machine, write the calibration results, and return a model ID."""
    cc, keys, _ = make_context()
    values = np.arange(SLOTS, dtype=np.float64).tolist()
    plaintext = cc.MakeCKKSPackedPlaintext(values)
    ciphertext = cc.Encrypt(keys.publicKey, plaintext)
    rotated = lambda: cc.EvalAdd(ciphertext, cc.EvalRotate(ciphertext, 1))
    multiplied = lambda: cc.EvalMult(ciphertext, plaintext)
    product = multiplied()
    rot_ms = _median_ms(rotated)
    mult_ms = _median_ms(lambda: cc.EvalAdd(product, multiplied()))
    plaintext_bytes = _plaintext_bytes(cc, values)

    lines = [
        "Command: `python scripts/bench_ops.py` (also called by `python scripts/phase0_smoke.py`).",
        "",
        f"- CPU: {_cpu_model()}; physical cores: {psutil.cpu_count(logical=False)}; logical CPUs: {psutil.cpu_count(logical=True)}",
        f"- RAM: {psutil.virtual_memory().total / 1024**3:.2f} GiB; GPU: {_gpu_name()}",
        f"- Python: {platform.python_version()}; OpenFHE: {_version('openfhe')}; torch: {_version('torch')}; transformers: {_version('transformers')}",
        f"- OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS', 'unset')}",
        f"- CKKS: ring dimension {RING_DIM}, slots {SLOTS}, depth {DEPTH}, scale bits {SCALE_BITS}, first modulus bits {FIRST_MOD_BITS}, HEStd_128_classic",
        f"- ROT_MS (rotate-and-add, median of 50 after 5 warmups): {rot_ms:.4f} ms",
        f"- MULT_MS (plaintext multiply-and-add, median of 50 after 5 warmups): {mult_ms:.4f} ms",
        f"- Encoded plaintext memory: {plaintext_bytes:,.0f} bytes per plaintext (RSS growth amortized over 128 retained encodings); method B limit: 4 GiB per layer.",
        "",
        "Predictions include server rotations, plaintext multiplies and their associated adds, but exclude encryption, decryption, bias adds and client work.",
        "",
        "| Model | Layer (out × in) | Calls/token | A rotations / multiplies | B rotations / multiplies | B plaintext GiB | Selected | Predicted ms/call |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    estimates = []
    costs = OperationCosts(rot_ms, mult_ms, plaintext_bytes)
    for name, hidden in MODELS:
        total_ms = 0.0
        for label, d_out, d_in, calls in (
            ("q/k/v/out projections", hidden, hidden, 32),
            ("c_fc", 4 * hidden, hidden, 8),
            ("c_proj", hidden, 4 * hidden, 8),
            ("lm_head", 50257, hidden, 1),
        ):
            choices, selected = layer_choices(d_in, d_out, SLOTS, costs)
            a, b = choices["A"], choices["B"]
            rotations, multiplies, _ = choices[selected]
            cost = rotations * rot_ms + multiplies * mult_ms
            total_ms += calls * cost
            b_memory = b[2] * plaintext_bytes / 1024**3
            b_note = " (over cap)" if b_memory > MEMORY_CAP / 1024**3 else ""
            lines.append(
                f"| {name} | {label} ({d_out} × {d_in}) | {calls} | "
                f"{a[0]} / {a[1]} | {b[0]} / {b[1]} | {b_memory:.3f}{b_note} | {selected} | {cost:.2f} |"
            )
        estimates.append((name, total_ms / 1000))
    lines.extend(["", "| Model | Predicted seconds/token | Eligible (≤ 10 s) |", "| --- | ---: | --- |"])
    for name, seconds in estimates:
        lines.append(f"| {name} | {seconds:.3f} | {'yes' if seconds <= 10 else 'no'} |")
    eligible = [(name, seconds) for name, seconds in estimates if seconds <= 10]
    if eligible:
        name, seconds = eligible[-1]
        selected = f"roneneldan/TinyStories-{name}"
        lines.extend(["", f"Chosen model: `{selected}` ({seconds:.3f} predicted seconds/token)."])
    else:
        selected = None
        lines.extend(["", "Chosen model: none; no model meets the 10 s/token limit."])
    write_section(RESULTS, HEADING, "\n".join(lines))
    if selected is None:
        raise RuntimeError("No TinyStories model meets the predicted 10 s/token limit; see RESULTS.md")
    return selected


if __name__ == "__main__":
    try:
        print(f"Selected model: {calibrate()}")
    except RuntimeError as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        sys.exit(1)
