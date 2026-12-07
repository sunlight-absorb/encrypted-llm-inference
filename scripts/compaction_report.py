"""Combine paired bench_split runs (without and with --compact) into results/compaction.md."""

import json
from pathlib import Path

RUNS = Path("results/compaction")
OUT = Path("results/compaction.md")
COLUMNS = ["Policy", "Compact", "Decrypts", "Rotations", "Plain mults", "Down MB", "Up MB",
           "Warm s", "LAN s", "WAN s", "Greedy"]


def load(backend, model, compact):
    path = RUNS / f"split_{backend}_{model}{'_compact' if compact else ''}.json"
    return json.loads(path.read_text()) if path.exists() else None


def row(r):
    lat = r["modeled_latency_s"]
    return [r["policy"].removesuffix("+compact"), "yes" if r.get("compact") else "no",
            f"{r['decryptions_per_token']:.0f}", f"{r['rotations_per_token']:.0f}", f"{r['plain_mults_per_token']:.0f}",
            f"{r['bytes_down_per_token'] / 1e6:.1f}", f"{r['bytes_up_per_token'] / 1e6:.1f}",
            f"{r['warm_s']:.3f}", f"{lat['lan']:.3f}", f"{lat['wan']:.3f}",
            f"{r['greedy_matches']}/{r['tokens_requested']}"]


def table(rows):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|---|---|" + "---:|" * (len(COLUMNS) - 2)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def main():
    lines = ["# Output compaction for method A", "",
             "Each pair ran serially with `scripts/bench_split.py` in `results/compaction/`. "
             "Values are means over the warm (cached) tokens. Down and Up are modeled from ciphertext counts times serialized "
             "OpenFHE sizes, as in `bench_split.py`. LAN is 0.5 ms RTT and 1 Gbit/s. WAN is 30 ms RTT and 100 Mbit/s. "
             "Each network figure adds the measured warm compute time to the modeled transfer time.", ""]
    for backend, models, tokens in (("gpu", ("1M", "3M", "8M"), 10), ("gpu-desilo", ("8M",), 5), ("openfhe", ("1M",), 5)):
        for model in models:
            plain, compact = load(backend, model, False), load(backend, model, True)
            if plain is None or compact is None:
                continue
            lines += [f"## `{backend}` TinyStories-{model}, {tokens} tokens", ""]
            rows = []
            for before, after in zip(plain["policies"], compact["policies"]):
                rows += [row(before), row(after)]
            lines += table(rows) + [""]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
