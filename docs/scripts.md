# Scripts

Run every script from the repository root with `uv run --locked python scripts/<name>.py`. Scripts that use a GPU backend need `uv sync --locked --extra gpu`.

`RESULTS.md` is written only by scripts. Do not edit it by hand. The code also reads the Phase 0 calibration from `RESULTS.md` (`model/selection.py`, `fhe/matvec.py`), so do not move or rename it.

| Script | Purpose | Writes |
| --- | --- | --- |
| `phase0_smoke.py` | Phase 0 gate: numerical checks, operation calibration and model selection. Calls `bench_ops.py`. | `RESULTS.md` (Phase 0 section) |
| `bench_ops.py` | Measures OpenFHE rotate and multiply costs (`ROT_MS`, `MULT_MS`) and selects a TinyStories model. | `RESULTS.md` (Phase 0 section) |
| `compare.py` | Gate 2: compares plaintext and encrypted generation. `--backend {mock,openfhe,gpu,gpu-desilo}`, `--model`, `--compact`. | `RESULTS.md` (Phase 2 section), unless `--no-write` or `--compact` |
| `verify.py` | Three-way verification suite. See [verification.md](verification.md). | `results/verification_<backend>_<model>.md`, `.json` (or `--out`) |
| `results.py` | Helper module: replaces one generated section of `RESULTS.md` atomically. Not a command. | — |
