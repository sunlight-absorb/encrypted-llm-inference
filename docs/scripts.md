# Scripts

Run every script from the repository root with `uv run --locked python scripts/<name>.py`. Scripts that use a GPU backend need `uv sync --locked --extra gpu`.

`RESULTS.md` and `results/` are written only by scripts. Do not edit them by hand. The code also reads the Phase 0 calibration from `RESULTS.md` (`model/selection.py`, `fhe/matvec.py`), so do not move or rename it.

| Script | Purpose | Writes |
| --- | --- | --- |
| `phase0_smoke.py` | Phase 0 gate: numerical checks, operation calibration and model selection. Calls `bench_ops.py`. | `RESULTS.md` (Phase 0 section) |
| `bench_ops.py` | Measures OpenFHE rotate and multiply costs (`ROT_MS`, `MULT_MS`) and selects a TinyStories model. | `RESULTS.md` (Phase 0 section) |
| `compare.py` | Gate 2: compares plaintext and encrypted generation. `--backend {mock,openfhe,gpu,gpu-desilo}`, `--model`, `--compact`. | `RESULTS.md` (Phase 2 section), unless `--no-write` or `--compact` |
| `write_results.py` | Phase 3 fixed benchmark (`Once upon a time`, 10 tokens). | `RESULTS.md` (Phase 3 section) |
| `phase4_blocks.py` | Phase 4: one token through two LFM2.5 blocks. | `RESULTS.md` (Phase 4 section) |
| `bench_gpu.py` | Compares OpenFHE, HEonGPU and DESILO: operations, layers and generation. See [gpu.md](gpu.md). | `results/gpu_<model>.md`, `.json` |
| `bench_split.py` | Benchmarks split policies, QKV fusion and compaction. See [split.md](split.md). | `<out-dir>/split_<backend>_<model>[_compact].md`, `.json` |
| `compaction_report.py` | Combines paired `bench_split.py` runs (with and without `--compact`) from `results/compaction/`. | `results/compaction.md` |
| `verify.py` | Three-way verification suite. See [verification.md](verification.md). | `results/verification_<backend>_<model>.md`, `.json` (or `--out`) |
| `results.py` | Helper module: replaces one generated section of `RESULTS.md` atomically. Not a command. | — |
