# GPU backends

Two CUDA backends implement the same `Backend` protocol as OpenFHE. Measurements and the design discussion are in [`../report/gpu.md`](../report/gpu.md).

| Backend name | Library | Class | Parameters |
| --- | --- | --- | --- |
| `gpu` | HEonGPU 0.1.0 | `fhe/gpu_backend.py::GPUBackend` | Same as OpenFHE: N = 2^14, depth 2, 40-bit scale, 60-bit first modulus, 128-bit security |
| `gpu-desilo` | DESILO FHE 2.2.0 | `fhe/desilo_backend.py::DesiloBackend` | DESILO preset (N = 2^14, `max_level=3`). The scale cannot be set, so it differs from OpenFHE. |

## Install

```sh
uv sync --locked --extra gpu
```

The `gpu` extra installs both libraries. Torch stays the CPU wheel. You need a CUDA GPU.

## Commands

```sh
uv run --locked python demo.py --backend gpu --model roneneldan/TinyStories-1M --max-new-tokens 5
uv run --locked python scripts/compare.py --backend gpu --model roneneldan/TinyStories-1M --no-write
uv run --locked --extra gpu python scripts/bench_gpu.py --model 1M
uv run --locked --extra gpu python scripts/bench_gpu.py --model 3M
```

- `--no-write` stops `compare.py` from changing `RESULTS.md`.
- `bench_gpu.py` writes `results/gpu_<model>.md` and `results/gpu_<model>.json`. Its variants are `openfhe`, `gpu`, `gpu-eager`, `gpu-desilo` and `desilo-port`. Each variant runs in its own child process. `--only VARIANT ...` reruns some variants and keeps the stored data for the others. `--tokens` and `--cpu-tokens` set the number of generated tokens.
- The GPU cases in `tests/test_matvec.py` skip when the library or a CUDA device is missing.

## Implementation notes (HEonGPU)

- `encode` copies the weights. A plaintext is valid for one depth and one scale. A plaintext for another depth or scale is encoded on first use and cached on the device.
- **Lazy rescale.** `mul_plain` does not rescale. The client decrypts a sum at scale 2^80. `create(lazy_rescale=False)` gives the eager variant (`gpu-eager` in `bench_gpu.py`).
- `rotate` rescales its input in place if needed, because HEonGPU rejects a rotation of an unrescaled ciphertext. The value does not change.
- `add` rescales an operand in place when the other operand is already rescaled.
- `add_plain` encodes the bias for the scale and depth of the ciphertext.
- Memory pool: `POOL_INITIAL_BYTES` (1 GiB) and `POOL_MAX_BYTES` (20 GiB) in `fhe/gpu_backend.py`. Increase `POOL_MAX_BYTES` for models larger than TinyStories-33M.

## Output compaction

A method-A output ciphertext holds only `8192 / d_pad` useful values. Compaction makes the server merge several output chunks into one ciphertext before the client downloads them. It is off by default and works on every backend.

Turn it on with one of:

- `--compact` in `demo.py`, `scripts/compare.py` and `scripts/bench_split.py`;
- `build_runtime(..., compact_outputs=True)`;
- `Server(backend, compact_outputs=True)` together with `Backend.create(compact_outputs=True)`.

`create(compact_outputs=True)` generates the right-rotation keys (`-1, -2, -4, ...`) that the merge needs. The default `create()` does not generate them.

How it works in the code (`fhe/matvec.py`):

1. Each chunk runs the normal method-A multiply and rotate-and-sum.
2. The server multiplies each chunk by a 0/1 mask that keeps slots `j * d_pad`. This uses the second level.
3. The server merges up to `d_pad` masked chunks with a rotate-and-add tree. Chunk `c` lands in slot `j * d_pad + c`.
4. The server adds one bias plaintext per merged ciphertext.

The client reads chunk `c` from ciphertext `c // d_pad`, at offset `c % d_pad` with stride `d_pad`. `LayerSpec.compact` and `LayerSpec.n_outputs` describe the layout, and `unpack_output` reads it. Method-B layers (such as `lm_head`) and layers with `d_pad = 1` are not compacted.

After compaction no level is left. A server-side operation after a compacted layer would need more depth.

To regenerate the compaction tables:

```sh
uv run --locked --extra gpu python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-8M \
    --policies all,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --out-dir results/compaction [--compact]
uv run --locked python scripts/compaction_report.py
```
