# Client-aided encrypted text generation

A language model continues a story without giving the server the words. The client holds the secret key and streams the text. The server evaluates the linear layers with plaintext weights on CKKS ciphertexts. The default model is TinyStories, and the default backend is OpenFHE on the CPU. GPU backends are optional.

- **Usage and code layout:** this file and [`docs/`](docs/README.md).
- **Report** (design decisions, measurements, analysis, limitations): [`report/`](report/README.md).

## Install

Use Linux x86_64 and `uv`. The locked environment uses CPython 3.12. The first run needs internet access for dependencies, model weights and tokenizer files.

```sh
uv sync --locked                 # CPU only (OpenFHE)
uv sync --locked --extra gpu     # also HEonGPU and DESILO (needs a CUDA GPU)
```

## Run the demo

```sh
uv run --locked python demo.py --prompt "Once upon a time" --max-new-tokens 10
```

The first token includes prompt processing. Later tokens reuse a client-side cache. Each line shows elapsed time and cumulative encrypted operation counts.

| Option | Effect |
| --- | --- |
| `--prompt TEXT` | Prompt. Default: `Once upon a time`. |
| `--max-new-tokens N` | Number of tokens to generate. Default: 10. |
| `--backend NAME` | `openfhe` (default, CPU), `mock` (no encryption, **no privacy**, for fast rehearsal), `gpu` (HEonGPU), `gpu-desilo` (DESILO). See [docs/gpu.md](docs/gpu.md). |
| `--model ID` | Hugging Face model ID. Default: the calibrated model in `RESULTS.md`. |
| `--split POLICY` | Which linear layers run encrypted on the server. Default: `all`. See [docs/split.md](docs/split.md). |
| `--fuse-qkv` | Encrypt the shared q/k/v input once and use one round trip for the three layers. |
| `--compact` | The server packs method-A outputs into fewer ciphertexts before download. See [docs/gpu.md](docs/gpu.md#output-compaction). |
| `--server-view` | Show the client and the server side by side (OpenFHE only). |
| `--compare` | Also generate with the plaintext model and compare tokens and timings. |

`--server-view` and `--compare` cannot be used together.

With `--server-view`, the client panel shows the prompt and the generated tokens. The server panel shows each serialized ciphertext it receives (layer, size, SHA-256). Under "Information the server knows", it shows what the server can still infer: prompt length, positions processed, time per position and traffic.

With `--compare`, the demo shows both outputs and a table that pairs each token with its plaintext and encrypted time. It works with `--backend mock` for rehearsal, but the encrypted panel then says "NOT encrypted".

Example with a GPU backend, a split policy and compaction:

```sh
uv run --locked python demo.py --backend gpu --model roneneldan/TinyStories-3M --split no_lm_head --fuse-qkv --compact
```

## Calibrate, check and benchmark

On a new machine, run the Phase 0 calibration first. It measures local operation costs and writes the selected model to `RESULTS.md`. After you change the selection, run the equivalence checks again.

```sh
uv run --locked python scripts/phase0_smoke.py
uv run --locked python scripts/compare.py --backend mock
uv run --locked python scripts/compare.py --backend openfhe
uv run --locked python scripts/write_results.py
```

For all scripts and the files they write, see [docs/scripts.md](docs/scripts.md).

## Tests

```sh
uv run --locked pytest -q tests
```

The GPU tests skip when the GPU libraries or a CUDA device are missing.

## Presentation

[Slide text and recording checklist](report/slides.md). [Build plan and gate definitions](PLAN.md).
