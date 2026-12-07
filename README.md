# Client-aided encrypted text generation

Can a language model continue a story without giving the server the words? This demo runs TinyStories on a CPU. The client holds the secret key and streams the text. The server evaluates linear layers with plaintext weights and OpenFHE ciphertexts.

## Extension

[EXTENSION.md](EXTENSION.md) extends this project. It adds GPU CKKS backends (`--backend gpu`, `--backend gpu-desilo`), which run 63 to 69 times faster than the CPU and make TinyStories-8M and 33M practical. It adds configurable client/server splits (`--split`, `--fuse-qkv`), output compaction (`--compact`), and a three-way verification suite (`scripts/verify.py`). It also analyzes how CKKS changes the computation. The sections below describe the original CPU baseline.

## Run the demo

Use Linux x86_64 and `uv`. The locked environment uses CPython 3.12. The first run needs internet access for dependencies, model weights and tokenizer files.

```sh
uv sync --locked
uv run --locked python demo.py --prompt "Once upon a time" --max-new-tokens 10
```

The first token includes prompt processing. Later tokens reuse a client-side cache. Each line shows elapsed time and cumulative encrypted operation counts. Add `--server-view` to show the client and the server side by side. The client panel shows the prompt and the generated tokens. The server panel shows each serialized ciphertext it receives (layer, size, SHA-256) and, under "Information the server knows", what it can still infer: prompt length, positions processed, time per position and traffic. For a fast rehearsal, use `--backend mock`. The mock backend provides **no privacy**.

Add `--compare` instead to also generate with the plaintext model. It shows both outputs and a table that pairs each token with its plaintext and encrypted time. It works with `--backend mock` for rehearsal, but the encrypted panel then says "NOT encrypted".

On another machine, run `uv run --locked python scripts/phase0_smoke.py` first. That command measures local operation costs and selects the model in `RESULTS.md`. After changing the selection, repeat the equivalence checks. To compare both paths and record a new benchmark:

```sh
uv run --locked python scripts/compare.py --backend mock
uv run --locked python scripts/compare.py --backend openfhe
uv run --locked python scripts/write_results.py
```

## What the TinyStories demo demonstrates

- The server computes only on ciphertexts. It never holds the secret key and never sees the prompt, the generated text or any intermediate activation in plaintext.
- Encryption is CKKS via OpenFHE at a 128-bit security setting (`HEStd_128_classic`, ring dimension 2^14).
- Every linear layer in the transformer blocks, plus the output layer, runs on the server under encryption.
- Encrypted generation matches plaintext generation.

OpenFHE equivalence gate (one prompt, greedy decoding):

```text
'Once upon a time': prompt top-1 4/4; greedy IDs 5/5; encrypted calls 392/392
  max |logit difference|: prompt=4.33326e-05, cached decode=4.29153e-05
```

## Measured results

`roneneldan/TinyStories-3M`, CPU only, prompt `Once upon a time`. Setup time is excluded. Warm timings exclude the first emission.

| Model | Emissions | Mean (s) | Min (s) | Max (s) | First/prefill (s) | Warm emissions | Warm mean (s) | Warm min (s) | Warm max (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plaintext | 10 | 0.002364 | 0.001670 | 0.006562 | 0.006562 | 9 | 0.001897 | 0.001670 | 0.003419 |
| OpenFHE | 10 | 7.713876 | 5.907258 | 23.684092 | 23.684092 | 9 | 5.939408 | 5.907258 | 5.952830 |

The fixed benchmark matched **10/10** greedy IDs. Both paths produced `, there was a little girl named Lily. She`. Peak sampled process RSS was **1425.45 MiB**, including the plaintext reference and encrypted model. See [RESULTS.md](RESULTS.md) for per-token operations, memory sampling, setup measurements and the separate LFM block experiment.

## Limitations

- It is not fully homomorphic end to end. Embeddings, LayerNorm, GELU and attention mixing run on the client in plaintext, with one round trip per linear layer.
- The model is not protected from the client. The client sees every layer's output, and method A's unused slots also expose partial sums of weight rows. Real systems mask these.
- The server is assumed semi-honest. Nothing checks that it computed the right thing.
- The server still learns metadata: the number of tokens, timing, and which layer is running.
- The network is simulated in one process. Round-trip latency and bandwidth are not measured unless Phase 3 adds ciphertext sizes.

The optional server view reports serialized sizes, not network throughput or latency.

## Presentation

[Slide text and recording checklist](SLIDES.md). [Build plan and gate definitions](PLAN.md).
