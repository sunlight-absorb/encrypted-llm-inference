# Baseline report: client-aided encrypted text generation on the CPU

This report describes the original CPU baseline: TinyStories on OpenFHE, before the extension in [extension.md](extension.md). The build plan and gate definitions are in [`../PLAN.md`](../PLAN.md). All numbers come from [`../RESULTS.md`](../RESULTS.md), which the scripts write.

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

The fixed benchmark matched **10/10** greedy IDs. Both paths produced `, there was a little girl named Lily. She`. Peak sampled process RSS was **1425.45 MiB**, including the plaintext reference and encrypted model. See [`../RESULTS.md`](../RESULTS.md) for per-token operations, memory sampling, setup measurements and the separate LFM block experiment.

## Limitations

- It is not fully homomorphic end to end. Embeddings, LayerNorm, GELU and attention mixing run on the client in plaintext, with one round trip per linear layer.
- The model is not protected from the client. The client sees every layer's output, and method A's unused slots also expose partial sums of weight rows. Real systems mask these.
- The server is assumed semi-honest. Nothing checks that it computed the right thing.
- The server still learns metadata: the number of tokens, timing, and which layer is running.
- The network is simulated in one process. Round-trip latency and bandwidth are not measured unless Phase 3 adds ciphertext sizes.

The optional server view reports serialized sizes, not network throughput or latency.
