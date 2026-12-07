## 4. Prefill against prompt length

Command: `uv run --locked python -m experiments.ckks_prefill`. Model roneneldan/TinyStories-1M, OpenFHE CPU, 4 OpenMP threads. The machine was heavily loaded, so the wall-clock columns are single noisy runs. Operation counts are exact: they were taken from the mock backend and asserted equal to the OpenFHE counters for rotations and plaintext multiplies. "Modeled server s" is rotations x 2.1373 ms + multiplies x 1.1188 ms from the `RESULTS.md` calibration, an estimate. Plaintext time is the median of 20 reference forwards.

| Prompt tokens | Plaintext ms | OpenFHE wall s (measured, noisy) | Rotations | Plain multiplies | Encryptions | Decryptions | Modeled server s | Rotations / multiplies with `logits_to_keep=1` | Modeled server s with `logits_to_keep=1` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 1.63 | 3.4 | 479 | 512 | 49 | 71 | 1.60 | 479 / 512 | 1.60 |
| 2 | 1.75 | 7.6 | 958 | 1024 | 98 | 142 | 3.19 | 895 / 576 | 2.56 |
| 4 | 1.64 | 13.2 | 1916 | 2048 | 196 | 284 | 6.39 | 1727 / 704 | 4.48 |
| 8 | 1.68 | 29.6 | 3832 | 4096 | 392 | 568 | 12.77 | 3391 / 960 | 8.32 |

Cached decode token after an 8-token prefill: OpenFHE 2.45 s (noisy), plaintext 1.28 ms.
Rotations and multiplies grow exactly linearly with the number of prompt positions: each position makes its own 49 encrypted calls. Plaintext prefill uses one batched matmul per layer, so its time barely changes between 1 and 8 tokens. `logits_to_keep=1` is a Hugging Face argument that computes the vocabulary projection for the last position only. The client needs only that row to pick the first token, so skipping the other rows removes most of the multiplies (the 448-multiply method-B output layer).

### Packing several positions into one ciphertext (estimate)

Estimate. Operation counts come from `layer_choices`; costs per rotation and per plaintext multiply come from the `RESULTS.md` calibration (2.1373 and 1.1188 ms, 3M-model calibration at 8 threads). "Positions per ct" is `slots // d_pad // d_out` for method A when one chunk holds all `d_out` rows, because each position then needs `d_out` blocks of `d_pad` slots; the weight plaintext is then repeated once per position group. Method B fills all slots with output rows, so it keeps one position per ciphertext.

| Model | Layer | d_out | d_in | Method | Rotations | Multiplies | ms per call | Positions per ct | Input slots holding distinct values |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | q/k/v/out | 64 | 64 | A | 6 | 1 | 13.9 | 2 | 1.6% |
| 1M | c_fc | 256 | 64 | A | 12 | 2 | 27.9 | 1 | 0.8% |
| 1M | c_proj | 64 | 256 | A | 16 | 2 | 36.4 | 1 | 3.1% |
| 1M | lm_head | 50257 | 64 | B | 63 | 448 | 635.9 | 1 | 0.8% |
| 1M | **per-token total** | | | | | | 1597 now, 1374 packed | **1.16x** server speedup | |
| 3M | q/k/v/out | 128 | 128 | A | 14 | 2 | 32.2 | 1 | 1.6% |
| 3M | c_fc | 512 | 128 | A | 56 | 8 | 128.6 | 1 | 1.6% |
| 3M | c_proj | 128 | 512 | A | 72 | 8 | 162.8 | 1 | 6.2% |
| 3M | lm_head | 50257 | 128 | B | 127 | 896 | 1273.9 | 1 | 1.6% |
| 3M | **per-token total** | | | | | | 4635 now, 4635 packed | **1.00x** server speedup | |

The last column is `d_in x positions / 8192`. Method A also replicates each input across the row blocks, which is why a single position wastes slots. Packing helps only the 64 x 64 projections of the 1M model (2 positions per ciphertext), because every other layer already fills its slots with weight rows. For the 3M model the estimate is no saving at all.

### Position-in-slot layout (measured)

Layout with one ciphertext per feature and positions along the slots. A 64 x 64 layer for 128 positions used 4096 scalar multiplies and adds, 0 rotations, and took 3.20 s on the server. Max abs error 1.77e-08. One position through method A (same layer, same run, best of 5) took 14.4 ms. The break-even is about 222 positions (estimate from these two timings). The cost does not depend on T up to 8192 positions, so this layout can only help long prefill, and it needs the client to send one ciphertext per feature.
