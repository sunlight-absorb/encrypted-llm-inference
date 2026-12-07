# CKKS analysis measurements

Every number below was produced by the command named in its section. Machine: Ryzen 7 7800X3D, OpenFHE CPU, `OMP_NUM_THREADS=4`.
Other jobs shared the CPU during these runs (load average above 20 on 16 logical CPUs), so latencies are inflated and noisy and are single runs
or best-of-N. Ratios inside one table are more reliable than absolute milliseconds. Models are estimates where a section says so.
Reproduce one section with `uv run --locked python -m experiments.ckks_report <name>`; names: analysis, levels, error, prefill, attention.

## 1. Sizes, one matvec, RoPE, precision, decode counts

Command: `uv run --locked python -m experiments.ckks_analysis`. Random seed 47; synthetic inputs and weights.

| Measurement | Result |
| --- | ---: |
| 128 float32 values | 512 bytes |
| Fresh ciphertext, OpenFHE binary serialization (N=16384, depth 2, scale 40) | 1,049,681 bytes |
| 128 x 128 float32 NumPy matvec, mean of 1000 calls | 0.001344 ms |
| Same shape, method A, encrypt + server + decrypt, median of 7 | 48.27 ms |
| Same call, server part only, median of 7 | 35.69 ms |
| Overhead factor, encrypted end to end / plaintext | 35,904 |
| Max abs error of the encrypted matvec against a float64 reference | 6.11e-09 |

RoPE under CKKS (3 encodes, 2 rotations, 3 plaintext multiplies, 2 adds; excludes encrypt/decrypt):

| Position | Server ms (incl. encoding) | Max abs error |
| ---: | ---: | ---: |
| 1 | 12.74 | 7.90e-09 |
| 128 | 12.92 | 8.08e-09 |
| 1024 | 12.47 | 9.19e-09 |

Precision against scale bits (repeated multiply by 0.9; each row is a separate context, so modulus chain changes with the scale):

| Scale bits | Encrypt/decrypt | One multiply | Two chained multiplies |
| ---: | ---: | ---: | ---: |
| 30 | 4.81e-06 | 7.24e-06 | 1.68e-05 |
| 35 | 1.49e-07 | 2.79e-07 | 3.33e-07 |
| 40 | 4.36e-09 | 1.05e-08 | 1.30e-08 |

Mock backend counters for one cached decode token of TinyStories-1M after a prefill of the given length:

| Prefill length | Rotations | Plain multiplies | Adds | Encryptions | Decryptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 479 | 512 | 897 | 49 | 71 |
| 8 | 479 | 512 | 897 | 49 | 71 |
| 32 | 479 | 512 | 897 | 49 | 71 |

Mock counts show routing only. They do not measure cryptographic error or latency.

## 2. Level and depth accounting (measured with `ct.GetLevel()`, `GetNoiseScaleDeg()`, `GetScalingFactor()`)

Command: `uv run --locked python -m experiments.ckks_levels`. Context: N=16384, depth 2, scale 40, first modulus 60, OpenFHE scaling technique FLEXIBLEAUTOEXT (the binding default; read with `GetScalingTechnique()`).
"Level" is the number of modulus drops used so far; the ciphertext serialized size shrinks accordingly.

A fresh ciphertext reads level 0, noise-scale degree 2, log2 scale 59.1, 1,049,681 bytes (about 4.00 RNS limbs of 2 x 16384 x 8 bytes).

### Layer A: 64 x 64 with bias, 6 rotate-and-add steps

| op | input level(s) | output level | noise-scale degree | log2 scale | count |
| --- | --- | ---: | ---: | ---: | ---: |
| mul_plain | 0 | 1 | 2 | 80.0 | 1 |
| rotate | 1 | 1 | 2 | 80.0 | 6 |
| add | 1, 1 | 1 | 2 | 80.0 | 6 |
| add | 1, 0 | 1 | 2 | 80.0 | 1 |
| add_plain | 1 | 1 | 2 | 80.0 | 1 |

After the full layer: level 1, noise-scale degree 2, log2 scale 80.0, 787,743 bytes. Max abs error against float64: 7.05e-09.

### Layer B: 64 x 64 with bias, 63 rotations and 64 multiplies

| op | input level(s) | output level | noise-scale degree | log2 scale | count |
| --- | --- | ---: | ---: | ---: | ---: |
| mul_plain | 0 | 1 | 2 | 80.0 | 64 |
| rotate | 0 | 0 | 2 | 59.1 | 63 |
| add | 1, 1 | 1 | 2 | 80.0 | 63 |
| add | 1, 0 | 1 | 2 | 80.0 | 1 |
| add_plain | 1 | 1 | 2 | 80.0 | 1 |

After the full layer: level 1, noise-scale degree 2, log2 scale 80.0, 787,743 bytes. Max abs error against float64: 6.57e-09.

### Repeated plaintext multiplies on one ciphertext

| step | level | noise-scale degree | log2 scale | serialized bytes | decryption | max abs error |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| fresh | 0 | 2 | 59.1 | 1,049,681 | ok | 7.57e-09 |
| mul_plain #1 | 1 | 2 | 80.0 | 787,743 | ok | 9.78e-09 |
| mul_plain #2 | 2 | 2 | 80.0 | 525,501 | ok | 1.07e-08 |
| mul_plain #3 | 3 | 2 | nan | 263,259 | decrypt fails: approximation error too high | nan |

The evaluator does not raise at the third multiply. The failure appears only when decrypting.

### ct x ct and square without client re-encryption

Without `EvalMultKeyGen`: `Call EvalMultKeyGen() to have EvalMultKey available`.

Ciphertext element count: fresh 2, after `EvalMultNoRelin` 3, after `Relinearize` 2.

| op | prior plaintext multiplies | level in | level out | decryption | max abs error |
| --- | ---: | ---: | ---: | --- | ---: |
| ct x ct | 0 | 0 | 1 | ok | 1.56e-08 |
| ct x ct | 1 | 1 | 2 | ok | 1.10e-08 |
| ct x ct | 2 | 2 | 3 | decrypt fails: approximation error too high | nan |
| square | 0 | 0 | 1 | ok | 2.00e-08 |
| square | 1 | 1 | 2 | ok | 9.43e-09 |
| square | 2 | 2 | 3 | decrypt fails: approximation error too high | nan |

### Chaining layers on the server

The second layer reads the output ciphertext of the first layer with no decrypt and re-encrypt. Reference value is `W2 @ (W1 @ x)`; for scale, its max abs value is shown.

| method | level after layer 1 | layer 1 error | level after naive layer 2 | naive layer 2 error | max abs of correct value |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 9.17e-09 | 2 | 1.79e+00 | 1.89 |
| B | 1 | 8.26e-09 | 2 | 1.65e+00 | 1.89 |

With method B and 7 extra rotate-and-add steps to rebuild the period-64 layout (no plaintext multiply, so no level): layer 2 ends at level 2 with error 1.25e-08. A third layer ends at level 3 and decrypt fails: approximation error too high.

## 3. Error attribution: CKKS noise or float32 arithmetic?

Command: `uv run --locked python -m experiments.ckks_error`. Model roneneldan/TinyStories-1M, prompt "Once upon a" (3 tokens). Every number is the max absolute difference over all prompt positions and all 50257 logits. Max |logit| 20.2, RMS 6.28 (float64 reference). Prompt argmax equals the float64 reference at every position: {'ref32': True, 'ref64': True, 'mock32': True, 'mock64': True, 'openfhe32': True, 'openfhe64': True}. The two OpenFHE forwards took 16 s in total on a loaded CPU.

Models (the `32`/`64` suffix is the dtype of the whole network except the linear arithmetic, which `EncryptedLinear` always does in float64):
- `ref32`, `ref64`: the Hugging Face model in float32 and float64. `ref32` is the baseline the README compares against.
- `mock32`, `mock64`: the routed model with the NumPy backend (float64 linear layers, no cryptography). In `mock32` the linear output is rounded to float32 and LayerNorm, attention and GELU run in float32. In `mock64` everything is float64.
- `openfhe32`, `openfhe64`: the same two routed models with real CKKS.
- `ref32_second_load`: a second load of the float32 checkpoint (determinism check).

| Pair | Max abs logit diff |
| --- | ---: |
| ref32 vs ref64 | 5.57e-05 |
| ref32 vs mock32 | 2.57e-05 |
| ref32 vs mock64 | 5.57e-05 |
| ref32 vs openfhe32 | 4.48e-05 |
| ref32 vs openfhe64 | 4.55e-05 |
| ref64 vs mock32 | 5.57e-05 |
| ref64 vs mock64 | 4.62e-14 |
| ref64 vs openfhe32 | 4.15e-05 |
| ref64 vs openfhe64 | 2.25e-05 |
| mock32 vs mock64 | 5.57e-05 |
| mock32 vs openfhe32 | 2.62e-05 |
| mock32 vs openfhe64 | 4.43e-05 |
| mock64 vs openfhe32 | 4.15e-05 |
| mock64 vs openfhe64 | 2.25e-05 |
| openfhe32 vs openfhe64 | 2.95e-05 |
| ref32 vs ref32_second_load | 0.00e+00 |

Noise injection. Gaussian noise of the stated standard deviation is added to every decrypted value of the mock backend, and `mock32` with that noise is compared with clean `mock32`. Measured per-layer CKKS error is about 1e-8.

| Injected noise std | Max abs logit diff vs clean mock32 |
| ---: | ---: |
| 0e+00 | 0.00e+00 |
| 1e-12 | 5.72e-06 |
| 1e-10 | 2.48e-05 |
| 1e-09 | 3.34e-05 |
| 1e-08 | 3.72e-05 |
| 1e-07 | 3.32e-04 |
| 1e-06 | 3.20e-03 |
| 1e-05 | 3.18e-02 |

Reading the tables:
- `ref32 vs ref64` (5.57e-05) is the difference between two plaintext models that differ only in float width. The README's 4e-5 level is therefore reachable with no encryption and no routing.
- `ref64 vs mock64` (4.62e-14) shows the routing itself adds no error when all arithmetic is float64.
- `ref64 vs openfhe64` (2.25e-05) is the CKKS contribution alone, with float32 rounding removed. It is 2.5 times smaller than the float32-versus-float64 difference.
- `mock32 vs openfhe32` (2.62e-05): a perturbation of about 1e-8 changes some float32 roundings, and the float32 client-side layers carry those changes to the float32 noise floor. The injection table shows the same plateau from 1e-10 to 1e-8.
- Above the plateau the logit difference is linear in the injected noise, with a gain of about 3,201 (max over 3 x 50257 logits per unit of per-layer noise std). A small per-layer error becomes a visible logit error because it passes through all 49 linear layers, LayerNorm and the 50257-way output layer.
- Conclusion: for the float32 routed model the end-to-end difference is dominated by float32 versus float64 arithmetic, with CKKS noise a smaller contribution. The argmax was identical at every position in these runs. A near tie between two logits can still flip, because the difference is not zero.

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

## 5. Attention on the server: measured primitives and a modeled cost curve

Command: `uv run --locked python -m experiments.ckks_attention`. OpenFHE CPU, 4 OpenMP threads, loaded machine, so each primitive is the best of 40 calls (least affected by other jobs).

| Parameter set | Slots | Fresh ct bytes | ct x ct + relinearize (+ lazy rescale) ms | MultNoRelin ms | Relinearize ms | Square ms | mul_plain ms | rotate ms | add ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N=2^14, depth 2 (deployed) | 8192 | 1,049,681 | 3.49 | 1.48 | 2.02 | 2.82 | 1.07 | 2.22 | 0.043 |
| N=2^15, depth 8 (deeper chain) | 16384 | 5,244,701 | 16.74 | 6.30 | 10.58 | 13.92 | 4.52 | 11.06 | 0.194 |

The ct x ct multiply costs 3.3x a plaintext multiply and 1.6x a rotation at the deployed parameters. Relinearization (key switching) is 58% of it.

### Model (estimate built from the measured primitives)

Assumptions, all estimates: TinyStories layers alternate global and local attention with window 256 (read from the model config); 16 heads; the K and V caches are ciphertexts holding `slots / hidden` key vectors each; one score ciphertext per K ciphertext (no compaction); exp by a polynomial costing 12 ct x ct per score ciphertext (Paterson-Stockmeyer estimate, degree about 15); softmax denominator reciprocal by Newton iteration costing 6 ct x ct on one ciphertext; head-sums and key-sums by log-step rotations. This design needs about 13 to 14 multiplicative levels per layer (1 for scores, about 4 for exp, about 7 for reciprocal and normalization, 1 for the value product). The deployed parameters give 2 levels and the N=2^15 depth-8 set gives 8, so the model is a lower bound: it ignores bootstrapping or a larger chain, and ignores the cost of an extra key-switching tower.

#### TinyStories-1M (hidden 64, head dim 4, 16 heads, 8 layers)

| Context T | Plaintext attention FLOPs/token | Plaintext attention measured us/layer, best of 40 (CPU, torch) | Plaintext KV cache bytes | Server attention ms/token, N=2^14, depth 2 | ct x ct/token | Server attention ms/token, N=2^15, depth 8 | ct x ct/token | Attention / linear layers (deployed) | Encrypted KV cache bytes (deployed ct size) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 43,008 | 7.1 | 65,536 | 955 | 168 | 4,798 | 168 | 0.6x | 16,794,896 |
| 64 | 172,032 | 11.4 | 262,144 | 955 | 168 | 4,798 | 168 | 0.6x | 16,794,896 |
| 256 | 688,128 | 10.5 | 1,048,576 | 1,472 | 288 | 4,798 | 168 | 0.9x | 33,589,792 |
| 2048 | 3,096,576 | 27.0 | 4,718,592 | 5,092 | 1128 | 13,482 | 588 | 3.2x | 151,154,064 |

Current client-aided design, same primitives at the deployed parameters: 479 rotations and 512 plaintext multiplies per token (from `layer_choices`) give about 1,611 ms of server time per token for every T. These are linear layers only, with attention on the client.

#### TinyStories-3M (hidden 128, head dim 8, 16 heads, 8 layers)

| Context T | Plaintext attention FLOPs/token | Plaintext attention measured us/layer, best of 40 (CPU, torch) | Plaintext KV cache bytes | Server attention ms/token, N=2^14, depth 2 | ct x ct/token | Server attention ms/token, N=2^15, depth 8 | ct x ct/token | Attention / linear layers (deployed) | Encrypted KV cache bytes (deployed ct size) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 75,776 | 8.1 | 131,072 | 955 | 168 | 4,798 | 168 | 0.2x | 16,794,896 |
| 64 | 303,104 | 8.7 | 524,288 | 955 | 168 | 4,798 | 168 | 0.2x | 16,794,896 |
| 256 | 1,212,416 | 11.1 | 2,097,152 | 2,615 | 528 | 7,459 | 288 | 0.6x | 67,179,584 |
| 2048 | 5,455,872 | 32.4 | 9,437,184 | 10,362 | 2208 | 26,088 | 1128 | 2.2x | 302,308,128 |

Current client-aided design, same primitives at the deployed parameters: 1599 rotations and 1088 plaintext multiplies per token (from `layer_choices`) give about 4,713 ms of server time per token for every T. These are linear layers only, with attention on the client.

The modeled server-attention cost is a staircase: it is flat while all keys fit in one ciphertext (T up to `slots / hidden`) and then grows linearly in T. Global layers grow with T, local layers stop growing at the window of 256.
