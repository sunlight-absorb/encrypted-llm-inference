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
