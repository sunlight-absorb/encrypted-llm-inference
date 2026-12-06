# Server-Side Non-Linear and ct × ct CKKS Measurements

Standalone benchmark and accuracy measurements on `roneneldan/TinyStories-1M` (`hidden_size=64`, `num_heads=16`, `head_dim=4`, `num_layers=8`, `activation_function=gelu_new`, `layer_norm_epsilon=1e-5`). The main inference path and `RESULTS.md` were not modified.

## Environment and Measurement Conditions

- Command: `uv run --locked python -m experiments.server_nonlinear --exp all --repeats 3`
- Hardware/software: same host as `RESULTS.md` (AMD Ryzen 7 7800X3D 8-core CPU, OpenFHE `1.6.1.0.24.4`, `SCALE_BITS=40`, `FIRST_MOD_BITS=60`, `HEStd_128_classic`, `OMP_NUM_THREADS=8`).
- **Noise notice (important):** Other agents ran CPU-intensive benchmarks on this machine concurrently (`load average: 26.48, 22.34, 12.15` immediately after the full run). Absolute latencies in the `--exp all` tables below reflect heavy CPU contention (~10–20× slower than an idle machine; for comparison, an earlier lower-contention run of Experiments 1–2 is also reported alongside where noted). Operation counts, multiplicative depths, ring dimensions, serialized key/wire sizes, numerical errors, and greedy next-token checks are deterministic and unaffected by CPU load.
- Prompts:
  - Short prompt: `"Once upon a time"` (4 tokens; evaluated at last position `pos = 3`; plaintext greedy next token: `","` (ID `11`), top-2 logit margin `0.8715`).
  - Long prompt (for `T = 4, 16, 64` attention and global range capture): 64-token TinyStories prefix starting with `"Once upon a time, there was a little girl named Lily..."` (`T = 4` matches `"Once upon a time"`).
- GPT-Neo attention scaling verification: `transformers.models.gpt_neo.modeling_gpt_neo.GPTNeoSelfAttention._attn` computes `torch.matmul(query, key.transpose(-1, -2))` with **no** `1 / sqrt(head_dim)` factor.

## Observed Real Activation Ranges (TinyStories-1M, 64 Tokens, All 8 Blocks)

Measured via forward hooks on the plaintext HF model across all 8 blocks:

| Quantity | Observed Min | Observed Max | Notes |
| --- | ---: | ---: | --- |
| GELU (`gelu_new`) input (all 8 blocks) | `-1.7526` | `+1.3197` | Block 0 `pos=3` range: `[-0.8238, +1.0413]`. Chebyshev interval used: `[-4.0, +4.0]` (>2× margin). |
| LayerNorm variance (all 16 LNs) | `2.066e-04` | `2.555e-02` | **124× spread** across depth: `h.0.ln_1` is `[0.0117, 0.0255]`; `h.7.ln_2` is `[0.00021, 0.00056]`. |
| Attention scores `q · K^T` (causal, block 0) | `-9.72` | `+7.06` | Block 0 head 0 (`T=16, pos=15`): `[-0.58, +0.92]`. |
| Attention scores `q · K^T` (causal, block 2) | `-216.36` | `+6.23` | Unscaled dot products reach deeply negative values (`head 0, T=16`: `[-63.33, -55.23]`). |
| Attention scores `q · K^T` (causal, blocks 1–7) | `-216.36` | `+9.67` | Every deeper block spans width `31` to `223`. |

---

## Experiment 1: Server-Side GELU (`gelu_new`, Chebyshev Approximation)

Target: `transformer.h[0].mlp.act` (`d_ff = 256`), `"Once upon a time"` (`pos = 3`), Chebyshev `EvalChebyshevFunction` on `[-4.0, 4.0]`, no rotation keys required (only relinearization key `EvalMultKeyGen`).

### In-Interval Accuracy, Depth, Key Sizes, and Latency

| Degree | Depth (Used) | Ring Dim (`N`) | KeyGen (s) | Public Key (MB) | Relin Key (MB) | Server ms (`--exp all`, noisy) | Server ms (quiet-window run) | Max Abs Err | Mean Abs Err | Greedy Match | Max \|Logit Diff\| |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 7 | 5 (5) | 32,768 | 0.075 | 3.67 | 15.73 | 450.7 | 55.5 | `5.201e-02` | `4.484e-02` | Yes | `1.040e+01` |
| 15 | 6 (6) | 32,768 | 0.062 | 4.20 | 17.31 | 737.6 | 92.6 | `2.758e-04` | `1.893e-04` | Yes | `2.514e-02` |
| 31 | 7 (7) | 32,768 | 0.079 | 4.72 | 18.88 | 1158.2 | 143.5 | `1.655e-07` | `3.204e-08` | Yes | `4.888e-05` |
| 59 | 7 (7) | 32,768 | 0.070 | 4.72 | 18.88 | 1845.0 | 221.5 | `4.094e-07` | `5.934e-08` | Yes | `5.531e-05` |

Notes:
- Encrypt/decrypt per call in `--exp all` (noisy): `42–69 ms` encrypt, `16–19 ms` decrypt.
- Degree 7 produces a `10.40` max logit shift (far exceeding the `0.87` top-2 margin); greedy match survived only because logits shifted together at this position. Degree 15 brings logit error to `0.025`, and degree 31 reaches the CKKS noise floor (`1.7e-7` activation error, `4.9e-5` logit error).
- Degree 59 uses the same Paterson-Stockmeyer depth (`7`) as degree 31, costs `~1.6×` more server compute, and has *slightly worse* CKKS accuracy (`4.1e-7` vs `1.7e-7`) due to extra homomorphic additions/multiplications.

### Out-of-Interval Explosion (`[-4.0, 4.0]` Chebyshev Evaluated Outside Bounds)

Measured absolute error `|P_d(x) - gelu_new(x)|` under OpenFHE CKKS (each probe encrypted individually so one overflow does not corrupt other slots):

| Degree | `x = -8.0` | `x = -6.0` | `x = -5.0` | `x = -4.5` | `x = +4.5` | `x = +5.0` | `x = +6.0` | `x = +8.0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | `7.28e+01` | `7.30e+00` | `1.18e+00` | `2.89e-01` | `2.89e-01` | `1.18e+00` | `7.30e+00` | `7.28e+01` |
| 15 | `2.63e+04` | `1.47e+02` | `2.63e+00` | `1.28e-01` | `1.28e-01` | `2.63e+00` | `1.47e+02` | `2.63e+04` |
| 31 | `RuntimeError` | `RuntimeError` | `6.38e+00` | `1.07e-02` | `1.48e-02` | `4.77e+00` | `RuntimeError` | `RuntimeError` |
| 59 | `RuntimeError` | `RuntimeError` | `RuntimeError` | `4.09e+02` | `1.14e+03` | `RuntimeError` | `RuntimeError` | `RuntimeError` |

`RuntimeError` indicates OpenFHE CKKS decryption precision overflow (`|P_d(x)|` exceeded the `2^(60-40) = 2^20` integer range). Higher degrees diverge catastrophically closer to the boundary: degree 59 produces errors `> 10^3` at just `±0.5` past the interval edge.

---

## Experiment 2: Fused Server-Side MLP vs. Two-Round-Trip Baseline

Target: `transformer.h[0].mlp` (`c_fc: 256×64`, `gelu_new`, `c_proj: 64×256`), `"Once upon a time"` (`pos = 3`).
- **Baseline:** current `fhe.parties.Client` / `Server` (`OpenFHEBackend`, `N = 16,384`, `depth = 2`, Method A for both `c_fc` and `c_proj`, plaintext client `gelu_new`, 2 round trips).
- **Fused Server MLP:** BSGS diagonal `c_fc` (`b = 8, g = 8`, 14 rotations, 64 plain mults, outputs already replicated 64× across `16,384` slots with zero garbage) → Chebyshev `gelu_new` on `[-4.0, 4.0]` → Method A `c_proj` (1 chunk, 8 rotations, 1 plain mult). 16 rotation keys (`{1..7, 8, 16, 24, 32, 40, 48, 56, 64, 128}`) + relin key.

| Variant | RTTs | Depth (Used) | Ring Dim (`N`) | KeyGen (s) | Eval Keys (MB) | Wire Bytes (MB) | Rots | Plain Mults | Total ms (`--exp all`, noisy) | Total ms (quiet-window) | Slowdown vs Baseline (noisy / quiet) | Max Abs Err | Greedy Match | Max \|Logit Diff\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| Baseline (2 RTT, client GELU) | 2 | 2 (1+1) | 16,384 | 0.064 | 27.2* | 5.25 | 28 | 4 | 1821.2 | 92.3 | 1.00× / 1.00× | `7.311e-08` | Yes | `4.053e-05` |
| Fused MLP (GELU deg 7) | 1 | 7 (7) | 32,768 | 0.297 | 320.91 | 5.77 | 22 | 65 | 3372.1 | 470.4 | 1.85× / 5.10× | `5.041e-02` | Yes | `1.040e+01` |
| Fused MLP (GELU deg 15) | 1 | 8 (8) | 32,768 | 0.341 | 374.40 | 6.29 | 22 | 65 | 3702.1 | 523.1 | 2.03× / 5.67× | `2.904e-04` | Yes | `2.515e-02` |
| Fused MLP (GELU deg 31) | 1 | 9 (9) | 32,768 | 0.276 | 401.14 | 6.82 | 22 | 65 | 3671.1 | 716.8 | 2.02× / 7.77× | `5.679e-08` | Yes | `4.196e-05` |

*Baseline rotation key size estimated from 13 power-of-two rotation keys at `N=16,384, depth=2` (~2.09 MB/key, no relin key).
- Even though Fused MLP removes 1 round trip and uses *fewer* rotations (`22` vs `28`), raising depth from `2` to `7–9` doubles `N` to `32,768` and quadruples the RNS limb count. On quiet CPU, Fused MLP is **5.1×–7.8× slower** (adding `378–625 ms` of compute to save 1 RTT), and total serialized ciphertext bytes actually **increase** (`5.77–6.82 MB` vs `5.25 MB` across both baseline round trips).
- Breakdown in quiet-window run: Baseline `92.3 ms` = `9.6 ms` enc + `69.2 ms` server + `13.5 ms` dec + `0.05 ms` client GELU; Fused deg 31 `716.8 ms` = `21.8 ms` enc + `688.9 ms` server + `6.2 ms` dec. (Baseline server `69.2 ms` closely matches `RESULTS.md`'s Phase 0 prediction for 1M `c_fc + c_proj = 27.88 + 36.43 = 64.31 ms`.)

---

## Experiment 3: Server-Side Attention (`q · K^T` and Softmax)

Target: `transformer.h[0].attn.attention`, head 0 (`head_dim = 4`), last token attending to `T = 4, 16, 64` cached keys.

### Experiment 3a: Attention Scores `q · K^T` (ct × ct)

Two encrypted KV-cache layouts compared:
- `per_token_kv`: 1 ciphertext per cached key `k_t` (matching the repo's per-position encryption model); computes `T` ct×ct products (relinearizations), `2T` inner-product rotations (`1, 2`), `T` slot-0 masks, and `T - 1` Horner right-shifts (`-1`) into one score ciphertext (3 rotation keys: `{-1, 1, 2}`).
- `simd_column_packed`: `K` column-packed into `head_dim = 4` ciphertexts; computes `4` ct×ct products and `0` rotations independent of `T` (for `T <= 8192`).

| `T` | Packing | Depth (Used) | Ring Dim (`N`) | KeyGen (s) | Eval Keys (MB) | ct×ct (Relins) | Rots | Plain Mults | Server ms (`--exp all`, noisy) | Server ms (earlier run) | Max Abs Err | Mean Abs Err | Greedy Match |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 4 | `per_token_kv` | 2 (2) | 16,384 | 0.030 | 12.59 | 4 | 11 | 4 | 957.0 | 53.9 | `7.221e-09` | `4.513e-09` | Yes |
| 4 | `simd_column_packed` | 1 (1) | 16,384 | 0.025 | 2.62 | 4 | 0 | 0 | 175.3 | 13.0 | `5.102e-09` | `3.850e-09` | Yes |
| 16 | `per_token_kv` | 2 (2) | 16,384 | 0.030 | 12.59 | 16 | 47 | 16 | 3968.4 | 218.2 | `1.190e-08` | `5.001e-09` | Yes |
| 16 | `simd_column_packed` | 1 (1) | 16,384 | 0.025 | 2.62 | 4 | 0 | 0 | 197.6 | 13.3 | `6.780e-09` | `3.043e-09` | Yes |
| 64 | `per_token_kv` | 2 (2) | 16,384 | 0.030 | 12.59 | 64 | 191 | 64 | 11238.5 | 3210.6* | `9.798e-09` | `3.519e-09` | Yes |
| 64 | `simd_column_packed` | 1 (1) | 16,384 | 0.025 | 2.62 | 4 | 0 | 0 | 198.7 | 98.3* | `1.159e-08` | `3.326e-09` | Yes |

*Contention spike began mid-run at `T = 64` in the earlier run.
- With `per_token_kv`, relinearizations grow strictly linearly (`4 → 16 → 64`) and rotations grow as `3T - 1` (`11 → 47 → 191`); server latency scales `~4×` from `T=4` to `T=16` (`53.9 → 218.2 ms` quiet; `957 → 3968 ms` noisy) and `~12–16×` to `T=64`.
- With `simd_column_packed`, score dot products stay `O(head_dim)` (`13.0–13.3 ms` quiet, `175–199 ms` noisy) up to `T = 8,192`, at the cost of per-token cache-append masking/rotation and `head_dim` ciphertexts per head (`4 × 16 = 64` ciphertexts per layer).

### Experiment 3b: Server-Side Softmax (Chebyshev `exp` + Goldschmidt `1/Z`)

Evaluated on `block 0, head 0` with `exp_degree = 7` (depth 5), `mask_T` (+1), `mask_0` (+1), `goldschmidt_iters = 6` (+7), final `e * inv_Z` (+1) → total depth **15**.

| `T` | Obs. Score Range | Interval `[a, b]` | Obs. `Z` | `Z` Domain | Depth (Used) | Ring Dim (`N`) | KeyGen (s) | Eval Keys (MB) | Server ms (noisy) | Max Abs Err | Prob Sum | Greedy Match | Max \|Logit Diff\| |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 4 | `[-0.34, +0.48]` | `[-2, +2]` | 0.544 | `[0.15, 4.00]` | 15 (15) | 65,536 | 0.493 | 346.06 | 1522.9 | `1.229e-05` | `1.00000` | Yes | `5.960e-05` |
| 16 | `[-0.58, +0.92]` | `[-2, +2]` | 2.786 | `[0.70, 16.00]` | 15 (15) | 65,536 | 0.456 | 622.90 | 2558.8 | `3.470e-06` | `1.00000` | Yes | `3.588e-05` |

### Why Server-Side Softmax Breaks on Deeper GPT-Neo Blocks (Measured Diagnostic)

On `block 2, head 0` (`T = 16`, `pos = 15`):
- Observed `head 0` scores: `[-63.33, -55.23]`.
- Observed `block 2` all-heads scores (`pos = 15`): `[-152.24, -6.20]` (full 64-token causal range: `[-216.36, +6.23]`).
- Shifting by public upper bound `-4.0` yields `exp` domain `[-154.0, 0.0]`.
- True `max_t exp(s_t - (-4))` on head 0 is **`5.661e-23`** (11 orders of magnitude below 40-bit CKKS precision `~10^-12`).
- Degree-31 Chebyshev `exp` evaluated under CKKS over `[-154, 0]` returns oscillating noise in **`[-2.678e-05, +6.601e-05]`** (`max_abs_error = 6.601e-05`, over `10^18×` larger than the true signal, with negative entries). Computing `Z = sum(e_t)` and `1/Z` on these values produces complete garbage.
- Fixing this server-side requires homomorphic `max(s)` subtraction (comparison/ReLU tree over `T` elements), which consumes an additional ~15–25 multiplicative levels and requires CKKS bootstrapping.

---

## Experiment 4: Server-Side LayerNorm

Target: `transformer.h[0].ln_1` (`d = 64`, `eps = 1e-5`), `"Once upon a time"` (`pos = 3`), observed variance `0.02058`.
Input packed replicated (`64` copies per block), so `sum(x)` and `sum((x - mu)^2)` use `2 × log2(64) = 12` rotations (`{1, 2, 4, 8, 16, 32}`) with **zero masking**. Computing `W = 64 · (var + eps)` stays at depth 2, and `(x - mu) · (sqrt(64) · gamma)` runs in parallel at level `1 → 2`, saving 1 multiplicative level.

| Variant | Method / Param | Var Interval | Depth (Used) | Ring Dim (`N`) | KeyGen (s) | Eval Keys (MB) | Rots | Server ms (noisy) | Max Abs Err | Mean Abs Err | Greedy Match | Max \|Logit Diff\| |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `cheb_deg7_local` | Chebyshev deg 7 | `[0.005, 0.05]` | 8 (8) | 32,768 | 0.151 | 154.17 | 12 | 1735.1 | `4.217e-03` | `1.373e-03` | Yes | `2.468e-03` |
| `cheb_deg15_local` | Chebyshev deg 15 | `[0.005, 0.05]` | 9 (9) | 32,768 | 0.165 | 165.18 | 12 | 2280.9 | `5.530e-06` | `1.798e-06` | Yes | `3.982e-05` |
| `cheb_deg31_local` | Chebyshev deg 31 | `[0.005, 0.05]` | 10 (10) | 32,768 | 0.181 | 176.19 | 12 | 2402.7 | `2.455e-07` | `6.906e-08` | Yes | `5.722e-05` |
| `cheb_deg31_global_all_layers` | Chebyshev deg 31 | `[0.0001, 0.04]` | 10 (10) | 32,768 | 0.184 | 176.19 | 12 | 2382.3 | `4.470e-03` | `1.456e-03` | Yes | `2.607e-03` |
| `newton_2iter_local` | Newton 2 iters | `[0.005, 0.05]` | 7 (7) | 32,768 | 0.166 | 132.14 | 12 | 1611.4 | `1.135e-01` | `3.695e-02` | Yes | `6.776e-02` |
| `newton_3iter_local` | Newton 3 iters | `[0.005, 0.05]` | 10 (10) | 32,768 | 0.165 | 176.19 | 12 | 1834.1 | `6.834e-03` | `2.225e-03` | Yes | `3.994e-03` |
| `newton_4iter_local` | Newton 4 iters | `[0.005, 0.05]` | 13 (13) | 32,768 | 0.226 | 209.22 | 12 | 2176.1 | `2.500e-05` | `8.167e-06` | Yes | `4.148e-05` |

Key findings:
- **Chebyshev dominates Newton-Raphson in CKKS:** At depth `9` (`N = 32,768`), Chebyshev degree 15 achieves `5.53e-6` max error; Newton-Raphson requires 4 iterations (depth `13`, 4 more levels and 27% larger keys) just to reach `2.50e-5`, because each Newton step consumes 3 multiplicative levels.
- **Per-layer calibration is mandatory:** Widening the Chebyshev domain from a layer-local `10×` range (`[0.005, 0.05]`) to a global `400×` range covering all 8 blocks (`[0.0001, 0.04]`) degrades degree-31 max error by **18,200×** (`2.46e-7 → 4.47e-3`), because `1/sqrt(v)` has steep curvature near `v = 10^-4`.
