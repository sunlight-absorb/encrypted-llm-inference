# Moving Non-Linear and ct × ct Transformer Ops to the CKKS Server

This note analyzes prototyping non-linear activations (`GELU`, `Softmax`, `LayerNorm`) and ciphertext × ciphertext attention (`q · K^T`) on the CKKS server for `roneneldan/TinyStories-1M`, and compares against the repository's current linear-only server split. All measured numbers are recorded in [server_nonlinear.md](../results/server_nonlinear.md) and reproduced by `uv run --locked python -m experiments.server_nonlinear --exp all`. For the experiment options, see [`../docs/experiments.md`](../docs/experiments.md).

---

## 1. Cost Taxonomy of Transformer Operations Under CKKS

In leveled CKKS (`HEStd_128_classic`, 40-bit scale, 60-bit first modulus), cost is governed less by FLOPs and more by **multiplicative depth**, which dictates the ring dimension `N` and number of RNS limbs (`Q`), and by **relinearization / rotation key-switching**.

| Cost Tier | Transformer Ops | Depth | Ring Dim (`N`) | Key Requirements | Context-Length Scaling | Accuracy & Failure Risk |
| --- | --- | ---: | ---: | --- | --- | --- |
| **Cheap** | Plaintext-weight linear (`q/k/v/out_proj`, `c_fc`, `c_proj`, `lm_head`) | 1 (ctx 2) | 16,384 | Power-of-two rot keys (~27 MB); **no relin key** | **O(1)** per decode token (independent of `T`) | Exact to `~1e-7`; no input-range assumption |
| **Moderate** | ct × ct attention scores (`q · K^T`) and mixing (`P · V`) | 1–2 | 16,384 | Relin key (~2.6–3.1 MB) + rot keys (~9.4 MB) | **O(T)** relins & rotations for per-token KV cache; **O(head_dim)** with SIMD column packing up to `T <= slots` (at cost of per-token cache updates) | Exact to `~1e-8`; no range assumption |
| **Expensive** | `GELU` (`gelu_new`), `LayerNorm`, Fused MLP | 5–13 | 32,768 | Relin + rot keys (**150–401 MB**) | O(1) per token | Polynomial approx over fixed `[a, b]`; **catastrophic divergence outside `[a, b]`**; LayerNorm needs per-layer variance intervals |
| **Prohibitive** | `Softmax` (general blocks), multi-block chaining | 15+ (→ bootstrapping) | 65,536+ | Relin + rot keys (**346–623 MB+**; multi-GB with bootstrap) | **O(log T)** rotations per head × `16` heads × `8` layers; grows with `T` | **Breaks on real GPT-Neo blocks** (`scores` down to `-216` without `1/sqrt(d_h)` scaling) unless homomorphic `max`-subtraction + bootstrapping are added |

---

## 2. Deep Dive by Experiment

### 2.1 GELU (`gelu_new`) on the Server
- OpenFHE's Paterson-Stockmeyer `EvalChebyshevFunction` evaluates degree `7 / 15 / 31 / 59` at multiplicative depth `5 / 6 / 7 / 7`, forcing OpenFHE at 128-bit security to double the ring dimension from `N = 16,384` to `N = 32,768`.
- Over `[-4.0, 4.0]` (>2× margin around the observed `[-1.75, +1.32]` range across all 8 blocks):
  - **Degree 7** is too coarse (`max_err = 5.2e-2`, causing a `10.4` logit shift on block 0).
  - **Degree 15** reaches `2.8e-4` activation error (`0.025` logit diff) at depth 6.
  - **Degree 31** hits the CKKS noise floor (`1.7e-7` activation error, `4.9e-5` logit diff) at depth 7.
  - **Degree 59** shares depth 7 with degree 31, runs `~1.6×` slower, and has *worse* accuracy (`4.1e-7`) due to accumulated CKKS noise.
- **Interval fragility:** Chebyshev polynomials grow as `~2^(d-1) |u|^d` for `|u| > 1`. Just `0.5` past `[-4.0, 4.0]`, degree 59 produces errors `> 10^3`; at `±5.0` (and `±6.0` for degree 31), OpenFHE throws `RuntimeError` because intermediate values overflow the `2^(60-40) = 2^20` integer modulus. Because the server cannot inspect ciphertext magnitudes, any out-of-distribution prompt activation silently corrupts generation or crashes decryption.

### 2.2 Fused MLP (`c_fc → GELU → c_proj`) and the Re-Layout Problem
In the existing codebase, Method A for `c_fc (256 × 64)` produces `h[j]` at stride `64` (`slot 64*j`) with partial-sum garbage in the other 63 slots per block. Feeding that directly into `EvalChebyshevFunction` and Method A `c_proj (64 × 256)` fails for two reasons:
1. Garbage partial sums can exceed the Chebyshev interval and destroy precision across all slots.
2. Method A `c_proj` expects `h[0..255]` packed **contiguously and replicated** across blocks of `256` slots.

Masking and compacting 256 stride-64 entries back into contiguous slots costs `+1–2` multiplicative levels and dozens of rotations. Instead, our prototype (`experiments/server_nonlinear/mlp.py::FusedMLPServer`) uses **BSGS diagonal packing for `c_fc` + Method A for `c_proj`**:
- With `N = 32,768` (`16,384` slots) and `d_in = 64, d_mid = 256`, each diagonal of `W_fc` is tiled `16,384 / 256 = 64` times across the slot vector. Because `64 | 256`, the rotated replicated input `x[s % 64]` aligns identically in all 64 copies.
- Baby-step giant-step (`b = 8, g = 8`) computes `c_fc` in only `(8 - 1) + (8 - 1) = 14` rotations (vs 63 for naive diagonal), depth `1`, and **zero garbage slots**.
- Its output is *already* in the exact replicated contiguous layout expected by both `EvalChebyshevFunction` and Method A `c_proj` (1 chunk, 8 rotations, depth 1). Total fused depth is `1 + depth(GELU) + 1 = 7..9`, with **zero re-layout depth overhead** and `22` total rotations (fewer than baseline's `28`).

**Yet fused MLP is still 5.1×–7.8× slower (quiet CPU) and larger on the wire:**
- Baseline (2 RTTs, `N = 16,384`, depth 2): **`92.3 ms`** total (`69.2 ms` server), `5.25 MB` total serialized ciphertexts.
- Fused deg 15 (1 RTT, `N = 32,768`, depth 8): **`523.1 ms`** total (`498.4 ms` server), `6.29 MB` wire bytes, `374 MB` eval keys.
- Fused deg 31 (1 RTT, `N = 32,768`, depth 9): **`716.8 ms`** total (`688.9 ms` server), `6.82 MB` wire bytes, `401 MB` eval keys.

Doubling `N` and increasing RNS limbs from 2 to 9–10 multiplies every rotation and multiplication cost by ~8–10× and enlarges fresh ciphertexts so much that 1 ciphertext round trip at depth 9 (`6.82 MB`) is heavier than 2 round trips at depth 2 (`5.25 MB`). Eliminating 1 round trip only pays off if network RTT exceeds **~430–625 ms** per hop.

### 2.3 Attention (`q · K^T` and Softmax)
- **GPT-Neo uses unscaled dot products** (`q · K^T`, verified in `GPTNeoSelfAttention._attn`), with `head_dim = 4` across `16` heads in TinyStories-1M.
- **`q · K^T` (ct × ct):**
  - Low depth (`1–2`, stays at `N = 16,384`), high accuracy (`~1e-8`), requires a small relinearization key (`2.6–3.1 MB`).
  - Unlike plaintext-weight linear layers (whose cost per decode token is independent of context length `T`), a **per-token encrypted KV cache** scales strictly linearly with `T`: `T` relinearizations and `3T - 1` rotations per head (`53.9 ms` at `T=4` → `218.2 ms` at `T=16` on quiet CPU; `957 ms → 3968 ms → 11239 ms` under contention across `T = 4, 16, 64`).
  - **SIMD column packing** amortizes `q · K^T` to `O(head_dim)` (`4` ct×ct mults, `0` rotations, `13 ms` quiet / `175–199 ms` noisy across `T = 4..64`), up to `T = 8,192`. However, appending each newly generated token `k_t` into slot `t` of the encrypted cache requires server-side masking/rotation, and across 16 heads × 8 blocks that maintains `512` live cache ciphertexts (`~4` GB at depth 2).
- **Softmax:**
  - Works on benign heads (block 0 head 0, scores in `[-0.58, +0.92]`): Chebyshev `exp` deg 7 + 6 Goldschmidt reciprocal iterations achieves `max_err = 3.5e-6–1.2e-5` and `prob_sum = 1.00000`, but consumes **depth 15**, forcing `N = 65,536`, **346–623 MB** of keys, and **1.5–2.6 s for a single head**.
  - **Breaks on deeper blocks without `max`-subtraction:** In block 2 (`T = 16`), head 0 scores sit in `[-63.3, -55.2]` while other heads in block 2 reach `-6.2` (and `+6.2` over 64 tokens). Shifting by a public block upper bound leaves `exp(s_t - b) <= 5.66e-23`, which underflows 40-bit CKKS completely; degree-31 Chebyshev `exp` over `[-154, 0]` outputs oscillating noise in `[-2.7e-5, +6.6e-5]`, destroying `1/Z`. Solving this on the server requires homomorphic `max` (comparison/ReLU polynomials, ~15–25 extra levels) and therefore **CKKS bootstrapping**.

### 2.4 LayerNorm on the Server
- Mean and variance are straightforward: with replicated input packing (`64` copies), `sum(x)` and `sum((x - mu)^2)` take `12` cyclic rotations with zero masking. Folding `W = 64(var + eps)` and multiplying `(x - mu) · gamma` at level `1 → 2` in parallel with `1/sqrt(W)` keeps total depth at **8–10** for Chebyshev degrees `7–31` (all inside `N = 32,768`).
- **Chebyshev vs. Newton-Raphson:** Chebyshev deg 15 (`depth 9`) reaches `5.5e-6` max error; Newton-Raphson needs 4 iterations (`depth 13`) just to reach `2.5e-5` (3 levels per iteration).
- **Cross-layer variance spread:** Real TinyStories-1M variances span **124×** from block 0 (`0.0255`) to block 7 (`0.00021`). Using one global polynomial over `[0.0001, 0.04]` degrades degree-31 accuracy by **18,200×** (`2.5e-7 → 4.5e-3`). Production server-side LayerNorm would require per-layer calibrated variance intervals and still risk out-of-range inputs on unseen prompts.

---

## 3. Recommended Client/Server Split and Expected Token Speed Impact

### Recommendation
**Keep the current linear-only server / client-nonlinear split** (`depth = 2`, `N = 16,384`, plaintext-weight linear layers on the server; `GELU`, `LayerNorm`, attention `q·K^T` / `Softmax` / `P·V`, embeddings, and KV cache on the client).

Why:
1. Plaintext-weight linear layers already offload the bulk of the model's weight-dependent compute at minimal ring dimension (`N = 16,384`, depth `2`, no relinearization keys, `~1e-7` accuracy, `O(1)` in context length).
2. Moving **any** non-linear op onto the server immediately forces `N = 32,768` (2×) or `N = 65,536` (4×), balloons evaluation keys by `6×–23×`, slows CPU compute by `5×–100×`, and introduces interval-overflow failure modes—while *not* preventing full-model client interaction unless **every** op in all 8 blocks is moved (which requires bootstrapping).
3. The only server-side addition that stays at `N = 16,384, depth = 1–2` is SIMD column-packed `q · K^T` (`~13 ms`/head quiet), which still requires returning scores to the client for Softmax, so it does not eliminate a round trip.

### Estimated Per-Token Speed Impact (1 Cached Decode Token, CPU, Quiet-Machine Estimates vs. Measured Baselines)

All extrapolations below are clearly marked **estimated** from measured per-op quiet/noisy ratios and `RESULTS.md` Phase 0 / Phase 3 baselines; final serial benchmarks should be re-measured on an idle host.

| Split Configuration | Ring Dim (`N`) / Depth | Server Round Trips / Token | Eval Keys | TinyStories-1M Est. s/tok | TinyStories-3M Est. s/tok | Practical Assessment |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Current: Linear-only server** *(recommended)* | `16,384` / `2` | 49 | ~27 MB | **~1.8 s** *(est. from 1.60 s server + enc/dec)* | **5.94 s** *(measured, `RESULTS.md`)* | Best speed, exact accuracy (`~4e-5` logits), O(1) in `T`, simplest keys |
| **+ Fused MLP** (`c_fc → GELU deg 15 → c_proj`) | `32,768` / `8` (MLP), `16,384` / `2` (rest) | 41 (`-8`) | ~401 MB | **~5.2 s** *(est.: +3.4 s for 8 fused MLPs @ 523 ms vs 92 ms quiet)* | **~17–22 s** *(est.: 2× dims → ~2–3× fused MLP cost)* | **~3× slower** for 8 fewer RTTs; +1 MB/block wire bytes; only wins if RTT > ~500 ms |
| **+ Server LayerNorm** (17 LNs, Cheb deg 15) | `32,768` / `9` | 41 | ~401 MB + LN | **~10–15 s** *(est.: +17 LNs @ ~0.3–0.6 s quiet)* | **~30–45 s** *(est.)* | Requires per-layer variance bounds; fragile to OOD variance |
| **+ Server Attention** (`q·K^T` + Softmax, `T=16`) | `65,536` / `15` | ~33 | ~623 MB+ | **~25–45 s** *(est. if 16 heads SIMD-batched)* / **~200+ s** *(unbatched 128 heads)* | **~60–120+ s** *(est.)* | **Breaks on block 2** (`scores = -216`) without homomorphic `max` + bootstrapping |
| **Full Non-Interactive FHE** (all ops + bootstrapping) | `65,536–131,072` / `30+` | **1** | Multi-GB | **Minutes / token** *(est.)* | **Tens of minutes / token** *(est.)* | Impractical on CPU without model retraining (poly activations, no max-softmax) + GPU FHE |
