# Verification of Encrypted TinyStories Inference

This document explains how we verify that the CKKS-encrypted server pipeline (`fhe/`, `model/`) produces the same outputs as a plaintext reference TinyStories implementation, what "identical" means under approximate CKKS arithmetic, what layer-wise error tracing reveals, and what defenses exist against a malicious server. For commands and the code layout, see [`../docs/verification.md`](../docs/verification.md).

## 1. Methodology

Verification combines three independent components in the `verify/` package and the CLI runner [`scripts/verify.py`](../scripts/verify.py):

1. **Independent NumPy float64 reference ([`verify/reference_gptneo.py`](../verify/reference_gptneo.py))**
   A from-scratch GPT-Neo forward pass implemented solely in NumPy `float64` from the checkpoint `state_dict` and `config.json` (loading weights directly from `pytorch_model.bin` / `model.safetensors` without invoking Hugging Face's GPT-Neo modeling code). It implements:
   - Token (`transformer.wte.weight`) + learned absolute position (`transformer.wpe.weight`) embeddings.
   - LayerNorm with `config.layer_norm_epsilon` (`1e-5`).
   - Alternating global and local causal self-attention per `config.attention_layers` (`window_size = 256`), with **no** $1/\sqrt{d_h}$ attention score scaling (matching `GPTNeoSelfAttention._attn`).
   - Bias-free `q_proj`, `k_proj`, `v_proj` and biased `out_proj`, `c_fc`, `c_proj`.
   - `gelu_new`: $0.5 x (1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3)))$.
   - Tied `lm_head` projection (`lm_head.weight` / `transformer.wte.weight`).
   - Stateless full-sequence recomputation during greedy decoding (`generate_greedy`) so KV-cache bugs cannot be shared with the PyTorch pipeline.

2. **Three-way end-to-end comparison ([`verify/compare.py`](../verify/compare.py))**
   For a suite of five diverse TinyStories prompts (`DEFAULT_PROMPTS`) and $N$ greedy tokens, we compare:
   - **(i) HF plaintext:** `runtime.reference.generate(do_sample=False, ...)` in PyTorch `float32`.
   - **(ii) Independent NumPy:** `NumPyGPTNeo.generate_greedy(...)` in `float64`.
   - **(iii) Encrypted pipeline:** `model.runtime.build_runtime(backend_name, model_id, include_reference=True)` generating through `model.streaming.stream_tokens`, with a temporary forward hook on `runtime.model.lm_head` to capture each step's next-token logit vector without duplicating encrypted work.

   Before running prompts, `verify_model_swap` checks that all 49 `nn.Linear` modules in TinyStories-1M/3M (6 per block $\times$ 8 blocks + `lm_head`) were replaced by `EncryptedLinear` and registered on the `Server`, with zero remaining `nn.Linear` layers. After each prompt, it checks that the backend `encrypt` counter matches the exact expected number of linear calls.

3. **Layer-wise forward-hook error tracing ([`verify/trace.py`](../verify/trace.py))**
   Forward hooks attached to every `nn.Linear` in the HF reference and every matching `EncryptedLinear` in the encrypted model measure error in two modes on the same prompt:
   - **Propagated:** full forward pass through both models, capturing per-layer error accumulation with depth.
   - **Isolated:** the exact reference input tensor to each layer is fed directly into the corresponding `EncryptedLinear` module, isolating that layer's own rounding/CKKS error from upstream perturbations.

## 2. Why Bitwise-Identical Logits Are Impossible Under CKKS

CKKS is an **approximate** homomorphic encryption scheme over the cyclotomic ring $\mathcal{R}_Q = \mathbb{Z}_Q[X]/(X^N + 1)$ (`RING_DIM = 16384`, `SLOTS = 8192`, `DEPTH = 2`, `SCALE_BITS = 40`, `FIRST_MOD_BITS = 60`, 128-bit classical security in [`fhe/context.py`](../fhe/context.py)). Bitwise-identical floating-point logits cannot be expected because:

1. **CKKS approximation noise:** Encoding maps real vectors into $\mathcal{R}_Q$ scaled by $\Delta = 2^{40}$ and rounds to integers; encryption injects fresh RLWE error; plaintext multiplication followed by rescaling introduces rounding error proportional to $\Delta^{-1} \approx 2^{-40} \approx 9.1 \times 10^{-13}$; and rotations (`EvalRotate`) add key-switching noise (6–8 rotations per chunk in Method A, 63–127 rotations in Method B).
2. **Float32 / float64 boundary and operation ordering:** PyTorch's HF reference executes matrix multiplies, LayerNorm, softmax, and GELU in IEEE-754 `float32` (machine epsilon $2^{-23} \approx 1.19 \times 10^{-7}$). Inside `EncryptedLinear.forward`, activations are cast to `float64`, evaluated by the backend (exact `float64` in `MockBackend` or 40-bit-scale CKKS in `OpenFHEBackend`), and cast back to `float32`. Different summation orders (tree-reduction via log-rotations in Method A, diagonal accumulation in Method B, BLAS GEMM in PyTorch) also change `float32` rounding.

### Formal Acceptance Criterion

Because exact logit bit-equality is unattainable, "identical output" is defined and audited by three quantitative criteria:

1. **Identical greedy token IDs:** All three pipelines (HF, NumPy `float64`, and encrypted) emit the exact same sequence of token IDs, verified by comparing the canonical SHA-256 digest of `",".join(map(str, token_ids))` across all three implementations.
2. **Certified argmax margin at every step:** At decode step $t$ (while prefixes match), let $\ell_t \in \mathbb{R}^V$ be the reference logit vector with top-1 index $i^*$ and top1–top2 gap $g_t = \ell_{t,(1)} - \ell_{t,(2)}$, and let $\hat{\ell}_t$ be the encrypted logit vector with observed worst-case error $\epsilon_t = \|\hat{\ell}_t - \ell_t\|_\infty$. For any competing token $j \neq i^*$,
   $$\hat{\ell}_t[i^*] - \hat{\ell}_t[j] = (\ell_t[i^*] - \ell_t[j]) + (\hat{\ell}_t[i^*] - \ell_t[i^*]) - (\hat{\ell}_t[j] - \ell_t[j]) \ge g_t - 2\epsilon_t.$$
   Whenever **$\epsilon_t < g_t / 2$**, $\hat{\ell}_t[i^*] > \hat{\ell}_t[j]$ for all $j \neq i^*$, which **mathematically guarantees** $\arg\max \hat{\ell}_t = \arg\max \ell_t$ for that run (not merely by lucky noise cancellation). We require $\epsilon_t < g_t / 2$ against both the NumPy and HF references at every step, and additionally flag any step with $g_t < 0.05$ as a **near-tie**.
3. **Bounded numerical error and rank stability:** $\max_t \|\hat{\ell}_t - \ell_t\|_\infty < 10^{-3}$ against both references, $\max_t \|\ell^{\text{np}}_t - \ell^{\text{hf}}_t\|_\infty < 10^{-4}$, finite logits everywhere, and top-5 ordered rank agreement reported per step.

## 3. Measured Verification Results

All runs below are real measurements saved under `results/`. **Timing note:** other CPU-intensive OpenFHE benchmarks ran concurrently on the same 8-core Ryzen 7800X3D host (load average $\sim 25\text{--}26$ during the OpenFHE runs), so wall-clock timings below include heavy CPU contention and are not clean latency benchmarks; numerical accuracy and token identity are unaffected by CPU load.

| Run | Report | Prompts × Tokens | 3-Way Identical | All Certified | Max \|enc − np\| | Max \|enc − hf\| | Max \|np − hf\| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Status |
| --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Mock 1M | [`verification_mock_1M.md`](../results/verification_mock_1M.md) | 5 × 20 (100 steps) | yes (5/5) | yes (100/100) | `9.398e-05` | `9.918e-05` | `8.260e-05` | `3.616e-02` | `1.874e-03` | 100/100 | **PASS** |
| Mock 3M | [`verification_mock_3M.md`](../results/verification_mock_3M.md) | 5 × 20 (100 steps) | yes (5/5) | yes (100/100) | `4.718e-05` | `9.298e-05` | `6.710e-05` | `1.921e-02` | `2.786e-03` | 100/100 | **PASS** |
| OpenFHE 1M | [`verification_openfhe_1M.md`](../results/verification_openfhe_1M.md) | 2 × 8 (16 steps) | yes (2/2) | yes (16/16) | `4.805e-05` | `6.354e-05` | `4.627e-05` | `1.031e-01` | `3.107e-04` | 16/16 | **PASS** |
| OpenFHE 3M | [`verification_openfhe_3M.md`](../results/verification_openfhe_3M.md) | 1 × 5 (5 steps) | yes (1/1) | yes (5/5) | `1.914e-05` | `4.768e-05` | `4.397e-05` | `1.389e+00` | `2.757e-05` | 5/5 | **PASS** |

Key observations from the four runs:
- **Zero token divergences** across all 221 measured decode steps (200 mock, 21 OpenFHE); every prompt's HF, NumPy, and encrypted SHA-256 digests match identically.
- **Safety margin of 350× to 36,000×:** even on the tightest near-tie observed (`"One day, Ben found"` step 5 on 3M, gap `0.0192`), the logit error was `< 0.0028` of the half-gap. On the OpenFHE runs, error was `< 0.00032` of the half-gap (`> 3,200×` margin on 1M and `> 36,000×` margin on 3M).
- **100% top-5 ordered rank agreement** on every single measured step (221/221).
- On OpenFHE 3M, the layer trace used the 2-token prefix `"Once upon"` (rather than all 4 tokens of `"Once upon a time"`) so the full 3M run (generation + both trace passes) completed in 4 min 3 s under shared-host CPU contention.

## 4. What the Layer-Wise Trace Shows

Comparing isolated vs. propagated errors across all 49 linear layers reveals three clear behaviors (full per-layer tables are in [`results/verification_openfhe_1M.md`](../results/verification_openfhe_1M.md) and [`results/verification_openfhe_3M.md`](../results/verification_openfhe_3M.md)):

| Run (Trace Prompt) | Max Isolated Abs | `h.0.q_proj` Iso / Prop L2 Rel | `h.3.c_proj` Iso / Prop L2 Rel | `h.7.c_proj` Iso / Prop L2 Rel | `lm_head` Iso / Prop Max Abs | `lm_head` Iso / Prop L2 Rel |
| --- | ---: | --- | --- | --- | --- | --- |
| Mock 1M (`"Once upon a time"`, 4 tok) | `6.676e-06` | `1.52e-7` / `1.52e-7` | `2.36e-7` / `1.09e-6` | `3.56e-7` / `2.08e-6` | `6.68e-6` / `3.15e-5` | `1.33e-7` / `6.14e-7` |
| OpenFHE 1M (`"Once upon a time"`, 4 tok) | `6.676e-06` | `1.52e-7` / `1.52e-7` | `2.42e-7` / `1.31e-6` | `3.73e-7` / `2.52e-6` | `6.68e-6` / `5.15e-5` | `1.33e-7` / `8.62e-7` |
| Mock 3M (`"Once upon a time"`, 4 tok) | `8.583e-06` | `2.13e-7` / `2.13e-7` | `2.43e-7` / `1.51e-6` | `3.10e-7` / `2.64e-6` | `8.58e-6` / `4.75e-5` | `1.69e-7` / `8.83e-7` |
| OpenFHE 3M (`"Once upon"`, 2 tok) | `2.861e-06` | `1.20e-7` / `1.21e-7` | `2.04e-7` / `5.18e-7` | `2.76e-7` / `8.18e-7` | `2.86e-6` / `1.43e-5` | `6.84e-8` / `3.30e-7` |

1. **Float32 rounding dominates 40-bit CKKS noise at single-layer granularity.**
   Comparing Mock 1M and OpenFHE 1M on the exact same 4-token prompt shows nearly identical isolated errors (`1.520e-7` vs `1.523e-7` on `h.0.q_proj`; `6.676e-6` / `1.332e-7` on both for `lm_head`). With `SCALE_BITS = 40`, CKKS's single-layer matvec error vs `float64` is $\sim 10^{-9}\text{--}10^{-8}$ (already checked in `tests/test_matvec.py`), which is 1–2 orders of magnitude below `float32` precision ($\sim 1.2 \times 10^{-7}$). The tiny CKKS noise floor only becomes distinguishable from `float32` rounding on layers with very small output magnitudes (for example, `h.7.attn.attention.out_proj` on 1M: mock isolated L2 rel `1.682e-7` vs OpenFHE `2.082e-7`).
2. **Error accumulates smoothly and modestly with depth (~10× over 8 blocks).**
   Because each layer receives slightly perturbed activations from prior blocks, propagated L2 relative error grows from `1.52e-7` at block 0 to `1.31e-6` at block 3 and `2.52e-6` at block 7 (`c_proj`) on OpenFHE 1M, then drops in relative terms after final `ln_f` to `8.62e-7` (max abs `5.15e-5`) at `lm_head`. Method B (`lm_head`, 63–127 rotations) exhibits no worse relative error than Method A (`6.84e-8`–`1.33e-7` isolated L2 rel).
3. **Isolated vs. propagated tracing localizes faults.**
   As verified by `tests/test_verification.py`, injecting a zero-mean perturbation into a single layer (`lm_head` or `h.2.mlp.c_proj`) produces an isolated error spike solely at the faulty layer while the propagated trace shows its downstream amplification through subsequent blocks. (Notably, a *constant* channel offset injected mid-network is largely cancelled by the next LayerNorm's mean subtraction; non-constant perturbations propagate directly to the output logits.)

## 5. Limits of This Verification

- **Semi-honest threat model:** CKKS encryption hides the client's prompt and intermediate activations from an honest-but-curious server, but provides **no cryptographic integrity guarantee** against a malicious server that returns forged ciphertexts, uses wrong/degraded weights, or perturbs outputs.
- **Weight-holding verifier:** Our three-way comparison and layer trace assume an auditor who holds the plaintext weights locally. A production client that does not have access to proprietary model weights cannot run `NumPyGPTNeo` or `runtime.reference`.
- **Greedy decoding and short prompts:** Certified margins apply to greedy `argmax` selection. Under stochastic sampling (`temperature > 0`), a $\sim 5 \times 10^{-5}$ logit perturbation slightly shifts sampling probabilities ($\Delta p \lesssim 5 \times 10^{-5}$), though it cannot be certified to yield identical random draws across implementations. Prompts in the OpenFHE runs are short ($\le 12$ tokens total, well below `window_size = 256`); local sliding-window attention in `NumPyGPTNeo` is verified separately via a synthetic `window_size = 2` unit test in `tests/test_verification.py`.

## 6. Integrity Against a Malicious Server

When the server may actively deviate from the protocol (e.g., substituting a cheaper quantized/pruned model, skipping chunks, or injecting targeted logit bias), the client needs lightweight integrity verification that does **not** require holding the full weight matrices $W$. Below are three concrete mechanisms, their estimated costs on TinyStories-3M, and our mock-backend proof-of-concept.

### Option A: Freivalds-Style Randomized Linear Verification (`FreivaldsCommitment`)

- **Protocol:** During a trusted offline setup (performed by the model owner or audited build), sample $k$ secret normalized Rademacher probe vectors $R \in \{\pm 1/\sqrt{d_{\text{out}}}\}^{k \times d_{\text{out}}}$ (derivable from a 32-byte seed) and precompute compact commitments $U = R W \in \mathbb{R}^{k \times d_{\text{in}}}$ and $v = R b \in \mathbb{R}^k$ for each linear layer. At inference time, after decrypting the server's response $\hat{y}$, the client checks
  $$\|R \hat{y} - (U x + v)\|_\infty \le \tau$$
  where $\tau$ is set above legitimate CKKS noise (e.g., $\tau = 10^{-4}$).
- **Estimated cost (TinyStories-3M, $k = 8$):**
  - *Server overhead:* **0%** (unchanged ciphertext protocol).
  - *Client compute:* $O(k(d_{\text{out}} + d_{\text{in}}))$ plaintext ops per layer. Across all 49 layers of 3M, $\sum (d_{\text{out}} + d_{\text{in}}) \approx 82{,}900$, so $k = 8$ costs $\sim 0.66\text{M}$ float64 ops/token (**< 0.5 ms** on CPU, vs ~5.9 s/token encrypted).
  - *Client storage:* storing $U$ and $v$ for all 49 layers with $k = 8$ takes $\sim 93\text{ KB}$ in float64 (re-generating $R$ from a seed), compared to $\sim 28\text{ MB}$ for the full 3M weights (~300× smaller) — and $U$ does not expose $W$ (for $k \ll d_{\text{out}}$).
- **Tradeoffs:** Catches arbitrary per-query tampering (including targeted single-logit shifts and wrong weights) as long as $R$ remains secret from the server. Requires a trusted setup phase to compute/sign $(U, v)$ and fresh $R$ per client/session (if a server learns $R$, it can add errors in $\ker(R)$).

### Option B: Canary / Known-Answer Slots and Indistinguishable Challenge Queries

- **Unused slots exist in our packing:** In Method A, TinyStories-1M `q/k/v/out_proj` ($d_{\text{out}} = d_{\text{pad}} = 64$, `rows_per_ct = 128`) leaves 64 of 128 row blocks unused (50% empty); in Method B, `lm_head` ($d_{\text{out}} = 50257$, 7 chunks $\times$ 8192 = 57,344 slots) leaves 7,087 trailing slots unused in chunk 6.
- **Important security pitfall:** Simply reading zeroed unused output slots does **not** detect a malicious server, because the server knows which weight rows are padding and can leave them untouched while tampering only with active rows.
- **Making canaries indistinguishable under IND-CPA:**
  1. **Interleaved challenge queries (`ChallengeQueryVerifier`):** During trusted setup, the client receives a small pool of known input-output pairs $(x_{\text{chal}}, y_{\text{chal}} = W x_{\text{chal}} + b)$. With probability $p$ per layer call, the client sends $\text{Enc}(x_{\text{chal}})$ instead of (or alongside) a real activation. Because CKKS is IND-CPA secure, the server cannot tell challenge ciphertexts from real queries. Overhead is a factor $(1 + p)$ in server latency (e.g., $p = 0.05 \Rightarrow 5\%$ overhead), catching persistent cheating (e.g. wrong weights) with probability $1 - (1 - p)^m$ over $m$ queries, though a one-shot attack succeeds with probability $1 - p$.
  2. **Randomized half-slot packing (where unused slots >= 50%):** For layers like 1M `q/k/v/out_proj`, if the server encodes two identical copies of $W$ in the upper and lower 4096 slots, the client can randomly assign $(x, x_{\text{chal}})$ or $(x_{\text{chal}}, x)$ to the two halves per query at **0% extra server cost**, catching any targeted corruption of one half with probability $1/2$ per call (and any global corruption with probability $1$).

### Option C: Redundant Computation and Verifiable FHE

- **Dual non-colluding servers with multiplicative blinding:** Send $\text{Enc}(x)$ to Server 1 and $\text{Enc}(\alpha x)$ (for random $\alpha$) to Server 2 and check $y_2 \approx \alpha y_1 + (1 - \alpha) b$. Needs no trusted setup or precomputed commitments, but doubles server cost and assumes servers do not collude.
- **Cryptographic Verifiable FHE (ZK-SNARKs over RNS-CKKS):** Proves honest homomorphic evaluation directly against a public commitment to $W$ with no secret client state, but current proof generation adds orders-of-magnitude server overhead relative to plaintext-matrix CKKS multiplication.

### Proof-of-Concept Implementation

[`verify/integrity.py`](../verify/integrity.py) implements two proof-of-concept verifiers tested on `MockBackend` in [`tests/test_verification.py`](../tests/test_verification.py):
- `FreivaldsCommitment`: constructs $(R, U, v)$ for a linear layer and verifies decrypted outputs in $O(k(d_{\text{out}} + d_{\text{in}}))$ time. Unit tests confirm honest outputs pass with residual $< 10^{-10}$, while a single-coordinate logit shift of `0.05` or a zeroed response is immediately rejected.
- `ChallengeQueryVerifier`: sends a known-answer query through `Client.encrypted_linear` / `Server.linear`. Unit tests confirm an honest `Server` passes while a `MaliciousServer` that scales outputs by `0.95` is rejected.
