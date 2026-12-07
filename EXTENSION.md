# Extension report

This report extends the client-aided CKKS TinyStories project (copied from `../final_project`, baseline commit `32a6d47`). It answers four questions:

- (a) Can a GPU make encrypted inference fast?
- (b) Which transformer layers should run on the server, and how does the split change token speed?
- (c) How do we confirm that the encrypted pipeline gives the same output as a reference TinyStories implementation?
- (d) What changes at the computational level under CKKS, compared with plaintext inference?

Each section links to a detailed document in `docs/` and to raw measurements in `results/`. All numbers below come from those files. Unless a row says otherwise, timings were measured serially on an idle machine: Ryzen 7 7800X3D (8 cores), RTX 4090, OpenFHE 1.6.1 on the CPU, HEonGPU 0.1.0 and DESILO 2.2.0 on the GPU.

## How the system works

The client holds the secret key. The server holds the weights and evaluation keys. Every `nn.Linear` layer that the split policy selects is replaced by `EncryptedLinear`. For each position, the client encrypts the layer input, the server computes a plaintext-weight matrix-vector product on the ciphertext, and the client decrypts the result. Embeddings, LayerNorm, GELU, attention mixing, the KV cache and sampling stay on the client in plaintext. Each layer call is one round trip.

```mermaid
sequenceDiagram
    participant C as Client (secret key)
    participant S as Server (weights, eval keys)
    loop each linear layer, each position
        C->>S: Enc(x) (1.05 MB)
        S->>S: mul_plain + rotations (method A or B)
        S-->>C: Enc(Wx + b) chunks (0.53–0.79 MB each)
        C->>C: decrypt, LayerNorm / GELU / attention in plaintext
    end
```

## Quick start

```sh
uv sync --locked --extra gpu
uv run --locked python demo.py --backend gpu --model roneneldan/TinyStories-3M --split no_lm_head --fuse-qkv --compact
uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-1M --tokens 20 --out results/verification_gpu_1M
uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-8M --policies all,no_lm_head+fuse_qkv --tokens 10 --compact
uv run --locked pytest -q tests
```

New options:

| Option | Effect |
| --- | --- |
| `--backend gpu` | HEonGPU CKKS on CUDA. It uses the same parameters as OpenFHE: N = 2^14, depth 2, 40-bit scale, 128-bit security. |
| `--backend gpu-desilo` | DESILO FHE on CUDA. Its parameter preset differs from OpenFHE. |
| `--split POLICY` | Selects the encrypted layers: `all`, `none`, `attention`, `mlp`, `lm_head`, `no_lm_head`, `first:K`, `last:K`, or a list of roles. |
| `--fuse-qkv` | Encrypts the shared q/k/v input once and uses one round trip for the three layers. |
| `--compact` | The server packs method-A outputs into fewer ciphertexts before the client downloads them. |

`stream_tokens` now projects only the last prompt position onto the vocabulary (`logits_to_keep=1`), so prefill no longer runs `lm_head` once per prompt position.

## (a) GPU acceleration

Details: [docs/gpu.md](docs/gpu.md). Data: [results/gpu_1M.md](results/gpu_1M.md), [results/gpu_3M.md](results/gpu_3M.md), [results/compaction.md](results/compaction.md).

The CPU baseline used OpenFHE, and OpenFHE has no GPU path in its Python wheel. We added two GPU backends behind the same `Backend` protocol. **HEonGPU** (`gpu`) accepts the exact OpenFHE parameters. **DESILO** (`gpu-desilo`) uses its own parameter preset.

Per-operation medians (ms, 8192 slots):

| Operation | OpenFHE CPU | HEonGPU | DESILO |
| --- | ---: | ---: | ---: |
| rotate | 2.68 | 0.050 | 0.155 |
| multiply by plaintext | 1.089 | 0.0058 | 0.0546 |
| encrypt | 4.82 | 0.143 | 0.559 |
| decrypt | 4.25 | 0.046 | 1.443 |

Greedy generation, warm (cached) token, policy `all`. Every run reproduces the plaintext tokens:

| Model | OpenFHE CPU s/token | HEonGPU s/token | Speedup |
| --- | ---: | ---: | ---: |
| TinyStories-1M | 2.41 | 0.038 | 63x |
| TinyStories-3M | 6.62 | 0.096 | 69x |
| TinyStories-8M | not run (Phase 0 model predicts 17.6) | 0.364 | — |
| TinyStories-33M, `no_lm_head+fuse_qkv+compact` | not run | 1.86 | — |

What we learned:

- On the GPU, the server time is almost all rotations. Each rotation is a key switch (NTT plus key inner product). For 1M, 479 rotations at 0.05 ms make up the 24 ms of server time per token. Plaintext multiplies and adds take about 5.6 µs. At that size, kernel launch overhead limits them, not the arithmetic.
- Lazy rescaling helps on the GPU: 0.0370 s against 0.0443 s per token on 1M. Weights cached on the device make multiplies 7 times faster. Hoisted rotations measured 1.6 times faster in isolation, but the current packings cannot use them.
- **Once the GPU makes compute cheap, network traffic is the bottleneck.** A method-A output ciphertext holds only `8192 / d_pad` useful values. TinyStories-8M downloaded 610 MB per token. We added **output compaction**: the server masks each chunk and merges up to `d_pad` chunks with a rotate-and-add tree. This uses the second CKKS level, which the depth-2 parameters already provide. Compaction costs 1% of GPU compute and divides the download by 1.8 (1M) to 20 (8M):

| HEonGPU, policy `all` | Down MB/token | Warm s | Modeled WAN s (30 ms, 100 Mbit/s) |
| --- | ---: | ---: | ---: |
| 8M, no compaction | 610.5 | 0.364 | 54.8 |
| 8M, compaction | 30.7 | 0.368 | 8.4 |
| 33M, `no_lm_head+fuse_qkv`, no compaction | 2423.1 | 1.849 | 197.5 |
| 33M, `no_lm_head+fuse_qkv`, compaction | 13.7 | 1.861 | 4.8 |

- A larger model became practical only after the GPU work. TinyStories-33M generated tokens that matched the plaintext model (5/5) at 1.86 s per token. It needed about 11 GB of GPU memory, so the HEonGPU pool limit was raised to 20 GiB.
- Caveat: at the same nominal parameters, HEonGPU has more noise than OpenFHE. The maximum logit error is 1.7e-4 to 2.1e-4 against 4e-5. The certified margins in (c) still hold for every measured step.

## (b) What to split between client and server

Details: [docs/split.md](docs/split.md) (linear-layer split, fusion, network model) and [docs/server_nonlinear.md](docs/server_nonlinear.md) (server-side nonlinear prototypes). Data: `results/split_*.md`, [results/server_nonlinear.md](results/server_nonlinear.md).

### Layer types under CKKS

| Layer type | Example | Server cost under CKKS | Verdict |
| --- | --- | --- | --- |
| Plaintext weight × ciphertext | q/k/v/out_proj, c_fc, c_proj, lm_head | 1 level, rotation keys only, N = 2^14, about 1e-8 error, cost independent of context length | Run on the server. This is the current design. |
| Ciphertext × ciphertext | attention scores q·Kᵀ, P·V | needs a relinearization key, 1–2 levels; per-token KV layout grows linearly with T (53.9 ms at T=4 → 218 ms at T=16, one head); SIMD column packing is 13 ms flat | Possible, but it does not save a round trip because softmax must follow on the client |
| Smooth nonlinearity | GELU (Chebyshev degree 15–31) | depth 6–7, N must double to 2^15; a fused c_fc→GELU→c_proj takes 523–717 ms against 92 ms for two round trips; fails outside the fitted interval | Keep on the client unless the RTT is above about 0.5 s |
| Normalization | LayerNorm (1/√var) | depth 8–10; needs a per-layer variance interval (variance spans 124× across blocks) | Keep on the client |
| Softmax | exp + reciprocal | depth 15, N = 2^16, 1.5–2.6 s per head; **breaks** on block 2 because unscaled scores reach −216 and a homomorphic max needs bootstrapping | Keep on the client |

Conclusion: in this setting only linear layers belong on the server. Each nonlinear operation that moves to the server raises the ring dimension and the key size, and slows compute by 5 to 100 times. To remove all client round trips, every operation must move to the server, and that needs bootstrapping.

### Which linear layers to encrypt

Measured per warm token, TinyStories-1M (OpenFHE CPU) and 3M (HEonGPU). WAN latency is modeled as compute + round trips × 30 ms + bytes / 100 Mbit/s:

| Policy | 1M CPU warm s | 1M CPU WAN s | 3M GPU warm s | 3M GPU WAN s |
| --- | ---: | ---: | ---: | ---: |
| `all` (baseline) | 2.170 | 12.23 | 0.096 | 18.22 |
| `all+fuse_qkv` | 2.088 | 10.32 | 0.093 | 16.40 |
| `no_lm_head+fuse_qkv` | 1.398 | 9.08 | 0.083 | 15.83 |
| `no_lm_head+fuse_qkv`, compaction | — | — | 0.085 | 5.75 |
| `attention+fuse_qkv` | — | — | 0.028 | 5.89 |
| `mlp` | 0.737 | 4.58 | 0.058 | 9.95 |

Findings:

- **Move `lm_head` to the client for TinyStories.** Its weight is tied to the token embedding `wte`, which the client already holds to embed tokens. Encrypting it hides no weights. It is still the most expensive single call: 40% of server compute on 1M, and 448 to 896 encoded plaintexts.
- **Always fuse q/k/v.** The three layers read the same input. Fusion cuts round trips from 49 to 33 and the upload by 33% with identical outputs.
- **Compute or network?** For 1M on the CPU (policy `all`), the network is 29% of the modeled LAN latency and 82% of the WAN latency. On the GPU it is 94.6% to 99.6% of both. The policy then matters mainly for traffic, and compaction becomes the most effective change.
- Keeping a layer on the client gives the client its weights. `none` is about 1,000 times faster than `all`, but it is only valid when the weights are not secret. `mlp`, `last:K` and similar policies protect only part of the weights.

## (c) Confirming that the encrypted output matches a reference

Details: [docs/verification.md](docs/verification.md). Code: `verify/`, `scripts/verify.py`, `tests/test_verification.py`.

CKKS is approximate, so bit-identical logits are impossible. The verifier uses this definition of "identical":

1. **Three independent implementations** produce the same greedy token IDs, compared by SHA-256 of the ID sequence: Hugging Face `generate(do_sample=False)` in float32, a GPT-Neo written from scratch in NumPy float64 (`verify/reference_gptneo.py`, which does not use the HF modeling code), and the encrypted pipeline.
2. **Certified argmax at every step.** If the logit error ε is less than half of the reference top-1/top-2 gap g, the argmax cannot change (ε < g/2). This proves the token equality for that run. It does not rely on lucky noise.
3. **Bounded error.** The maximum logit error is below 1e-3, and the NumPy and HF references agree within 1e-4.
4. **Layer trace.** Hooks compare each encrypted layer with its plaintext layer in two modes. The isolated mode gives the layer's own CKKS error. The propagated mode shows how the error accumulates with depth: about 10 times over 8 blocks.

| Run | Prompts × tokens | Same token IDs | Certified steps | Max error / (gap/2) |
| --- | --- | :---: | :---: | ---: |
| mock 1M / 3M | 5 × 20 each | 5/5, 5/5 | 100/100, 100/100 | ≤ 2.8e-3 |
| OpenFHE 1M | 2 × 8 | 2/2 | 16/16 | 3.1e-4 |
| OpenFHE 3M | 1 × 5 | 1/1 | 5/5 | 2.8e-5 |
| HEonGPU 1M | 5 × 20 | 5/5 | 100/100 | 9.7e-3 |
| HEonGPU 3M | 5 × 20 | 5/5 | 100/100 | 8.8e-3 |
| HEonGPU 8M | 3 × 10 | 3/3 | 30/30 | 1.5e-3 |

A negative test injects a perturbation larger than the gap into one layer. The verifier detects it, and the layer trace locates the faulty layer. Against a *malicious* server, `verify/integrity.py` has two proofs of concept, tested on the mock backend: Freivalds-style checks with a commitment `U = R·W` from the model owner (about 93 KB for 3M, negligible client compute), and indistinguishable known-answer challenge queries.

Error attribution ([docs/ckks_vs_plaintext.md](docs/ckks_vs_plaintext.md) §2): most of the reported ~4e-5 logit difference comes from float32 versus float64 arithmetic. Two plaintext models that differ only in float width differ by 5.6e-5. CKKS alone, with float64 everywhere, contributes about 1.4e-5 to 2.3e-5.

## (d) What changes at the computational level under CKKS

Details: [docs/ckks_vs_plaintext.md](docs/ckks_vs_plaintext.md). Data: `results/ckks_*.md`. Experiments: `experiments/ckks_*.py`.

| Topic | Plaintext inference | CKKS (this design) |
| --- | --- | --- |
| A 128-value activation | 512 bytes | 1,049,681-byte ciphertext (about 2,050 times larger) |
| 128 × 128 matvec | 0.0013 ms | 48 ms on the CPU (about 36,000 times slower) |
| Matmul primitive | multiply-add | `mul_plain` + slot rotations (Galois automorphism + key switching) |
| Depth | unlimited | 2 levels. A linear layer uses 1. A third multiply decrypts to garbage, and the evaluator raises no error. |
| Nonlinear operations, comparisons, argmax | native | impossible on ciphertexts without polynomial approximations, so they run on the client |
| Prefill of T tokens | one batched matmul, almost flat in T | T times the per-token cost (exactly linear counters) |
| Decode cost against context T | attention grows with T | server cost is **constant** in T. Attention is on the client. |
| Exactness | deterministic float32 | about 1e-8 noise per layer, never bitwise equal |

**Position-dependent layers.**

- *Learned absolute position embeddings* (GPT-Neo) are a table lookup. The client adds them before it encrypts. On the server, the same operation would be an `add_plain` of a public row. The server would need to know the position, but the server can already count the calls.
- *RoPE* (Llama-style models) was implemented under CKKS. It uses plaintext multiplies by cos/sin vectors and rotations by ±1 with masks: 2 rotations, 3 plaintext multiplies and 1 level per call. The error is below 1e-8. The cost does **not** depend on the position: 12.5–12.9 ms at positions 1, 128 and 1024. The cos/sin plaintexts do depend on the position, so the server must know the position, or the client must apply RoPE itself.
- *Causal mask and ALiBi* are additive position terms on the attention scores. They matter only if the scores are computed on the server, where they would be cheap `add_plain` operations. The softmax that follows is the hard part.
- *GPT-Neo local attention* (window 256) limits the cost of an all-server design for half of the layers. The global layers still grow with T. Measured primitive costs give a model in which all-server attention at T = 2048 costs 2.2 times (3M) to 3.2 times (1M) as much as all linear layers together, and this is a lower bound.
- *The KV cache* stays in plaintext on the client. Mock counters show 479 rotations and 512 multiplies per 1M token for prefill lengths 1, 8 and 32.

## How the work was distributed

| Workstream | Agent | Model |
| --- | --- | --- |
| (b) split policies, QKV fusion, network model | agy-task `split` | Gemini 4 Neon (High) |
| (b) server-side nonlinear prototypes | agy-task `nonlinear` | Gemini 4 Neon (High) |
| (c) verification suite | agy-task `verify` | Gemini 4 Neon (High) |
| refresh of `docs/split.md` with the final numbers | agy-task `splitdoc` | Gemini 4 Hydrogen (High) |
| (a) GPU backends, output compaction | omp task `GpuBackend` | the omp task role (switched to Claude Sonnet 5.5 during the run) |
| (d) CKKS analysis | omp task `CkksAnalysis` | first pass on the omp default task model (GPT-6.1), deepening pass on Claude Sonnet 5.5 |
| planning, review, merges, serial reruns, `logits_to_keep`, 8M/33M runs, this report | lead | Claude Opus 5.5 |

## Limitations and open items

- The network is simulated. Traffic numbers multiply ciphertext counts by OpenFHE serialized sizes. We did not measure real HEonGPU or DESILO wire bytes, and the client and server share one process.
- The upload (one fresh 1.05 MB ciphertext per call) is now the largest traffic item after compaction. It was not reduced. Seeded or symmetric encryption could reduce it, but this was not measured.
- CPU runs for 8M and 33M were not done. They would take tens of seconds per token. GPU runs only.
- The server-side nonlinear results come from standalone experiments on one block or one head. They are not part of the generation path.
- The threat model is unchanged: the server is semi-honest, the client sees all layer outputs, and the server learns the token count and the timing.
