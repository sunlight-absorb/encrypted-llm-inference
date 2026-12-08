# Draft report: secure inference and inference engineering for client-aided CKKS text generation

> **ROUGH DRAFT. This draft is over-complete on purpose.** It collects every relevant detail, number, decision and caveat from the repository so that the final report can be cut down from it. Nothing here is final wording. Sections are ordered for completeness, not for reading flow. A suggested pruning plan is at the end (§9).

Branch: `report-draft` (separate worktree). Base commit: `e31122b` on `main`.

---

## 0. How to read this draft

### 0.1 Tags on numbers

Every number has one of these tags, or names its source file directly.

| Tag | Meaning |
| --- | --- |
| **[M]** | Measured by a script in this repository. The source file is named, for example `results/gpu_3M.md`. |
| **[D]** | Derived: arithmetic on measured numbers. The formula is shown or obvious. No new measurement. |
| **[E]** | Estimate or model: the Phase 0 cost model, the network latency model, or an extrapolation. This is not a measurement. |
| **[B]** | Background knowledge that does not come from this repository. Each [B] item now carries a `cite:` key. |
| **`cite: KEY`** | A reference key in **Appendix E (References)**. Appendix E says for each reference whether it was checked online or written from memory. Some citations were also added to non-[B] text (libraries, models, methods). |

### 0.2 Hardware and software

- CPU: AMD Ryzen 7 7800X3D, 8 physical cores, 16 logical CPUs. RAM: 30.49 GiB. GPU: NVIDIA GeForce RTX 4090 (24 GB). Source: `RESULTS.md`, Phase 0.
- Python 3.12.12; OpenFHE 1.6.1.0.24.4 (PyPI wheel) [cite: OpenFHE22]; torch 2.15.0+cpu (the CPU wheel, also on GPU runs); transformers 5.23.0 [cite: HF20]; HEonGPU 0.1.0 (`heongpu`, CUDA 13.0 wheel) [cite: HEonGPU24]; DESILO FHE 2.2.0 (`desilofhe-cu132`) [cite: DESILO].
- All runs use one machine. The client and the server are two Python objects in **one process**. There is no real network. All network numbers are modeled (§7.6).

### 0.3 Noise caveat for timings

- Some runs (`results/ckks_analysis.md`, `results/server_nonlinear.md`, `results/verification_*`) were taken while other agents loaded the CPU, with load averages up to about 26 on 16 logical CPUs. Their absolute times are inflated by 2 to 20 times. Their operation counts, depths, sizes and errors are deterministic and remain valid.

> **[Review correction — §0.3]:** The 2–20× CPU-load inflation in `results/verification_*` applies to the **OpenFHE** verification runs (`results/verification_openfhe_*.md`), not to the GPU verification runs (`results/verification_gpu_*.md`). The GPU verification runs were collected later and match the idle GPU benchmarks (`0.037 s` for 1M, `0.096 s` for 3M, `0.364 s` for 8M).
- The headline performance runs were taken serially on an idle machine: `RESULTS.md` Phase 3; `results/gpu_*.md` (load 1.3 to 2.7); `results/split_*`; `results/compaction/*` (load below 1.5).
- One CPU run at load average 21 measured 31 s/token for 3M. It was discarded and measured again (`report/gpu.md`, "What did not work").

### 0.4 Two questions this draft answers

1. **Part I (§3–§5).** How does running the model in this system differ from running it on a reference or standard inference server? How does each difference contribute to secure inference, and what does it cost?
2. **Part II (§6–§8).** Inference engineering. Which engineering decisions made encrypted inference faster? What did each one cost (memory, accuracy, privacy, complexity)? Which ideas did not work?

---

## 1. Executive summary

**What the system does.** A small pretrained language model (TinyStories [cite: TinyStories23], GPT-Neo architecture [cite: GPTNeo21]) continues a story. The client holds the CKKS secret key. The server holds the model weights and the public evaluation keys. Each selected `nn.Linear` layer is replaced by a weightless `EncryptedLinear` module. For each position and each linear layer, the client encrypts the layer input. The server computes `W·x + b` on the ciphertext with plaintext weights, and returns ciphertexts. The client decrypts the result. Tokenization, embeddings, LayerNorm, attention (scores, softmax, mixing), GELU, residual adds, the KV cache and token selection stay on the client in plaintext.

**Security in one paragraph.** On a standard inference server, the operator can read the prompt, every activation, the KV cache, the logits and the generated text. In this system, the server receives only fresh CKKS ciphertexts (RLWE-based, `HEStd_128_classic`, ring dimension 2^14). It never holds the secret key and never sees a token ID, an activation, a logit or the output text in plaintext. What the server still learns is metadata: the number of calls, which layer each call is for, the timing, and therefore the prompt length and the number of generated tokens. The threat model is a semi-honest (honest-but-curious) server. The design does **not** protect the model from the client, and it does not stop a malicious server from returning wrong results. Integrity checks exist only as proofs of concept.

**Correctness.** CKKS is approximate, so the logits never match bit for bit. Every measured run still produced the same greedy token IDs as two independent plaintext implementations: Hugging Face float32 and a NumPy float64 GPT-Neo written from scratch. Every step was *certified*: the logit error was smaller than half of the top-1/top-2 gap, so the argmax cannot change. Maximum logit error: 4.3e-5 against HF float32 (OpenFHE 3M, Gate 2), up to 2.0e-4 against HF and 2.1e-4 against NumPy (HEonGPU 1M). [M] `RESULTS.md`, `results/verification_*.md`.

**Speed (warm, cached decode token, policy `all` unless stated).** [M]

| Model | Plaintext HF (CPU) | OpenFHE CPU | HEonGPU (RTX 4090) | DESILO GPU | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| TinyStories-1M | 0.0013 s | 2.17–2.41 s | 0.037 s | 0.267 s | `results/gpu_1M.md`, `results/split_openfhe_1M.md` |
| TinyStories-3M | 0.0018–0.0019 s | 5.94–6.62 s | 0.096 s | 0.719 s | `RESULTS.md`, `results/gpu_3M.md` |
| TinyStories-8M | 0.0034 s | not run (cost model: 17.6 s server only [E]) | 0.364 s | 2.773 s (5 tokens) | `results/split_gpu_8M.md`, `results/compaction.md` |
| TinyStories-33M, `no_lm_head+fuse_qkv` | 0.0100 s | not run | 1.849 s (1.861 s with compaction) | not run | `results/split_gpu_33M*.md` |

- HEonGPU is 63× (1M) to 69× (3M) faster than OpenFHE per warm token [M]. DESILO is about 9× faster [M].
- Slowdown against plaintext CPU inference [D]: about 1,850× (1M) and 3,100× (3M) on the CPU; 29× (1M), 53× (3M), 107× (8M) and 185–199× (33M) with HEonGPU.

> **[Review correction — §1 speed table & ratios]:**
> - **Source / value mismatch (1M HEonGPU):** `results/gpu_1M.md` measures `0.0380 s` (`0.038 s`), not `0.037 s`; `0.037 s` comes from `results/split_gpu_1M.md` (not listed in the Source column; likewise 3M plaintext `0.0018 s` is from `results/split_gpu_3M.md`).
> - **4-thread vs 8-thread OpenFHE comparison:** The `63×` (1M), `69×` (3M), and `~9×` (DESILO) speedups are against the **4-thread** OpenFHE runs in `bench_gpu.py` (`2.41 s` / `6.62 s`). Against the **8-thread** idle OpenFHE runs (`2.17 s` in `split_openfhe_1M.md`, `5.94 s` in `RESULTS.md` Phase 3), HEonGPU is **57–59×** (1M) and **62×** (3M), and DESILO is **8.1–8.3×**.
> - **Inconsistent CPU slowdown pair:** `1,850×` for 1M uses 4-thread OpenFHE (`2.4106 / 0.0013`), whereas `3,100×` for 3M uses 8-thread OpenFHE (`5.939 / 0.001897 = 3,131×`). On a consistent 8-thread basis, 1M is **~1,670×** (`2.170 / 0.0013`, matching §5.6's "about 1,700×"); on a 4-thread basis, 3M is **~3,680×** (`6.624 / 0.0018`).
> - **33M slowdown (`185–199×`):** The table above shows only `no_lm_head+fuse_qkv` (`1.849 / 0.0100 = 185×` uncompacted; `1.861 / 0.0097 = 192×` compacted). The `199×` upper bound comes from `all+fuse_qkv+compact` (`1.926 / 0.0097`), while uncompacted `all+fuse_qkv` (`2.488 / 0.0100`) is **249×**.
> - **OpenFHE max logit error (previous paragraph):** `4.3e-5` is specifically Gate 2 on 3M; across all OpenFHE verification runs, max `|enc − HF|` reached **`6.4e-5`** (`results/verification_openfhe_1M.md`) and **`4.8e-5`** (`results/verification_openfhe_3M.md`).

**The bottleneck moves.** On the CPU, the server's rotations dominate the time. On the GPU, server compute becomes small, and the ciphertext traffic dominates. TinyStories-8M downloads 610.5 MB and uploads 51.4 MB per token [M/D, OpenFHE-equivalent sizes]. Output compaction (an engineering change in this project) reduces the download to 30.7 MB per token, at about 1% extra GPU compute. The modeled WAN latency (30 ms RTT, 100 Mbit/s) falls from 54.8 s to 8.4 s per token for 8M [E]. With QKV fusion and `lm_head` on the client, it falls to 6.0 s [E].

**Engineering decisions that mattered most** (details in §7):

1. Client-aided design with no bootstrapping. This allows the smallest CKKS parameters (N = 2^14, depth 2).
2. Two SIMD packings for the matrix-vector product (method A and method B), selected per layer by a cost model calibrated on this machine. For the 1M `lm_head`, method B needs 63 rotations instead of 2,358.
3. Weights are encoded once and kept as cached plaintexts (on the GPU device for GPU backends).
4. The KV cache and attention stay on the client. The server's cost per token is therefore independent of the context length.
5. `logits_to_keep=1`: prefill projects only the last prompt position onto the vocabulary.
6. GPU backends: HEonGPU with lazy rescaling (16–20% per token), and plaintexts cached on the device (7× per multiply).

> **[Review correction — §1 item 6]:** From the current `results/gpu_1M.md` and `results/gpu_3M.md` (and §7.4.2), lazy rescaling cuts per-token latency by **13–14%** (**1.15–1.17×** speedup: `0.0444 → 0.0380 s` on 1M, `0.1103 → 0.0956 s` on 3M), not `16–20%` (which was a stale throughput figure from an earlier `report/gpu.md` run).
7. QKV fusion: 49 → 33 round trips per token and 33% less upload, with identical outputs.
8. `no_lm_head` split for weight-tied models: this removes the most expensive single call (about 40% of 1M server compute) at no privacy cost, because the client already holds the tied embedding.
9. Output compaction: the download falls by 1.8× (1M) to 177× (33M).

---

## 2. System recap

### 2.1 Parties and what each one holds

| Party | Holds | Does |
| --- | --- | --- |
| Client | CKKS secret key and public key; tokenizer; `wte` and `wpe` embeddings; all LayerNorm parameters; plaintext copies of any linear layer that the split policy keeps on the client; the KV cache | Tokenize; embed; LayerNorm; attention scores, softmax, mixing; GELU; residual adds; encrypt layer inputs; decrypt layer outputs; choose the next token (greedy argmax); detokenize |
| Server | Public key and evaluation keys (rotation keys for power-of-two shifts); the weights and biases of every encrypted linear layer, **in plaintext**, pre-encoded as CKKS plaintexts | `mul_plain`, `rotate`, `add`, `add_plain` on ciphertexts. Nothing else. |

Code: `fhe/parties.py` (`Server`, `Client`), `fhe/backend.py` (`Backend` protocol: the evaluator has `encode`, `mul_plain`, `add`, `add_plain`, `rotate` and no `encrypt` or `decrypt`; `ClientKeys` has `encrypt` and `decrypt`).

### 2.2 Per-token protocol

1. The client embeds the current token (`wte[token] + wpe[position]`) and applies `ln_1` in plaintext.
2. At every encrypted linear layer, the client packs the input vector into 8,192 slots, encrypts it as **one** ciphertext, and sends it. The server multiplies by its plaintext weights, sums with rotations, adds the bias, and returns 1 to `n_chunks` ciphertexts. The client decrypts and unpacks them.
3. The client runs the next nonlinear step in plaintext (attention, residual, LayerNorm, GELU) and continues to the next linear layer.
4. After the last block, the client applies `ln_f`. The server computes the encrypted logits with `lm_head`, or the client computes them in plaintext under the `no_lm_head` policy.
5. The client takes the argmax, appends the token, and repeats. The KV cache never leaves the client.

TinyStories-1M/3M/8M have 8 blocks of 6 linear layers, plus `lm_head`: 49 encrypted calls per position. TinyStories-33M has 4 blocks: 25 calls per position.

```mermaid
sequenceDiagram
    participant C as Client (secret key, KV cache)
    participant S as Server (weights, evaluation keys)
    loop each encrypted linear layer, each position
        C->>S: Enc(x) — 1 ciphertext, 1,049,681 B (OpenFHE)
        S->>S: mul_plain + rotate-and-sum (method A) or diagonals (method B), + bias
        S-->>C: Enc(Wx+b) — n_chunks ciphertexts, 787,743 B each
        C->>C: decrypt, unpack; LayerNorm / attention / GELU in plaintext
    end
    C->>C: argmax over decrypted logits → next token
```

### 2.3 CKKS parameters

Defined in `fhe/context.py`. They are the same for OpenFHE and HEonGPU. DESILO uses its own preset.

| Parameter | Value | Note |
| --- | --- | --- |
| Ring dimension N | 2^14 = 16,384 | |
| Slots | 8,192 (= N/2) | `SetBatchSize(SLOTS)`, so rotations wrap over all slots |
| Multiplicative depth | 2 | A linear layer uses 1 level; output compaction uses the second |
| Scale | 2^40 (`SCALE_BITS = 40`) | |
| First modulus | 60 bits | |
| Security | `HEStd_128_classic` | 128-bit classical security per the HE standard tables [B; cite: HES18, Guide24] |
| Scaling technique | `FLEXIBLEAUTOEXT` (OpenFHE default, read with `GetScalingTechnique()`) [cite: KPP22] | A fresh ciphertext has 4 RNS limbs [M]. The extra limb is consistent with the EXT variant of the scaling technique [cite: KPP22] |
| Rotation keys | Left shifts 1, 2, 4, …, 4,096 (13 keys); with compaction also −1, …, −4,096 (26 keys) | `rotation_shifts()` |
| Relinearization key | **None** | No ct × ct products in the deployed path |
| DESILO | N = 2^14, `max_level=3`, log2(q) = 430 (DESILO documentation), no scale control | Not an equal-parameter comparison |

> **[Review correction — §2.3 rotation keys]:** `fhe/context.py::rotation_shifts(8192, right=True)` returns a 26-element list (`1..4096` and `-1..-4096`), but `+4096 ≡ −4096 (mod 8192)` map to the same cyclic shift. OpenFHE deduplicates them to **25 distinct automorphism keys** (and `fhe/desilo_backend.py` overwrites key `4096` in its `{shift % slots: ...}` dict, storing 25 keys).

Measured ciphertext sizes (OpenFHE binary serialization) [M] `results/ckks_analysis.md` §2:

| State | Level | Bytes |
| --- | ---: | ---: |
| Fresh (uploaded input) | 0 | 1,049,681 |
| After 1 `mul_plain` (normal layer output) | 1 | 787,743 |
| After 2 `mul_plain` (compacted output) | 2 | 525,501 |
| After 3 `mul_plain` | 3 | 263,259 — **does not decrypt** ("approximation error is too high") |

HEonGPU serializes a fresh ciphertext as 786,483 B and a plaintext as 393,257 B [M] `results/gpu_1M.md`. DESILO in-memory sizes: ciphertext 1,311,472 B, full plaintext 655,904 B, light plaintext 66,064 B, one rotation key 7,916,217 B (compact level 1) [M].

### 2.4 Models

Configs read from the Hugging Face cache. Parameter counts are [D] from the shapes. The `config.json` of each model sets `activation_function = gelu_new`, `window_size = 256`, alternating global/local attention, and vocabulary 50,257.

| Model | Hidden | Blocks | Heads (head dim) | FFN | Linear layers | Block-linear params (server-only secret) | `wte` params (client) | `wpe` params (client) | Share of all params that only the server holds [D] |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 64 | 8 | 16 (4) | 256 | 49 | 396,288 | 3,216,448 | 131,072 | 10.6% |
| 3M | 128 | 8 | 16 (8) | 512 | 49 | 1,579,008 | 6,432,896 | 262,144 | 19.1% |
| 8M | 256 | 8 | 16 (16) | 1,024 | 49 | 6,303,744 | 12,865,792 | 524,288 | 32.0% |
| 33M | 768 | 4 | 16 (48) | 3,072 | 25 | 28,329,984 | 38,597,376 | 1,572,864 | 41.3% |

- `lm_head.weight` is the same tensor as `transformer.wte.weight`. This was verified with `data_ptr()` equality for 1M and 3M (`report/split.md`). For 8M and 33M the config does not untie them, so they are assumed tied.
- **Observation for the report [D]:** in TinyStories, the client must hold the embedding table, and the embedding table is the *majority* of the parameters (89% for 1M, 59% for 33M). The secret that the encrypted design protects for the model owner is only the block-linear weights. For large modern LLMs the embedding share is much smaller. Example: Llama-3-8B has `vocab_size` 128,256 and `hidden_size` 4,096, so its input embedding is about 525M of about 8.0B parameters (about 6.5%) [B/D; cite: Llama3, Llama3-cfg]. So this observation is specific to small-vocabulary-heavy models.

> **[Review correction — §2.4]:**
> - **8M and 33M weight tying verified:** Loading all four cached checkpoints directly confirms `lm_head.weight.data_ptr() == transformer.wte.weight.data_ptr()` for **1M, 3M, 8M, and 33M** (`tie_word_embeddings=True` in all four).
> - **Embedding share wording:** `89%` (`89.4%`) for 1M and `59%` (`58.6%`) for 33M are **`wte + wpe`** combined (token + positional embeddings), not `wte` alone (`wte` alone is **85.9%** for 1M and **56.3%** for 33M).

### 2.5 Per-layer packing selected by the cost model

From `RESULTS.md` Phase 0 for 1M/3M/8M [M/E]. The 33M rows are [D]: the same `layer_choices()` with the same calibration. They are consistent with the measured counters (37,884 rotations, 7,168 multiplies and 3,076 decrypts per token for `no_lm_head+fuse_qkv`).

| Model | Layer (out × in) | Calls/token | `d_pad` | Method | Chunks | Rotations/call | `mul_plain`/call | Decrypts/call |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1M | q/k/v/out (64 × 64) | 32 | 64 | A | 1 | 6 | 1 | 1 |
| 1M | c_fc (256 × 64) | 8 | 64 | A | 2 | 12 | 2 | 2 |
| 1M | c_proj (64 × 256) | 8 | 256 | A | 2 | 16 | 2 | 2 |
| 1M | lm_head (50,257 × 64) | 1 | 64 | B | 7 | 63 | 448 | 7 |
| 3M | q/k/v/out (128 × 128) | 32 | 128 | A | 2 | 14 | 2 | 2 |
| 3M | c_fc (512 × 128) | 8 | 128 | A | 8 | 56 | 8 | 8 |
| 3M | c_proj (128 × 512) | 8 | 512 | A | 8 | 72 | 8 | 8 |
| 3M | lm_head (50,257 × 128) | 1 | 128 | B | 7 | 127 | 896 | 7 |
| 8M | q/k/v/out (256 × 256) | 32 | 256 | A | 8 | 64 | 8 | 8 |
| 8M | c_fc (1,024 × 256) | 8 | 256 | A | 32 | 256 | 32 | 32 |
| 8M | c_proj (256 × 1,024) | 8 | 1,024 | A | 32 | 320 | 32 | 32 |
| 8M | lm_head (50,257 × 256) | 1 | 256 | B | 7 | 255 | 1,792 | 7 |
| 33M | q/k/v/out (768 × 768) | 16 | 1,024 | A | 96 | 960 | 96 | 96 |
| 33M | c_fc (3,072 × 768) | 4 | 1,024 | **B** | 1 | 1,023 | 1,024 | 1 |
| 33M | c_proj (768 × 3,072) | 4 | 4,096 | A | 384 | 4,608 | 384 | 384 |
| 33M | lm_head (50,257 × 768) | 1 | 1,024 | B | 7 | 1,023 | 7,168 | 7 |

Per-token totals under policy `all` [M]:

| Model | Rotations | `mul_plain` | Encryptions | Decryptions | Encoded plaintexts at setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 479 | 512 | 49 | 71 | 552 |
| 3M | 1,599 | 1,088 | 49 | 199 | 1,232 |
| 8M | 6,911 | 2,560 | 49 | 775 | 3,136 |
| 33M (`all+fuse_qkv`) | 38,907 | 14,336 | 17 | 3,083 | 16,260 |

Note: 33M is the only model where the cost model picks method B for a *block* layer (`c_fc`): 1,023 rotations instead of 3,840. It is a first sign that the method choice matters more as models grow (§7.2.4).

> **[Review correction — §2.5 cross-reference]:** `§7.2.4` is "Method B loop order"; this should point to **§7.2.2 / §7.2.3** (method B and the cost model).


---

# PART I — The model on a standard inference server versus this system

## 3. What we compare against

### 3.1 "Reference" inside this repository

The repository has three plaintext references. All three run the same checkpoint.

| Reference | Where | Arithmetic | Use |
| --- | --- | --- | --- |
| HF reference model | `model/build.py::build_models(include_reference=True)` loads a second, untouched `AutoModelForCausalLM`; `runtime.reference` | PyTorch float32, CPU | Gate 2 (`scripts/compare.py`), the Phase 3 benchmark, `demo.py --compare`, `bench_split.py` reference IDs |
| HF `generate(do_sample=False)` | `verify/compare.py` | float32 | First leg of the three-way verification |
| NumPy GPT-Neo | `verify/reference_gptneo.py::NumPyGPTNeo` | float64, written from scratch from the `state_dict` and `config.json`, **without** the HF modeling code, with no KV cache (it recomputes the full sequence at each step) | Second leg of the three-way verification. It cannot share a bug with the HF code or the KV cache. |

The encrypted model is the **same** HF [cite: HF20] module tree with each `nn.Linear` swapped for an `EncryptedLinear`. The forward code of GPT-Neo is not changed. This was a plan decision ("swap modules, never rewrite the model"), because GPT-Neo has quirks, such as attention without 1/√d scaling, and a rewrite is where silent bugs hide.

### 3.2 "Standard inference server" for this comparison

By a standard server we mean the usual deployment pattern [B; cite: Orca22, vLLM23, TGI, TLS13]: the user sends a prompt (text or token IDs) over TLS. The provider's server runs the whole model on its accelerator: HF `generate`, or a serving engine such as vLLM or TGI with continuous batching and a paged KV cache. It keeps the KV cache in its own memory, samples the next token, and streams the text back. TLS protects the data *in transit* only. The server decrypts it on arrival and computes on plaintext.

The plaintext timings in this report (for example 1.8 ms/token for 3M) come from the HF reference on the **CPU**, at batch size 1. They are a reference speed, not a tuned serving engine.

### 3.3 One request, step by step

| Step | Standard server | This system | Who sees the plaintext here |
| --- | --- | --- | --- |
| 1. Transport of the prompt | Text or token IDs over TLS. TLS ends at the server. | Nothing about the prompt is sent. The first message is a ciphertext of a LayerNorm output. | Client only |
| 2. Tokenization | Server (or client, then IDs are sent) | Client (`model/build.py::_load_tokenizer`; TinyStories falls back to the `EleutherAI/gpt-neo-125M` tokenizer) | Client only |
| 3. Embedding lookup (`wte`, `wpe`) | Server | Client | Client only |
| 4. LayerNorm | Server | Client | Client only |
| 5. Q/K/V/out projections | Server (plaintext GEMM) | Server on ciphertexts (`mul_plain` + rotations), unless the split policy keeps them on the client | Nobody sees the plaintext input or output except the client |
| 6. Attention scores, mask, softmax, mixing | Server (fused kernel, for example FlashAttention [B; cite: FA22]) | Client, in plaintext | Client only |
| 7. KV cache | Server memory (often paged and shared across requests by prefix [B; cite: vLLM23, SGLang24]) | Client memory (HF `past_key_values` returned to the client loop) | Client only |
| 8. MLP `c_fc` → GELU → `c_proj` | Server | `c_fc` and `c_proj` on the server, encrypted; GELU on the client | Client only |
| 9. Residual adds, final LayerNorm | Server | Client | Client only |
| 10. `lm_head` (vocabulary projection) | Server | Server, encrypted (`all`), or client (`no_lm_head`) | Client only |
| 11. Sampling / argmax | Server | Client (`model/streaming.py::stream_tokens`, greedy) | Client only |
| 12. Detokenize and stream | Server streams text | Client decodes locally. The server never has text to stream. | Client only |
| 13. Logging and state after the request | Server can log prompts and outputs, and keep caches | Server can log only ciphertexts and metadata. It keeps no session state except keys and weights. | — |

```mermaid
flowchart LR
    subgraph Standard["Standard inference server"]
        U1[User text] -->|TLS| T1[tokenize]
        T1 --> E1[embed] --> B1[8 blocks: LN, QKV, attention, KV cache, MLP] --> H1[lm_head] --> S1[sample] -->|TLS| O1[text]
    end
```

```mermaid
flowchart LR
    subgraph Client["Client (secret key)"]
        T2[tokenize] --> E2[embed] --> L2[LayerNorm] --> ENC[encrypt]
        DEC[decrypt] --> NL[attention / GELU / residual / LN, KV cache]
        NL --> ENC
        DEC --> ARG[argmax → token]
    end
    subgraph Server["Server (weights, eval keys, no secret key)"]
        LIN["W·Enc(x) + b<br/>mul_plain + rotate + add"]
    end
    ENC -->|"Enc(x)"| LIN
    LIN -->|"Enc(Wx+b)"| DEC
```

---

## 4. The differences, one by one, and what each contributes to secure inference

Each subsection has the same structure: what a standard server does, what this system does, what that contributes to security, what it costs, and the evidence in the repository.

### 4.1 The decryption capability never reaches the server (trust boundary)

- **Standard:** TLS terminates at the server. The operator, its logs, its memory, any co-tenant with a memory leak, and any legal request see the plaintext. Encryption protects data in transit and at rest, but not *in use*.
- **This system:** The data is encrypted under a key that only the client holds. The server computes on it without decrypting it: encryption *in use*.
- **Security contribution:** It removes the server from the set of parties that can read the user's data. A full compromise of the server reveals ciphertexts and metadata only. This is the core property. Every other difference in this section exists to make it work.
- **How the code enforces it:**
  - The `Backend` protocol (the evaluator given to `Server`) has no `encrypt` or `decrypt` method. Encryption and decryption are in `ClientKeys` (`_OpenFHEClientKeys`, `_GPUClientKeys`, `_DesiloClientKeys`), which only `Client` holds.
  - `Server.__init__(backend)` never receives a `ClientKeys` object.
  - `tests/test_matvec.py::test_reuse_and_key_ownership` walks the server's object graph and fails if it finds `openfhe.KeyPair`/`PrivateKey`, `heongpu.ckks.SecretKey`/`Decryptor`, or `desilofhe.SecretKey`. This runs for every backend.
- **Caveat:** Client and server share one Python process and one address space. The separation is structural (object ownership), not enforced by the operating system. A deployment needs separate processes or machines, serialization and authentication. The `--server-view` mode serializes each ciphertext with `openfhe.Serialize(..., BINARY)` to show what a networked server would receive (`model/runtime.py::ObservedServer`).

### 4.2 Tokenization and embedding move to the client

- **Standard:** The server receives text or token IDs.
- **This system:** The client tokenizes and computes `wte[token] + wpe[position]` and `ln_1`. The first value that crosses the boundary is an encrypted, normalized, real-valued vector.
- **Security contribution:** Token IDs are a discrete, low-entropy encoding of the text. Seeing them is the same as seeing the text. Because the lookup runs on the client, no token ID ever crosses the boundary. The embedding lookup is also an indexed table read (data-dependent addressing). Under CKKS it would need a one-hot × table product over 50,257 rows. Keeping it on the client avoids that cost and the leakage problem together.
- **Cost:** The client stores `wte`: 12.9 MB (1M), 25.7 MB (3M), 51.5 MB (8M), 154.4 MB (33M) in float32 [D: 50,257 × hidden × 4 B], plus `wpe` and the tokenizer.
- **Side effect on model privacy:** The client now holds the embedding table and all LayerNorm parameters. For TinyStories this is the majority of the model's parameters (§2.4). Because `lm_head` is tied to `wte`, the client also holds the `lm_head` weights in effect. This is why the `no_lm_head` policy costs no privacy for TinyStories (§7.4.2).

> **[Review correction — §4.2 cross-reference]:** `§7.4.2` is HEonGPU lazy rescaling; `no_lm_head` is **§7.5.2**.

### 4.3 Activations become CKKS ciphertexts

- **Standard:** float32 or bf16 tensors. A 128-value activation is 512 bytes in float32.
- **This system:** Each activation vector (one position, one layer input) is packed into the 8,192 slots of one CKKS ciphertext. The ciphertext is a pair of polynomials of degree < 2^14 with 4 RNS limbs: 1,049,681 bytes, whether it holds 1 value or 8,192 [M]. Expansion against float32 [D]: 4,100× (hidden 64), 2,050× (128), 1,025× (256), 342× (768).
- **Security contribution:**
  - **Confidentiality under RLWE.** CKKS is IND-CPA secure under the Ring-LWE assumption [B; cite: CKKS17, LPR10]. IND-CPA is the right notion here *only* because decryptions are never shown to the server. See §5.2 and [cite: LM21]. Without the secret key, ciphertexts of different activations are computationally indistinguishable. The parameters are set at `HEStd_128_classic`, and OpenFHE builds the context only if the modulus fits that security level [B; cite: HES18, OpenFHE22. Checked online: the HE standard's 128-bit classical bound is log Q ≤ 438 bits for N = 2^14 and ≤ 218 bits for N = 2^13. Not checked: the claim that OpenFHE refuses a ring dimension that is too small for the chosen security level. Verify it in the OpenFHE source/docs before stating it.].

> **[Review correction — §4.3 OpenFHE check resolved]:** Verified directly against the installed `openfhe` 1.6.1.0.24.4: `GenCryptoContext` **does** refuse a ring dimension that violates the requested security level. Calling it with `N = 8192`, `HEStd_128_classic`, `SCALE_BITS = 40`, `FIRST_MOD_BITS = 60`, and `DEPTH = 2` (or even `DEPTH = 1`) raises `RuntimeError` in `ParamsGenCKKSRNSInternal()`: *"The specified ring dimension (8192) does not comply with HE standards recommendation (16384)."*
  - **Randomized encryption.** Every call encrypts with fresh randomness. The same activation encrypted twice gives unrelated ciphertexts. The server cannot tell whether two positions carry equal vectors. The `--server-view` panel shows a different SHA-256 for every received ciphertext.
  - **Constant size.** Every uploaded ciphertext is the same size, and every output chunk of a layer is the same size. Sizes do not leak values.
- **Cost:** Bandwidth (§7.6), memory, and approximate arithmetic (§4.10).
- **Subtle point [B; cite: Gen09, Guide24]:** The evaluation keys (rotation keys) are encryptions of functions of the secret key. Giving them to the server relies on the standard circular-security assumption that FHE schemes make [B; cite: Gen09, CKKS17, Guide24].

### 4.4 The server runs a fixed, data-oblivious circuit

- **Standard:** The server runs GEMM kernels and many data-dependent steps: top-k/top-p sampling, early stopping on an EOS token, and in other models MoE routing or dynamic sparsity. Its control flow depends on the data.
- **This system:** The server can only call `mul_plain`, `rotate`, `add` and `add_plain`. The sequence of operations for a call depends only on public layer metadata (`d_in`, `d_out`, `d_pad`, method, chunk count). It never depends on the encrypted values. The exact counts per call are known in advance. The tests assert that the backend counters equal the cost model's prediction (`tests/test_matvec.py`).
- **Security contribution:** There is no data-dependent branch, memory access or loop on the server, so the server cannot learn anything from its own execution path, and there is no control-flow side channel on secret data. Timing depends only on the layer shape and on machine noise. This is stronger than "the server is careful": the server *cannot* branch on the data, because the data is encrypted.
- **Cost:** Everything that needs a comparison, a branch, a table lookup or a non-polynomial function must leave the server: argmax, softmax, LayerNorm (1/√·), GELU (tanh), the causal mask (an index comparison) and the embedding lookup (`report/ckks_vs_plaintext.md` §3).

### 4.5 Weights stay with the server, in plaintext, encoded once

- **Standard:** Weights are tensors in GPU memory.
- **This system:** Weights are **not encrypted**. They stay on the server in plaintext and are *encoded* (scaled by 2^40, rounded, placed in the slot layout of method A or method B) into CKKS plaintexts once, at `Server.register_linear()`. The server is the model owner. Plaintext weight × ciphertext activation is the cheapest homomorphic product: one level, no relinearization key.
- **Security contribution:** The model owner never ships the weights of encrypted layers to the client. The client cannot simply download them. Combined with §4.1, this gives the intended split: the user keeps the data, and the provider keeps the model. **But** this is not cryptographic weight privacy (§4.11).
- **Cost:** Encoding expands the weights. The 3M server keeps 1,232 plaintexts. At 575,616 B each (Phase 0 RSS calibration) that is about 709 MB [D] for about 32 MB of float32 linear weights (6.3 MB block-linear plus 25.7 MB `lm_head`), roughly 22×. A method-A plaintext holds `8192 / d_pad` weight rows. A method-B plaintext holds one diagonal of up to 8,192 rows.

### 4.6 Nonlinear layers run on the client: one round trip per linear layer

- **Standard:** The whole forward pass runs in one place, with one request and one stream.
- **This system:** LayerNorm, GELU, attention and residuals run on the client. Every encrypted linear layer is one round trip: encrypt → server → decrypt.
- **Why this is needed (measured).** CKKS evaluates polynomials of bounded depth. The deployed parameters allow depth 2. Moving any nonlinear step to the server needs a polynomial approximation, more depth, and a larger ring (`report/server_nonlinear.md`, `results/server_nonlinear.md`):

  | Operation on the server | Depth | Ring N | Evaluation keys | Result |
  | --- | ---: | ---: | ---: | --- |
  | GELU [cite: GELU16], Chebyshev degree 15 / 31 (OpenFHE `EvalChebyshevFunction`, Paterson–Stockmeyer [cite: PS73, OpenFHE22]) | 6 / 7 | 2^15 | relinearization key 17–19 MB | Error 2.8e-4 / 1.7e-7. Diverges, or decryption fails, outside the fitted interval [−4, 4]. |
  | Fused `c_fc` → GELU → `c_proj` | 7–9 | 2^15 | 321–401 MB | 5.1–7.8× slower than 2 round trips (523–717 ms against 92 ms, quiet CPU). Saves 1 round trip. Break-even RTT about 430–625 ms. |
  | LayerNorm [cite: LN16] (Chebyshev 1/√·) | 8–10 | 2^15 | 154–176 MB | Needs a variance interval for each layer. Variance spans 124× across blocks. One global interval degrades the error by 18,200×. |
  | Softmax (exp + Goldschmidt reciprocal [cite: CKKLL19]) | 15 | 2^16 | 346–623 MB | 1.5–2.6 s for one head. **Breaks** on block 2, because unscaled scores reach −216 and a homomorphic max [cite: CKK20] would need bootstrapping. |
  | q·Kᵀ (ct × ct) | 1–2 | 2^14 | 2.6–12.6 MB | Possible and accurate (about 1e-8). It saves no round trip, because softmax must follow on the client. |

> **[Review correction — §4.6 table & cost bullet]:**
> - **Fused MLP row mixes degree-7 and degree-15–31 numbers:** From `results/server_nonlinear.md` Exp. 2, depth 7 (degree 7, 321 MB keys) took **`470.4 ms`** (`5.10×` slower than `92.3 ms`, break-even RTT **`378 ms`**), whereas `523–717 ms` and break-even RTT `430–625 ms` are for **degrees 15–31** (depths 8–9, 374–401 MB keys, **`5.7–7.8×`** slower).
> - **Softmax timing caveat missing:** The `1.5–2.6 s` per-head softmax timing comes from the **heavily loaded CPU** (`--exp all`, load ~26), unlike the quiet-CPU numbers cited for Fused MLP in the row above.
> - **Calls vs round trips (Cost bullet below):** With QKV fusion, the number of encrypted linear calls (`layer_calls`) stays **49**, while `round_trips` drops to **33** (for 8-block models; 33M has 25 calls / 17 round trips under `all+fuse_qkv`).

- **Security contribution:**
  - *Positive for the user:* no user data ever needs a server-side nonlinear evaluation. Range failures (an activation outside the fitted interval) cannot corrupt the output silently, because the client computes exact nonlinear functions in floating point.
  - *Noise reset:* the client decrypts and re-encrypts at every layer, so every server call starts with a fresh ciphertext. The noise never accumulates across layers, and no bootstrapping is needed. Correctness does not depend on the depth of the network.
  - *Negative for model privacy:* the client sees the plaintext output of every linear layer (§4.11).
- **Cost:** The number of round trips per token equals the number of encrypted linear calls (49, or 33 with QKV fusion). With 30 ms of RTT, that is 1.47 s (49) or 0.99 s (33) per token of pure latency [D].

### 4.7 The KV cache and attention stay on the client: the server is stateless

- **Standard:** The server keeps the KV cache for every active session, often paged and shared between requests with the same prefix [B; cite: vLLM23, SGLang24].
- **This system:** HF's `past_key_values` are returned to the client's generation loop (`stream_tokens`). Attention over the cache runs on the client. The server keeps no per-session state except the session's evaluation keys and its own weights.
- **Security contribution:**
  - The server holds no user state that could leak later: no cache, no prefix tree, no stored activations.
  - There is no cross-user cache sharing. Prefix caching in plaintext servers is a known timing side channel between tenants [B; cite: Song24, Zheng24, Gu25]. Here there is nothing to share.
  - The server's work per token is **independent of the context length T**. For TinyStories-1M, one cached decode token costs 479 rotations, 512 `mul_plain`, 897 adds, 49 encryptions and 71 decryptions after prefills of 1, 8 or 32 tokens [M] (`results/ckks_analysis.md` §1; asserted in `tests/test_ckks_analysis.py::test_cached_decode_server_counts_do_not_depend_on_context`). The server's per-call compute time therefore reveals nothing about T. The call *count* still does (§4.9).
- **Cost:** Client memory grows with T. Client attention compute grows with T, but it is plaintext and tiny: 7.1 µs per layer at T = 16 and 27 µs at T = 2,048 for 1M [M, loaded CPU]. Modeled all-server attention, by contrast, would be 2.2× (3M) to 3.2× (1M) the cost of *all* linear layers at T = 2,048, and that is a lower bound [E].

### 4.8 Logits and token selection stay on the client

- **Standard:** The server computes the logits and samples. It sees the generated text.
- **This system:** `lm_head` returns encrypted logits: 7 dense ciphertexts of 8,192 slots that cover 50,257 values (method B). The client decrypts them and takes the argmax. Under `no_lm_head`, the client computes the logits itself.
- **Security contribution:** **Output privacy.** The generated story is as private as the prompt. A standard server always knows its outputs.
- **Detail:** `stream_tokens` passes `logits_to_keep=1`, so prefill projects only the last prompt position onto the vocabulary (§7.3.5). This changes the cost, not the privacy.

> **[Review correction — §4.8 cross-reference]:** `§7.3.5` is the mock backend; `logits_to_keep=1` is **§7.3.3**.

### 4.9 Metadata that the server still learns

The server's view is: the public key, the evaluation keys, the sequence of received ciphertexts, the layer name of each call (in this prototype the call names the layer, because the server must pick the right weights), the number of returned chunks, and the timing.

From that, the server can infer:

| Leak | How | Shown in the demo |
| --- | --- | --- |
| Prompt length | Number of consecutive calls to the first layer before the second layer starts (prefill runs one position at a time through each layer) | Yes: `--server-view`, "Information the server knows" (`model/split_view.py`) |
| Positions processed / tokens generated | Number of calls per layer | Yes |
| Time per position | Timestamps of calls to the first layer | Yes |
| Which layer is running | Layer name in the call | Yes |
| Traffic volume | Ciphertext counts and sizes | Yes |
| Model architecture and split policy | Which layers are called and in what order | Implicit |

- **Standard server comparison:** A standard server learns all of this *plus* the content.
- **Mitigations (not implemented):** pad the prompt to a fixed length, send dummy positions, generate at a constant rate, and always generate a fixed number of tokens. The server must know the layer identity in order to use the right weights. Hiding it would need a fixed public schedule, which reveals nothing beyond the schedule itself.

### 4.10 Arithmetic is approximate

- **Standard:** Deterministic float32/bf16 (up to kernel non-determinism).
- **This system:** CKKS encodes values as scaled integers and adds noise at encryption and at every operation. The per-layer error is about 1e-8 (OpenFHE, 40-bit scale) [M]. End-to-end logits differ from the two references by 1.9e-5 (OpenFHE 3M vs NumPy) to 2.1e-4 (HEonGPU 1M vs NumPy) [M]. Outputs are never bitwise equal.
- **Where the error comes from (OpenFHE, 1M)** [M] `results/ckks_analysis.md` §3:

  | Pair | Max abs logit difference |
  | --- | ---: |
  | HF float32 vs HF float64 (no encryption at all) | 5.57e-5 |
  | HF float64 vs routed mock float64 (routing only, no CKKS) | 4.62e-14 |
  | HF float64 vs OpenFHE float64 (CKKS only) | 2.25e-5 |
  | HF float32 vs OpenFHE float32 (as deployed) | 4.48e-5 |

  So the deployed error is mostly float32 rounding, not CKKS. CKKS noise alone is 2.5× smaller than the float32-versus-float64 difference. A noise-injection experiment shows a gain of about 3,200 from per-layer noise to logit error above a plateau [M].
- **Security relevance:** An integrity check must allow for legitimate noise (the Freivalds tolerance τ = 1e-4). Values must also stay within range. With a 60-bit first modulus and a 40-bit scale, there are about 20 bits of headroom for the integer part, and values beyond that fail to decrypt. The linear layers' weights and activations are far from that bound, but a server-side polynomial outside its interval hits it (GELU degree 31 at x = ±6 raised `RuntimeError`) [M].
- **Correctness evidence:** §5.

### 4.11 The model is not protected from the client

- **Standard:** The client sees output tokens, and maybe log-probabilities. Extracting the model takes many black-box queries [B; cite: Tramer16, Carlini24].
- **This system:** The client sees every intermediate activation, so it sees the plaintext output of every encrypted layer. It also chooses every layer input. By linearity, querying a layer with the basis vectors e_1, …, e_{d_in} returns the columns of W, and the zero vector returns b. So `d_in + 1` chosen queries per layer extract the layer exactly [D: by linearity; not implemented or measured. Related, stronger attacks extract whole ReLU networks from black-box access: cite: Carlini20]. In addition:
  - **Method A partial sums.** After rotate-and-sum, the slots between the output slots (`j·d_pad`) hold partial sums of products of neighboring weight rows with x. Without compaction the client decrypts all 8,192 slots and sees them (PLAN.md limitation).
  - **No circuit privacy.** The server does not re-randomize or noise-flood its outputs, so the noise in the returned ciphertext can depend on the computation [B; cite: Gen09, DS16, LMSS22. Circuit privacy in FHE needs noise flooding or sanitization].
- **Observation [D, not tested as a security property]:** output compaction multiplies every method-A output chunk by a 0/1 mask before merging (§7.5.3). The non-output slots then hold zero plus CKKS noise, not partial sums. Compaction therefore removes the partial-sum leak as a side effect. Chosen-input extraction remains.
- **What would fix it [B; cite: GAZELLE18, Iron22, BOLT24, BumbleBee25]:** additive masking or secret sharing of layer outputs, with the nonlinear layers evaluated jointly (garbled circuits, oblivious transfer, or HE-MPC hybrids). This is the main cost of hybrid secure-inference protocols in the literature, and this project does not attempt it.

### 4.12 Integrity: the server is trusted to compute correctly

- **Standard:** The user trusts the provider to run the advertised model.
- **This system:** The server is semi-honest. A malicious server could return `Enc(W'x)` for a cheaper W' or a targeted bias, and the client would not notice. The CKKS layer adds no integrity. Two proofs of concept exist (`verify/integrity.py`, tested on the mock backend):
  - `FreivaldsCommitment` (Freivalds' randomized check [cite: Fre79]): in a trusted setup, the model owner publishes `U = R·W`, `v = R·b` for k secret Rademacher probes R. The client checks `‖R·ŷ − (U·x + v)‖∞ ≤ τ`. For 3M with k = 8: about 93 KB of client state and about 0.66 M flops per token, against 5.9 s per token of encrypted inference [E]. It catches any tampering while R stays secret.

> **[Review correction — §4.12 Freivalds arithmetic error]:** The `93 KB` and `0.66 M flops` figures (inherited from `report/verification.md` §6, which assumed `∑(d_out + d_in) ≈ 82,900`) are incorrect for TinyStories-3M. Across all 49 `nn.Linear` layers of 3M (`32 × 128×128`, `8 × 512×128`, `8 × 128×512`, `1 × 50257×128`), `∑ d_in = 9,344`, `∑ d_out = 59,473`, and `∑(d_out + d_in) = 68,817`. For `k = 8` in `float64` (as in `verify/integrity.py`, where `R` is normalized by `1/√d_out`):
> - Storing `(U, v)` takes `(8 × 9,344 + 8 × 49) × 8 = 601,152 B` ≈ **601 KB (587 KiB)** — **~6.5× larger** than `93 KB` (and `verify/integrity.py` currently retains `self.R` in RAM too, which would be `~4.4 MB` unless regenerated from a seed).
> - Client compute is `8 × 68,817 = 550,536` multiply-adds ≈ **0.55 M MACs (~1.10 M FLOPs)**, not `0.66 M flops`.
  - `ChallengeQueryVerifier`: the client mixes in known-answer queries. IND-CPA makes them indistinguishable from real queries. With rate p, the server overhead is (1 + p), and persistent cheating is caught with probability 1 − (1 − p)^m over m queries.
  - Tests: honest outputs pass with residual below 1e-10. A 0.05 single-logit shift, a zeroed response, or a server that scales outputs by 0.95 is rejected.
- **Security contribution:** The design makes integrity *checkable* without the client holding W. A plaintext standard server could offer the same Freivalds check, so this is not unique to FHE.

### 4.13 No cross-user batching

- **Standard:** Continuous batching packs many users' tokens into one GEMM. This is the main source of serving throughput [B; cite: Orca22, vLLM23].
- **This system:** Each user has their own key pair. Ciphertexts under different keys cannot share one SIMD slot vector or be added together. The server processes each user's calls separately.
- **Security contribution:** There is no mixing of user data in one computation, and nothing to leak across tenants through shared batches. Each user's data is protected by a different key.
- **Cost:** No batching amortization. Throughput scales only by running independent calls concurrently (GPU streams, more GPUs). Multi-key FHE could combine users, but at a large cost [B; cite: LTV12, CDKS19].

### 4.14 Session setup and transport

- **Standard:** A TLS handshake, then small requests (prompt bytes) and small responses (token text).
- **This system:** Before the first token, the client sends the public key and the evaluation keys: 13 power-of-two rotation keys at about 2.09 MB each, so about 27 MB at N = 2^14 and depth 2 [E: estimate from `results/server_nonlinear.md`]. That doubles to about 54 MB with the right-rotation keys for compaction [D]. DESILO rotation keys are about 7.9 MB each, about 103 MB for 13 keys [D]. Then, per token, 51.4 MB up and 55.9 MB (1M) to 610.5 MB (8M) down without compaction [M/D].

> **[Review correction — §4.14 OpenFHE key sizes]:** The `27 MB / 54 MB` estimate (`~2.09 MB/key`) underestimates the true OpenFHE serialized size by ~1.5×. Directly measuring `fhe/context.py::make_context()` with `openfhe.Serialize(..., BINARY)` and `SerializeEvalAutomorphismKeyString(BINARY, tag)` gives: public key = **`1.05 MB`** (`1,049,637 B`), 13 rotation keys = **`40.91 MB`** (`40,908,015 B`, ~3.15 MB/key, matching `results/server_nonlinear.md` Exp. 3a's 12.59 MB for 4 depth-2 keys), and with compaction = **`78.67 MB`** (`78,668,127 B`, 25 distinct keys because `+4096 ≡ −4096 mod 8192`). This correction also applies to §7.2.5 and §7.5.3.
- **Note:** TLS is still needed for authentication and transport integrity. CKKS replaces TLS's role only for confidentiality *against the server*.

### 4.15 Summary matrix: difference → security property

| Design difference | Input confidentiality | Output confidentiality | Activation confidentiality | Model confidentiality (vs client) | Integrity | Metadata privacy | Main cost |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Secret key only on client (4.1) | ✔ | ✔ | ✔ | — | — | — | Client must encrypt and decrypt (16% of token time on CPU 3M) |
| Tokenize and embed on client (4.2) | ✔ | — | ✔ | ✘ client holds `wte`, `wpe`, LN | — | — | Client storage (13–154 MB) |
| CKKS ciphertexts (4.3) | ✔ | ✔ | ✔ | — | — | partial (constant sizes) | 342–4,100× expansion; approximate |
| Data-oblivious server circuit (4.4) | ✔ (no control-flow leak) | ✔ | ✔ | — | — | ✔ timing independent of values | Nonlinear ops must leave the server |
| Plaintext weights on server (4.5) | — | — | — | partial (weights never shipped) | — | — | About 22× memory expansion |
| Nonlinear on client, round trip per layer (4.6) | ✔ (exact, no range failures) | — | ✔ | ✘ client sees all layer outputs | — | ✘ call pattern visible | 33–49 round trips per token |
| KV cache on client (4.7) | ✔ | ✔ | ✔ | — | — | ✔ server compute independent of T | Client memory and compute grow with T |
| Logits and sampling on client (4.8) | — | ✔ | — | — | — | — | None |
| Per-user keys, no batching (4.13) | ✔ (isolation) | ✔ | ✔ | — | — | — | No throughput amortization |
| Freivalds / challenge queries (4.12, PoC) | — | — | — | — | ✔ (PoC) | — | Trusted setup; (1 + p) server cost |

---

## 5. Threat model, security argument, limits, and equivalence

### 5.1 Threat model

- **Adversary:** the server, semi-honest (it follows the protocol but records everything it sees) and computationally bounded.
- **Assets:** the client's prompt, all intermediate activations, the logits, and the generated text.
- **Trusted:** the client's machine and code; the key generation; the model owner's setup (for the integrity PoC only).
- **Out of scope:** a malicious server (only PoC mitigations exist); a malicious client (the model is not protected); side channels on the client; network-level attacks (the network is simulated).

### 5.2 Security argument (sketch, not a proof)

1. Every message from the client to the server is a fresh CKKS encryption under the client's public key. The client sends nothing else: no token IDs, no plaintext, and no decrypted values.
2. The server's view is therefore (pk, evaluation keys, c_1, …, c_n, L), where L is the leakage function: the number of calls, the layer identity and timing of each call, and the number of chunks per call.
3. Under IND-CPA security of CKKS (RLWE), plus the usual circular-security assumption for the evaluation keys [B; cite: CKKS17, Gen09, Guide24], a simulator that knows only L can produce encryptions of zero that the server cannot tell apart from the real view.
4. So the server learns nothing beyond L.

**Why the known CKKS IND-CPA^D attack does not apply here [B; cite: LM21; see also LMSS22, Guide24].** That attack recovers the secret key when an adversary sees *decryption results* of CKKS ciphertexts, because CKKS decryptions contain noise that depends on the key. In this protocol the client never returns decrypted values to the server. It returns *fresh encryptions* of values computed from them. If a deployment ever returned decrypted values to the server (for example, logging the client's decrypted logits on the server), this attack would become relevant.

### 5.3 What is not protected (limitations, stated plainly)

Copied in substance from the plan's binding list, with additions from this extension:

1. It is not fully homomorphic end to end. Embeddings, LayerNorm, GELU and attention mixing run on the client in plaintext, with one round trip per linear layer.
2. The model is not protected from the client (§4.11). The client sees every layer's output. Without compaction, method A's unused slots also expose partial sums of weight rows. With chosen inputs the client can extract each layer.
3. The server is assumed semi-honest. Nothing in the deployed path checks that it computed the right thing. Integrity checks are mock-backend PoCs.
4. The server still learns metadata: the number of tokens, the prompt length, timing, and which layer is running (§4.9).
5. The network is simulated in one process. Traffic is modeled from OpenFHE serialized sizes. HEonGPU and DESILO wire sizes were not measured end to end.
6. The client and server objects share an address space. The isolation is structural, not enforced.
7. The security level is classical 128-bit (`HEStd_128_classic`), not the post-quantum level (`HEStd_128_quantum`), which would need a smaller modulus for the same N [B; cite: HES18, OpenFHE22].

### 5.4 Equivalence with the reference model

Verification design (`verify/`, `scripts/verify.py`, `report/verification.md`):

1. **Three independent implementations** must give the same greedy token IDs, compared by SHA-256 of the comma-joined IDs: HF `generate(do_sample=False)` in float32, NumPy float64 GPT-Neo, and the encrypted pipeline.
2. **Certified argmax.** At step t, with reference gap g_t (top-1 minus top-2) and encrypted error ε_t = ‖ℓ̂_t − ℓ_t‖∞, for every j ≠ i*: ℓ̂[i*] − ℓ̂[j] ≥ g_t − 2ε_t. If ε_t < g_t/2, the argmax cannot change. This must hold against **both** references at every step. Steps with g_t < 0.05 are flagged as near-ties.
3. **Bounded error:** below 1e-3 against both references, and NumPy vs HF below 1e-4.
4. **Model swap check:** all 49 `nn.Linear` modules are replaced and registered, none remain, and the encrypt counter equals the expected number of calls.
5. **Layer trace:** forward hooks compare every encrypted layer with its plaintext layer. *Isolated* mode feeds the reference input, so it measures the layer's own error. *Propagated* mode runs end to end.

Results [M]:

| Run | Prompts × tokens | Same IDs | Certified steps | Max err/(gap/2) | Max \|enc − HF\| |
| --- | --- | :---: | :---: | ---: | ---: |
| Mock 1M | 5 × 20 | 5/5 | 100/100 | 1.9e-3 | 9.9e-5 |
| Mock 3M | 5 × 20 | 5/5 | 100/100 | 2.8e-3 | 9.3e-5 |
| OpenFHE 1M | 2 × 8 | 2/2 | 16/16 | 3.1e-4 | 6.4e-5 |
| OpenFHE 3M | 1 × 5 | 1/1 | 5/5 | 2.8e-5 | 4.8e-5 |
| HEonGPU 1M | 5 × 20 | 5/5 | 100/100 | 9.7e-3 | about 2.0e-4 |
| HEonGPU 3M | 5 × 20 | 5/5 | 100/100 | 8.8e-3 | 1.1e-4 |
| HEonGPU 8M | 3 × 10 | 3/3 | 30/30 | 1.5e-3 | 5.3e-5 |

- The tightest near-tie: `"One day, Ben found"` on 3M, gap 0.0192. The error was still below 0.0028 of the half-gap on mock and below 0.0088 on HEonGPU.
- Layer trace: error grows about 10× over 8 blocks (1.5e-7 → 2.5e-6 relative L2 on OpenFHE 1M), then drops in relative terms after `ln_f`. Method B (`lm_head`) is no worse than method A.

> **[Review correction — §5.4]:**
> - On `"One day, Ben found"` (3M, HEonGPU), `max_margin_ratio` is **`8.818e-03`** (`0.008818`), which is slightly *above* `0.0088` (say "about `0.0088`" or "below `0.0089`").
> - Propagated L2 relative error growth over 8 blocks (`h.0.q_proj → h.7.c_proj`) is ~6.7–16.5× on OpenFHE/Mock (`1.52e-7 → 2.52e-6` = 16.5× on OpenFHE 1M), but **~58× on HEonGPU 1M** (`1.71e-7 → 9.94e-6`, dropping to `3.81e-6` at `lm_head`).
> - Item 4 ("all 49 `nn.Linear` modules") applies to the 8-block models (1M/3M/8M); `verify_model_swap` checks all reference `nn.Linear` modules dynamically (25 for 4-block 33M).
- A negative test injects a perturbation larger than the gap into one layer. The verifier rejects it, and the isolated trace finds the faulty layer. A *constant* offset injected mid-network is largely removed by the next LayerNorm's mean subtraction.
- **Limit:** the verifier must hold the plaintext weights. A real client of a proprietary model could not run it. It is an audit tool for the model owner or a third party.

### 5.5 How standard serving techniques fare under this design

| Standard technique [B; cite: given in each row] | What happens here | Why |
| --- | --- | --- |
| Continuous / dynamic batching across users [cite: Orca22, vLLM23] | Not applicable | Different keys per user (§4.13). Users can run concurrently, but they cannot share slots. |
| Batched prefill (one GEMM for T tokens) | Lost. Prefill costs T × (decode cost). | `EncryptedLinear` encrypts each position separately. Counters are exactly linear in T: 479/958/1,916/3,832 rotations for T = 1/2/4/8 [M]. Packing positions in slots gives ≤ 1.16× (1M) and 1.00× (3M) [E] (§8.1). |
| Paged KV cache, prefix caching [cite: vLLM23, SGLang24] | Moved to the client. The server is stateless. | §4.7. It also removes a cross-tenant side-channel class. |
| FlashAttention / fused attention kernels [cite: FA22] | Irrelevant to the server | Attention runs on the client in plaintext. |
| Weight quantization (INT8/FP8/INT4) [cite: LLMint8, GPTQ] | No speed or memory benefit | A CKKS plaintext has a fixed size (a full ring element) whatever the weight precision. Quantization would only add error. The analogous trick is DESILO "light plaintexts" (66 KB instead of 656 KB) for weights in [−1, 1] (§7.4.4). |
| Speculative decoding [cite: SpecDec23] | No benefit | Verifying k draft tokens is k positions, so k× the server work, with no batching gain. The draft model would also need weights on the client. |
| Tensor parallelism [cite: Megatron19] | Possible in principle, not implemented | The output chunks of a layer are independent ciphertext computations. They could run on several CUDA streams or GPUs (§8.3). |
| Pipeline parallelism across layers | Not possible within one token | Each layer depends on the client's nonlinear step after the previous one. |
| CUDA graphs / kernel fusion | Analog: lazy rescale, hoisted rotations | §7.4. At these sizes the GPU is limited by launch overhead (a multiply and an add both take about 5.6 µs). |
| Prefill/decode disaggregation [cite: DistServe24] | No benefit | Prefill has no batching efficiency here. |
| Server-side sampling, stop sequences, logit processors | Moved to the client | The server never has logits in plaintext (§4.8). |
| Load balancing and autoscaling | Easier | Calls are stateless. Any replica with the weights and that session's evaluation keys can serve any call [D]. |
| Keeping weights resident in HBM | Same idea: device-cached encoded plaintexts | About 22× expansion, so device memory runs out sooner (§7.7). |
| Request logging, observability, debugging | Only ciphertexts and metadata on the server | Debugging needs client-side tools: the mock backend, `verify/trace.py`. |
| Model architecture choice for speed | Different trade-offs | The server cost is only the linear layers. Attention vs convolution hardly matters to the server, because mixing runs on the client. In the LFM2.5-350M [cite: LFM25] probe, one convolution block and one attention block both spent about 43 s of 50–54 s in their feed-forward layers [M] `RESULTS.md` Phase 4(b). |

> **[Review correction — §5.5]:**
> - **Cross-reference ("Weight quantization" row):** DESILO "light plaintexts" is **§7.4.5**, not `§7.4.4` (which is the HEonGPU plaintext cache).
> - **Prefill rotations ("Batched prefill" row):** `479/958/1,916/3,832` are the counts *without* `logits_to_keep=1`; with `logits_to_keep=1` (as `stream_tokens` uses), rotations are `479/895/1,727/3,391` (`416·T + 63`).

### 5.6 Alternatives for the same goal (for the discussion section)

| Approach | Protects the input from the server? | Protects the model from the client? | Speed | Trust assumption |
| --- | :---: | :---: | --- | --- |
| Standard server | No | Yes | Plaintext speed | Trust the provider |
| On-device inference (our `--split none`) | Yes (nothing is sent) | **No**: the client holds all weights | Plaintext speed: about 1,700× faster than encrypted OpenFHE `all` for 1M (0.0013 vs 2.17 s) [D] | Trust your own device |
| This project (client-aided CKKS, linear layers only) | Yes, except metadata | No (§4.11) | 0.037 s/token (1M) to 1.85–2.49 s/token (33M) on the GPU (localhost); network-bound when networked | RLWE hardness; semi-honest server |
| Hybrid HE + MPC (secret-shared nonlinear layers) [B; cite: GAZELLE18, Iron22, BOLT24, BumbleBee25] | Yes | Yes, largely | Slower: more communication and rounds [B; cite: same] | Cryptographic; often 2 parties |
| Trusted execution environments (CPU enclaves, GPU confidential computing) [B; cite: SGX16, H100CC] | Yes, if the hardware is trusted | Yes | Near plaintext (vendor claim) [B; cite: H100CC] | Trust the hardware vendor; side channels [B; cite: Foreshadow18] |
| Full FHE, non-interactive, with bootstrapping [cite: THE-X22, NEXUS25, Odin26] | Yes | Partially | Odin (`PLAN.md` calls it "Themis"): Llama-3-8B, 128-token input, all 32 layers, 366.4 s of server-side FHE evaluation and 58.9 GiB peak memory on one H100 80 GB. That is 4.51× faster than the THOR baseline on the same setup. No token-by-token generation is reported. [cite: Odin26, checked online] | RLWE; needs polynomial-friendly models |

Key framing for the report: this project sits between on-device inference (fast, but the model is given away) and full FHE (non-interactive, but minutes per pass). It buys input and output privacy at "seconds per token on a CPU, tenths of a second on a GPU" for tiny models, by keeping every nonlinear step on the client.


---

# PART II — Inference engineering

## 6. Cost anatomy: where the time goes

Engineering decisions only make sense against a cost model. This section sets up the numbers that §7 uses.

### 6.1 Cost of one primitive

Median ms, 8,192 slots, N = 2^14. Sources: `results/gpu_1M.md` (OpenFHE: 20 runs, 4 threads; GPU: 100 runs, synchronized) and `RESULTS.md` Phase 0 (8 threads, 50 runs after 5 warm-ups) [M].

| Operation | OpenFHE CPU (Phase 0, 8 thr) | OpenFHE CPU (bench_gpu, 4 thr) | HEonGPU (lazy) | HEonGPU (eager) | DESILO (compact 1, light) | DESILO (compact 2, full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| encode | — | 1.342 | 0.039 | 0.039 | 0.408 | 0.414 |
| encrypt | — | 4.825 | 0.143 | 0.143 | 0.559 | 0.572 |
| decrypt | — | 4.176 | 0.046 | 0.046 | 1.435 | 0.979 |
| `mul_plain` | 1.1188 (with add) | 1.103 | 0.0058 | 0.0251 | 0.0545 | 0.0938 |
| add | — | 0.0566 | 0.0055 | 0.0055 | 0.0119 | 0.0158 |
| rotate | 2.1373 (with add) | 2.666 | 0.0501 | 0.0500 | 0.1548 | 0.1849 |

HEonGPU speedup over OpenFHE (4 threads) [M]: encode 34×, encrypt 34×, decrypt 91×, `mul_plain` 190× (44× eager), add 10×, rotate 53×.

**Why a rotation is expensive [M + B; cite: GHS12, HS14, HK20, KPZ21].** A rotation applies a Galois automorphism to the ciphertext polynomials. That step is cheap: a permutation of coefficients. The result is then encrypted under a permuted secret key, so a *key-switching* step with the rotation key brings it back. Key switching needs extra NTTs and an inner product with the key, and it works on extended moduli (hybrid key switching) [B; cite: HK20, KPZ21]. A plaintext multiply is a slot-wise product on each limb. Measured ratio rotate/`mul_plain`: 1.9 (Phase 0) to 2.1 on the CPU, and **8.6 on HEonGPU** (0.0501/0.0058) [D]. On the GPU a multiply is so cheap (5.8 µs, about the same as an add) that it is limited by kernel-launch and Python overhead, not arithmetic.

> **[Review correction — §6.1 rotate/`mul_plain` ratio]:** In the `bench_gpu` (4-thread) column of the §6.1 table immediately above, the OpenFHE CPU ratio is `2.666 / 1.103 =` **`2.4`** (`2.3` in `results/gpu_3M.md`), not `2.1` (`2.1` came from `results/ckks_analysis.md` §5: `2.22 / 1.07`). So the measured CPU range across tables is **1.9 to 2.4**.

At the deeper parameters a server-side nonlinear step would need (N = 2^15, depth 8): rotate 11.06 ms, `mul_plain` 4.52 ms, ct × ct + relinearize 16.74 ms, fresh ciphertext 5,244,701 B. That is about 4.2–5× the deployed parameters' cost [M, loaded CPU] (`results/ckks_analysis.md` §5).

### 6.2 Operation-count formulas

`d_pad = next_pow2(d_in)`, `S = 8192` slots.

| Quantity | Method A | Method B |
| --- | --- | --- |
| Rows per ciphertext | `R = S / d_pad` | `S` (dense) |
| Chunks | `ceil(d_out / R)` | `ceil(d_out / S)` |
| Rotations per call | `chunks × log2(d_pad)` | `d_pad − 1` (one shared chain of rotate-by-1) |
| `mul_plain` per call | `chunks` | `chunks × d_pad` |
| Stored plaintexts | `chunks` (+ `chunks` biases) | `chunks × d_pad` (+ `chunks` biases) |
| Output slots used | 1 of every `d_pad` | contiguous |
| Ciphertexts downloaded | `chunks` | `chunks` |
| Compaction adds (method A only) | +`chunks − groups` rotations, +`chunks` `mul_plain` (mask), downloads → `ceil(chunks / d_pad)` | not applied |

> **[Review correction — §6.2 formulas]:**
> - Biases are added only for biased layers (`out_proj`, `c_fc`, `c_proj` in GPT-Neo); `q_proj`, `k_proj`, `v_proj`, and `lm_head` have `bias=None` (`+0` bias plaintexts).
> - Compaction requires `method == "A"` **and `d_pad > 1`** (`fhe/matvec.py::pack_linear`), adds **1 mask plaintext** per compacted layer, and adds `+(chunks − groups)` ciphertext-ciphertext merges in `_compact` while removing `(chunks − groups)` bias `add_plain` calls on biased layers (net `counters['add']` delta is `0` for biased layers and `+(chunks − groups)` for unbiased layers; see `tests/test_matvec.py::assert_evaluation_counts`).

Per-token server time model (Phase 0) [E]: `Σ_layers (rotations × ROT_MS + mul_plain × MULT_MS)`, with ROT_MS = 2.1373 ms and MULT_MS = 1.1188 ms. Encryption, decryption, bias adds and client work are excluded.

### 6.3 Where one token's time goes

**OpenFHE CPU, TinyStories-3M, warm token** [M] `RESULTS.md` Phase 3 (mean of 9 warm tokens; shares [D]):

| Part | Seconds | Share |
| --- | ---: | ---: |
| Server (1,599 rotations, 1,088 `mul_plain`, adds) | 5.00 | 84.2% |
| Client decrypt (199 decryptions) | 0.69 | 11.6% |
| Client encrypt (49 encryptions) | 0.24 | 4.1% |
| Client plaintext work (LN, attention, GELU, framework) | 0.01 | 0.1% |
| **Total** | **5.94** | |
| Plaintext HF reference, same token | 0.0019 | — |

**HEonGPU, TinyStories-3M, warm token, synchronized pass** [M] `results/gpu_3M.md` (shares of the synced 0.0969 s [D]):

| Part | Seconds | Share |
| --- | ---: | ---: |
| Server | 0.0761 | 78.5% |
| Decrypt | 0.0095 | 9.8% |
| Encrypt | 0.0075 | 7.7% |
| Other (Python, plaintext layers, transfers) | 0.0038 | 3.9% |

Within the server time, rotations dominate more as models grow. Under the CPU calibration [D/E]:

| Model | Rotation ms | `mul_plain` ms | Rotation share | Same counts at HEonGPU op costs: rotation ms / `mul_plain` ms |
| --- | ---: | ---: | ---: | --- |
| 1M | 1,024 | 573 | 64.1% | 24.0 / 3.0 |
| 3M | 3,418 | 1,217 | 73.7% | 80.3 / 6.3 |
| 8M | 14,771 | 2,864 | 83.8% | 346.9 / 14.8 |
| 33M (`no_lm_head`) | 80,969 | 8,020 | 91.0% | 1,901.8 / 41.6 |

On HEonGPU, 479 rotations × 0.050 ms = 24 ms, which matches the measured 24.2 ms of server time for a 1M token [M/D]. The GPU server is almost entirely rotations.

**Measured GPU time per rotation, everything included** [D: warm s/token ÷ rotations/token]: 0.077 ms (1M), 0.060 ms (3M), 0.053 ms (8M), 0.046–0.049 ms (33M). It converges to the isolated rotation cost (0.050 ms) as models grow. Rotations are the right thing to optimize at scale.

### 6.4 Prefill (time to first token) against decode (time per output token)

Under plaintext inference, prefill is one batched matmul per layer, so its time is nearly flat in prompt length T: 1.63 ms for T = 1 and 1.68 ms for T = 8 on 1M [M]. Here each position makes its own calls, so prefill is linear in T:

| Prompt tokens (1M) | Plaintext ms | Rotations | `mul_plain` | Encryptions | Modeled server s, before / after `logits_to_keep=1` [E] |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.63 | 479 | 512 | 49 | 1.60 / 1.60 |
| 2 | 1.75 | 958 | 1,024 | 98 | 3.19 / 2.56 |
| 4 | 1.64 | 1,916 | 2,048 | 196 | 6.39 / 4.48 |
| 8 | 1.68 | 3,832 | 4,096 | 392 | 12.77 / 8.32 |

Measured time to first token (4-token prompt "Once upon a time") [M]:

| Model / backend | TTFT (prefill + first token) | Warm per token | Ratio |
| --- | ---: | ---: | ---: |
| 3M OpenFHE (Phase 3, before `logits_to_keep`) | 23.68 s | 5.94 s | 4.0 |
| 3M OpenFHE (bench_gpu, 4 threads) | 26.22 s | 6.62 s | 4.0 |
| 1M HEonGPU | 0.153 s | 0.038 s | 4.0 |
| 3M HEonGPU | 0.390 s | 0.096 s | 4.1 |
| 8M HEonGPU (after `logits_to_keep`) | 1.478 s | 0.364 s | 4.1 |
| 33M HEonGPU (`no_lm_head+fuse_qkv`) | 7.41 s | 1.85 s | 4.0 |

TTFT ≈ T × the warm per-token time. This is a direct consequence of one ciphertext per position (§8.1).

> **[Review correction — §6.4 TTFT table]:** `3M OpenFHE (bench_gpu)`, `1M HEonGPU (0.153 s)`, and `3M HEonGPU (0.390 s)` were also measured **before** `logits_to_keep=1` (commit `548b6ec` vs `269e5b4`). After `logits_to_keep=1` (`results/compaction/`), 4-token prefill dropped to `0.136 s` (`3.7×`) on 1M HEonGPU, `0.360 s` (`3.8×`) on 3M HEonGPU, and **`6.626 s` (`3.0×` vs `2.191 s` warm)** on 1M OpenFHE CPU (`results/compaction/split_openfhe_1M.json`), where skipping 3 `lm_head` calls removes ~25% of prefill. Thus `TTFT ≈ T × warm` holds on GPU (where `lm_head` is small) and pre-`logits_to_keep`, not on CPU after `logits_to_keep=1`.

---

## 7. Engineering decisions: what made it faster, and what each one cost

Each decision lists: **what**, **why**, **effect** (measured where possible), **trade-offs**, and **code**. The decisions are grouped by layer of the stack: protocol (§7.1), packing (§7.2), runtime (§7.3), GPU (§7.4), communication (§7.5).

### 7.1 Protocol-level decisions

#### 7.1.1 Client-aided design, no bootstrapping (the decision that makes everything else possible)

- **What.** The server evaluates only linear layers, each exactly one plaintext multiply deep. The client decrypts after every layer, runs the nonlinear step, and sends a *fresh* ciphertext to the next layer.
- **Why.** A fresh ciphertext has fresh noise, so the noise budget never runs out and bootstrapping is never needed. Bootstrapping is the most expensive FHE operation. It needs a deep modulus chain, a much larger ring, and many rotation keys [B; cite: CKKSBoot18, BMTH21, Guide24]. Dropping it was the plan's key decision for a 6-hour build.
- **Effect.** It allows the smallest secure parameters (N = 2^14, depth 2). Compared with the next parameter set that any server-side nonlinear step would need (N = 2^15, depth 7–9), every primitive is about 4–5× cheaper and every ciphertext about 5× smaller [M, §6.1]. The measured fused-MLP experiment shows the whole-layer effect: 92 ms (2 round trips, depth 2) against 523–717 ms (1 round trip, depth 8–9) [M, quiet CPU].
- **Trade-offs.**
  - One round trip per linear layer: 49 per token (33 with fusion). Latency-bound on real networks (§7.6).
  - The client must stay online and do real work: encryption and decryption are 16% of a CPU token (§6.3), and the client runs all nonlinear layers.
  - The model is exposed to the client (§4.11), and the call pattern is visible to the server (§4.9).
- **Code.** `fhe/context.py` (DEPTH = 2), `model/encrypted_linear.py`.

#### 7.1.2 The smallest viable CKKS parameters

- **What.** N = 2^14 (8,192 slots), depth 2, 40-bit scale, 60-bit first modulus, `HEStd_128_classic`.
- **Why each value.**
  - *Depth 2:* a linear layer needs 1 level. The second level is spare, and output compaction uses it (§7.5.3).
  - *40-bit scale:* the precision table [M] gives a per-operation error of 4.4e-9 → 1.3e-8 at 40 bits, 1.5e-7 → 3.3e-7 at 35 bits, and 4.8e-6 → 1.7e-5 at 30 bits. With the measured noise-to-logit gain of about 3,200, a 30-bit scale would give logit errors of about 0.015–0.054 [E]. That is above the smallest half-gap observed in verification (0.0096 on the 3M near-tie), so tokens could flip. 35 bits would give about 5e-4–1e-3 [E]. That would still certify most steps, but with a thin margin. 40 bits puts the CKKS error below float32 rounding (§4.10).
  - *N = 2^14:* 8,192 slots hold a whole replicated activation and many weight rows. It is a standard 128-bit size for this modulus [B; cite: HES18].
- **Trade-offs.** No headroom at all:
  - A third chained multiply returns a ciphertext that **does not decrypt**, and the evaluator raises no error [M]. That is a silent-failure risk, which `tests/test_ckks_analysis.py::test_third_chained_multiply_cannot_be_decrypted` documents.
  - Two linear layers can be chained on the server only with a layout repair (7 extra rotate-and-adds for method B). A third layer is impossible [M].
  - Any server-side nonlinear step needs a separate, larger context.
- **Not explored.** N = 2^13 would halve the ciphertext size and roughly halve the cost of each operation [B; NTT-based operations cost O(N log N) per RNS limb; cite: RNSCKKS18], but give only 4,096 slots. We did not check whether this modulus chain (with key-switching primes) fits the 128-bit bound for 2^13 (log Q ≤ 218 bits [B; cite: HES18, checked online]).

> **[Review correction — §7.1.2 / §8.2 `N = 2^13`]:** Checked directly against OpenFHE 1.6.1.0.24.4: `N = 2^13` is **rejected** at `HEStd_128_classic` with `FIRST_MOD_BITS=60, SCALE_BITS=40` for both `DEPTH=2` and `DEPTH=1` (`RuntimeError`: *"The specified ring dimension (8192) does not comply with HE standards recommendation (16384)"*). So `N = 2^13` is not viable under this modulus/security choice in OpenFHE.

#### 7.1.3 Keep the KV cache and attention on the client

- **What.** HF's `past_key_values` are kept by the client's generation loop. Attention runs on the client in plaintext.
- **Effect.** The server cost per token is **constant in context length** (479 rotations / 512 `mul_plain` for 1M at prefill lengths 1, 8 and 32 [M]). The alternative, server-side attention, is modeled at 955 ms/token at T ≤ 64, rising to 5,092 ms (1M) and 10,362 ms (3M) at T = 2,048, at the *optimistic* depth-2 primitive costs. That is a lower bound, because real server attention needs about 13–14 levels and bootstrapping [E]. The encrypted KV cache at T = 2,048 would be about 151 MB (1M), against 4.7 MB in plaintext [E].
- **Trade-offs.** Client memory and client compute grow with T (both small at TinyStories scale). There is no prefix reuse across sessions.

### 7.2 Packing decisions (the matrix-vector product)

#### 7.2.1 Method A: replicate the input, multiply, rotate-and-sum

Related packings in the literature: [cite: GAZELLE18, HS14]. Method A is a row-wise inner-product packing with a log-depth rotate-and-sum.

- **What.** The client zero-pads x to `d_pad` and tiles it `S/d_pad` times. Each weight plaintext holds `S/d_pad` rows, one per block. The server does 1 `mul_plain` per chunk, then `log2(d_pad)` rotate-and-add steps with shifts 1, 2, 4, …, d_pad/2. Output row j of a chunk is in slot `j·d_pad`.
- **Why.** It is cheapest when `d_out` is small relative to the slots (square and wide layers): one multiply and a logarithmic number of rotations per chunk. For the 3M q/k/v/out projections: 2 chunks × 7 = 14 rotations, against 127 with method B [M].
- **Effect.** It is selected for 48 of 49 layers in 1M/3M/8M [M].
- **Trade-offs.**
  - **Sparse outputs:** an output ciphertext carries only `S/d_pad` useful values out of 8,192 (128 of 8,192 for 1M; 8 of 8,192 for 33M). Download dominates on the GPU (§7.5.3).
  - **Partial-sum leak:** the other slots hold partial sums of weight rows, which the client sees (§4.11).
  - **Wasted upload slots:** the replicated input holds only `d_in` distinct values (0.78% of slots for 1M, 1.6% for 3M) [M].
- **Code.** `fhe/matvec.py::PackedLinear.forward` (method A branch), `pack_input`, `pack_linear`.

#### 7.2.2 Method B: diagonals with one shared rotation chain

This is the diagonal method of Halevi and Shoup [cite: HS14], generalized to tall matrices by stacking output chunks.

- **What.** `D[c][i][s] = W[c·S + s, (s + i) mod d_pad]`. The server computes `rots[i] = rotate(rots[i−1], 1)` once for i = 1 … d_pad−1 and shares it across all output chunks. Each chunk is `Σ_i mul_plain(rots[i], D[c][i])`. The output is dense: `y[c·S + s]` lands in slot s.
- **Why.** For tall matrices (`lm_head`: 50,257 rows) method A needs one chunk per `S/d_pad` rows: 393 chunks (1M) and 2,358 rotations. Method B needs `d_pad − 1` rotations, whatever `d_out` is.
- **Effect** [M]:

  | Layer | Method A rotations / multiplies | Method B rotations / multiplies | OpenFHE layer time A → B (incl. enc/dec) | HEonGPU layer time A → B |
  | --- | --- | --- | --- | --- |
  | 1M `lm_head` 50,257 × 64 | 2,358 / 393 | 63 / 448 | 8.07 s → 0.73 s (11×) | 0.125 s → 0.0053 s (24×) |
  | 3M `lm_head` 50,257 × 128 | 5,502 / 786 | 127 / 896 | 18.26 s → 1.43 s (12.7×) | 0.283 s → 0.0102 s (28×) |
  | 8M `lm_head` 50,257 × 256 | 12,568 / 1,571 | 255 / 1,792 | not run | not run |
  | 33M `c_fc` 3,072 × 768 [D] | 3,840 / 384 | 1,023 / 1,024 | not run | modeled 195 → 57 ms [E] |

  Per token, a method-A-only design would cost about 23.4 s instead of 6.6 s for 3M on the CPU, and about 9.8 s instead of 2.4 s for 1M [E: warm token − B layer time + A layer time].
  - Only the rotation-by-1 key is needed.
  - Dense outputs: 7 downloads cover 50,257 logits. There is no partial-sum leak: unused rows are zero.
- **Trade-offs.**
  - **Memory:** `chunks × d_pad` plaintexts. `lm_head` needs 448 (1M, about 240 MiB at 575,616 B), 896 (3M, about 480 MiB) and 1,792 (8M, about 0.96 GiB). Hence the 4 GiB per-layer cap.

> **[Review correction — §7.2.2 / §7.5.2 unit conversion]:** `448 × 575,616 B = 245.9 MiB` (`0.240 GiB` = `257.9 MB` decimal), and `896 × 575,616 B = 491.9 MiB` (`0.480 GiB` = `515.8 MB` decimal). Saying `240 MiB` and `480 MiB` (also in §7.5.2) multiplied `GiB` by `1,000` instead of `1,024`.
  - Its multiplies scale with `d_out × d_pad / S`. It loses for square layers (§2.5).
  - Its rotations run on the *fresh* level-0 ciphertext (more limbs), while method A rotates after the multiply at level 1 [M: level table]. A rotation at level 0 should cost more, because key-switching cost grows with the number of RNS limbs [B; cite: HK20, KPZ21; not measured separately].
- **Code.** `fhe/matvec.py::PackedLinear.forward` (method B branch).

#### 7.2.3 A calibrated cost model picks the method per layer, and picks the model

- **What.** `scripts/bench_ops.py` measures on *this* machine: `ROT_MS` (rotate-and-add) and `MULT_MS` (multiply-and-add), each the median of 50 runs after 5 warm-ups; and the memory of one encoded plaintext (RSS growth over 128 retained encodings: 575,616 B). `fhe/matvec.py::layer_choices` takes the cheaper of A and B by `rotations × ROT_MS + multiplies × MULT_MS`. B is eligible only if its plaintexts fit under 4 GiB. Calibration: ROT_MS = 2.1373, MULT_MS = 1.1188 [M].
- **It also selects the model.** It picks the largest TinyStories model predicted at ≤ 10 s/token: 1M 1.597 s, 3M 4.635 s, 8M 17.635 s → **3M** chosen [M/E]. `model/selection.py` reads the choice from `RESULTS.md`.
- **Accuracy of the model** [D]: predicted server time 1.597 s vs measured 1.689 s for 1M (+5.8%); 4.635 s vs 5.00 s for 3M (+7.9%). With an added encrypt/decrypt model, the predicted warm 1M `all` token is 2.086 s against 2.170 s measured (4%).
- **Trade-offs.**
  - The model is calibrated on the OpenFHE CPU, and the same numbers drive method choice on the GPU backends. On HEonGPU the rotation/multiply ratio is 8.6, not 1.9. For the 33M `c_proj` (768 × 3,072), B would be about 2% cheaper on the GPU (229 vs 234 ms modeled [E]) but would need 4,096 plaintexts per layer (about 1.6 GB at HEonGPU's 393 KB each [D]). The CPU-calibrated choice (A) is the sensible one here. For every other layer the choice is the same on both platforms [E].
  - The model ignores encryption, decryption and download counts. Method B also reduces downloads (dense outputs), which the model does not reward.
  - Coupling: the code reads the calibration from `RESULTS.md`, so that file must not be moved or hand-edited.
- **Code.** `fhe/matvec.py::OperationCosts.from_results`, `layer_choices`; `scripts/bench_ops.py`; tests in `tests/test_matvec.py` (`test_mock_auto_respects_b_memory_cap`, `test_mock_auto_tie_chooses_a`, `test_mock_forced_b_over_memory_cap_rejected`).

#### 7.2.4 Method B loop order: consume each rotation before making the next

- **What.** The plan's reference code built the whole list `rots[0 … d_pad−1]`, then looped over chunks. The implementation computes `rotated = rotate(rotated, 1)` and immediately multiplies it into *every* chunk's accumulator before the next rotation ("Consume each shared rotation across all chunks before releasing it").
- **Effect** [D]. Only one rotated ciphertext is alive instead of `d_pad`. The peak memory saved is `(d_pad − 1) × 1,049,681 B`: 66 MB (1M), 133 MB (3M), 268 MB (8M), 1.07 GB (33M `lm_head` and `c_fc`). Same operation count.
- **Trade-off.** All chunk accumulators (7 for `lm_head`) stay alive. That is a small cost.

#### 7.2.5 Only power-of-two rotation keys

- **What.** Keys for shifts 1, 2, …, 4,096 (13 keys). Method A uses shifts up to `d_pad/2`. Method B uses only shift 1.
- **Effect.** About 27 MB of evaluation keys at N = 2^14, depth 2 [E]. Short key generation: 0.024 s (OpenFHE, Phase 3), about 0.2 s (HEonGPU, including context) [M].

> **[Review correction — §7.2.5]:** Actual measured OpenFHE serialized size of the 13 rotation keys is **`40.91 MB`** (39.01 MiB), not `27 MB` (see §4.14 correction).
- **Trade-offs.** No arbitrary shifts. A baby-step giant-step method B or hoisted rotations [cite: HS18] would need more keys (§8.3). Compaction doubles the set (§7.5.3).

### 7.3 Runtime and integration decisions

#### 7.3.1 Encode weights once at registration and keep them

- **What.** `Server.register_linear()` encodes every weight chunk, diagonal and bias once, and stores the plaintext objects. Calls reuse them. (Plan pitfall: "Weights re-encoded on every call → tokens many times slower than the cost model.")
- **Effect** [M]. HEonGPU `mul_plain` with a cached plaintext takes 0.0056 ms, against 0.038 ms if each call encodes (6.8×). DESILO: 0.057 vs 0.40 ms (7×). On the CPU, OpenFHE encode costs 1.2–1.3 ms, about the same as the multiply it feeds.
- **Setup cost** [M]: 3M OpenFHE 2.03 s for 1,232 plaintexts (Phase 3); 3M HEonGPU 0.13 s; 8M HEonGPU 0.28 s for 3,136; 33M HEonGPU 1.37 s for 16,260 (`all+fuse_qkv`).
- **Trade-offs.** Memory (§7.7). Plaintexts are fixed to one level and scale, which matters on HEonGPU (§7.4.4).
- **Test.** `test_reuse_and_key_ownership` zeroes the caller's W and b after registration and checks that results are still correct. It proves the server owns copies (the mock backend's `encode` copies, because "an encoded weight must survive reuse or mutation of the packing buffer").

#### 7.3.2 Swap modules, never rewrite the forward pass

- **What.** `model/build.py` walks `named_modules()`. For every selected `nn.Linear` it calls `server.register_linear(name, W, b)`, then replaces the module with `EncryptedLinear` on its parent. It never hard-codes paths. The tied `lm_head` weight is copied to the server, and `wte` stays in place for the client's embedding lookup.
- **Why (engineering).** The HF forward pass keeps working: the KV cache, causal and local-window masks, unscaled GPT-Neo attention, and `logits_to_keep` all come for free. This avoids a class of silent correctness bugs, and it made the 3-way verification meaningful.
- **Trade-offs.**
  - `EncryptedLinear.forward` reshapes `(batch, seq, d_in)` to rows and loops in Python, one encryption per row. Prefill is therefore not batched (§8.1).
  - Every call converts float32 → float64 → NumPy → (encrypt) and back. On the GPU this Python and framework overhead is visible: "other" is 3.9% of a 3M token.
- **Code.** `model/build.py::build_models`, `model/encrypted_linear.py`.

#### 7.3.3 Project only the last prompt position onto the vocabulary (`logits_to_keep=1`)

- **What.** `model/streaming.py::stream_tokens` passes `logits_to_keep=1` to the model on every step. During prefill, HF computes `lm_head` only for the last position. The client only needs that row to pick the first new token.
- **Effect.** For 1M and 8 prompt tokens: rotations 3,832 → 3,391, multiplies 4,096 → 960. Modeled server time 12.77 → 8.32 s (−35%) [M counts, E time]. For the 4-token benchmark prompt on 3M: rotations 6,396 → 6,015 and multiplies 4,352 → 1,664, which saves about 3.8 s of 18.5 s of modeled server time [D/E]. The saving grows with prompt length.
- **Trade-offs.** None for generation. The equivalence gate (`compare.py`) still compares logits at *every* prompt position, because it calls the model without `logits_to_keep`.
- **Note.** The Phase 3 numbers in `RESULTS.md` (23.68 s prefill, 6,396 rotations) predate this change. The GPU 8M/33M prefill numbers include it.

#### 7.3.4 OpenMP threads set to the number of physical cores

- **What.** `fhe/context.py::configure_threads()` sets `OMP_NUM_THREADS = min(physical cores, CPUs in the affinity mask)` = 8 on this machine, unless already set.
- **Effect.** The Phase 3 baseline (8 threads) measured 5.94 s/token for 3M. The bench_gpu run (4 threads, `OMP_WAIT_POLICY=passive`, because other jobs shared the CPU) measured 6.62 s [M]. These are not a controlled A/B comparison.
- **Trade-off.** Hyper-threads are not used. OpenFHE parallelizes its low-level (double-CRT) operations with OpenMP, mostly over RNS limbs [B; cite: OpenFHE-perf]. A ciphertext here has only 2–4 limbs, so the loop-level parallelism is small [D, not measured].

#### 7.3.5 A mock backend with identical counters

- **What.** `MockBackend`: ciphertexts are NumPy arrays, `rotate` is `np.roll(v, −k)`, encrypt and decrypt are the identity, and the counters are the same as the real backends.
- **Why (engineering velocity).** Most FHE bugs are layout bugs: wrong slot, wrong rotation direction, missing padding. On the mock they show up exactly (errors about 1e-12), with no noise to hide them. The mock 3M runs a full prefill in 0.073 s and a decode in 0.020 s/token [M], so the verification suite and the split benchmarks could iterate quickly. Operation counts from the mock equal OpenFHE's, which the tests assert.
- **Trade-off.** **No privacy.** The demo labels mock runs "NOT encrypted".

### 7.4 GPU decisions

#### 7.4.1 One backend protocol, several libraries

- **What.** HEonGPU (`--backend gpu`) and DESILO (`--backend gpu-desilo`) implement the same `Backend` + `ClientKeys` protocol as OpenFHE. The packing, model and verification code did not change.
- **Effect.** The same tests (`tests/test_matvec.py`, parametrized over `mock`, `openfhe`, `gpu`, `gpu-desilo`) and the same verification run on every backend. GPU tests skip without CUDA.
- **Library choice** (`report/gpu.md`): DESILO was tried first, because it documents rotation and plaintext multiply. A probe of HEonGPU showed faster operations *and* exact control over the OpenFHE parameters, so HEonGPU became the default. FIDESlib [cite: FIDES25] (needs a native build and a patched OpenFHE), Phantom [cite: Phantom24] and liberate.fhe [cite: Liberate] were not tried. EasyFHE [cite: EasyFHE], which the plan suggested, was not used. For background on GPU FHE acceleration, see [cite: Jung21].
- **Effect on speed** [M]:

  | Model | OpenFHE warm s/token | HEonGPU | DESILO | HEonGPU speedup | DESILO speedup |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 1M | 2.4106 | 0.0380 | 0.2667 | 63.4× | 9.0× |
  | 3M | 6.6242 | 0.0956 | 0.7194 | 69.3× | 9.2× |

  Per-layer HEonGPU speedup (including encrypt and decrypt): median 71.8× (1M) and 71.6× (3M), range 54–141× [M].


#### 7.4.2 HEonGPU: lazy rescaling

- **What.** In CKKS, a product of two scale-Δ values has scale Δ². A *rescale* divides by one prime and drops a level. The eager way rescales after every multiply. `GPUBackend.mul_plain` does **not** rescale (`lazy_rescale=True`). A sum of many products stays at scale 2^80 and is rescaled at most once. If nothing forces it, it is never rescaled, and the client decrypts at scale 2^80.
- **Why it works.** The level still has about 140 bits of modulus, so a 2^80 scale fits. The measured error is the same order as with eager rescaling.
- **Effect** [M] (`results/gpu_*.md`, variants `gpu` vs `gpu-eager`):

  | Measurement | Eager | Lazy | Gain |
  | --- | ---: | ---: | ---: |
  | One `mul_plain` | 0.0248–0.0251 ms | 0.0056–0.0058 ms | 4.3× |
  | 1M `lm_head` layer (method B, 448 multiplies) | 0.0126 s | 0.0053 s | 2.4× |
  | 1M warm token | 0.0444 s | 0.0380 s | 1.17× |
  | 3M warm token | 0.1103 s | 0.0956 s | 1.15× |

  Method B benefits most, because it sums `d_pad` products per chunk with no rotation in between.
- **Trade-offs.** Ciphertexts at scale 2^80 are larger in value, so the headroom is smaller. `add` must align operands whose rescale states differ, which the next decision handles. There is more code complexity, plus a flag (`create(lazy_rescale=False)`) to measure the eager variant.

#### 7.4.3 HEonGPU: in-place rescale on demand inside `rotate` and `add`

- **What.** HEonGPU refuses to rotate an unrescaled ciphertext (`Ciphertext can not be rotated! Rescale it first.`), and its automatic rescale mode does not rescale a product. So `rotate` rescales its input *in place* if needed, and `add` rescales whichever operand still needs it. The value does not change, so the caller can keep using the ciphertext.
- **Why.** It makes the lazy strategy correct under the library's constraints, without changing the packing code. Method A rotates right after its single multiply, so it pays one rescale per chunk. Method B rotates only the fresh input, so its products are never rescaled.
- **Trade-off.** Hidden mutation of an argument. This is safe here only because rescaling preserves the encrypted value.

#### 7.4.4 GPU plaintext cache keyed by (depth, scale)

- **What.** `_Plain` keeps the raw weight values and a dictionary of encodings keyed by `(depth, scale)`. The first use at a new depth or scale encodes and caches. The default encoding (depth 0, scale 2^40) is made at registration. A bias added to a level-1 ciphertext at scale 2^80 gets its own cached encoding on first use.

> **[Review correction — §7.4.4 bias `(depth, scale)` example]:** In `fhe/gpu_backend.py` + `fhe/matvec.py`, uncompacted Method A rescales inside `rotate`, so its bias is added at **`depth = 1, scale ≈ 2^40`** (not `2^80`), whereas Method B never rescales products, so its bias is added at **`depth = 0, scale = 2^80`** (not `level 1`). A bias is added at `depth = 1, scale ≈ 2^80` only for a single-chunk compacted Method-A biased layer (e.g., 1M `out_proj`, where `_compact` does 0 merge rotations); multi-chunk compacted Method-A layers add bias at `depth = 2, scale ≈ 2^40`.
- **Why.** A CKKS plaintext is valid for one level and one scale. Lazy rescaling produces ciphertexts at varying (depth, scale), so the bias must match. Without the cache, each call would re-encode: 0.038 ms instead of 0.0056 ms (§7.3.1).
- **Effect.** All weights live on the device. The 3M model shows 1,646 MiB of device memory growth after load (this includes the CUDA context, the keys and the 1 GiB pool) [M].
- **Trade-off.** Extra memory for each additional (depth, scale) variant of a bias.

#### 7.4.5 DESILO options: compact level 1 and light plaintexts

- **What.** `Engine(mode='gpu', max_level=3, compact_level=1)`. Weights with |w| ≤ 1 are encoded as *light plaintexts* (DESILO documents them for multiply inputs in [−1, 1]), with a fallback to full plaintexts above 1.
- **Effect** [M]:
  - Compact level 1 vs 2: `mul_plain` 0.055 vs 0.094 ms. The 1M server part takes 0.112 vs 0.126 s/token.
  - Light vs full plaintext: 66,064 B vs 655,904 B (about 10× smaller). Device memory growth for 1M: 556 MiB (backend `gpu-desilo`) vs 940 MiB (variant `desilo-port`: compact level 2 and full plaintexts). Speed changes by a few percent.
- **DESILO bottleneck found.** DESILO decrypts on the GPU in 0.03 ms but **decodes on one CPU thread** in 1.64 ms. Decode is 46–48% of the token time (0.124 of 0.267 s for 1M; 0.347 of 0.719 s for 3M) [M]. Seven threads take as long as seven serial calls (11.67 vs 11.50 ms), so the library serializes the call. This is why output compaction pays off most on DESILO (§7.5.3).
- **Trade-off.** DESILO has no scale control, so its parameter set is not equal to OpenFHE's. Its comparison is not apples to apples.

#### 7.4.6 Bound the GPU memory pool

- **What.** `heongpu.initialize(MemoryPoolConfig(initial_device_bytes=1 GiB, max_device_bytes=20 GiB))`.
- **Why.** By default HEonGPU reserves about half of the free GPU memory (about 12 GB measured) [M]. The bound keeps the device shareable and makes memory use visible. The maximum was 8 GiB for 1M/3M and was raised to 20 GiB for 33M, which needs about 11 GB [M per `report/gpu.md`].
- **Trade-off.** A model larger than the pool fails. `POOL_MAX_BYTES` must be raised by hand for bigger models.

### 7.5 Communication decisions (round trips and bytes)

These decisions mainly cut the *number of round trips* and the *bytes per token*, which dominate once the GPU makes compute cheap (§7.6).

#### 7.5.1 QKV fusion

- **What.** In `GPTNeoSelfAttention.forward`, `q_proj`, `k_proj` and `v_proj` read the same `hidden_states` and share `d_in` and `d_pad`. `Server.linear_many(names, ct_x)` evaluates several layers on **one** uploaded ciphertext in one call. `Client.encrypted_linear_many` encrypts once and decrypts each layer's outputs. In `model/build.py`, every block with at least two of {q, k, v} encrypted gets a `FusedLinearGroup`. Its members are `FusedEncryptedLinear` modules (a subclass of `EncryptedLinear`, so `isinstance` checks still pass). The first projection called runs the whole group and caches the other outputs. The next calls pop them from the cache. The HF forward is not patched.
- **Cache key subtlety.** The cache is keyed by tensor identity *and* version: `x._version` for normal tensors. Inference-mode tensors have no usable version counter, so the code stores a clone and compares with `torch.equal`. The cache is cleared as soon as all members have taken their outputs.
- **Effect** [M]:

  | Metric (per warm token) | `all` | `all+fuse_qkv` |
  | --- | ---: | ---: |
  | Round trips | 49 | 33 (−32.7%) |
  | Encryptions | 49 | 33 |
  | Upload | 51.43 MB | 34.64 MB |
  | OpenFHE 1M warm / modeled WAN | 2.170 s / 12.23 s | 2.088 s / 10.32 s |
  | HEonGPU 1M warm / modeled WAN | 0.037 s / 10.10 s | 0.034 s / 8.27 s |
  | HEonGPU 3M warm / modeled WAN | 0.096 s / 18.22 s | 0.093 s / 16.40 s |

  Server rotations, multiplies, decryptions and download are unchanged. The greedy tokens are identical (5/5 on mock and OpenFHE; the logits are bit-identical on mock).
- **Alternative rejected:** a client-side ciphertext cache would save 2 encryptions per block, but each projection would still be its own server call. The round trips and upload would not change.
- **Trade-offs.** No privacy cost: the same layers stay encrypted. The cost is code complexity in the fusion cache.

#### 7.5.2 Split policies, and `no_lm_head` for tied weights

- **What.** `model/split.py` classifies each linear layer by role (`q`, `k`, `v`, `attn_out`, `mlp_in`, `mlp_out`, `lm_head`) and block. A policy (`all`, `none`, `attention`, `mlp`, `lm_head`, `no_lm_head`, `first:K`, `last:K`, or a role list, optionally `+fuse_qkv`) selects what to encrypt. Excluded layers stay as plaintext `nn.Linear` modules on the client.
- **The key engineering finding: `no_lm_head`.** In TinyStories `lm_head.weight` *is* `wte.weight`, which the client already holds for the embedding lookup. Encrypting `lm_head` therefore hides **no** weight from the client. It is also the single most expensive call: about 39.8% (1M) and 27.5% (3M) of the estimated server compute, plus 448/896 plaintexts (about 240/480 MiB) [E/M].

  | Measurement [M] | `all` | `no_lm_head` | `no_lm_head+fuse_qkv` |
  | --- | ---: | ---: | ---: |
  | OpenFHE 1M warm | 2.170 s | 1.467 s (1.48×) | 1.398 s (1.55×) |
  | OpenFHE 1M modeled WAN | 12.23 s | 10.97 s | 9.08 s |
  | HEonGPU 3M warm | 0.096 s | 0.086 s | 0.084 s (1.14×) |
  | HEonGPU 8M warm | 0.364 s | 0.346 s | 0.347 s |
  | HEonGPU 33M warm | — | — | 1.849 s (vs 2.488 s for `all+fuse_qkv`) |

  The gain is largest on the CPU (where `lm_head`'s 448–896 multiplies are expensive) and small on the GPU, where multiplies are cheap and `lm_head` adds only 1 round trip and 6.56 MB.
- **Other policies trade weight secrecy for speed.** Any layer kept on the client gives the client that layer's weights:
  - `none`: everything in plaintext on the client. About 1,700× faster than OpenFHE `all` for 1M [D]. No FHE, and no model protection.
  - `attention+fuse_qkv` / `mlp` / `last:2`: 2.6–4.4× lower modeled WAN latency [M/E]. Valid only if part of the model is public (for example, a public base model with private fine-tuned MLPs or last blocks).

> **[Review correction — §7.5.2]:** `2.6–4.4×` holds for 1M (and for `attention+fuse_qkv` / `last:2` on 3M), but **`mlp` on 3M** reduces WAN latency by only **`1.83–1.86×`** (`18.22 → 9.95 s` on GPU), and **`1.60×` on 8M** (`54.79 → 34.33 s`).
- **Trade-off for untied models.** In a model with a separate unembedding matrix (for example, Llama-3-8B has `tie_word_embeddings: false` [B; cite: Llama3-cfg]), `no_lm_head` would give the client that matrix.

#### 7.5.3 Output compaction (opt-in, `--compact`)

- **Problem.** A method-A output ciphertext carries only `S/d_pad` useful values. For 8M, one token needs 775 decrypts and downloads 610.5 MB, while uploading 51.4 MB [M/D].
- **What the server does** (`fhe/matvec.py::PackedLinear._compact`):
  1. Run the normal method-A multiply and rotate-and-sum for each chunk. Row j is at slot `j·d_pad`.
  2. Multiply each chunk by one shared 0/1 mask that keeps slots `j·d_pad`. This uses the **second level**, which the depth-2 parameters already had. One mask serves every chunk, because the unused rows of the last chunk are already zero.
  3. Merge up to `d_pad` masked chunks with a rotate-and-add tree. Merge level L rotates the odd partner *right* by 2^L, so chunk c lands at slot `j·d_pad + c`. n chunks need n − 1 rotations.
  4. Add one bias plaintext per merged ciphertext, instead of one per chunk.
  - The client reads chunk c from ciphertext `c // d_pad`, at offset `c % d_pad` with stride `d_pad` (`LayerSpec.compact`, `LayerSpec.n_outputs`, `unpack_output`).
  - It needs right-rotation keys (−1, −2, …), so `create(compact_outputs=True)` makes 26 keys instead of 13. The default key setup is unchanged.
  - On HEonGPU, `add` rescales one operand in place when the other is already rescaled, which keeps lazy rescaling valid.
- **Cost per layer.** +(n_chunks − groups) rotations, +n_chunks `mul_plain`, +(n_chunks − groups) adds. Downloads and decrypts fall from `n_chunks` to `ceil(n_chunks / d_pad)`. A compacted ciphertext has used both levels, so it is smaller: **525,501 B instead of 787,743 B** [M].
- **Effect** [M] (`results/compaction.md`; LAN/WAN [E]):

  | Backend, model, policy | Compact | Decrypts | Rotations | `mul_plain` | Down MB | Up MB | Warm s | LAN s | WAN s |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | HEonGPU 1M `all` | no | 71 | 479 | 512 | 55.9 | 51.4 | 0.037 | 0.921 | 10.10 |
  | HEonGPU 1M `all` | yes | 55 | 495 | 576 | 30.7 | 51.4 | 0.038 | 0.720 | 8.08 |
  | HEonGPU 3M `all` | no | 199 | 1,599 | 1,088 | 156.8 | 51.4 | 0.096 | 1.786 | 18.22 |
  | HEonGPU 3M `all` | yes | 55 | 1,743 | 1,280 | 30.7 | 51.4 | 0.097 | 0.779 | 8.14 |
  | HEonGPU 8M `all` | no | 775 | 6,911 | 2,560 | 610.5 | 51.4 | 0.364 | 5.684 | 54.79 |
  | HEonGPU 8M `all` | yes | 55 | 7,631 | 3,328 | 30.7 | 51.4 | 0.368 | 1.050 | 8.41 |
  | HEonGPU 8M `no_lm_head+fuse_qkv` | yes | 48 | 7,376 | 1,536 | 25.2 | 33.6 | 0.346 | 0.833 | 6.01 |
  | DESILO 8M `all` | no | 775 | 6,911 | 2,560 | 610.5 | 51.4 | 2.773 | 8.093 | 57.20 |
  | DESILO 8M `all` | yes | 55 | 7,631 | 3,328 | 30.7 | 51.4 | 1.646 | 2.328 | 9.69 |
  | OpenFHE 1M `all` | no | 71 | 479 | 512 | 55.9 | 51.4 | 2.191 | 3.074 | 12.25 |
  | OpenFHE 1M `all` | yes | 55 | 495 | 576 | 30.7 | 51.4 | 2.222 | 2.904 | 10.27 |
  | HEonGPU 33M `no_lm_head+fuse_qkv` | no | 3,076 | 37,884 | 7,168 | 2,423.1 | 16.8 | 1.849 | 21.38 | 197.5 |
  | HEonGPU 33M `no_lm_head+fuse_qkv` | yes | 24 | 40,936 | 10,240 | 13.7 | 16.8 | 1.861 | 2.11 | 4.78 |
  | HEonGPU 33M `all+fuse_qkv` | no | 3,083 | 38,907 | 14,336 | 2,428.6 | 17.8 | 2.488 | 22.07 | 198.7 |
  | HEonGPU 33M `all+fuse_qkv` | yes | 31 | 41,959 | 17,408 | 19.2 | 17.8 | 1.926 | 2.23 | 5.40 |

  - Under `all`, every 1M/3M/8M model needs 55 decrypts after compaction: 48 compacted method-A outputs plus the 7 dense `lm_head` chunks. The download is 30.7 MB, of which `lm_head` is 5.5 MB.
  - Download reduction: 1.8× (1M), 5.1× (3M), 19.9× (8M), 177× (33M `no_lm_head+fuse_qkv`) [D].
  - On localhost the effect depends on the backend (per-chunk merge cost against the decrypt it saves) [M/D]:

    | Backend | Merge cost per chunk (rotate + mask multiply + add) | Decrypt saved per chunk | Localhost effect |
    | --- | ---: | ---: | --- |
    | OpenFHE CPU | 2.7 + 1.1 + 0.06 = 3.9 ms | 4.2 ms | About neutral (1M: +1.4%, within noise) |
    | HEonGPU | 0.050 + 0.006 + 0.006 = 0.062 ms | 0.046 ms | About +1% (8M: 0.364 → 0.368 s) |
    | DESILO | 0.155 + 0.055 + 0.012 = 0.22 ms | 1.4 ms (CPU decode) | **−41%** (8M: 2.77 → 1.65 s) |

  - On any network, compaction wins on every backend. Each removed ciphertext saves 0.79 MB: 6.3 ms on the LAN model and 63 ms on the WAN model [D]. That is 100× the HEonGPU merge cost.
- **Trade-offs.**
  - It uses the last level. A server-side operation after a compacted layer would need depth 3 or a round trip.
  - It doubles the rotation key set (≈ 27 → 54 MB [E]).
  - It raises the HEonGPU matvec error slightly: largest test error 3.2e-7 for 256 × 1,024, against a 1e-6 tolerance. End-to-end logits on HEonGPU 1M: 1.4e-4 (prompt) and 2.0e-4 (decode), against 1.7e-4 and 2.0e-4 without compaction [M].
  - Method-B layers (`lm_head`, and `c_fc` in 33M) are not compacted, because they are already dense.
  - **Side benefit [D]:** the mask zeroes method A's partial-sum slots, so the client no longer sees partial sums of weight rows (§4.11).
- **Unexplained observation (flag for the report).** For 33M `all+fuse_qkv`, compaction *lowered* the localhost time from 2.488 to 1.926 s (prefill 9.93 → 7.46 s). For `no_lm_head+fuse_qkv` it did not (1.849 → 1.861 s). The difference between the two uncompacted runs (0.64 s) is much larger than `lm_head` should cost: about 1,023 rotations + 7,168 multiplies + 7,168 adds ≈ 0.13 s at HEonGPU op costs [E]. A plausible cause is device memory pressure in the uncompacted `all` run: 16,260 plaintexts plus 3,083 output ciphertexts per token in a 20 GiB pool. This was **not investigated**.

> **[Review correction — §7.5.3]:**
> - **Rotation keys:** Actual OpenFHE serialized size goes from **`40.91 → 78.67 MB`** (13 → 25 unique keys, since `+4096 ≡ −4096 mod 8192`), not `27 → 54 MB` (see §4.14 correction).
> - **Net `add` count:** `+(n_chunks − groups)` counts ciphertext-ciphertext merges in `_compact`; on biased layers, `-(n_chunks − groups)` fewer bias `add_plain` calls cancel them so total `counters['add']` is unchanged (see §6.2 correction).
> - **33M `lm_head` adds:** Method B performs `chunks × (d_pad − 1) = 7 × 1,023 =` **`7,161` adds** (`lm_head` has no bias), not `7,168` (modeled cost remains `~0.13 s`).
- **Tests.** `tests/test_matvec.py::test_compact_outputs*` checks results *and exact counts* on mock, OpenFHE, HEonGPU and DESILO, including the shape (12,000 × 2): three chunks with `d_pad = 2`, so more chunks than `d_pad`, which gives two merged ciphertexts. Mock tests with 8 slots cover partial last groups. `compare.py --compact` passes on HEonGPU (1M, 3M) and DESILO (1M).

### 7.6 The network model, and how the bottleneck moves

**Model** (`scripts/bench_split.py`) [E]:

latency per token = warm compute (measured) + round trips × RTT + (bytes up + bytes down) / bandwidth

| Profile | RTT | Bandwidth |
| --- | ---: | ---: |
| localhost | 0 | ∞ |
| LAN | 0.5 ms | 1 Gbit/s (125 MB/s) |
| WAN | 30 ms | 100 Mbit/s (12.5 MB/s) |

Bytes are ciphertext counts × OpenFHE serialized sizes (1,049,681 B up; 787,743 B down; 525,501 B for compacted outputs). They are **not** measured HEonGPU or DESILO wire bytes. HEonGPU's own serialized fresh ciphertext is 786,483 B, so its real traffic would be lower. The model assumes no overlap between compute and transfer, which is conservative.

**Share of latency due to the network** [D from `report/split.md`]:

| Configuration | LAN network share | WAN network share |
| --- | ---: | ---: |
| OpenFHE CPU 1M `all` | 28.9% | 82.3% |
| HEonGPU 1M `all` | 95.9% | 99.6% |
| HEonGPU 3M `all` | 94.6% | 99.5% |

**Anatomy of one 8M WAN token** [D]:

| Item | `all` | `all+fuse_qkv+compact` |
| --- | ---: | ---: |
| Compute | 0.36 s | 0.36 s |
| RTT (round trips × 30 ms) | 1.47 s (49) | 0.99 s (33) |
| Transfer (MB / 12.5 MB/s) | 52.96 s (661.9 MB) | 5.23 s (65.3 MB) |
| **Total** | **54.79 s** | **6.58 s** |

> **[Review correction — §7.6 rounding]:** `34.64 + 30.74 = 65.38 MB`, which rounds to **`65.4 MB`** (not `65.3 MB`; transfer time `5.23 s` and total `6.58 s` are unchanged).

**What dominates after compaction.** Under 8M `all` with compaction, the upload (51.4 MB) is 62.6% of the remaining traffic [D]. The upload is the next thing to attack (§8.3).

**Conclusion for the report.** On the CPU, compute and network matter about equally on a LAN. Once the GPU makes compute about 65× cheaper, the protocol becomes network-bound. From then on, *bytes and round trips are the cost metric*, not FLOPs. QKV fusion (round trips, upload) and compaction (download) were built for this reason.

### 7.7 Memory engineering

| Item | 1M | 3M | 8M | 33M (`all+fuse_qkv`) | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Encoded plaintexts at setup | 552 | 1,232 | 3,136 | 16,260 | [M] |
| …with compaction (`all`) | — | — | 2,632 | 14,368 | [M] |
| Plaintext bytes at 575,616 B (OpenFHE RSS calibration) | 318 MB | 709 MB | 1.81 GB | 9.36 GB | [D] |
| Plaintext bytes at 393,257 B (HEonGPU serialized) | 217 MB | 485 MB | 1.23 GB | 6.39 GB | [D] |
| float32 linear weights (block + `lm_head`) | 14.5 MB | 32.0 MB | 76.7 MB | 267.7 MB | [D] |
| Device memory growth after load, HEonGPU | 1,646 MiB | 1,646 MiB | — | about 11 GB | [M] (includes 1 GiB pool and CUDA context) |
| Device memory growth after load, DESILO light | 556 MiB | 588 MiB | — | — | [M] |
| Peak process RSS, OpenFHE CPU | — | 1,425 MiB (with the plaintext reference model loaded) | — | — | [M] `RESULTS.md` |

Memory decisions:

- **Method B cap of 4 GiB per layer** (`MEMORY_CAP`). It stops the cost model from choosing B where its `chunks × d_pad` plaintexts would exhaust RAM. For 8M `c_proj`, B would need 1,024 plaintexts (0.55 GiB). That is under the cap, but B loses on cost anyway. Phase 4(b) for LFM2.5-350M was skipped if it needed more than 8 GB of plaintexts. It needed 4.42 GB (decimal), so it ran [M].
- **Light plaintexts (DESILO)**: 10× smaller weights (§7.4.5).
- **One live rotation in method B** (§7.2.4).
- **Compaction** reduces bias plaintexts (one per merged group): 3,136 → 2,632 for 8M.

> **[Review correction — §7.7 compaction plaintext counts]:** Compaction also adds **one mask plaintext per compacted Method-A layer** (+48 for 1M/3M/8M, +20 for 33M), and the 1M and 3M counts *were* measured in `results/compaction/split_gpu_{1M,3M}_compact.json` (so those `—` cells can be filled in):
> - **1M `all`:** `552 →` **`584`** (**+32**, because +48 masks exceed −16 saved biases).
> - **3M `all`:** `1,232 →` **`1,160`** (−72: +48 masks, −120 biases).
> - **8M `all`:** `3,136 → 2,632` (−504: +48 masks, −552 biases).
> - **33M `all+fuse_qkv`:** `16,260 → 14,368` (−1,892: +20 masks, −1,912 biases).
- **The `no_lm_head` policy** removes 448–7,168 plaintexts (the 33M `lm_head` alone is 7,168 plaintexts, about 2.8 GB at 393 KB each [D]).

### 7.8 Accuracy cost of each speed decision

| Decision | Accuracy effect | Evidence |
| --- | --- | --- |
| 40-bit scale (not lower) | Per-layer error about 1e-8, below float32 rounding | [M] precision table; [E] 30/35-bit projection in §7.1.2 |
| Method B instead of A | No worse: isolated relative L2 error 6.8e-8 to 1.3e-7 for `lm_head` | [M] layer trace |
| HEonGPU instead of OpenFHE | About 4–5× larger logit error: 1.7e-4–2.1e-4 vs 4e-5. Matvec error about 1e-7 vs about 1e-8. Key-switching primes and noise sampling are library defaults that were not compared. | [M] `report/gpu.md` |
| Lazy rescaling | Same order as eager | [M] |
| Compaction | Matvec error up to 3.2e-7 (tolerance 1e-6). End-to-end logits unchanged in order. | [M] |
| DESILO (larger modulus preset) | 5.0e-5 / 5.5e-5 max logit error, close to OpenFHE | [M] |
| All of the above | **Every** measured step remained certified (max err/(gap/2) ≤ 9.7e-3, a margin of more than 100×) | [M] §5.4 |

> **[Review correction — §7.8 "HEonGPU instead of OpenFHE" row]:** `1.7e-4–2.1e-4 vs 4e-5` compares HEonGPU **1M** against OpenFHE **3M**. Comparing the same model in `results/verification_*.md`: on **1M**, OpenFHE is `6.4e-5` (vs HF) / `4.8e-5` (vs NumPy) vs HEonGPU `2.0e-4` / `2.1e-4` (**3.1× / 4.4×**); on **3M**, OpenFHE is `4.8e-5` / `1.9e-5` vs HEonGPU `1.1e-4` / `1.1e-4` (**2.3× / 5.7×**); on **8M**, HEonGPU max error is `5.3e-5`.

The speed decisions cost accuracy only on HEonGPU, and the certified-margin verification shows the cost is harmless at these model sizes. The lesson for the report: a faster backend must be re-verified, not assumed equivalent, even at the "same" nominal parameters.

### 7.9 Cumulative effect (waterfall)

**TinyStories-3M, warm token** [M unless marked]:

| Step | Localhost s/token | Modeled WAN s/token | Source |
| --- | ---: | ---: | --- |
| OpenFHE, method A everywhere (hypothetical) | about 23.4 | — | [E] §7.2.2 |
| OpenFHE, cost-model A/B, 4 threads | 6.62 | — | `results/gpu_3M.md` |
| OpenFHE, 8 threads (Phase 3 baseline) | 5.94 | 23.7 (Phase 0 estimate) | `RESULTS.md`, `report/split.md` [E] |
| HEonGPU, eager rescale | 0.110 | — | `results/gpu_3M.md` |
| HEonGPU, lazy rescale (`all`) | 0.096 | 18.22 | `results/split_gpu_3M.md` |
| + QKV fusion | 0.093 | 16.40 | same |
| + `lm_head` on the client | 0.084 | 15.83 | same |
| + output compaction | 0.085 | 5.75 | `results/compaction.md` |

From the CPU baseline to the best GPU configuration: about 70× on localhost [D]. Then about 3.2× on the modeled WAN, from 18.22 to 5.75 s [E].

**TinyStories-8M** [M/E]: cost-model CPU estimate 17.6 s server-only per token (not run) → HEonGPU `all` 0.364 s (WAN 54.8 s) → `all+fuse_qkv+compact` 0.364 s (WAN 6.58 s) → `no_lm_head+fuse_qkv+compact` 0.346 s (WAN 6.01 s).

**TinyStories-33M** [M/E]: cost-model CPU estimate about 89–99 s server-only per token [E: 37,884–38,907 rotations × 2.1373 ms + 7,168–14,336 multiplies × 1.1188 ms] → HEonGPU `no_lm_head+fuse_qkv` 1.849 s (WAN 197.5 s) → + compaction 1.861 s (WAN 4.78 s). 33M became practical only after the GPU and compaction work.

### 7.10 Scaling with model size

| Model | Hidden | Rotations/token | `mul_plain`/token | Decrypts/token (no compaction → compaction) | HEonGPU warm s | Plaintext s | Slowdown vs plaintext [D] | Down MB/token (no compaction → compaction) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 1M (`all`) | 64 | 479 | 512 | 71 → 55 | 0.037 | 0.0013 | 29× | 55.9 → 30.7 |
| 3M (`all`) | 128 | 1,599 | 1,088 | 199 → 55 | 0.096 | 0.0018 | 53× | 156.8 → 30.7 |
| 8M (`all`) | 256 | 6,911 | 2,560 | 775 → 55 | 0.364 | 0.0034 | 107× | 610.5 → 30.7 |
| 33M (`no_lm_head+fuse_qkv`) | 768 | 37,884 | 7,168 | 3,076 → 24 | 1.849 | 0.0100 | 185× | 2,423 → 13.7 |

- **Why rotations grow faster than the parameter count [D].** For a square h × h method-A layer, rotations = (h · d_pad / S) × log2(d_pad) ∝ h² log h. Plaintext cost grows like h². The relative cost of encryption therefore *rises* with model size: the slowdown goes 29× → 53× → 107× → 185×. Each doubling of the hidden size multiplies rotations by about 3.3–4.3×.
- **Downloads without compaction grow like h² / S** (sparse method-A outputs). With compaction they are nearly constant (one ciphertext per layer, while `n_chunks ≤ d_pad`).
- **The upload is constant per call** (one ciphertext). It stops being constant only if `d_pad > 8,192`, which no TinyStories layer reaches.
- **Extrapolation warning.** Bigger models also hit memory limits (plaintexts grow like the weights × about 22) and `d_pad` limits: a layer with `d_in > 8,192` would not fit one ciphertext with this packing. The code rejects it (`padded input dimension must divide the slot count`).

### 7.11 Measurement methodology (how the numbers were made trustworthy)

- **Scripts write every number.** `RESULTS.md` and `results/` are written only by scripts, and each section names its command. This is a binding rule from the plan ("No invented numbers").
- **Gates print PASS or FAIL** (Gate 0 smoke test, Gate 1 pytest, Gate 2 equivalence, Gate 3 benchmark).
- **Warm vs prefill are reported separately.** The first emission includes the prompt. "Warm" means the mean over cached decode tokens.
- **Timers.** The client times encrypt, server and decrypt with `perf_counter`. "Other" is the emission wall time minus those parts.
- **GPU timing.** Operation medians call `synchronize()` before stopping the clock. `bench_gpu.py` also runs a *synced pass* that synchronizes after every encrypt and server call to attribute time to each party. The free-running pass gives the headline warm time.
  - **Caveat found while drafting [D]:** `bench_split.py` does **not** synchronize, so on the GPU its server/decrypt split is unreliable. Kernels run asynchronously, and decrypt blocks until queued server work is done. Example: HEonGPU 8M, decrypt per call appears to be 0.136 ms without compaction but 1.34 ms with compaction. That is an attribution artifact, not a slower decrypt. Only the *total* warm time from `bench_split.py` should be quoted for GPU runs.
- **Isolation.** `bench_gpu.py` runs each variant in its own child process, with its own CUDA context, OpenMP pool and memory reading.
- **Load recorded.** The 1-minute load average is recorded at the start of each GPU variant. A run at load 21 (31 s/token for 3M) was discarded.
- **Counts are exact and asserted.** Rotations, multiplies, encryptions and decryptions per call are checked against the cost model in the tests. Mock counts are asserted equal to OpenFHE counts in the prefill experiment.
- **Repeatability of errors.** CKKS noise is random. Two runs of the same float64 comparison gave 1.4e-5 and 2.3e-5 [M].

> **[Review correction — §7.11 provenance]:** Only the `2.25e-5` (`2.3e-5`) run is saved in `results/ckks_analysis.md` and `results/ckks_part_error.md`; `1.4e-5` appears only in `report/ckks_vs_plaintext.md` prose from an earlier overwritten run with no saved result artifact.

---

## 8. Negative results, rejected designs, and future engineering

### 8.1 Tried or analyzed, and rejected

| Idea | Result | Why it was rejected | Source |
| --- | --- | --- | --- |
| Server-side GELU (Chebyshev, Paterson–Stockmeyer [cite: PS73]) | Accurate at degree 31, but depth 7 forces N = 2^15. It fails outside the interval (errors > 10^3 at ±0.5 past the edge for degree 59; `RuntimeError` at ±5–6). | Slower, larger keys, fragile on unseen inputs | `results/server_nonlinear.md` Exp. 1 |
| Fused MLP on the server (BSGS `c_fc` → GELU → `c_proj`, 1 round trip) | 5.1–7.8× slower than 2 round trips on a quiet CPU. The wire bytes even *increase* (5.77–6.82 MB vs 5.25 MB). | Pays only if the RTT is above about 430–625 ms | Exp. 2 |
| Server-side LayerNorm | Depth 8–10. Needs per-layer variance intervals (a global interval makes the error 18,200× worse). | Fragile, slow | Exp. 4 |
| Server-side softmax | Depth 15, N = 2^16, 1.5–2.6 s per head. **Breaks** on block 2 (scores to −216; needs a homomorphic max [cite: CKK20] and bootstrapping [cite: CKKSBoot18]). | Infeasible without bootstrapping | Exp. 3b |
| Server-side q·Kᵀ (ct × ct) | Works (about 1e-8). Per-token KV cache grows linearly in T (53.9 → 218 ms for T = 4 → 16). SIMD column packing stays flat (13 ms). | Saves no round trip (softmax must follow on the client) | Exp. 3a |
| Chaining 2 linear layers on the server without a round trip | Wrong answer (error 1.8 vs values up to 1.89) because of the layout mismatch. Method B plus a 7-step layout repair works for 2 layers; a 3rd fails to decrypt. | A transformer has nonlinear steps between linear layers anyway | `results/ckks_analysis.md` §2 |
| Packing several prompt positions per ciphertext | 1.16× server speedup for 1M (only the 64 × 64 layers have room), **1.00×** for 3M | The weights already fill the slots | `results/ckks_analysis.md` §4, `report/split.md` §3 |
| Position-in-slot layout (feature i of all positions in ciphertext i) | 128 positions in 3.20 s with 0 rotations, vs 14.4 ms per position with method A; break-even about 222 positions [E] | Helps only long prefill; needs one ciphertext per feature | `results/ckks_analysis.md` §4 |
| Hoisted rotations [cite: HS18] (HEonGPU `rotate_hoisted`, DESILO `rotate_many`) | 1.6× faster for 6 rotations of the same ciphertext in isolation (0.159 vs 0.248 ms; 0.52 vs 0.89 ms) | The current packings cannot use them: method A rotates a *new* ciphertext at each step; method B rotates by 1 in a chain | `results/gpu_1M.md` |
| DESILO stacked chunks (one call on 7 stacked units) | 0.76 ms vs 0.35 ms for 7 separate calls (compact level 1) | The GPU is already busy, so fewer launches do not help | `results/gpu_1M.md` |
| Threads for DESILO decode | 11.67 ms with 7 threads vs 11.50 ms for 7 serial calls | The library serializes decode | `results/gpu_1M.md` |
| Client-side ciphertext cache for q/k/v | Would save encryptions only | Round trips and upload unchanged; superseded by `linear_many` | `report/split.md` §3 |
| Re-encoding weights per call | 6.8–7× slower multiply | Always cache (plan pitfall) | `results/gpu_1M.md` |
| Eager rescale on HEonGPU | 1.15–1.17× slower per token | Replaced by lazy rescale | `results/gpu_*.md` |
| DESILO `decode_to_pytorch_tensor` (decode on the GPU) | Not tried | Needs a CUDA PyTorch build; the project keeps the CPU wheel | `report/gpu.md` |

> **[Review correction — §8.1 table]:**
> - **Fused MLP:** Same degree-7 vs degree-15–31 mismatch as §4.6 — `5.1–7.8×` (degrees 7–31) corresponds to break-even RTT **`378–625 ms`**, whereas `430–625 ms` is for degrees 15–31 (`5.7–7.8×`).
> - **Server-side softmax:** `1.5–2.6 s` per head was measured on a **heavily loaded CPU** (load ~26), unlike the quiet-CPU numbers in the Fused MLP and `q·Kᵀ` rows.
> - **Hoisted rotations:** `0.159 vs 0.248 ms` mixes sources — `results/gpu_1M.md` (cited in the Source column) gives `0.1589 vs 0.2469 ms` (`0.247 ms`); `0.2480 ms` is from `results/gpu_3M.md`.

### 8.2 Knobs not explored

- **N = 2^13** (§7.1.2): a possible ~2× per-operation saving if the chain fits the 128-bit bound. Half the slots.

> **[Review correction — §8.2]:** Tested directly in OpenFHE 1.6.1.0.24.4: `N = 2^13` does **not** fit the 128-bit classical bound for this modulus chain (rejected even at `DEPTH=1`; see §7.1.2 correction).
- **Scale 35 bits** with a shorter modulus chain: smaller ciphertexts. Accuracy is projected to be borderline for near-ties [E].
- **A GPU-calibrated cost model**: calibrate `ROT_MS` and `MULT_MS` per backend instead of using the CPU numbers. It would change only the 33M `c_proj` choice, and only marginally [E].
- **Equal-parameter noise comparison** of HEonGPU and OpenFHE (key-switching primes, noise distribution).

### 8.3 Future engineering, with expected effects

| Idea | Expected effect | Risk / cost | Status |
| --- | --- | --- | --- |
| Baby-step giant-step method B with hoisted baby steps [cite: HS18, BMTH21] | Method B rotations from `d_pad − 1` to about 2√d_pad (e.g. 255 → about 30 for 8M `lm_head`); hoisting measured 1.6× on 6 rotations | More rotation keys; plaintexts must be pre-rotated | Not built. The fused-MLP prototype already used BSGS (`b = g = 8`, 14 rotations instead of 63). |
| Fused rotate-and-sum for method A | Fewer kernel launches | HEonGPU's `sum_slots`/`inner_product` sum *all* slots; method A needs partial sums over `d_pad` slots | Not built |
| Several CUDA streams per layer | Overlap the independent output chunks of a layer (8M `c_fc`: 32 chunks) | Stream management; HEonGPU takes a stream argument in every call | Not built |
| Pipelining transfer and compute | Overlap the download of chunk i with the compute of chunk i + 1. The network model currently assumes no overlap. | Needs a real network stack | Not built |
| Seeded or symmetric-key encryption for uploads | Roughly halves the upload [B; cite: SEAL. SEAL documents that symmetric-key ciphertexts have "half of the ciphertext data … pseudo-random and can be generated from a seed, reducing the size … by nearly 50%". The client holds the secret key, so it can use symmetric-key encryption] | Library support | Not measured |
| Encrypt inputs at a lower level | A layer without compaction needs 1 level, so a level-1 fresh ciphertext (787,743 B instead of 1,049,681 B) would cut the upload by about 25% [E] | Must keep the level needed for compaction | Not measured |
| Mod-switch outputs to the lowest decryptable level before download | Uncompacted outputs 787,743 → 525,501 B (−33%) [E] | Level-3 ciphertexts do not decrypt [M], so level 2 is the floor | Not measured |
| Measure real serialized bytes on GPU backends | HEonGPU's fresh ciphertext is 786,483 B vs OpenFHE 1,049,681 B, so the true traffic is likely lower than modeled | — | Not measured |
| Pad or constant-rate scheduling to hide metadata | Hides the prompt length and the token count | Wasted compute and traffic | Not built |
| Output masking / secret sharing for model privacy | Protects the weights from the client | Requires MPC for the nonlinear layers; large cost [B; cite: GAZELLE18, BOLT24, BumbleBee25] | Out of scope |

---

## 9. Pruning plan and suggested outline for the final report

Suggested final structure (about 8–12 pages):

1. **Introduction:** a standard server sees everything; the goal is input and output privacy with server-held weights.
2. **System:** parties, protocol, parameters (§2, compressed; one diagram).
3. **Secure inference: differences from a standard server** (§3.3 table + the summary matrix §4.15 + the leakage table from §4.9 + threat model §5.1–5.3). Keep 4.1, 4.3, 4.4, 4.6, 4.7, 4.8 as short paragraphs. Fold 4.2, 4.5, 4.10–4.14 into the matrix and the limitations.
4. **Correctness:** the certified-argmax argument + the results table (§5.4), and the error attribution (§4.10 table).
5. **Inference engineering:** cost anatomy (§6.1 table + §6.3 breakdowns), then the decisions as one table (decision | effect | trade-off), with 3–4 highlighted in prose: method A/B + cost model, the GPU + lazy rescale, `no_lm_head` + QKV fusion, compaction. Then the waterfall (§7.9) and the network shift (§7.6).
6. **Negative results** (§8.1 as a compact table).
7. **Limitations and future work** (§5.3 + §8.3).

Figures worth making:

- F1: the protocol sequence diagram (§2.2).
- F2: the per-token time breakdown, CPU vs GPU (stacked bars, §6.3).
- F3: the waterfall for 3M (log scale, localhost and WAN, §7.9).
- F4: traffic per token vs model size, with and without compaction (log scale, §7.10).
- F5: the method A vs method B slot layouts (worked example: 4 × 2 matrix, 8 slots, from `PLAN.md`).
- F6: the measured GPU ms per rotation converging to 0.050 ms (§6.3).

Candidates to cut first: §5.5 (keep 3–4 rows), §5.6 (keep as a short paragraph), §7.3.4 (threads), §7.4.3–7.4.6 (merge into one "GPU backend engineering" paragraph), §7.11 (move to an appendix), and [B] material that is not central to the argument.

**Claims that must keep their qualifiers in the final report:**

- "Traffic" means modeled from OpenFHE serialized sizes, not measured on the wire.
- "WAN/LAN latency" is modeled, not measured.
- 8M and 33M CPU numbers are cost-model estimates. These models were never run on the CPU.
- The integrity mechanisms are mock-backend proofs of concept.
- The large-model comparison point is "Odin" in the current arXiv version (`PLAN.md` says "Themis"). Cite it as [cite: Odin26].
- The server-side nonlinear results come from stand-alone experiments, on one block or one head, mostly on a loaded CPU.
- The 33M `all+fuse_qkv` localhost anomaly is unexplained.

---

## Appendix A. Reproduction commands

```sh
# environment
uv sync --locked                 # CPU (OpenFHE)
uv sync --locked --extra gpu     # + HEonGPU, DESILO

# calibration and gates
uv run --locked python scripts/phase0_smoke.py
uv run --locked python scripts/compare.py --backend openfhe
uv run --locked python scripts/write_results.py
uv run --locked pytest -q tests

# GPU benchmarks
uv run --locked --extra gpu python scripts/bench_gpu.py --model 1M
uv run --locked --extra gpu python scripts/bench_gpu.py --model 3M

# split / fusion / compaction
uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M \
    --policies all,attention,mlp,lm_head,no_lm_head,all+fuse_qkv --tokens 5
uv run --locked --extra gpu python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-8M \
    --policies all,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --out-dir results/compaction [--compact]
uv run --locked python scripts/compaction_report.py

# verification
uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-3M --tokens 20

# CKKS analysis and server-side nonlinear prototypes
uv run --locked python -m experiments.ckks_report
uv run --locked python -m experiments.server_nonlinear --exp all

# demo
uv run --locked python demo.py --prompt "Once upon a time" --max-new-tokens 10 --server-view
uv run --locked python demo.py --backend gpu --model roneneldan/TinyStories-3M --split no_lm_head --fuse-qkv --compact
```

> **[Review correction — Appendix A]:**
> - The GPU demo command and the GPU `scripts/verify.py` command require `--extra gpu` (i.e., `uv run --locked --extra gpu python ...`) to include `heongpu`/`desilofhe`.
> - The OpenFHE `bench_split.py` command that generated `results/split_openfhe_1M.md` also included `no_lm_head+fuse_qkv` in `--policies`.

## Appendix B. Where each part lives in the code

| Concern | File / symbol |
| --- | --- |
| CKKS parameters, thread setup, rotation keys | `fhe/context.py` (`RING_DIM`, `DEPTH`, `SCALE_BITS`, `configure_threads`, `rotation_shifts`, `make_context`) |
| Evaluator/key split, mock and OpenFHE backends | `fhe/backend.py` (`Backend`, `ClientKeys`, `MockBackend`, `OpenFHEBackend`, `_OpenFHEClientKeys`) |
| HEonGPU backend, lazy rescale, plaintext cache, pool | `fhe/gpu_backend.py` (`GPUBackend`, `_Plain`, `POOL_*`) |
| DESILO backend, light plaintexts | `fhe/desilo_backend.py` (`DesiloBackend`, `LIGHT_PLAINTEXT_BOUND`) |
| Packing, cost model, compaction | `fhe/matvec.py` (`layer_choices`, `pack_linear`, `PackedLinear.forward`, `_compact`, `pack_input`, `unpack_output`, `MEMORY_CAP`) |
| Client and server | `fhe/parties.py` (`Server.register_linear`, `linear`, `linear_many`; `Client.encrypted_linear`, `encrypted_linear_many`) |
| Module swap | `model/build.py::build_models`; `model/encrypted_linear.py` |
| Split policies, QKV fusion | `model/split.py` (`classify_linear`, `parse_split_policy`, `FusedLinearGroup`, `FusedEncryptedLinear`) |
| Generation loop, `logits_to_keep` | `model/streaming.py::stream_tokens` |
| Server view (serialized sizes, SHA-256, leak panel) | `model/runtime.py::ObservedServer`; `model/split_view.py` |
| Verification | `verify/reference_gptneo.py`, `verify/compare.py`, `verify/trace.py`, `verify/integrity.py` |
| Benchmarks | `scripts/bench_ops.py`, `scripts/bench_gpu.py`, `scripts/bench_split.py`, `scripts/compaction_report.py`, `scripts/write_results.py` |
| Experiments | `experiments/ckks_*.py`, `experiments/server_nonlinear/*` |

## Appendix C. Number provenance (main headline numbers)

| Number | Value | File |
| --- | --- | --- |
| OpenFHE 3M warm s/token (8 threads) | 5.939 | `RESULTS.md` Phase 3 |
| OpenFHE 3M TTFT | 23.684 s | `RESULTS.md` Phase 3 |
| OpenFHE 1M/3M warm (4 threads) | 2.4106 / 6.6242 | `results/gpu_1M.md`, `results/gpu_3M.md` |
| HEonGPU 1M/3M warm | 0.0380 / 0.0956 | same |
| HEonGPU 8M warm `all` | 0.364 | `results/split_gpu_8M.md` |
| HEonGPU 33M warm | 1.849 / 1.861 (compact) | `results/split_gpu_33M*.md` |
| ROT_MS / MULT_MS | 2.1373 / 1.1188 ms | `RESULTS.md` Phase 0 |
| Ciphertext sizes | 1,049,681 / 787,743 / 525,501 B | `results/ckks_analysis.md` §2 |
| 8M download per token | 610.5 → 30.7 MB | `results/compaction.md` |
| OpenFHE 3M equivalence | 5/5 tokens; 4.33e-5 max logit diff | `RESULTS.md` Phase 2 |
| Error attribution | 5.57e-5 / 2.25e-5 / 4.62e-14 | `results/ckks_analysis.md` §3 |
| Fused MLP slowdown | 5.1–7.8× | `results/server_nonlinear.md` Exp. 2 |

## Appendix D. Glossary

- **CKKS:** an approximate homomorphic encryption scheme for real or complex vectors, based on RLWE.
- **Slot:** one of the N/2 = 8,192 SIMD positions in a CKKS plaintext or ciphertext.
- **Level / depth:** the number of rescales (multiplicative levels) used. Here the budget is 2.
- **Rescale:** dividing by one modulus prime after a multiply. It keeps the scale near Δ and drops one level.
- **Rotation:** a cyclic shift of the slots. It is a Galois automorphism plus key switching with a rotation key.
- **Key switching:** changing which secret key a ciphertext decrypts under, using an evaluation key. It is the expensive part of rotations and relinearization.
- **Relinearization:** key switching after a ct × ct product (3 → 2 ciphertext elements). It is not used in the deployed path.
- **Method A / method B:** the two matrix-vector packings (§7.2).
- **`d_pad`:** `d_in` rounded up to a power of two.
- **Chunk:** one output ciphertext's worth of rows.
- **Compaction:** the server-side merge of sparse method-A outputs (§7.5.3).
- **Warm token / TPOT:** a cached decode token. **TTFT:** time to first token (prefill plus the first token).
- **Round trip:** one encrypt → server → decrypt exchange.
- **Semi-honest:** follows the protocol but tries to learn from what it sees.
- **IND-CPA:** indistinguishability under chosen-plaintext attack. Ciphertexts reveal nothing about their plaintexts to a bounded adversary.

## Appendix E. References

**How to use this list (for the agent that writes the final report).**

- In-text keys look like `[cite: KEY]`. Each one maps to one row below.
- **Status:** ✔ means the title, venue and identifier were checked online while this draft was written (December 2026). ○ means the reference was written from memory. Check every ○ entry before final use. Page numbers were not checked for any entry.
- Where a paper has a peer-reviewed venue, cite the venue. The arXiv, ePrint or DOI identifier is for access.
- "Used in" lists the draft sections that cite the entry, so that unused entries can be dropped after pruning.
- Software (OpenFHE, HEonGPU, DESILO, transformers) should also be cited with the **exact versions** from §0.2.

### E.1 CKKS, lattices and FHE foundations

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| CKKS17 | J. H. Cheon, A. Kim, M. Kim, Y. Song. "Homomorphic Encryption for Arithmetic of Approximate Numbers." ASIACRYPT 2017, LNCS 10624. | ePrint 2016/421 | ○ | §4.3, §5.2 |
| RNSCKKS18 | J. H. Cheon, K. Han, A. Kim, M. Kim, Y. Song. "A Full RNS Variant of Approximate Homomorphic Encryption." SAC 2018, LNCS 11349. | ePrint 2018/931 | ○ | §7.1.2 |
| CKKSBoot18 | J. H. Cheon, K. Han, A. Kim, M. Kim, Y. Song. "Bootstrapping for Approximate Homomorphic Encryption." EUROCRYPT 2018. | ePrint 2018/153 | ○ | §7.1.1, §8.1 |
| LPR10 | V. Lyubashevsky, C. Peikert, O. Regev. "On Ideal Lattices and Learning with Errors over Rings." EUROCRYPT 2010 (journal version: J. ACM 60(6), 2013). | DOI 10.1007/978-3-642-13190-5_1 | ○ | §4.3 |
| Gen09 | C. Gentry. "Fully Homomorphic Encryption Using Ideal Lattices." STOC 2009. (Also: "A Fully Homomorphic Encryption Scheme," PhD thesis, Stanford, 2009. Circular security and circuit privacy are discussed there.) | DOI 10.1145/1536414.1536440 | ○ | §4.3, §4.11, §5.2 |
| GHS12 | C. Gentry, S. Halevi, N. P. Smart. "Fully Homomorphic Encryption with Polylog Overhead." EUROCRYPT 2012. (Slot permutations via Galois automorphisms.) | ePrint 2011/566 | ○ | §6.1 |
| HK20 | K. Han, D. Ki. "Better Bootstrapping for Approximate Homomorphic Encryption." CT-RSA 2020. (Hybrid key switching and its cost.) | ePrint 2019/688 | ○ | §6.1, §7.2.2 |
| KPZ21 | A. Kim, Y. Polyakov, V. Zucca. "Revisiting Homomorphic Encryption Schemes for Finite Fields." ASIACRYPT 2021. (Key-switching variants and costs; used in OpenFHE.) | ePrint 2021/204 | ○ | §6.1, §7.2.2 |
| KPP22 | A. Kim, A. Papadimitriou, Y. Polyakov. "Approximate Homomorphic Encryption with Reduced Approximation Error." CT-RSA 2022, LNCS 13161, pp. 120–144. (Source of OpenFHE's FLEXIBLEAUTO/FLEXIBLEAUTOEXT scaling.) | ePrint 2020/1118 | ✔ | §2.3 |
| BMTH21 | J.-P. Bossuat, C. Mouchet, J. Troncoso-Pastoriza, J.-P. Hubaux. "Efficient Bootstrapping for Approximate Homomorphic Encryption with Non-Sparse Keys." EUROCRYPT 2021. (BSGS and hoisting in CKKS linear transforms.) | ePrint 2020/1203 | ○ | §7.1.1, §8.3 |
| HES18 | M. Albrecht et al. "Homomorphic Encryption Security Standard." HomomorphicEncryption.org, Toronto, November 2018. (Also published as "Homomorphic Encryption Standard," in *Protecting Privacy through Homomorphic Encryption*, Springer 2021.) 128-bit classical bounds: log Q ≤ 218 (N = 2^13), ≤ 438 (N = 2^14). | https://homomorphicencryption.org/standard/ ; ePrint 2019/939 | ✔ (bounds) | §2.3, §4.3, §5.3, §7.1.2 |
| Guide24 | J.-P. Bossuat, R. Cammarota, J. H. Cheon, I. Chillotti, B. R. Curtis, W. Dai, H. Gong, E. Hales, D. Kim, B. Kumara, C. Lee, X. Lu, C. Maple, A. Pedrouzo-Ulloa, R. Player, L. A. Ruiz Lopez, Y. Song, D. Yhee, B. Yildiz. "Security Guidelines for Implementing Homomorphic Encryption." IACR Communications in Cryptology 1(4), 2024. (A general reference for parameter selection, IND-CPA^D and circuit privacy.) | DOI 10.62056/anxra69p1 ; ePrint 2024/463 | ✔ | §2.3, §4.3, §5.2, §7.1.1 |
| LM21 | B. Li, D. Micciancio. "On the Security of Homomorphic Encryption on Approximate Numbers." EUROCRYPT 2021, LNCS 12696. (Passive key-recovery attack on CKKS when decryptions are shared; IND-CPA^D.) | DOI 10.1007/978-3-030-77870-5_23 ; ePrint 2020/1533 | ✔ | §4.3, §5.2 |
| LMSS22 | B. Li, D. Micciancio, M. Schultz, J. Sorrell. "Securing Approximate Homomorphic Encryption Using Differential Privacy." CRYPTO 2022. (Noise flooding for CKKS decryptions.) | ePrint 2022/816 | ○ | §4.11, §5.2 |
| DS16 | L. Ducas, D. Stehlé. "Sanitization of FHE Ciphertexts." EUROCRYPT 2016. (Circuit privacy.) | ePrint 2016/164 | ○ | §4.11 |
| LTV12 | A. López-Alt, E. Tromer, V. Vaikuntanathan. "On-the-Fly Multiparty Computation on the Cloud via Multikey Fully Homomorphic Encryption." STOC 2012. | DOI 10.1145/2213977.2214086 | ○ | §4.13 |
| CDKS19 | H. Chen, W. Dai, M. Kim, Y. Song. "Efficient Multi-Key Homomorphic Encryption with Packed Ciphertexts with Application to Oblivious Neural Network Inference." ACM CCS 2019. | ePrint 2019/524 | ○ | §4.13 |

### E.2 Encrypted linear algebra and polynomial approximation

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| HS14 | S. Halevi, V. Shoup. "Algorithms in HElib." CRYPTO 2014. (The diagonal method for matrix-vector products = our method B.) | ePrint 2014/106 | ○ | §6.1, §7.2.1, §7.2.2 |
| HS18 | S. Halevi, V. Shoup. "Faster Homomorphic Linear Transformations in HElib." CRYPTO 2018. (Hoisting; baby-step giant-step.) | ePrint 2018/244 | ○ | §7.2.5, §8.1, §8.3 |
| GAZELLE18 | C. Juvekar, V. Vaikuntanathan, A. Chandrakasan. "GAZELLE: A Low Latency Framework for Secure Neural Network Inference." USENIX Security 2018. (HE packings for matrix-vector products; hybrid HE + garbled circuits.) | arXiv 1801.05507 | ○ | §4.11, §5.6, §7.2.1, §8.3 |
| PS73 | M. S. Paterson, L. J. Stockmeyer. "On the Number of Nonscalar Multiplications Necessary to Evaluate Polynomials." SIAM J. Computing 2(1), 1973. (The basis of OpenFHE's `EvalChebyshevFunction` depth.) | DOI 10.1137/0202007 | ○ | §4.6, §8.1 |
| CKKLL19 | J. H. Cheon, D. Kim, D. Kim, H. H. Lee, K. Lee. "Numerical Method for Comparison on Homomorphically Encrypted Numbers." ASIACRYPT 2019. (Goldschmidt-style inverse under HE.) | ePrint 2019/417 | ○ | §4.6 |
| CKK20 | J. H. Cheon, D. Kim, D. Kim. "Efficient Homomorphic Comparison Methods with Optimal Complexity." ASIACRYPT 2020. (Homomorphic comparison and max.) | ePrint 2019/1234 | ○ | §4.6, §8.1 |
| Fre79 | R. Freivalds. "Fast Probabilistic Algorithms." MFCS 1979, LNCS 74, pp. 57–69. (Randomized verification of matrix products.) | DOI 10.1007/3-540-09526-8_5 | ○ | §4.12 |

### E.3 FHE libraries and GPU acceleration

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| OpenFHE22 | A. Al Badawi et al. "OpenFHE: Open-Source Fully Homomorphic Encryption Library." WAHC 2022 (co-located with ACM CCS 2022). The software used here is `openfhe` 1.6.1.0.24.4 (Python wheel). | ePrint 2022/915 ; https://github.com/openfheorg/openfhe-python | ✔ | §0.2, §4.3, §4.6, §5.3 |
| OpenFHE-perf | OpenFHE documentation, "Best Performance" (OpenMP parallelization of double-CRT operations over RNS limbs). | https://github.com/openfheorg/openfhe-development/blob/main/docs/static_docs/Best_Performance.md | ✔ | §7.3.4 |
| HEonGPU24 | A. Ş. Özcan, E. Savaş. "HEonGPU: a GPU-based Fully Homomorphic Encryption Library 1.0." IACR ePrint 2024/1543. The software used here is `heongpu` 0.1.0. | ePrint 2024/1543 ; https://github.com/Alisah-Ozcan/HEonGPU | ✔ (title, ePrint) | §0.2 |
| DESILO | DESILO Inc. "DESILO FHE library" documentation. The software used here is `desilofhe-cu132` 2.2.0. (Source for light plaintexts, `compact_level`, and log2(q) = 430 of the `max_level=3` preset.) | https://docs.desilo.ai/ ; https://pypi.org/project/desilofhe/ | ✔ (URLs) | §0.2 |
| Liberate | DESILO. "Liberate.FHE" (open-source GPU FHE library). | https://github.com/Desilo/liberate-fhe | ○ | §7.4.1 |
| FIDES25 | "FIDESlib: A Fully-Fledged Open-Source FHE Library for Efficient CKKS on GPUs." 2025 (IEEE proceedings version exists, IEEE Xplore doc. 11096404). Authors not checked: copy them from arXiv. | arXiv 2507.04775 | ✔ (title, ID) | §7.4.1 |
| Phantom24 | H. Yang, S. Shen, W. Dai, L. Zhou, Z. Liu, Y. Zhao. "Phantom: A CUDA-Accelerated Word-Wise Homomorphic Encryption Library." IEEE Trans. Dependable and Secure Computing 21(5), 2024. | DOI 10.1109/TDSC.2024.3363900 ; ePrint 2023/049 | ✔ | §7.4.1 |
| EasyFHE | Z. Ji et al. "EasyFHE" (GPU CKKS runtime; alpha). Suggested in `PLAN.md`, not used. | https://github.com/jizhuoran/EasyFHE | ○ | §7.4.1 |
| Jung21 | W. Jung, S. Kim, J. H. Ahn, J. H. Cheon, Y. Lee. "Over 100x Faster Bootstrapping in Fully Homomorphic Encryption through Memory-centric Optimization with GPUs." IACR TCHES 2021(4). | ePrint 2021/508 | ○ | §7.4.1 |
| SEAL | Microsoft SEAL (open-source HE library). `native/src/seal/serializable.h` documents that symmetric-key ciphertexts are seeded and about 50% smaller when serialized. | https://github.com/microsoft/SEAL | ✔ (quote) | §8.3 |

### E.4 Private / secure transformer inference

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| Odin26 | Y. Fan, Y. Chen, K. Ye, Z. Ji. "An Open-Source End-to-End FHE Implementation for Privacy-Preserving Llama 3 8B Inference." arXiv:2609.12378v3, October 2026. The system is named **Odin** in the current abstract. `PLAN.md` calls it "Themis". Reports 366.4 s and 58.9 GiB for Llama-3-8B with a 128-token input on one H100 80 GB, and 4.51× faster than THOR. | arXiv 2609.12378 ; DOI 10.48550/arXiv.2609.12378 | ✔ | §5.6, §9 |
| THE-X22 | T. Chen, H. Bao, S. Huang, L. Dong, B. Jiao, D. Jiang, H. Zhou, J. Li, F. Wei. "THE-X: Privacy-Preserving Transformer Inference with Homomorphic Encryption." Findings of ACL 2022. | arXiv 2206.00216 ; ACL Anthology 2022.findings-acl.277 | ✔ | §5.6 |
| NEXUS25 | J. Zhang et al. "Secure Transformer Inference Made Non-interactive." NDSS 2025. (Non-interactive FHE.) | ePrint 2024/136 | ✔ | §5.6 |
| Iron22 | M. Hao, H. Li, H. Chen, P. Xing, G. Xu, T. Zhang. "Iron: Private Inference on Transformers." NeurIPS 2022. (HE + MPC.) Co-author list from memory. | https://proceedings.neurips.cc/paper_files/paper/2022/hash/64e2449d74f84e5b1a5c96ba7b3d308e-Abstract-Conference.html | ✔ (title, venue) | §4.11, §5.6 |
| BOLT24 | Q. Pang, J. Zhu, H. Möllering, W. Zheng, T. Schneider. "BOLT: Privacy-Preserving, Accurate and Efficient Inference for Transformers." IEEE S&P 2024. (HE + MPC.) Co-author list from memory. | ePrint 2023/1893 | ✔ (title, venue, ePrint) | §4.11, §5.6, §8.3 |
| BumbleBee25 | W.-j. Lu et al. "BumbleBee: Secure Two-party Inference Framework for Large Transformers." NDSS 2025. (HE + MPC.) The ePrint number was not confirmed, so use the NDSS page. | https://www.ndss-symposium.org/ndss-paper/bumblebee-secure-two-party-inference-framework-for-large-transformers/ | ✔ (title, venue) | §4.11, §5.6, §8.3 |

### E.5 Attacks: model extraction and serving side channels

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| Tramer16 | F. Tramèr, F. Zhang, A. Juels, M. K. Reiter, T. Ristenpart. "Stealing Machine Learning Models via Prediction APIs." USENIX Security 2016. | arXiv 1609.02943 | ✔ | §4.11 |
| Carlini20 | N. Carlini, M. Jagielski, I. Mironov. "Cryptanalytic Extraction of Neural Network Models." CRYPTO 2020. | arXiv 2003.04884 | ✔ | §4.11 |
| Carlini24 | N. Carlini et al. "Stealing Part of a Production Language Model." ICML 2024. (Recovers the embedding projection layer of production LLMs.) | arXiv 2403.06634 | ✔ | §4.11 |
| Song24 | L. Song, Z. Pang, et al. "The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems." arXiv preprint, 2024. | arXiv 2409.20002 | ✔ | §4.7 |
| Zheng24 | X. Zheng et al. "InputSnatch: Stealing Input in LLM Services via Timing Side-Channel Attacks." arXiv preprint, 2024. | arXiv 2411.18191 | ✔ | §4.7 |
| Gu25 | C. Gu, X. L. Li, R. Kuditipudi, P. Liang, T. Hashimoto. "Auditing Prompt Caching in Language Model APIs." ICML 2025. Co-author list from memory. | arXiv 2502.07776 | ✔ (title, ID) | §4.7 |
| SGX16 | V. Costan, S. Devadas. "Intel SGX Explained." IACR ePrint 2016/086. | ePrint 2016/086 | ○ | §5.6 |
| Foreshadow18 | J. Van Bulck et al. "Foreshadow: Extracting the Keys to the Intel SGX Kingdom with Transient Out-of-Order Execution." USENIX Security 2018. | USENIX Sec '18 proceedings | ○ | §5.6 |
| H100CC | NVIDIA. "NVIDIA H100 Tensor Core GPU Architecture" whitepaper (section on confidential computing), and NVIDIA Confidential Computing documentation. Treat its performance claims as vendor claims. | https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c ; https://docs.nvidia.com/confidential-computing/ | ✔ (URLs) | §5.6 |

### E.6 LLM serving systems

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| Orca22 | G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. "Orca: A Distributed Serving System for Transformer-Based Generative Models." OSDI 2022. (Iteration-level / continuous batching.) | USENIX OSDI '22 proceedings | ○ | §3.2, §4.13, §5.5 |
| vLLM23 | W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. | arXiv 2309.06180 | ○ | §3.2, §3.3, §4.7, §4.13, §5.5 |
| SGLang24 | L. Zheng et al. "SGLang: Efficient Execution of Structured Language Model Programs." NeurIPS 2024. (RadixAttention prefix caching.) | arXiv 2312.07104 | ○ | §3.3, §4.7, §5.5 |
| TGI | Hugging Face. "Text Generation Inference" (serving software). | https://github.com/huggingface/text-generation-inference | ○ | §3.2 |
| FA22 | T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." NeurIPS 2022. | arXiv 2205.14135 | ○ | §3.3, §5.5 |
| SpecDec23 | Y. Leviathan, M. Kalman, Y. Matias. "Fast Inference from Transformers via Speculative Decoding." ICML 2023. | arXiv 2211.17192 | ○ | §5.5 |
| Megatron19 | M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, B. Catanzaro. "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism." arXiv 2019. | arXiv 1909.08053 | ○ | §5.5 |
| DistServe24 | Y. Zhong et al. "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving." OSDI 2024. | arXiv 2401.09670 | ○ | §5.5 |
| LLMint8 | T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale." NeurIPS 2022. | arXiv 2208.07339 | ○ | §5.5 |
| GPTQ | E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." ICLR 2023. | arXiv 2210.17323 | ○ | §5.5 |
| TLS13 | E. Rescorla. "The Transport Layer Security (TLS) Protocol Version 1.3." RFC 8446, IETF, 2018. | RFC 8446 | ○ | §3.2 |

### E.7 Models and ML building blocks

| Key | Reference | Identifier | Status | Used in |
| --- | --- | --- | :---: | --- |
| TinyStories23 | R. Eldan, Y. Li. "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?" arXiv 2023. Checkpoints used: `roneneldan/TinyStories-{1M,3M,8M,33M}` on Hugging Face. | arXiv 2305.07759 | ○ | §1 |
| GPTNeo21 | S. Black, L. Gao, P. Wang, C. Leahy, S. Biderman. "GPT-Neo: Large Scale Autoregressive Language Modeling with Mesh-Tensorflow." Zenodo, 2021. | DOI 10.5281/zenodo.5297715 | ○ | §1 |
| HF20 | T. Wolf et al. "Transformers: State-of-the-Art Natural Language Processing." EMNLP 2020: System Demonstrations. The software used here is `transformers` 5.23.0. | arXiv 1910.03771 | ○ | §0.2, §3.1 |
| GELU16 | D. Hendrycks, K. Gimpel. "Gaussian Error Linear Units (GELUs)." arXiv 2016. | arXiv 1606.08415 | ○ | §4.6 |
| LN16 | J. L. Ba, J. R. Kiros, G. E. Hinton. "Layer Normalization." arXiv 2016. | arXiv 1607.06450 | ○ | §4.6 |
| Llama3 | A. Grattafiori et al. (Llama Team, AI @ Meta). "The Llama 3 Herd of Models." arXiv 2024. | arXiv 2407.21783 | ○ | §2.4 |
| Llama3-cfg | Meta. `Meta-Llama-3-8B` `config.json` on Hugging Face (`tie_word_embeddings: false`, `vocab_size: 128256`, `hidden_size: 4096`). The official repository is gated; the values were checked on a public mirror. | https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/config.json | ✔ (values) | §2.4, §7.5.2 |
| LFM25 | Liquid AI. `LiquidAI/LFM2.5-350M` model card and `config.json` (revision `9921cd4d82c0e3986887aa4b376f9446729ef8a3` was used in Phase 4(b)). | https://huggingface.co/LiquidAI/LFM2.5-350M | ○ | §5.5 |

### E.8 Notes on accuracy of the cited claims

- **HE standard bounds (HES18).** The values 218 (N = 2^13) and 438 (N = 2^14) are the 128-bit *classical* bounds, and they were checked. The draft does not give the post-quantum bounds. If the final report needs them, take them from the standard's tables.
- **"OpenFHE refuses non-compliant parameters" (§4.3)** is from memory. Before stating it, check OpenFHE's parameter-generation code or docs, or soften the claim to "OpenFHE selects parameters for the requested security level."

> **[Review correction — Appendix E.8]:** Now verified directly against OpenFHE 1.6.1.0.24.4 (`ParamsGenCKKSRNSInternal()` throws `RuntimeError` when the requested `RingDim` does not comply with the HE standards recommendation for `HEStd_128_classic`; see §4.3 correction).
- **Odin26 vs `PLAN.md`.** `PLAN.md` calls the system "Themis" and cites arXiv 2609.12378v3. The current arXiv abstract calls it "Odin". Use the arXiv title and the name Odin. A separate THEMIS paper on encrypted transformer inference also appears to exist (IACR ePrint 2026/2264, seen only in a search snippet, not checked). Do not confuse the two.
- **BumbleBee25 ePrint number** was not confirmed. Cite NDSS 2025.
- **FIDES25 authors** were not checked. Copy them from the arXiv page.
- **The DESILO preset value log2(q) = 430** comes from DESILO's documentation, as recorded in `results/gpu_*.md`. It was not checked again here.
