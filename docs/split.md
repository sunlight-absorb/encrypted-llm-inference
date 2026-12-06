# Configurable Client/Server Split, QKV Fusion, and Traffic Analysis

This document analyzes how choosing which linear layers run encrypted on the server (CKKS via OpenFHE) versus plaintext on the client affects compute latency, ciphertext traffic, modeled network latency, and privacy on `roneneldan/TinyStories-1M` and `roneneldan/TinyStories-3M` (8-block GPT-Neo models, 49 `nn.Linear` layers each).

## 1. Split Policies and Usage

Every `nn.Linear` in GPT-Neo is classified in `model/split.py` by functional role (`q`, `k`, `v`, `attn_out`, `mlp_in`, `mlp_out`, `lm_head`) and transformer block index (`0..7`, or `None` for `lm_head`). Layers excluded by a policy stay as their original PyTorch `nn.Linear` modules and execute in plaintext on the client.

Built-in presets and custom selectors:
- `all` (default): encrypt all 49 linear layers.
- `none`: encrypt 0 layers (all 49 run plaintext on the client).
- `attention`: encrypt `q`, `k`, `v`, `attn_out` across all blocks (32 layers).
- `mlp`: encrypt `mlp_in` (`c_fc`) and `mlp_out` (`c_proj`) across all blocks (16 layers).
- `lm_head`: encrypt only `lm_head` (1 layer).
- `no_lm_head`: encrypt all 48 transformer block linear layers; keep `lm_head` on the client.
- `first:K` / `last:K`: encrypt all 6 linear layers in the first or last `K` transformer blocks (`6*K` layers; `lm_head` stays on the client).
- Custom comma-separated roles: e.g. `q,k,v`, `q,lm_head`, `mlp_in,attn_out`.
- QKV fusion: enable with `--fuse-qkv` or append `+fuse_qkv` (e.g. `all+fuse_qkv`, `attention+fuse_qkv`).

CLI examples:
```sh
uv run --locked python demo.py --backend mock --split attention --max-new-tokens 3
uv run --locked python demo.py --backend openfhe --model roneneldan/TinyStories-1M --split no_lm_head --fuse-qkv --max-new-tokens 5
uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M --policies all,attention,mlp,lm_head,no_lm_head,all+fuse_qkv --tokens 5
```

## 2. Per-Role Cost Breakdown Under CKKS

CKKS parameters (from `fhe/context.py`, fixed across runs): ring dimension $N = 2^{14} = 16{,}384$, $S = 8{,}192$ SIMD slots, multiplicative depth 2, 40-bit scale, 128-bit security (`HEStd_128_classic`).

Two matrix-vector packing layouts (`fhe/matvec.py`) are chosen automatically per layer from the Phase 0 cost model (`ROT_MS = 2.1373 ms`, `MULT_MS = 1.1188 ms`, 575,616 B per encoded plaintext, 4 GiB method-B cap):
- **Method A (replicated rows + log-rotation sum):** packs $\text{rows} = S / d_{\text{pad}}$ output rows per ciphertext. Uses $\lceil d_{\text{out}} / \text{rows} \rceil$ chunks, $\log_2(d_{\text{pad}})$ rotations and 1 plaintext multiply per chunk. Best when $d_{\text{out}}$ is small relative to $S$.
- **Method B (diagonal / BSGS-free rotation method):** packs $S$ output rows per ciphertext across $\lceil d_{\text{out}} / S \rceil$ chunks. Uses $d_{\text{pad}} - 1$ shared input rotations (reused across all chunks) and $\text{chunks} \cdot d_{\text{pad}}$ plaintext multiplies. Wins dramatically when $d_{\text{out}} \gg S$.

Measured OpenFHE serialized ciphertext sizes (`openfhe.Serialize(..., BINARY)`):
- **Uploaded input ciphertext** (fresh, depth 2): **1,049,681 B** (~1.05 MB)
- **Downloaded output ciphertext** (level 1, after 1 plaintext multiply; identical for Method A and B, with or without bias): **787,743 B** (~0.79 MB) per chunk

### Per-role cost per warm token (deterministic counts + Phase 0 estimated server ms)

| Model | Role | Layers | Shape ($d_{\text{out}} \times d_{\text{in}}$) | Method | Chunks / layer | Rotations / token | Plain mults / token | Up / Down ct | Traffic (MB/tok) | Est. server ms/tok (Phase 0) | Linear params |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1M | `q`, `k`, `v`, `attn_out` (each) | 8 | $64 \times 64$ | A | 1 | 48 | 8 | 8 / 8 | 14.70 | 111.5 | 32,768 (+512 `out_proj` bias) |
| 1M | `attention` total | 32 | $64 \times 64$ | A | 1 | 192 | 32 | 32 / 32 | 58.80 | 446.2 | 131,584 |
| 1M | `mlp_in` (`c_fc`) | 8 | $256 \times 64$ | A | 2 | 96 | 16 | 8 / 16 | 21.00 | 223.1 | 133,120 |
| 1M | `mlp_out` (`c_proj`) | 8 | $64 \times 256$ | A | 2 | 128 | 16 | 8 / 16 | 21.00 | 291.5 | 131,584 |
| 1M | `lm_head` | 1 | $50257 \times 64$ | B | 7 | 63 | 448 | 1 / 7 | 6.56 | 635.9 | 3,216,448 |
| 3M | `attention` total | 32 | $128 \times 128$ | A | 2 | 448 | 64 | 32 / 64 | 84.01 | 1,029.1 | 525,312 |
| 3M | `mlp_in` (`c_fc`) | 8 | $512 \times 128$ | A | 8 | 448 | 64 | 8 / 64 | 58.81 | 1,029.1 | 528,384 |
| 3M | `mlp_out` (`c_proj`) | 8 | $128 \times 512$ | A | 8 | 576 | 64 | 8 / 64 | 58.81 | 1,302.7 | 525,312 |
| 3M | `lm_head` | 1 | $50257 \times 128$ | B | 7 | 127 | 896 | 1 / 7 | 6.56 | 1,273.9 | 6,432,896 |

### Why `lm_head` is uniquely expensive — and redundant for weight-tied TinyStories

`lm_head` projects from $d_{\text{model}}$ (64 or 128) to the full GPT-2 vocabulary ($V = 50{,}257$). Under Method A it would require 393 chunks (1M) or 786 chunks (3M) and 2,358–5,502 rotations. Method B brings it down to 7 output chunks ($\lceil 50257 / 8192 \rceil = 7$) and $d_{\text{pad}} - 1$ rotations, yet it still requires $7 \times d_{\text{pad}}$ plaintext multiplies (448 on 1M, 896 on 3M) and 448/896 encoded weight plaintexts (~240 MiB on 1M, ~480 MiB on 3M). As a single call, `lm_head` accounts for **39.8% of total estimated server compute on 1M** (636 ms / 1,597 ms) and **27.5% on 3M** (1,274 ms / 4,635 ms), while generating only 6.56 MB of traffic (1 round trip).

Critically, in both `TinyStories-1M` and `TinyStories-3M`, `config.tie_word_embeddings=True` and `lm_head.weight` shares the exact underlying tensor with `transformer.wte.weight` (verified by `data_ptr()` equality). Because the client already holds `transformer.wte` in plaintext to embed input tokens locally, **encrypting `lm_head` on the server hides zero additional model weights in TinyStories**. Keeping `lm_head` on the client (`no_lm_head`) eliminates the single costliest FHE call (and ~40% of 1M / ~28% of 3M server compute, plus 240–480 MiB of encoded plaintexts) at zero cost to either input privacy or weight privacy. (For models with untied output heads, keeping `lm_head` on the client would expose the separate unembedding matrix.)

## 3. Server-Call Fusion

### QKV Fusion (`--fuse-qkv` / `+fuse_qkv`)

In `GPTNeoSelfAttention.forward`, `self.q_proj(hidden_states)`, `self.k_proj(hidden_states)`, and `self.v_proj(hidden_states)` are called back-to-back on the exact same `hidden_states` tensor, and all three share identical `d_in` and `d_pad` (so `pack_input` produces the exact same slot layout).

**Why not a simple client-side ciphertext cache?** Caching `ct_x` on the client alone would save 2 encryptions per block, but each projection would still call `Server.linear` separately — leaving round trips and uploaded ciphertext bytes unchanged.

**Chosen design (`FusedLinearGroup` + `FusedEncryptedLinear` + `Server.linear_many`):**
- `Server.linear_many(names, ct_x)` evaluates multiple registered layers on one uploaded ciphertext and returns all output chunk lists in a single server call (1 round trip, 1 uploaded ciphertext).
- `Client.encrypted_linear_many(server, specs, x)` packs and encrypts `x` once, sends it once via `server.linear_many`, and decrypts/unpacks each layer's outputs.
- In `model/build.py`, when `policy.fuse_qkv` is enabled, any attention block with at least 2 of `{q, k, v}` selected gets a `FusedLinearGroup` shared by `FusedEncryptedLinear` subclasses (so `isinstance(m, EncryptedLinear)` remains true and Hugging Face's `GPTNeoSelfAttention.forward` needs no monkey-patching). When `q_proj(hidden_states)` runs first, it evaluates all encrypted siblings in one round trip and caches the remaining outputs keyed by tensor identity and version/value snapshot; `k_proj` and `v_proj` pop their tensors and immediately clear the cache.

**Effect of QKV fusion (per warm token, 8 blocks):**
- Round trips: **49 -> 33** (-32.7%) for `all`, **32 -> 16** (-50.0%) for `attention`.
- Client encryptions: **49 -> 33** (-32.7%, saving ~79 ms/token unloaded on CPU).
- Uploaded traffic: **51.43 MB -> 34.64 MB** (-16.79 MB/token = -32.7% uplink, -15.6% total on 1M, -8.1% total on 3M).
- Server rotations, plaintext multiplies, decryptions, and downlink traffic: unchanged.
- Modeled network savings: **-0.142 s/token on LAN**, **-1.824 s/token on WAN** (for both 1M and 3M).
- Exact greedy token match: **5/5** on both `mock` and `openfhe` (bit-identical logits on `mock`).

### Prefill Position Batching (Analysis — Not Implemented)

We analyzed packing multiple prompt positions into one ciphertext during prefill under the existing row-packed Method A / Method B layouts ($S = 8{,}192$ slots):
- **TinyStories-3M:** every Method A layer fills **100%** of its ciphertext slots (`q/k/v/out`: $128 \times 128$ uses 2 full chunks of 64 rows; `c_fc`: $512 \times 128$ uses 8 full chunks; `c_proj`: $128 \times 512$ uses 8 full chunks), and `lm_head` uses 7 Method B chunks across all 8,192 slots. **Zero spare slots exist** to pack a second prompt position without changing the packing scheme.
- **TinyStories-1M:** `c_fc`, `c_proj`, and `lm_head` are likewise 100% full (or full-width Method B). Only the $64 \times 64$ attention projections use half a chunk ($64 \times 64 = 4{,}096$ of $8{,}192$ slots), which could pack at most 2 prompt positions per ciphertext — halving prefill attention calls (saving ~0.22 s unloaded out of ~8.3 s for a 4-token 1M prefill, or ~2.7%) and saving nothing on 3M or cached decode.
- **Batch-major alternative:** packing $P$ prompt positions across slots per feature requires $d_{\text{in}}$ input ciphertexts and $d_{\text{out}}$ output ciphertexts (with zero rotations), which only beats row-packing when prompt length $P$ is comparable to or larger than $d_{\text{in}}$ (e.g., $P \ge 64\text{--}128$), not for 4-token prompts or 1-token autoregressive decode. Because the gain on short TinyStories prompts is negligible (<3% on 1M prefill, 0% on 3M and decode), we did not add a separate prefill packing path.

## 4. Measured Results

All benchmark artifacts (Markdown + JSON) are under `results/`:
- [split_openfhe_1M.md](file:///home/ActiveHybrid7/School/deep_learning/.agy-worktrees/final_project_extended-split/results/split_openfhe_1M.md) (`results/split_openfhe_1M.json`)
- [split_mock_1M.md](file:///home/ActiveHybrid7/School/deep_learning/.agy-worktrees/final_project_extended-split/results/split_mock_1M.md) (`results/split_mock_1M.json`)
- [split_mock_3M.md](file:///home/ActiveHybrid7/School/deep_learning/.agy-worktrees/final_project_extended-split/results/split_mock_3M.md) (`results/split_mock_3M.json`)

> **Host contention caveat (measured timings are noisy):** During the OpenFHE TinyStories-1M run, concurrent CPU workloads from other agents pushed the 8-core host load average to ~22–28. Default `OMP_NUM_THREADS=8` suffered severe OpenMP barrier spin-wait thrashing (>10x slowdown, causing an initial run to be cancelled); the recorded run used `OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4` to finish all 6 presets (5 tokens each) in 5m10s. Consequently, wall-clock seconds below reflect fluctuating host contention (e.g. `all` ran during heavier contention than `all+fuse_qkv` despite identical server rotations/multiplies, and `attention` ran during heavier contention than `mlp`). **All operation counts, round trips, ciphertext counts, serialized byte sizes, client FLOPs, and greedy token matches are deterministic.** Final clean wall-clock timings should be rerun serially on an idle host.

### Measured OpenFHE TinyStories-1M (5 tokens: 4-token prefill + 4 warm decode; noisy concurrent host)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 479 | 512 | 49 | 71 | 48.538 | 12.239 | 10.932 | 0.504 | 0.772 | 0.031 | 0.000 | 0.0% | 5/5 |
| `attention` | 32 | 32 | 32 | 192 | 32 | 32 | 32 | 20.230 | 4.909 | 4.155 | 0.361 | 0.365 | 0.028 | 6.960 | 96.4% | 5/5 |
| `mlp` | 16 | 16 | 16 | 224 | 32 | 16 | 32 | 10.142 | 1.174 | 0.900 | 0.097 | 0.171 | 0.006 | 6.696 | 92.7% | 5/5 |
| `lm_head` | 1 | 1 | 1 | 63 | 448 | 1 | 7 | 6.669 | 1.041 | 0.998 | 0.005 | 0.036 | 0.002 | 0.790 | 11.0% | 5/5 |
| `no_lm_head` | 48 | 48 | 48 | 416 | 64 | 48 | 64 | 22.719 | 9.185 | 8.073 | 0.436 | 0.657 | 0.020 | 6.433 | 89.0% | 5/5 |
| `all+fuse_qkv` | 49 | 49 | 33 | 479 | 512 | 33 | 71 | 39.808 | 8.207 | 7.326 | 0.267 | 0.597 | 0.017 | 0.000 | 0.0% | 5/5 |

Plaintext reference on the same run: prefill 0.0135 s, warm 0.0024 s/token, continuation `", there was a little"`. All 10 presets on `mock` (1M and 3M, including `none`, `first:2`, `last:2`, `attention+fuse_qkv`) also matched **5/5** greedy token IDs.

## 5. Traffic and Network-Modeled Latency

Modeled per-token latency:
$$\text{latency} = t_{\text{compute}} + \text{round\_trips} \cdot \text{RTT} + \frac{\text{bytes}_{\text{up}} + \text{bytes}_{\text{down}}}{\text{bandwidth}}$$
Profiles: **Localhost** (0 ms RTT, $\infty$), **LAN** (0.5 ms RTT, 1 Gbit/s = 125 MB/s), **WAN** (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

### Measured OpenFHE 1M (noisy compute + directly measured `openfhe.Serialize` bytes)

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Network LAN (s) | Network WAN (s) | Localhost (s) [measured] | LAN (s) [measured] | WAN (s) [measured] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 55.93 | 107.36 | 0.883 | 10.059 | 12.239 | 13.122 | 22.298 |
| `attention` | 32 | 33.59 | 25.21 | 58.80 | 0.486 | 5.664 | 4.909 | 5.396 | 10.573 |
| `mlp` | 16 | 16.79 | 25.21 | 42.00 | 0.344 | 3.840 | 1.174 | 1.518 | 5.014 |
| `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.053 | 0.555 | 1.041 | 1.094 | 1.596 |
| `no_lm_head` | 48 | 50.38 | 50.42 | 100.80 | 0.830 | 9.504 | 9.185 | 10.016 | 18.689 |
| `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 0.741 | 8.235 | 8.207 | 8.948 | 16.442 |

### Contention-free estimates (Phase 0 unloaded OpenFHE cost model + measured ciphertext bytes)

To remove host contention noise and compare 1M vs 3M fairly, the table below uses the unloaded Phase 0 calibration from `RESULTS.md` (`ROT_MS = 2.1373 ms`, `MULT_MS = 1.1188 ms`, plus Phase 3 unloaded averages of ~4.93 ms/encrypt and ~3.47 ms/decrypt, and 2 ms client-other; **explicitly estimated**, not freshly measured under idle CPU):

| Model | Policy | Round trips | Total (MB) | Est. Compute (s) | Est. LAN (s) | Est. WAN (s) | Speedup vs `all` (Localhost / WAN) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1M | `all` | 49 | 107.36 | 2.086 | 2.970 | 12.146 | 1.00x / 1.00x |
| 1M | `all+fuse_qkv` | 33 | 90.57 | 2.007 | 2.749 | 10.243 | 1.04x / 1.19x |
| 1M | `no_lm_head` | 48 | 100.80 | 1.421 | 2.252 | 10.925 | 1.47x / 1.11x |
| 1M | `no_lm_head+fuse_qkv` | 32 | 84.01 | 1.342 | 2.030 | 9.023 | 1.55x / 1.35x |
| 1M | `attention` | 32 | 58.80 | 0.717 | 1.203 | 6.381 | 2.91x / 1.90x |
| 1M | `attention+fuse_qkv` | 16 | 42.00 | 0.638 | 0.982 | 4.478 | 3.27x / 2.71x |
| 1M | `mlp` | 16 | 42.00 | 0.706 | 1.050 | 4.547 | 2.95x / 2.67x |
| 1M | `lm_head` | 1 | 6.56 | 0.667 | 0.720 | 1.222 | 3.13x / 9.94x |
| 1M | `first:2` / `last:2` | 12 | 25.20 | 0.357 | 0.564 | 2.733 | 5.84x / 4.44x |
| 1M | `none` | 0 | 0.00 | 0.002 | 0.002 | 0.002 | ~1000x |
| 3M | `all` | 49 | 208.20 | 5.568 | 7.258 | 23.694 | 1.00x / 1.00x |
| 3M | `all+fuse_qkv` | 33 | 191.40 | 5.490 | 7.037 | 21.792 | 1.01x / 1.09x |
| 3M | `no_lm_head` | 48 | 201.63 | 4.265 | 5.902 | 21.836 | 1.31x / 1.09x |
| 3M | `no_lm_head+fuse_qkv` | 32 | 184.84 | 4.186 | 5.681 | 19.933 | 1.33x / 1.19x |
| 3M | `attention+fuse_qkv` | 16 | 67.21 | 1.332 | 1.878 | 7.189 | 4.18x / 3.30x |
| 3M | `mlp` | 16 | 117.63 | 2.857 | 3.806 | 12.747 | 1.95x / 1.86x |
| 3M | `lm_head` | 1 | 6.56 | 1.305 | 1.358 | 1.860 | 4.27x / 12.74x |
| 3M | `first:2` / `last:2` | 12 | 50.41 | 1.068 | 1.477 | 5.460 | 5.21x / 4.34x |

**Key takeaway on network bottlenecks:** On WAN (100 Mbit/s, 30 ms RTT), **network transfer dominates CKKS CPU compute by 3x–5x** (10.06 s network vs ~2.09 s compute on 1M; 18.13 s network vs ~5.57 s compute on 3M), and bandwidth accounts for 85–92% of the WAN overhead while RTT accounts for 8–15%. Even on a 1 Gbit/s LAN, traffic adds 0.88 s (1M) to 1.69 s (3M) per token. Moving FHE compute to a faster backend (e.g. GPU) will hit a hard **network ceiling** unless traffic and round trips are reduced (QKV fusion, selective splits, ciphertext compression / modulus switching before download).

## 6. Privacy vs. Speed Recommendations

Keeping a linear layer on the client requires giving the client that layer's weights (and adds negligible client CPU work: at most 7.22 MFLOPs/token on 1M or 16.02 MFLOPs/token on 3M, <2 ms on CPU). Conversely, the server never sees plaintext activations in any policy because every server-bound vector is encrypted under CKKS.

| Threat model / goal | Recommended split | Why | Expected impact (unloaded est.) |
| --- | --- | --- | --- |
| **Input privacy only** (client may hold weights; server must not see prompt/tokens) | `none` | If the client already has the weights, running locally gives full input privacy at ~2 ms/token with zero FHE cost. FHE only makes sense when the **server holds proprietary weights** (or client lacks compute/storage for a much larger model). | ~1000x faster than `all` |
| **Input privacy + protect all non-embedding weights (TinyStories / weight-tied LMs)** | `no_lm_head+fuse_qkv` | In TinyStories, `lm_head` is weight-tied to `wte`, which the client already holds. Moving `lm_head` to the client exposes zero new weights while saving 28–40% of server compute and 240–480 MiB of encoded plaintexts; QKV fusion cuts round trips by 33% and uplink by 33% with zero privacy loss. | **1.55x faster** on 1M localhost (**1.35x** WAN); **1.33x** on 3M localhost (**1.19x** WAN) |
| **Input privacy + protect untied `lm_head` too** | `all+fuse_qkv` | Strictly dominates `all`: identical weight and input privacy, identical greedy output, 16 fewer round trips and 16.79 MB less upload per token. Always enable `--fuse-qkv`. | **1.04x** localhost, **1.19x** WAN on 1M; **1.09x** WAN on 3M |
| **Partial weight protection / bandwidth-constrained WAN (protect proprietary MLP knowledge or adapter layers)** | `mlp` or `last:2` | Keeps traffic at 25–42 MB (1M) or 50–118 MB (3M) with 12–16 round trips instead of 49. Note: exposing remaining layers' weights to the client means this is a **partial-secrecy** trade-off (e.g., public base model + private fine-tuned last blocks or MLP weights). | **2.7x–4.4x** faster on WAN |

> **Important caveat on weight privacy in client-aided FHE:** Even under `all`, the current protocol does not provide cryptographic weight privacy against a malicious client: the client sees every intermediate layer's decrypted output (and Method A's unused slots contain partial sums of weight rows), which allows model extraction via repeated queries unless output masking / additive secret sharing is added.

## 7. Layers That Cannot Simply Move to the Server

The split policies above only toggle `nn.Linear` layers. The remaining transformer operations stay on the client in plaintext because CKKS natively evaluates only fixed-depth leveled arithmetic circuits (slotwise additions, plaintext/ciphertext multiplications, and cyclic rotations):
- **LayerNorm:** requires mean/variance reduction across features followed by $1/\sqrt{\sigma^2 + \epsilon}$, a non-polynomial operation whose wide dynamic range makes low-degree polynomial approximation inaccurate without high multiplicative depth.
- **GELU:** non-polynomial ($\frac{1}{2}x(1 + \operatorname{erf}(x/\sqrt{2}))$); accurate polynomial approximations require higher degree (and thus larger multiplicative depth / bootstrapping) and bounded input intervals.
- **Attention score products ($QK^T / \sqrt{d_k}$ and $AV$):** unlike weight-matrix linear layers (ciphertext $\times$ plaintext), these are **ciphertext $\times$ ciphertext** products involving the cached past $K, V$ states across variable context lengths, consuming extra multiplicative levels, requiring relinearization, and complicating KV-cache packing.
- **Attention Softmax:** requires $\exp(x)$ and division by $\sum_j \exp(x_j)$ across all sequence positions, which is highly non-polynomial and sensitive to input scale.
- **Token embeddings (`wte`, `wpe`) and greedy `argmax`:** table lookup and non-smooth comparison/max over 50,257 logits cannot be evaluated as low-depth CKKS polynomials.

Moving those nonlinearities server-side requires polynomial approximations, deeper CKKS parameters, and/or bootstrapping (covered separately in the server-side nonlinear prototypes).
