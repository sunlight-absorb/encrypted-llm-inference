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
- [split_openfhe_1M.md](../results/split_openfhe_1M.md) (`results/split_openfhe_1M.json`)
- [split_gpu_1M.md](../results/split_gpu_1M.md) (`results/split_gpu_1M.json`)
- [split_gpu_3M.md](../results/split_gpu_3M.md) (`results/split_gpu_3M.json`)
- [split_mock_1M.md](../results/split_mock_1M.md) (`results/split_mock_1M.json`)
- [split_mock_3M.md](../results/split_mock_3M.md) (`results/split_mock_3M.json`)

The OpenFHE runs were measured serially on an idle 8-core Ryzen 7800X3D (OMP default threads), and the GPU runs (`--backend gpu`, HEonGPU) were measured on an RTX 4090.

### Measured OpenFHE TinyStories-1M (5 tokens: 4-token prompt, 1 prefill + 4 warm decode)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 479 | 512 | 49 | 71 | 8.673 | 2.170 | 1.689 | 0.237 | 0.239 | 0.005 | 0.000 | 0.0% | 5/5 |
| `attention` | 32 | 32 | 32 | 192 | 32 | 32 | 32 | 2.953 | 0.742 | 0.474 | 0.156 | 0.108 | 0.004 | 6.960 | 96.4% | 5/5 |
| `mlp` | 16 | 16 | 16 | 224 | 32 | 16 | 32 | 2.944 | 0.737 | 0.549 | 0.077 | 0.108 | 0.003 | 6.696 | 92.7% | 5/5 |
| `lm_head` | 1 | 1 | 1 | 63 | 448 | 1 | 7 | 2.758 | 0.688 | 0.657 | 0.005 | 0.024 | 0.002 | 0.790 | 11.0% | 5/5 |
| `no_lm_head` | 48 | 48 | 48 | 416 | 64 | 48 | 64 | 5.845 | 1.467 | 1.013 | 0.233 | 0.216 | 0.005 | 6.433 | 89.0% | 5/5 |
| `all+fuse_qkv` | 49 | 49 | 33 | 479 | 512 | 33 | 71 | 8.393 | 2.088 | 1.682 | 0.160 | 0.242 | 0.005 | 0.000 | 0.0% | 5/5 |
| `no_lm_head+fuse_qkv` | 48 | 48 | 32 | 416 | 64 | 32 | 64 | 5.581 | 1.398 | 1.023 | 0.155 | 0.215 | 0.005 | 6.433 | 89.0% | 5/5 |

Plaintext reference on the same run: prefill 0.0045 s, warm 0.0013 s/token, continuation `", there was a little"`. All 10 presets on `mock` (1M and 3M, including `none`, `first:2`, `last:2`, `attention+fuse_qkv`) also matched **5/5** greedy token IDs.

### GPU backend (HEonGPU)

The `--backend gpu` (HEonGPU) runs generated 10 tokens (4-token prompt, 1 prefill + 9 warm cached decode) on an RTX 4090 under the same CKKS parameters as OpenFHE ($N = 2^{14}$, 8,192 slots, depth 2, 40-bit scale; see [gpu.md](gpu.md)). Plaintext reference: prefill 0.0041 s, warm 0.0013 s/token on 1M; prefill 0.0057 s, warm 0.0018 s/token on 3M.

#### Per-warm-token compute (1M and 3M)

| Model | Policy | Round trips | Rotations | Warm (s) | Server (s) | Greedy match |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | `all` | 49 | 479 | 0.037 | 0.020 | 10/10 |
| 1M | `none` | 0 | 0 | 0.001 | 0.000 | 10/10 |
| 1M | `attention` | 32 | 192 | 0.017 | 0.007 | 10/10 |
| 1M | `mlp` | 16 | 224 | 0.016 | 0.008 | 10/10 |
| 1M | `lm_head` | 1 | 63 | 0.007 | 0.005 | 10/10 |
| 1M | `no_lm_head` | 48 | 416 | 0.032 | 0.015 | 10/10 |
| 1M | `first:2` | 12 | 104 | 0.009 | 0.004 | 10/10 |
| 1M | `last:2` | 12 | 104 | 0.009 | 0.004 | 10/10 |
| 1M | `all+fuse_qkv` | 33 | 479 | 0.034 | 0.019 | 10/10 |
| 1M | `attention+fuse_qkv` | 16 | 192 | 0.015 | 0.007 | 10/10 |
| 1M | `no_lm_head+fuse_qkv` | 32 | 416 | 0.029 | 0.015 | 10/10 |
| 3M | `all` | 49 | 1,599 | 0.096 | 0.060 | 10/10 |
| 3M | `none` | 0 | 0 | 0.002 | 0.000 | 10/10 |
| 3M | `attention` | 32 | 448 | 0.031 | 0.015 | 10/10 |
| 3M | `mlp` | 16 | 1,024 | 0.058 | 0.036 | 10/10 |
| 3M | `lm_head` | 1 | 127 | 0.011 | 0.009 | 10/10 |
| 3M | `no_lm_head` | 48 | 1,472 | 0.086 | 0.052 | 10/10 |
| 3M | `first:2` | 12 | 368 | 0.023 | 0.013 | 10/10 |
| 3M | `last:2` | 12 | 368 | 0.023 | 0.013 | 10/10 |
| 3M | `all+fuse_qkv` | 33 | 1,599 | 0.093 | 0.060 | 10/10 |
| 3M | `attention+fuse_qkv` | 16 | 448 | 0.028 | 0.015 | 10/10 |
| 3M | `no_lm_head+fuse_qkv` | 32 | 1,472 | 0.084 | 0.051 | 10/10 |

#### Network-modeled latency (1M and 3M)

Traffic bytes are estimated from the measured OpenFHE CKKS serialized ciphertext sizes (`1,049,681 B` up / `787,743 B` down per ciphertext) using the Section 5 profiles (localhost: 0 ms RTT, $\infty$; LAN: 0.5 ms RTT, 125 MB/s; WAN: 30 ms RTT, 12.5 MB/s).

| Model | Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | `all` | 49 | 51.43 | 55.93 | 107.36 | 0.037 | 0.921 | 10.096 |
| 1M | `none` | 0 | 0.00 | 0.00 | 0.00 | 0.001 | 0.001 | 0.001 |
| 1M | `attention` | 32 | 33.59 | 25.21 | 58.80 | 0.017 | 0.504 | 5.681 |
| 1M | `mlp` | 16 | 16.79 | 25.21 | 42.00 | 0.016 | 0.360 | 3.857 |
| 1M | `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.007 | 0.060 | 0.562 |
| 1M | `no_lm_head` | 48 | 50.38 | 50.42 | 100.80 | 0.032 | 0.862 | 9.536 |
| 1M | `first:2` | 12 | 12.60 | 12.60 | 25.20 | 0.009 | 0.217 | 2.385 |
| 1M | `last:2` | 12 | 12.60 | 12.60 | 25.20 | 0.009 | 0.217 | 2.385 |
| 1M | `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 0.034 | 0.775 | 8.270 |
| 1M | `attention+fuse_qkv` | 16 | 16.79 | 25.21 | 42.00 | 0.015 | 0.359 | 3.855 |
| 1M | `no_lm_head+fuse_qkv` | 32 | 33.59 | 50.42 | 84.01 | 0.029 | 0.717 | 7.710 |
| 3M | `all` | 49 | 51.43 | 156.76 | 208.20 | 0.096 | 1.786 | 18.221 |
| 3M | `none` | 0 | 0.00 | 0.00 | 0.00 | 0.002 | 0.002 | 0.002 |
| 3M | `attention` | 32 | 33.59 | 50.42 | 84.01 | 0.031 | 0.719 | 7.712 |
| 3M | `mlp` | 16 | 16.79 | 100.83 | 117.63 | 0.058 | 1.007 | 9.948 |
| 3M | `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.011 | 0.064 | 0.566 |
| 3M | `no_lm_head` | 48 | 50.38 | 151.25 | 201.63 | 0.086 | 1.723 | 17.657 |
| 3M | `first:2` | 12 | 12.60 | 37.81 | 50.41 | 0.023 | 0.432 | 4.416 |
| 3M | `last:2` | 12 | 12.60 | 37.81 | 50.41 | 0.023 | 0.432 | 4.416 |
| 3M | `all+fuse_qkv` | 33 | 34.64 | 156.76 | 191.40 | 0.093 | 1.641 | 16.395 |
| 3M | `attention+fuse_qkv` | 16 | 16.79 | 50.42 | 67.21 | 0.028 | 0.574 | 5.885 |
| 3M | `no_lm_head+fuse_qkv` | 32 | 33.59 | 151.25 | 184.84 | 0.084 | 1.578 | 15.831 |

On the GPU, compute per warm token drops to tens of milliseconds (`0.037 s` for 1M `all` vs. `2.170 s` on CPU; `0.096 s` for 3M `all`), so modeled LAN and WAN latency is overwhelmingly dominated by ciphertext traffic (~0.79–1.05 MB per ciphertext: `1,049,681 B` up, `787,743 B` down) and round trips. For `all`, network time is **82.3%** of WAN latency on OpenFHE 1M CPU (`10.059 s` of `12.229 s`, and **28.9%** of LAN `3.053 s`), whereas on GPU network accounts for **99.6%** of WAN latency on 1M (`10.059 s` of `10.096 s`; **95.9%** of LAN `0.921 s`, `0.883 s` network) and **99.5%** of WAN latency on 3M (`18.125 s` of `18.221 s`; **94.6%** of LAN `1.786 s`, `1.690 s` network). Consequently, split selection and QKV fusion matter more on GPU than on CPU: `all+fuse_qkv` cuts LAN latency by **1.19x** on 1M GPU (`0.921 -> 0.775 s`) vs. **1.08x** on 1M CPU (`3.053 -> 2.829 s`), and `no_lm_head` saves relatively little on GPU WAN (`10.096 -> 9.536 s` on 1M, **1.06x**) because `lm_head` adds only 1 round trip and 6.56 MB, whereas reducing block traffic via `no_lm_head+fuse_qkv` (`7.710 s`, **1.31x**), `attention+fuse_qkv` (`3.855 s`, **2.62x** on 1M; `5.885 s`, **3.10x** on 3M), or `last:2` (`2.385 s`, **4.23x** on 1M; `4.416 s`, **4.13x** on 3M) yields the main end-to-end gains. Further speeding up networked GPU inference requires reducing wire traffic directly—such as fewer output chunks, modulus-switching outputs to the lowest level before download, or ciphertext compression / seeded public-key encryption for uploads—which remain future work (**not measured**).

## 5. Traffic and Network-Modeled Latency

Modeled per-token latency:
$$\text{latency} = t_{\text{compute}} + \text{round\_trips} \cdot \text{RTT} + \frac{\text{bytes}_{\text{up}} + \text{bytes}_{\text{down}}}{\text{bandwidth}}$$
Profiles: **Localhost** (0 ms RTT, $\infty$), **LAN** (0.5 ms RTT, 1 Gbit/s = 125 MB/s), **WAN** (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

### Measured OpenFHE 1M (idle host + directly measured `openfhe.Serialize` bytes)

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Network LAN (s) | Network WAN (s) | Localhost (s) [measured] | LAN (s) [measured] | WAN (s) [measured] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 55.93 | 107.36 | 0.883 | 10.059 | 2.170 | 3.053 | 12.229 |
| `attention` | 32 | 33.59 | 25.21 | 58.80 | 0.486 | 5.664 | 0.742 | 1.228 | 6.405 |
| `mlp` | 16 | 16.79 | 25.21 | 42.00 | 0.344 | 3.840 | 0.737 | 1.081 | 4.577 |
| `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.053 | 0.555 | 0.688 | 0.741 | 1.243 |
| `no_lm_head` | 48 | 50.38 | 50.42 | 100.80 | 0.830 | 9.504 | 1.467 | 2.297 | 10.971 |
| `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 0.741 | 8.235 | 2.088 | 2.829 | 10.323 |
| `no_lm_head+fuse_qkv` | 32 | 33.59 | 50.42 | 84.01 | 0.688 | 7.680 | 1.398 | 2.086 | 9.078 |

### Phase 0 OpenFHE Cost Model Estimates (1M and 3M + measured ciphertext bytes)

To cover policies not run in the OpenFHE 1M benchmark and compare 1M vs. 3M under OpenFHE, the table below uses the Phase 0 unloaded calibration from `RESULTS.md` (`ROT_MS = 2.1373 ms`, `MULT_MS = 1.1188 ms`, plus Phase 3 unloaded averages of ~4.93 ms/encrypt and ~3.47 ms/decrypt, and 2 ms client-other; **modeled estimates**). Its 1M `all` warm compute estimate (`2.086 s`) agrees within 4.0% (`+0.084 s`) with the idle-host OpenFHE 1M `all` measurement (`2.170 s`).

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

**Key takeaway on network bottlenecks:** On WAN (100 Mbit/s, 30 ms RTT), **network transfer dominates CKKS CPU compute by 3x–5x** (10.059 s network vs. 2.170 s measured compute on 1M; 18.126 s network vs. ~5.568 s Phase 0 est. compute on 3M), and bandwidth accounts for 85–92% of the WAN overhead while RTT accounts for 8–15%. Even on a 1 Gbit/s LAN, traffic adds 0.883 s (1M) to 1.690 s (3M) per token. As the HEonGPU runs show, accelerating FHE compute on GPU hits this **network ceiling** directly unless traffic and round trips are reduced (QKV fusion, selective splits, and—as unmeasured future work—ciphertext compression / modulus switching before download).

## 6. Privacy vs. Speed Recommendations

Keeping a linear layer on the client requires giving the client that layer's weights (and adds negligible client CPU work: at most 7.22 MFLOPs/token on 1M or 16.02 MFLOPs/token on 3M, <2 ms on CPU). Conversely, the server never sees plaintext activations in any policy because every server-bound vector is encrypted under CKKS.

| Threat model / goal | Recommended split | Why | Expected impact (measured; Phase 0 est. where noted) |
| --- | --- | --- | --- |
| **Input privacy only** (client may hold weights; server must not see prompt/tokens) | `none` | If the client already has the weights, running locally gives full input privacy at ~1–2 ms/token with zero FHE cost. FHE only makes sense when the **server holds proprietary weights** (or client lacks compute/storage for a much larger model). | OpenFHE 1M: ~1000x faster than `all` (Phase 0 est.; plaintext ref 0.0013 s vs. 2.170 s). GPU: **37x** (1M: 0.037 -> 0.001 s) and **48x** (3M: 0.096 -> 0.002 s) localhost; >9,000x WAN |
| **Input privacy + protect all non-embedding weights (TinyStories / weight-tied LMs)** | `no_lm_head+fuse_qkv` | In TinyStories, `lm_head` is weight-tied to `wte`, which the client already holds. Moving `lm_head` to the client exposes zero new weights while saving 28–40% of server compute and 240–480 MiB of encoded plaintexts; QKV fusion cuts round trips by 33% and uplink by 33% with zero privacy loss. | OpenFHE 1M: **1.55x** localhost (2.170 -> 1.398 s), **1.35x** WAN (12.229 -> 9.078 s). OpenFHE 3M (Phase 0 est.): **1.33x** localhost, **1.19x** WAN. GPU 1M: **1.28x** localhost (0.037 -> 0.029 s), **1.31x** WAN (10.096 -> 7.710 s). GPU 3M: **1.14x** localhost (0.096 -> 0.084 s), **1.15x** WAN (18.221 -> 15.831 s) |
| **Input privacy + protect untied `lm_head` too** | `all+fuse_qkv` | Strictly dominates `all`: identical weight and input privacy, identical greedy output, 16 fewer round trips and 16.79 MB less upload per token. Always enable `--fuse-qkv`. | OpenFHE 1M: **1.04x** localhost (2.170 -> 2.088 s), **1.18x** WAN (12.229 -> 10.323 s). OpenFHE 3M (Phase 0 est.): **1.09x** WAN. GPU 1M: **1.09x** localhost (0.037 -> 0.034 s), **1.19x** LAN, **1.22x** WAN (10.096 -> 8.270 s). GPU 3M: **1.03x** localhost (0.096 -> 0.093 s), **1.09x** LAN, **1.11x** WAN (18.221 -> 16.395 s) |
| **Partial weight protection / bandwidth-constrained WAN (protect proprietary MLP knowledge or adapter layers)** | `mlp` or `last:2` | Keeps traffic at 25.20–42.00 MB (1M) or 50.41–117.63 MB (3M) with 12–16 round trips instead of 49. Note: exposing remaining layers' weights to the client means this is a **partial-secrecy** trade-off (e.g., public base model + private fine-tuned last blocks or MLP weights). | OpenFHE 1M: **2.67x** WAN (`mlp`: 12.229 -> 4.577 s); `last:2` **4.44x** WAN (Phase 0 est.). OpenFHE 3M (Phase 0 est.): **1.86x** (`mlp`) to **4.34x** (`last:2`) WAN. GPU 1M: **2.62x** (`mlp`: 10.096 -> 3.857 s) to **4.23x** (`last:2`: 10.096 -> 2.385 s) WAN. GPU 3M: **1.83x** (`mlp`: 18.221 -> 9.948 s) to **4.13x** (`last:2`: 18.221 -> 4.416 s) WAN |

> **Important caveat on weight privacy in client-aided FHE:** Even under `all`, the current protocol does not provide cryptographic weight privacy against a malicious client: the client sees every intermediate layer's decrypted output (and Method A's unused slots contain partial sums of weight rows), which allows model extraction via repeated queries unless output masking / additive secret sharing is added.

## 7. Layers That Cannot Simply Move to the Server

The split policies above only toggle `nn.Linear` layers. The remaining transformer operations stay on the client in plaintext because CKKS natively evaluates only fixed-depth leveled arithmetic circuits (slotwise additions, plaintext/ciphertext multiplications, and cyclic rotations):
- **LayerNorm:** requires mean/variance reduction across features followed by $1/\sqrt{\sigma^2 + \epsilon}$, a non-polynomial operation whose wide dynamic range makes low-degree polynomial approximation inaccurate without high multiplicative depth.
- **GELU:** non-polynomial ($\frac{1}{2}x(1 + \operatorname{erf}(x/\sqrt{2}))$); accurate polynomial approximations require higher degree (and thus larger multiplicative depth / bootstrapping) and bounded input intervals.
- **Attention score products ($QK^T / \sqrt{d_k}$ and $AV$):** unlike weight-matrix linear layers (ciphertext $\times$ plaintext), these are **ciphertext $\times$ ciphertext** products involving the cached past $K, V$ states across variable context lengths, consuming extra multiplicative levels, requiring relinearization, and complicating KV-cache packing.
- **Attention Softmax:** requires $\exp(x)$ and division by $\sum_j \exp(x_j)$ across all sequence positions, which is highly non-polynomial and sensitive to input scale.
- **Token embeddings (`wte`, `wpe`) and greedy `argmax`:** table lookup and non-smooth comparison/max over 50,257 logits cannot be evaluated as low-depth CKKS polynomials.

Moving those nonlinearities server-side requires polynomial approximations, deeper CKKS parameters, and/or bootstrapping (covered separately in the server-side nonlinear prototypes).
