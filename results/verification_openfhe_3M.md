# Verification Report: `openfhe` on `roneneldan/TinyStories-3M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-06T23:41:40Z
- **Command:** `uv run --locked python scripts/verify.py --backend openfhe --model roneneldan/TinyStories-3M --tokens 5 --max-prompts 1 --out results/verification_openfhe_3M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.043 s, weight encoding 2.836 s (1232 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 5 | yes | yes | 1.914e-05 | 4.768e-05 | 4.397e-05 | 1.389e+00 | 2.757e-05 | 5/5 | none | 165.686 | 8.913 | PASS |

### Token Sequence SHA-256 Digests and Continuations

SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).

#### Prompt: `Once upon a time`
- Continuation (encrypted): `", there was a little"`
- HF SHA-256: `58c12b1f644cd5f6ebe7dd09db8abec009e7af6e02ae221c31421b55df1c37a7`
- NumPy SHA-256: `58c12b1f644cd5f6ebe7dd09db8abec009e7af6e02ae221c31421b55df1c37a7`
- Encrypted SHA-256: `58c12b1f644cd5f6ebe7dd09db8abec009e7af6e02ae221c31421b55df1c37a7`
- Encrypted calls: 392/392; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

## Layer-Wise Error Trace

Trace prompt: `Once upon` (2 tokens)
- Propagated forward time: 13.279 s; max abs error: `1.43051e-05`
- Isolated forward time: 21.448 s; max abs error: `2.86102e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 128×128 | A | 2.384e-07 | 1.204e-07 | 2.384e-07 | 1.212e-07 |
| `transformer.h.0.attn.attention.k_proj` | 128×128 | A | 1.788e-07 | 1.007e-07 | 1.788e-07 | 1.014e-07 |
| `transformer.h.0.attn.attention.v_proj` | 128×128 | A | 6.147e-08 | 9.324e-08 | 6.333e-08 | 9.198e-08 |
| `transformer.h.0.attn.attention.out_proj` | 128×128 | A | 5.960e-08 | 8.277e-08 | 5.960e-08 | 8.907e-08 |
| `transformer.h.0.mlp.c_fc` | 512×128 | A | 1.192e-07 | 1.206e-07 | 2.384e-07 | 1.562e-07 |
| `transformer.h.0.mlp.c_proj` | 128×512 | A | 5.960e-08 | 1.598e-07 | 6.333e-08 | 2.152e-07 |
| `transformer.h.1.attn.attention.q_proj` | 128×128 | A | 3.725e-07 | 1.196e-07 | 7.153e-07 | 2.164e-07 |
| `transformer.h.1.attn.attention.k_proj` | 128×128 | A | 9.537e-07 | 7.824e-08 | 9.537e-07 | 7.812e-08 |
| `transformer.h.1.attn.attention.v_proj` | 128×128 | A | 1.192e-07 | 1.221e-07 | 1.788e-07 | 2.119e-07 |
| `transformer.h.1.attn.attention.out_proj` | 128×128 | A | 5.960e-08 | 1.104e-07 | 8.196e-08 | 2.613e-07 |
| `transformer.h.1.mlp.c_fc` | 512×128 | A | 1.192e-07 | 1.274e-07 | 3.129e-07 | 3.108e-07 |
| `transformer.h.1.mlp.c_proj` | 128×512 | A | 3.353e-08 | 1.802e-07 | 6.706e-08 | 3.352e-07 |
| `transformer.h.2.attn.attention.q_proj` | 128×128 | A | 4.768e-07 | 9.430e-08 | 1.490e-06 | 2.649e-07 |
| `transformer.h.2.attn.attention.k_proj` | 128×128 | A | 4.768e-07 | 7.840e-08 | 9.537e-07 | 9.867e-08 |
| `transformer.h.2.attn.attention.v_proj` | 128×128 | A | 1.192e-07 | 1.223e-07 | 2.682e-07 | 3.082e-07 |
| `transformer.h.2.attn.attention.out_proj` | 128×128 | A | 2.980e-08 | 1.278e-07 | 8.196e-08 | 4.221e-07 |
| `transformer.h.2.mlp.c_fc` | 512×128 | A | 1.788e-07 | 1.160e-07 | 4.023e-07 | 3.434e-07 |
| `transformer.h.2.mlp.c_proj` | 128×512 | A | 4.470e-08 | 2.271e-07 | 7.451e-08 | 4.566e-07 |
| `transformer.h.3.attn.attention.q_proj` | 128×128 | A | 4.768e-07 | 9.170e-08 | 1.192e-06 | 2.791e-07 |
| `transformer.h.3.attn.attention.k_proj` | 128×128 | A | 4.768e-07 | 8.535e-08 | 1.192e-06 | 1.557e-07 |
| `transformer.h.3.attn.attention.v_proj` | 128×128 | A | 7.451e-08 | 1.294e-07 | 2.682e-07 | 4.269e-07 |
| `transformer.h.3.attn.attention.out_proj` | 128×128 | A | 2.049e-08 | 1.097e-07 | 4.470e-08 | 3.701e-07 |
| `transformer.h.3.mlp.c_fc` | 512×128 | A | 1.788e-07 | 1.312e-07 | 5.066e-07 | 4.753e-07 |
| `transformer.h.3.mlp.c_proj` | 128×512 | A | 4.657e-08 | 2.038e-07 | 1.043e-07 | 5.176e-07 |
| `transformer.h.4.attn.attention.q_proj` | 128×128 | A | 7.153e-07 | 1.045e-07 | 1.550e-06 | 3.935e-07 |
| `transformer.h.4.attn.attention.k_proj` | 128×128 | A | 4.768e-07 | 8.289e-08 | 9.537e-07 | 1.819e-07 |
| `transformer.h.4.attn.attention.v_proj` | 128×128 | A | 8.941e-08 | 1.655e-07 | 2.906e-07 | 6.200e-07 |
| `transformer.h.4.attn.attention.out_proj` | 128×128 | A | 1.490e-08 | 1.203e-07 | 4.470e-08 | 4.757e-07 |
| `transformer.h.4.mlp.c_fc` | 512×128 | A | 1.788e-07 | 1.296e-07 | 7.749e-07 | 5.219e-07 |
| `transformer.h.4.mlp.c_proj` | 128×512 | A | 4.470e-08 | 2.481e-07 | 9.686e-08 | 5.739e-07 |
| `transformer.h.5.attn.attention.q_proj` | 128×128 | A | 2.533e-07 | 9.632e-08 | 1.185e-06 | 3.122e-07 |
| `transformer.h.5.attn.attention.k_proj` | 128×128 | A | 4.768e-07 | 8.647e-08 | 7.153e-07 | 2.052e-07 |
| `transformer.h.5.attn.attention.v_proj` | 128×128 | A | 6.706e-08 | 1.513e-07 | 2.831e-07 | 6.379e-07 |
| `transformer.h.5.attn.attention.out_proj` | 128×128 | A | 1.490e-08 | 1.123e-07 | 4.470e-08 | 4.351e-07 |
| `transformer.h.5.mlp.c_fc` | 512×128 | A | 1.490e-07 | 1.218e-07 | 6.557e-07 | 5.560e-07 |
| `transformer.h.5.mlp.c_proj` | 128×512 | A | 3.539e-08 | 2.468e-07 | 1.118e-07 | 7.464e-07 |
| `transformer.h.6.attn.attention.q_proj` | 128×128 | A | 4.768e-07 | 9.485e-08 | 1.281e-06 | 4.573e-07 |
| `transformer.h.6.attn.attention.k_proj` | 128×128 | A | 3.576e-07 | 8.116e-08 | 6.258e-07 | 2.385e-07 |
| `transformer.h.6.attn.attention.v_proj` | 128×128 | A | 8.941e-08 | 1.563e-07 | 2.533e-07 | 6.108e-07 |
| `transformer.h.6.attn.attention.out_proj` | 128×128 | A | 1.490e-08 | 1.216e-07 | 5.588e-08 | 3.596e-07 |
| `transformer.h.6.mlp.c_fc` | 512×128 | A | 2.384e-07 | 1.237e-07 | 7.153e-07 | 5.839e-07 |
| `transformer.h.6.mlp.c_proj` | 128×512 | A | 3.353e-08 | 2.313e-07 | 1.099e-07 | 6.812e-07 |
| `transformer.h.7.attn.attention.q_proj` | 128×128 | A | 4.768e-07 | 9.024e-08 | 1.431e-06 | 3.284e-07 |
| `transformer.h.7.attn.attention.k_proj` | 128×128 | A | 2.384e-07 | 7.323e-08 | 5.811e-07 | 1.877e-07 |
| `transformer.h.7.attn.attention.v_proj` | 128×128 | A | 1.192e-07 | 1.897e-07 | 3.148e-07 | 6.394e-07 |
| `transformer.h.7.attn.attention.out_proj` | 128×128 | A | 2.235e-08 | 1.025e-07 | 5.588e-08 | 4.027e-07 |
| `transformer.h.7.mlp.c_fc` | 512×128 | A | 2.384e-07 | 1.037e-07 | 9.537e-07 | 6.281e-07 |
| `transformer.h.7.mlp.c_proj` | 128×512 | A | 5.215e-08 | 2.763e-07 | 1.416e-07 | 8.177e-07 |
| `lm_head` | 50257×128 | B | 2.861e-06 | 6.843e-08 | 1.431e-05 | 3.299e-07 |
