# Verification Report: `mock` on `roneneldan/TinyStories-1M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-06T23:41:53Z
- **Command:** `uv run --locked python scripts/verify.py --backend mock --model roneneldan/TinyStories-1M --tokens 20 --out results/verification_mock_1M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.000 s, weight encoding 0.047 s (552 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 20 | yes | yes | 5.561e-05 | 6.676e-05 | 7.953e-05 | 6.127e-02 | 1.026e-03 | 20/20 | none | 0.114 | 0.026 | PASS |
| `The little dog` | 20 | yes | yes | 6.613e-05 | 6.700e-05 | 4.942e-05 | 3.616e-02 | 1.404e-03 | 20/20 | 19 | 0.137 | 0.031 | PASS |
| `Lily wanted to` | 20 | yes | yes | 9.398e-05 | 7.725e-05 | 8.260e-05 | 1.872e-01 | 3.242e-04 | 20/20 | none | 0.108 | 0.018 | PASS |
| `One day, Ben found` | 20 | yes | yes | 7.651e-05 | 9.918e-05 | 5.747e-05 | 3.634e-02 | 1.874e-03 | 20/20 | 8 | 0.111 | 0.013 | PASS |
| `Mom smiled and said,` | 20 | yes | yes | 6.740e-05 | 9.346e-05 | 6.859e-05 | 1.678e-01 | 4.779e-04 | 20/20 | none | 0.119 | 0.011 | PASS |

### Token Sequence SHA-256 Digests and Continuations

SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).

#### Prompt: `Once upon a time`
- Continuation (encrypted): `", there was a little girl named Lily. She loved to play outside in the sunshine. One day"`
- HF SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- NumPy SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- Encrypted SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- Encrypted calls: 1127/1127; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `The little dog`
- Continuation (encrypted): `" was very scared. He wanted to go back to the park and play with his friends. He was"`
- HF SHA-256: `d96454f1515dcbd477acb26cb4d03da1817152f2a53b8c35e9c0c4365a6b31ce`
- NumPy SHA-256: `d96454f1515dcbd477acb26cb4d03da1817152f2a53b8c35e9c0c4365a6b31ce`
- Encrypted SHA-256: `d96454f1515dcbd477acb26cb4d03da1817152f2a53b8c35e9c0c4365a6b31ce`
- Encrypted calls: 1078/1078; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `Lily wanted to`
- Continuation (encrypted): `" go to the park. She saw a big slide and wanted to go on it. She ran to"`
- HF SHA-256: `3e827781ea2d8a6e3cc9cf21ab37cff35cef2122e259fd247d0aa9671326b28c`
- NumPy SHA-256: `3e827781ea2d8a6e3cc9cf21ab37cff35cef2122e259fd247d0aa9671326b28c`
- Encrypted SHA-256: `3e827781ea2d8a6e3cc9cf21ab37cff35cef2122e259fd247d0aa9671326b28c`
- Encrypted calls: 1127/1127; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `One day, Ben found`
- Continuation (encrypted): `" a big box in the garage. He wanted to open it, but he was too small. He"`
- HF SHA-256: `2d30aa960c5d20fe45c28119a32f066048fe7daa2bd93d26c9f72b7e0bc1f9b4`
- NumPy SHA-256: `2d30aa960c5d20fe45c28119a32f066048fe7daa2bd93d26c9f72b7e0bc1f9b4`
- Encrypted SHA-256: `2d30aa960c5d20fe45c28119a32f066048fe7daa2bd93d26c9f72b7e0bc1f9b4`
- Encrypted calls: 1176/1176; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `Mom smiled and said,`
- Continuation (encrypted): `" \"Yes, I will!\"\n\nThey went to the park and played on the swings. They"`
- HF SHA-256: `0995f850c93d5c1cf8c304cbd38586c1c0d1b1188a31974dfa0eb2806a015a30`
- NumPy SHA-256: `0995f850c93d5c1cf8c304cbd38586c1c0d1b1188a31974dfa0eb2806a015a30`
- Encrypted SHA-256: `0995f850c93d5c1cf8c304cbd38586c1c0d1b1188a31974dfa0eb2806a015a30`
- Encrypted calls: 1176/1176; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

## Layer-Wise Error Trace

Trace prompt: `Once upon a time` (4 tokens)
- Propagated forward time: 0.038 s; max abs error: `3.14713e-05`
- Isolated forward time: 0.084 s; max abs error: `6.67572e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 64×64 | A | 4.768e-07 | 1.520e-07 | 4.768e-07 | 1.520e-07 |
| `transformer.h.0.attn.attention.k_proj` | 64×64 | A | 3.576e-07 | 1.489e-07 | 3.576e-07 | 1.489e-07 |
| `transformer.h.0.attn.attention.v_proj` | 64×64 | A | 1.192e-07 | 1.632e-07 | 1.192e-07 | 1.632e-07 |
| `transformer.h.0.attn.attention.out_proj` | 64×64 | A | 1.490e-08 | 1.131e-07 | 1.490e-08 | 1.372e-07 |
| `transformer.h.0.mlp.c_fc` | 256×64 | A | 2.980e-07 | 1.500e-07 | 2.980e-07 | 1.579e-07 |
| `transformer.h.0.mlp.c_proj` | 64×256 | A | 7.451e-08 | 1.640e-07 | 9.686e-08 | 2.033e-07 |
| `transformer.h.1.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.323e-07 | 8.345e-07 | 2.253e-07 |
| `transformer.h.1.attn.attention.k_proj` | 64×64 | A | 4.768e-07 | 1.184e-07 | 7.153e-07 | 1.909e-07 |
| `transformer.h.1.attn.attention.v_proj` | 64×64 | A | 2.384e-07 | 1.448e-07 | 3.576e-07 | 2.154e-07 |
| `transformer.h.1.attn.attention.out_proj` | 64×64 | A | 4.470e-08 | 1.033e-07 | 5.215e-08 | 1.377e-07 |
| `transformer.h.1.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.473e-07 | 3.576e-07 | 3.027e-07 |
| `transformer.h.1.mlp.c_proj` | 64×256 | A | 3.353e-08 | 1.452e-07 | 7.451e-08 | 2.903e-07 |
| `transformer.h.2.attn.attention.q_proj` | 64×64 | A | 1.907e-06 | 1.483e-07 | 1.907e-06 | 2.023e-07 |
| `transformer.h.2.attn.attention.k_proj` | 64×64 | A | 1.431e-06 | 1.016e-07 | 1.431e-06 | 1.233e-07 |
| `transformer.h.2.attn.attention.v_proj` | 64×64 | A | 1.788e-07 | 1.449e-07 | 2.384e-07 | 2.686e-07 |
| `transformer.h.2.attn.attention.out_proj` | 64×64 | A | 4.470e-08 | 1.277e-07 | 2.626e-07 | 9.480e-07 |
| `transformer.h.2.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.412e-07 | 9.835e-07 | 1.074e-06 |
| `transformer.h.2.mlp.c_proj` | 64×256 | A | 2.980e-08 | 1.840e-07 | 1.639e-07 | 1.012e-06 |
| `transformer.h.3.attn.attention.q_proj` | 64×64 | A | 1.192e-06 | 1.322e-07 | 3.815e-06 | 5.924e-07 |
| `transformer.h.3.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 9.876e-08 | 2.265e-06 | 2.194e-07 |
| `transformer.h.3.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.169e-07 | 5.290e-07 | 7.183e-07 |
| `transformer.h.3.attn.attention.out_proj` | 64×64 | A | 2.980e-08 | 1.256e-07 | 6.706e-08 | 5.014e-07 |
| `transformer.h.3.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.524e-07 | 1.669e-06 | 1.236e-06 |
| `transformer.h.3.mlp.c_proj` | 64×256 | A | 2.608e-08 | 2.356e-07 | 1.062e-07 | 1.094e-06 |
| `transformer.h.4.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.237e-07 | 1.121e-05 | 1.022e-06 |
| `transformer.h.4.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.196e-07 | 2.816e-06 | 3.434e-07 |
| `transformer.h.4.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.348e-07 | 4.768e-07 | 9.315e-07 |
| `transformer.h.4.attn.attention.out_proj` | 64×64 | A | 9.313e-09 | 1.102e-07 | 2.608e-08 | 5.255e-07 |
| `transformer.h.4.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.417e-07 | 1.229e-06 | 1.220e-06 |
| `transformer.h.4.mlp.c_proj` | 64×256 | A | 2.608e-08 | 2.502e-07 | 1.136e-07 | 1.180e-06 |
| `transformer.h.5.attn.attention.q_proj` | 64×64 | A | 9.537e-07 | 1.189e-07 | 5.245e-06 | 7.089e-07 |
| `transformer.h.5.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.383e-07 | 2.414e-06 | 3.976e-07 |
| `transformer.h.5.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.507e-07 | 5.094e-07 | 1.080e-06 |
| `transformer.h.5.attn.attention.out_proj` | 64×64 | A | 1.118e-08 | 1.262e-07 | 3.481e-08 | 4.961e-07 |
| `transformer.h.5.mlp.c_fc` | 256×64 | A | 1.490e-07 | 1.571e-07 | 1.311e-06 | 1.334e-06 |
| `transformer.h.5.mlp.c_proj` | 64×256 | A | 1.956e-08 | 2.499e-07 | 9.441e-08 | 1.277e-06 |
| `transformer.h.6.attn.attention.q_proj` | 64×64 | A | 1.252e-06 | 1.606e-07 | 3.815e-06 | 6.502e-07 |
| `transformer.h.6.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.221e-07 | 3.099e-06 | 3.083e-07 |
| `transformer.h.6.attn.attention.v_proj` | 64×64 | A | 6.706e-08 | 1.534e-07 | 3.949e-07 | 1.056e-06 |
| `transformer.h.6.attn.attention.out_proj` | 64×64 | A | 1.118e-08 | 1.297e-07 | 3.353e-08 | 6.132e-07 |
| `transformer.h.6.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.455e-07 | 1.550e-06 | 1.504e-06 |
| `transformer.h.6.mlp.c_proj` | 64×256 | A | 2.282e-08 | 2.753e-07 | 1.201e-07 | 1.413e-06 |
| `transformer.h.7.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.456e-07 | 4.590e-06 | 8.415e-07 |
| `transformer.h.7.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.406e-07 | 1.907e-06 | 3.454e-07 |
| `transformer.h.7.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.567e-07 | 5.215e-07 | 1.001e-06 |
| `transformer.h.7.attn.attention.out_proj` | 64×64 | A | 1.863e-08 | 1.682e-07 | 4.470e-08 | 7.696e-07 |
| `transformer.h.7.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.399e-07 | 1.542e-06 | 1.315e-06 |
| `transformer.h.7.mlp.c_proj` | 64×256 | A | 3.353e-08 | 3.556e-07 | 1.369e-07 | 2.083e-06 |
| `lm_head` | 50257×64 | B | 6.676e-06 | 1.332e-07 | 3.147e-05 | 7.257e-07 |
