# Verification Report: `gpu` on `roneneldan/TinyStories-1M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-07T00:09:52Z
- **Command:** `uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-1M --tokens 20 --out results/verification_gpu_1M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.231 s, weight encoding 0.061 s (552 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 20 | yes | yes | 1.753e-04 | 1.879e-04 | 7.953e-05 | 6.127e-02 | 5.471e-03 | 20/20 | none | 0.172 | 0.037 | PASS |
| `The little dog` | 20 | yes | yes | 1.664e-04 | 1.678e-04 | 4.942e-05 | 3.616e-02 | 7.533e-03 | 20/20 | 19 | 0.118 | 0.037 | PASS |
| `Lily wanted to` | 20 | yes | yes | 2.100e-04 | 1.917e-04 | 8.260e-05 | 1.872e-01 | 1.576e-03 | 20/20 | none | 0.156 | 0.037 | PASS |
| `One day, Ben found` | 20 | yes | yes | 1.994e-04 | 1.984e-04 | 5.747e-05 | 3.634e-02 | 9.719e-03 | 20/20 | 8 | 0.193 | 0.037 | PASS |
| `Mom smiled and said,` | 20 | yes | yes | 1.817e-04 | 1.812e-04 | 6.859e-05 | 1.678e-01 | 1.689e-03 | 20/20 | none | 0.221 | 0.037 | PASS |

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
- Propagated forward time: 0.142 s; max abs error: `0.000186205`
- Isolated forward time: 0.147 s; max abs error: `6.67572e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 64×64 | A | 4.768e-07 | 1.551e-07 | 7.153e-07 | 1.714e-07 |
| `transformer.h.0.attn.attention.k_proj` | 64×64 | A | 3.576e-07 | 1.563e-07 | 3.576e-07 | 1.519e-07 |
| `transformer.h.0.attn.attention.v_proj` | 64×64 | A | 1.192e-07 | 2.203e-07 | 1.490e-07 | 2.345e-07 |
| `transformer.h.0.attn.attention.out_proj` | 64×64 | A | 6.193e-08 | 7.935e-07 | 8.009e-08 | 7.985e-07 |
| `transformer.h.0.mlp.c_fc` | 256×64 | A | 3.576e-07 | 1.731e-07 | 3.576e-07 | 2.464e-07 |
| `transformer.h.0.mlp.c_proj` | 64×256 | A | 1.639e-07 | 5.095e-07 | 1.490e-07 | 5.203e-07 |
| `transformer.h.1.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.348e-07 | 1.192e-06 | 3.238e-07 |
| `transformer.h.1.attn.attention.k_proj` | 64×64 | A | 4.768e-07 | 1.251e-07 | 1.431e-06 | 2.604e-07 |
| `transformer.h.1.attn.attention.v_proj` | 64×64 | A | 2.384e-07 | 1.669e-07 | 4.172e-07 | 3.994e-07 |
| `transformer.h.1.attn.attention.out_proj` | 64×64 | A | 8.941e-08 | 2.803e-07 | 1.192e-07 | 3.479e-07 |
| `transformer.h.1.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.959e-07 | 4.321e-07 | 6.681e-07 |
| `transformer.h.1.mlp.c_proj` | 64×256 | A | 1.453e-07 | 7.793e-07 | 2.235e-07 | 1.051e-06 |
| `transformer.h.2.attn.attention.q_proj` | 64×64 | A | 1.907e-06 | 1.431e-07 | 3.815e-06 | 4.104e-07 |
| `transformer.h.2.attn.attention.k_proj` | 64×64 | A | 1.431e-06 | 9.996e-08 | 2.861e-06 | 1.982e-07 |
| `transformer.h.2.attn.attention.v_proj` | 64×64 | A | 1.788e-07 | 1.708e-07 | 6.035e-07 | 6.972e-07 |
| `transformer.h.2.attn.attention.out_proj` | 64×64 | A | 7.451e-08 | 3.909e-07 | 6.817e-07 | 2.076e-06 |
| `transformer.h.2.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.765e-07 | 2.265e-06 | 2.504e-06 |
| `transformer.h.2.mlp.c_proj` | 64×256 | A | 1.360e-07 | 1.181e-06 | 4.433e-07 | 2.716e-06 |
| `transformer.h.3.attn.attention.q_proj` | 64×64 | A | 1.192e-06 | 1.354e-07 | 8.821e-06 | 1.210e-06 |
| `transformer.h.3.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.038e-07 | 8.941e-06 | 5.499e-07 |
| `transformer.h.3.attn.attention.v_proj` | 64×64 | A | 1.192e-07 | 1.745e-07 | 1.371e-06 | 1.666e-06 |
| `transformer.h.3.attn.attention.out_proj` | 64×64 | A | 6.706e-08 | 5.735e-07 | 1.807e-07 | 1.232e-06 |
| `transformer.h.3.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.866e-07 | 2.861e-06 | 2.733e-06 |
| `transformer.h.3.mlp.c_proj` | 64×256 | A | 1.341e-07 | 1.525e-06 | 2.747e-07 | 2.880e-06 |
| `transformer.h.4.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.247e-07 | 1.454e-05 | 2.380e-06 |
| `transformer.h.4.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.228e-07 | 7.093e-06 | 8.798e-07 |
| `transformer.h.4.attn.attention.v_proj` | 64×64 | A | 1.043e-07 | 2.128e-07 | 1.207e-06 | 2.652e-06 |
| `transformer.h.4.attn.attention.out_proj` | 64×64 | A | 6.735e-08 | 1.347e-06 | 8.568e-08 | 1.875e-06 |
| `transformer.h.4.mlp.c_fc` | 256×64 | A | 2.086e-07 | 1.727e-07 | 3.099e-06 | 3.335e-06 |
| `transformer.h.4.mlp.c_proj` | 64×256 | A | 1.490e-07 | 1.893e-06 | 2.645e-07 | 3.917e-06 |
| `transformer.h.5.attn.attention.q_proj` | 64×64 | A | 9.537e-07 | 1.240e-07 | 3.195e-05 | 3.027e-06 |
| `transformer.h.5.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.387e-07 | 7.153e-06 | 1.365e-06 |
| `transformer.h.5.attn.attention.v_proj` | 64×64 | A | 1.043e-07 | 2.644e-07 | 1.371e-06 | 3.552e-06 |
| `transformer.h.5.attn.attention.out_proj` | 64×64 | A | 7.823e-08 | 1.294e-06 | 1.185e-07 | 2.005e-06 |
| `transformer.h.5.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.994e-07 | 3.755e-06 | 4.720e-06 |
| `transformer.h.5.mlp.c_proj` | 64×256 | A | 1.849e-07 | 2.662e-06 | 3.539e-07 | 5.045e-06 |
| `transformer.h.6.attn.attention.q_proj` | 64×64 | A | 1.252e-06 | 1.638e-07 | 4.148e-05 | 3.331e-06 |
| `transformer.h.6.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.206e-07 | 8.583e-06 | 9.943e-07 |
| `transformer.h.6.attn.attention.v_proj` | 64×64 | A | 9.686e-08 | 2.653e-07 | 2.131e-06 | 4.257e-06 |
| `transformer.h.6.attn.attention.out_proj` | 64×64 | A | 6.938e-08 | 1.366e-06 | 1.572e-07 | 2.876e-06 |
| `transformer.h.6.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.804e-07 | 5.409e-06 | 5.771e-06 |
| `transformer.h.6.mlp.c_proj` | 64×256 | A | 1.229e-07 | 2.174e-06 | 2.980e-07 | 5.804e-06 |
| `transformer.h.7.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.478e-07 | 1.884e-05 | 3.785e-06 |
| `transformer.h.7.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.429e-07 | 1.585e-05 | 1.875e-06 |
| `transformer.h.7.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 2.388e-07 | 2.712e-06 | 5.326e-06 |
| `transformer.h.7.attn.attention.out_proj` | 64×64 | A | 7.544e-08 | 1.407e-06 | 2.608e-07 | 3.712e-06 |
| `transformer.h.7.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.564e-07 | 8.941e-06 | 6.784e-06 |
| `transformer.h.7.mlp.c_proj` | 64×256 | A | 1.565e-07 | 2.231e-06 | 8.252e-07 | 9.939e-06 |
| `lm_head` | 50257×64 | B | 6.676e-06 | 1.332e-07 | 1.862e-04 | 3.814e-06 |
