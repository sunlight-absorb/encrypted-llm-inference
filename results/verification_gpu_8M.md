# Verification Report: `gpu` on `roneneldan/TinyStories-8M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-07T00:28:00Z
- **Command:** `uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-8M --tokens 10 --max-prompts 3 --out results/verification_gpu_8M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.227 s, weight encoding 0.281 s (3136 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 10 | yes | yes | 5.185e-05 | 5.329e-05 | 3.385e-05 | 9.824e-01 | 5.312e-05 | 10/10 | none | 1.419 | 0.364 | PASS |
| `The little dog` | 10 | yes | yes | 3.197e-05 | 3.165e-05 | 1.288e-05 | 3.931e-02 | 1.461e-03 | 10/10 | 5 | 1.072 | 0.364 | PASS |
| `Lily wanted to` | 10 | yes | yes | 3.591e-05 | 4.292e-05 | 2.323e-05 | 9.122e-02 | 5.096e-04 | 10/10 | none | 1.391 | 0.364 | PASS |

### Token Sequence SHA-256 Digests and Continuations

SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).

#### Prompt: `Once upon a time`
- Continuation (encrypted): `", there was a little girl named Lily. She"`
- HF SHA-256: `7887338ed770591df68f356259eabaeaef34a327be4e071198a92dbc82ccf058`
- NumPy SHA-256: `7887338ed770591df68f356259eabaeaef34a327be4e071198a92dbc82ccf058`
- Encrypted SHA-256: `7887338ed770591df68f356259eabaeaef34a327be4e071198a92dbc82ccf058`
- Encrypted calls: 634/634; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `The little dog`
- Continuation (encrypted): `" was so happy and he ran around the park with"`
- HF SHA-256: `8995b3b954d36352aa6daa9c0287e4fe5dd164144a92fc7a2ad28e9aff84d237`
- NumPy SHA-256: `8995b3b954d36352aa6daa9c0287e4fe5dd164144a92fc7a2ad28e9aff84d237`
- Encrypted SHA-256: `8995b3b954d36352aa6daa9c0287e4fe5dd164144a92fc7a2ad28e9aff84d237`
- Encrypted calls: 586/586; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `Lily wanted to`
- Continuation (encrypted): `" play with the ball, but she was afraid it"`
- HF SHA-256: `bcc8c0fb2f24e5f859fd34a0181067e077a32809ce9372c425f1dd9fc7c540df`
- NumPy SHA-256: `bcc8c0fb2f24e5f859fd34a0181067e077a32809ce9372c425f1dd9fc7c540df`
- Encrypted SHA-256: `bcc8c0fb2f24e5f859fd34a0181067e077a32809ce9372c425f1dd9fc7c540df`
- Encrypted calls: 634/634; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

## Layer-Wise Error Trace

Trace prompt: `Once upon a time` (4 tokens)
- Propagated forward time: 1.447 s; max abs error: `3.52859e-05`
- Isolated forward time: 1.452 s; max abs error: `6.19888e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 256×256 | A | 9.537e-07 | 1.716e-07 | 9.537e-07 | 1.761e-07 |
| `transformer.h.0.attn.attention.k_proj` | 256×256 | A | 1.669e-06 | 1.492e-07 | 1.669e-06 | 1.499e-07 |
| `transformer.h.0.attn.attention.v_proj` | 256×256 | A | 2.980e-07 | 3.580e-07 | 2.384e-07 | 3.586e-07 |
| `transformer.h.0.attn.attention.out_proj` | 256×256 | A | 1.751e-07 | 8.329e-07 | 2.906e-07 | 1.083e-06 |
| `transformer.h.0.mlp.c_fc` | 1024×256 | A | 6.557e-07 | 2.084e-07 | 2.325e-06 | 7.290e-07 |
| `transformer.h.0.mlp.c_proj` | 256×1024 | A | 3.949e-07 | 6.900e-07 | 4.293e-07 | 9.560e-07 |
| `transformer.h.1.attn.attention.q_proj` | 256×256 | A | 7.153e-07 | 1.705e-07 | 2.146e-06 | 6.573e-07 |
| `transformer.h.1.attn.attention.k_proj` | 256×256 | A | 8.345e-07 | 1.454e-07 | 1.669e-06 | 3.807e-07 |
| `transformer.h.1.attn.attention.v_proj` | 256×256 | A | 3.576e-07 | 2.764e-07 | 9.537e-07 | 9.098e-07 |
| `transformer.h.1.attn.attention.out_proj` | 256×256 | A | 1.788e-07 | 4.831e-07 | 4.023e-07 | 8.633e-07 |
| `transformer.h.1.mlp.c_fc` | 1024×256 | A | 5.960e-07 | 1.902e-07 | 3.248e-06 | 9.197e-07 |
| `transformer.h.1.mlp.c_proj` | 256×1024 | A | 3.278e-07 | 1.012e-06 | 6.668e-07 | 1.585e-06 |
| `transformer.h.2.attn.attention.q_proj` | 256×256 | A | 9.537e-07 | 1.728e-07 | 3.338e-06 | 8.609e-07 |
| `transformer.h.2.attn.attention.k_proj` | 256×256 | A | 1.907e-06 | 1.710e-07 | 3.815e-06 | 3.530e-07 |
| `transformer.h.2.attn.attention.v_proj` | 256×256 | A | 3.278e-07 | 3.036e-07 | 1.967e-06 | 1.485e-06 |
| `transformer.h.2.attn.attention.out_proj` | 256×256 | A | 1.984e-07 | 7.901e-07 | 4.433e-07 | 1.553e-06 |
| `transformer.h.2.mlp.c_fc` | 1024×256 | A | 7.153e-07 | 2.000e-07 | 3.928e-06 | 1.266e-06 |
| `transformer.h.2.mlp.c_proj` | 256×1024 | A | 3.949e-07 | 8.759e-07 | 6.184e-07 | 1.639e-06 |
| `transformer.h.3.attn.attention.q_proj` | 256×256 | A | 8.345e-07 | 2.054e-07 | 2.816e-06 | 9.646e-07 |
| `transformer.h.3.attn.attention.k_proj` | 256×256 | A | 1.192e-06 | 1.796e-07 | 2.444e-06 | 4.329e-07 |
| `transformer.h.3.attn.attention.v_proj` | 256×256 | A | 3.576e-07 | 2.923e-07 | 1.431e-06 | 1.564e-06 |
| `transformer.h.3.attn.attention.out_proj` | 256×256 | A | 1.863e-07 | 5.572e-07 | 4.172e-07 | 1.027e-06 |
| `transformer.h.3.mlp.c_fc` | 1024×256 | A | 6.258e-07 | 2.067e-07 | 3.219e-06 | 1.291e-06 |
| `transformer.h.3.mlp.c_proj` | 256×1024 | A | 3.949e-07 | 1.050e-06 | 6.715e-07 | 1.852e-06 |
| `transformer.h.4.attn.attention.q_proj` | 256×256 | A | 1.192e-06 | 1.933e-07 | 3.636e-06 | 9.902e-07 |
| `transformer.h.4.attn.attention.k_proj` | 256×256 | A | 1.907e-06 | 1.845e-07 | 3.099e-06 | 3.926e-07 |
| `transformer.h.4.attn.attention.v_proj` | 256×256 | A | 3.576e-07 | 2.874e-07 | 1.615e-06 | 1.537e-06 |
| `transformer.h.4.attn.attention.out_proj` | 256×256 | A | 1.695e-07 | 6.772e-07 | 4.768e-07 | 1.485e-06 |
| `transformer.h.4.mlp.c_fc` | 1024×256 | A | 1.192e-06 | 2.079e-07 | 2.995e-06 | 1.266e-06 |
| `transformer.h.4.mlp.c_proj` | 256×1024 | A | 3.278e-07 | 1.166e-06 | 6.482e-07 | 1.970e-06 |
| `transformer.h.5.attn.attention.q_proj` | 256×256 | A | 1.669e-06 | 1.805e-07 | 4.053e-06 | 7.479e-07 |
| `transformer.h.5.attn.attention.k_proj` | 256×256 | A | 2.384e-06 | 1.853e-07 | 4.768e-06 | 3.220e-07 |
| `transformer.h.5.attn.attention.v_proj` | 256×256 | A | 3.576e-07 | 3.194e-07 | 1.729e-06 | 1.831e-06 |
| `transformer.h.5.attn.attention.out_proj` | 256×256 | A | 1.746e-07 | 6.840e-07 | 4.470e-07 | 1.964e-06 |
| `transformer.h.5.mlp.c_fc` | 1024×256 | A | 7.153e-07 | 1.986e-07 | 3.338e-06 | 1.315e-06 |
| `transformer.h.5.mlp.c_proj` | 256×1024 | A | 3.837e-07 | 1.071e-06 | 5.160e-07 | 1.889e-06 |
| `transformer.h.6.attn.attention.q_proj` | 256×256 | A | 7.153e-07 | 1.758e-07 | 3.837e-06 | 1.073e-06 |
| `transformer.h.6.attn.attention.k_proj` | 256×256 | A | 1.907e-06 | 1.757e-07 | 2.384e-06 | 3.993e-07 |
| `transformer.h.6.attn.attention.v_proj` | 256×256 | A | 3.129e-07 | 3.315e-07 | 2.146e-06 | 2.083e-06 |
| `transformer.h.6.attn.attention.out_proj` | 256×256 | A | 1.621e-07 | 6.517e-07 | 4.470e-07 | 1.553e-06 |
| `transformer.h.6.mlp.c_fc` | 1024×256 | A | 9.537e-07 | 1.992e-07 | 4.023e-06 | 1.294e-06 |
| `transformer.h.6.mlp.c_proj` | 256×1024 | A | 3.427e-07 | 9.078e-07 | 7.972e-07 | 1.712e-06 |
| `transformer.h.7.attn.attention.q_proj` | 256×256 | A | 9.537e-07 | 1.815e-07 | 3.010e-06 | 9.699e-07 |
| `transformer.h.7.attn.attention.k_proj` | 256×256 | A | 1.192e-06 | 1.653e-07 | 2.339e-06 | 4.710e-07 |
| `transformer.h.7.attn.attention.v_proj` | 256×256 | A | 4.135e-07 | 3.208e-07 | 3.844e-06 | 2.216e-06 |
| `transformer.h.7.attn.attention.out_proj` | 256×256 | A | 2.384e-07 | 3.443e-07 | 9.313e-07 | 1.336e-06 |
| `transformer.h.7.mlp.c_fc` | 1024×256 | A | 8.345e-07 | 1.878e-07 | 5.305e-06 | 1.435e-06 |
| `transformer.h.7.mlp.c_proj` | 256×1024 | A | 3.949e-07 | 6.978e-07 | 1.684e-06 | 2.238e-06 |
| `lm_head` | 50257×256 | B | 6.199e-06 | 1.487e-07 | 3.529e-05 | 7.508e-07 |
