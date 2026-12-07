# Verification Report: `openfhe` on `roneneldan/TinyStories-1M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-06T23:37:13Z
- **Command:** `uv run --locked python scripts/verify.py --backend openfhe --model roneneldan/TinyStories-1M --tokens 8 --max-prompts 2 --out results/verification_openfhe_1M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.025 s, weight encoding 0.862 s (552 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 8 | yes | yes | 4.805e-05 | 6.354e-05 | 4.627e-05 | 8.715e-01 | 9.721e-05 | 8/8 | none | 9.211 | 3.957 | PASS |
| `The little dog` | 8 | yes | yes | 4.739e-05 | 4.792e-05 | 2.693e-05 | 1.031e-01 | 3.107e-04 | 8/8 | none | 10.409 | 26.232 | PASS |

### Token Sequence SHA-256 Digests and Continuations

SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).

#### Prompt: `Once upon a time`
- Continuation (encrypted): `, there was a little girl named Lily`
- HF SHA-256: `da581d29b7727a4d97830b9c312734a88c8eb392707cf02a33bd3ef9123fcf1c`
- NumPy SHA-256: `da581d29b7727a4d97830b9c312734a88c8eb392707cf02a33bd3ef9123fcf1c`
- Encrypted SHA-256: `da581d29b7727a4d97830b9c312734a88c8eb392707cf02a33bd3ef9123fcf1c`
- Encrypted calls: 539/539; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `The little dog`
- Continuation (encrypted): ` was very scared. He wanted to go`
- HF SHA-256: `b924c7defaf7d8c1c2a08df3338f6df159f996d9a6dbd85ce6355536edcd8415`
- NumPy SHA-256: `b924c7defaf7d8c1c2a08df3338f6df159f996d9a6dbd85ce6355536edcd8415`
- Encrypted SHA-256: `b924c7defaf7d8c1c2a08df3338f6df159f996d9a6dbd85ce6355536edcd8415`
- Encrypted calls: 490/490; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

## Layer-Wise Error Trace

Trace prompt: `Once upon a time` (4 tokens)
- Propagated forward time: 147.361 s; max abs error: `5.14984e-05`
- Isolated forward time: 115.306 s; max abs error: `6.67572e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 64×64 | A | 4.768e-07 | 1.523e-07 | 4.768e-07 | 1.522e-07 |
| `transformer.h.0.attn.attention.k_proj` | 64×64 | A | 3.576e-07 | 1.457e-07 | 3.576e-07 | 1.491e-07 |
| `transformer.h.0.attn.attention.v_proj` | 64×64 | A | 1.192e-07 | 1.670e-07 | 1.192e-07 | 1.632e-07 |
| `transformer.h.0.attn.attention.out_proj` | 64×64 | A | 1.490e-08 | 1.293e-07 | 1.863e-08 | 1.482e-07 |
| `transformer.h.0.mlp.c_fc` | 256×64 | A | 2.980e-07 | 1.489e-07 | 2.980e-07 | 1.593e-07 |
| `transformer.h.0.mlp.c_proj` | 64×256 | A | 7.451e-08 | 1.650e-07 | 8.196e-08 | 2.027e-07 |
| `transformer.h.1.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.321e-07 | 8.345e-07 | 2.423e-07 |
| `transformer.h.1.attn.attention.k_proj` | 64×64 | A | 4.768e-07 | 1.186e-07 | 7.153e-07 | 1.855e-07 |
| `transformer.h.1.attn.attention.v_proj` | 64×64 | A | 2.384e-07 | 1.451e-07 | 3.576e-07 | 2.216e-07 |
| `transformer.h.1.attn.attention.out_proj` | 64×64 | A | 4.470e-08 | 1.039e-07 | 5.960e-08 | 1.472e-07 |
| `transformer.h.1.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.468e-07 | 2.980e-07 | 2.998e-07 |
| `transformer.h.1.mlp.c_proj` | 64×256 | A | 4.470e-08 | 1.554e-07 | 7.451e-08 | 2.933e-07 |
| `transformer.h.2.attn.attention.q_proj` | 64×64 | A | 2.861e-06 | 1.583e-07 | 2.861e-06 | 2.475e-07 |
| `transformer.h.2.attn.attention.k_proj` | 64×64 | A | 1.431e-06 | 1.025e-07 | 1.431e-06 | 1.138e-07 |
| `transformer.h.2.attn.attention.v_proj` | 64×64 | A | 1.788e-07 | 1.448e-07 | 2.980e-07 | 2.770e-07 |
| `transformer.h.2.attn.attention.out_proj` | 64×64 | A | 4.470e-08 | 1.337e-07 | 2.282e-07 | 9.875e-07 |
| `transformer.h.2.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.422e-07 | 1.237e-06 | 1.221e-06 |
| `transformer.h.2.mlp.c_proj` | 64×256 | A | 2.980e-08 | 1.920e-07 | 1.788e-07 | 1.112e-06 |
| `transformer.h.3.attn.attention.q_proj` | 64×64 | A | 1.192e-06 | 1.326e-07 | 5.007e-06 | 6.141e-07 |
| `transformer.h.3.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 9.881e-08 | 1.907e-06 | 2.195e-07 |
| `transformer.h.3.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.157e-07 | 4.917e-07 | 7.171e-07 |
| `transformer.h.3.attn.attention.out_proj` | 64×64 | A | 2.980e-08 | 1.292e-07 | 6.706e-08 | 4.595e-07 |
| `transformer.h.3.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.519e-07 | 1.520e-06 | 1.436e-06 |
| `transformer.h.3.mlp.c_proj` | 64×256 | A | 2.608e-08 | 2.418e-07 | 2.303e-07 | 1.309e-06 |
| `transformer.h.4.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.232e-07 | 5.484e-06 | 8.796e-07 |
| `transformer.h.4.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.180e-07 | 3.889e-06 | 4.147e-07 |
| `transformer.h.4.attn.attention.v_proj` | 64×64 | A | 7.451e-08 | 1.319e-07 | 6.706e-07 | 1.211e-06 |
| `transformer.h.4.attn.attention.out_proj` | 64×64 | A | 1.118e-08 | 1.547e-07 | 6.519e-08 | 7.764e-07 |
| `transformer.h.4.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.412e-07 | 1.285e-06 | 1.411e-06 |
| `transformer.h.4.mlp.c_proj` | 64×256 | A | 2.608e-08 | 2.594e-07 | 1.285e-07 | 1.453e-06 |
| `transformer.h.5.attn.attention.q_proj` | 64×64 | A | 9.537e-07 | 1.188e-07 | 1.001e-05 | 1.078e-06 |
| `transformer.h.5.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.378e-07 | 2.623e-06 | 5.285e-07 |
| `transformer.h.5.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.541e-07 | 5.066e-07 | 1.195e-06 |
| `transformer.h.5.attn.attention.out_proj` | 64×64 | A | 1.118e-08 | 1.616e-07 | 3.912e-08 | 5.259e-07 |
| `transformer.h.5.mlp.c_fc` | 256×64 | A | 1.788e-07 | 1.589e-07 | 1.475e-06 | 1.598e-06 |
| `transformer.h.5.mlp.c_proj` | 64×256 | A | 1.863e-08 | 2.745e-07 | 1.332e-07 | 1.667e-06 |
| `transformer.h.6.attn.attention.q_proj` | 64×64 | A | 1.252e-06 | 1.600e-07 | 8.821e-06 | 1.022e-06 |
| `transformer.h.6.attn.attention.k_proj` | 64×64 | A | 9.537e-07 | 1.222e-07 | 3.099e-06 | 3.089e-07 |
| `transformer.h.6.attn.attention.v_proj` | 64×64 | A | 6.706e-08 | 1.543e-07 | 6.557e-07 | 1.415e-06 |
| `transformer.h.6.attn.attention.out_proj` | 64×64 | A | 1.118e-08 | 1.824e-07 | 3.725e-08 | 6.800e-07 |
| `transformer.h.6.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.457e-07 | 1.818e-06 | 1.648e-06 |
| `transformer.h.6.mlp.c_proj` | 64×256 | A | 2.328e-08 | 2.968e-07 | 1.285e-07 | 1.627e-06 |
| `transformer.h.7.attn.attention.q_proj` | 64×64 | A | 7.153e-07 | 1.455e-07 | 5.722e-06 | 9.246e-07 |
| `transformer.h.7.attn.attention.k_proj` | 64×64 | A | 7.153e-07 | 1.418e-07 | 2.891e-06 | 4.539e-07 |
| `transformer.h.7.attn.attention.v_proj` | 64×64 | A | 8.941e-08 | 1.578e-07 | 5.960e-07 | 1.203e-06 |
| `transformer.h.7.attn.attention.out_proj` | 64×64 | A | 2.235e-08 | 2.082e-07 | 4.843e-08 | 8.180e-07 |
| `transformer.h.7.mlp.c_fc` | 256×64 | A | 2.384e-07 | 1.392e-07 | 3.397e-06 | 1.783e-06 |
| `transformer.h.7.mlp.c_proj` | 64×256 | A | 3.539e-08 | 3.729e-07 | 2.123e-07 | 2.516e-06 |
| `lm_head` | 50257×64 | B | 6.676e-06 | 1.332e-07 | 5.150e-05 | 8.621e-07 |
