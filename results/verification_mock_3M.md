# Verification Report: `mock` on `roneneldan/TinyStories-3M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-06T23:42:03Z
- **Command:** `uv run --locked python scripts/verify.py --backend mock --model roneneldan/TinyStories-3M --tokens 20 --out results/verification_mock_3M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.000 s, weight encoding 0.104 s (1232 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 20 | yes | yes | 4.718e-05 | 4.196e-05 | 4.397e-05 | 1.369e-01 | 2.982e-04 | 20/20 | none | 0.146 | 0.029 | PASS |
| `The little dog` | 20 | yes | yes | 3.785e-05 | 5.436e-05 | 5.014e-05 | 2.824e-02 | 9.718e-04 | 20/20 | 14 | 0.125 | 0.029 | PASS |
| `Lily wanted to` | 20 | yes | yes | 3.326e-05 | 5.817e-05 | 3.948e-05 | 2.373e-02 | 1.108e-03 | 20/20 | 0 | 0.156 | 0.030 | PASS |
| `One day, Ben found` | 20 | yes | yes | 4.559e-05 | 9.298e-05 | 6.710e-05 | 1.921e-02 | 2.786e-03 | 20/20 | 5 | 0.168 | 0.033 | PASS |
| `Mom smiled and said,` | 20 | yes | yes | 3.088e-05 | 3.910e-05 | 3.622e-05 | 8.702e-02 | 4.502e-04 | 20/20 | none | 0.174 | 0.029 | PASS |

### Token Sequence SHA-256 Digests and Continuations

SHA-256 is computed over comma-separated decimal generated token IDs (`','.join(map(str, ids))`).

#### Prompt: `Once upon a time`
- Continuation (encrypted): `", there was a little girl named Lily. She loved to play outside in the sunshine. One day"`
- HF SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- NumPy SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- Encrypted SHA-256: `f96dcd5f9efe660b1b209bc4aafae46f86e4a893fc657a9fdd336931992206f4`
- Encrypted calls: 1127/1127; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `The little dog`
- Continuation (encrypted): `" was so happy that he ran around the park with the little girl. He was so happy that he"`
- HF SHA-256: `1b557d3086b765add4246b962c3803746d4e56dc1f28cbee684a9f37134b6b62`
- NumPy SHA-256: `1b557d3086b765add4246b962c3803746d4e56dc1f28cbee684a9f37134b6b62`
- Encrypted SHA-256: `1b557d3086b765add4246b962c3803746d4e56dc1f28cbee684a9f37134b6b62`
- Encrypted calls: 1078/1078; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `Lily wanted to`
- Continuation (encrypted): `" play with her toys. She saw a big box on the floor. She wanted to see what was"`
- HF SHA-256: `a266c088c58ebdaab57fc6e01b0a29177661560455df096c26bd4067fa1a472b`
- NumPy SHA-256: `a266c088c58ebdaab57fc6e01b0a29177661560455df096c26bd4067fa1a472b`
- Encrypted SHA-256: `a266c088c58ebdaab57fc6e01b0a29177661560455df096c26bd4067fa1a472b`
- Encrypted calls: 1127/1127; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `One day, Ben found`
- Continuation (encrypted): `" a big box in the park. He wanted to see what was inside. He opened the box and"`
- HF SHA-256: `b148bac2c4366302c1a307610075b770624c5c50278f4bea46f0c055709eff3f`
- NumPy SHA-256: `b148bac2c4366302c1a307610075b770624c5c50278f4bea46f0c055709eff3f`
- Encrypted SHA-256: `b148bac2c4366302c1a307610075b770624c5c50278f4bea46f0c055709eff3f`
- Encrypted calls: 1176/1176; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

#### Prompt: `Mom smiled and said,`
- Continuation (encrypted): `" \"Yes, I can help you. Let's go to the store and buy some candy.\"\n"`
- HF SHA-256: `062b3c0aad7f7949ebcad5fb6d37a28ab47431d78cd8fbafd07a0cce04513db8`
- NumPy SHA-256: `062b3c0aad7f7949ebcad5fb6d37a28ab47431d78cd8fbafd07a0cce04513db8`
- Encrypted SHA-256: `062b3c0aad7f7949ebcad5fb6d37a28ab47431d78cd8fbafd07a0cce04513db8`
- Encrypted calls: 1176/1176; first divergences: hf_vs_np=None, hf_vs_enc=None, np_vs_enc=None

## Layer-Wise Error Trace

Trace prompt: `Once upon a time` (4 tokens)
- Propagated forward time: 0.110 s; max abs error: `4.75049e-05`
- Isolated forward time: 0.127 s; max abs error: `8.58307e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 128×128 | A | 3.576e-07 | 2.128e-07 | 3.576e-07 | 2.128e-07 |
| `transformer.h.0.attn.attention.k_proj` | 128×128 | A | 5.960e-07 | 2.112e-07 | 5.960e-07 | 2.112e-07 |
| `transformer.h.0.attn.attention.v_proj` | 128×128 | A | 1.788e-07 | 1.801e-07 | 1.788e-07 | 1.801e-07 |
| `transformer.h.0.attn.attention.out_proj` | 128×128 | A | 1.192e-07 | 1.923e-07 | 1.192e-07 | 2.008e-07 |
| `transformer.h.0.mlp.c_fc` | 512×128 | A | 3.576e-07 | 2.083e-07 | 3.576e-07 | 2.492e-07 |
| `transformer.h.0.mlp.c_proj` | 128×512 | A | 7.451e-08 | 1.710e-07 | 7.451e-08 | 2.508e-07 |
| `transformer.h.1.attn.attention.q_proj` | 128×128 | A | 1.907e-06 | 1.699e-07 | 1.907e-06 | 2.354e-07 |
| `transformer.h.1.attn.attention.k_proj` | 128×128 | A | 2.861e-06 | 1.847e-07 | 2.384e-06 | 1.933e-07 |
| `transformer.h.1.attn.attention.v_proj` | 128×128 | A | 2.980e-07 | 2.037e-07 | 3.278e-07 | 3.178e-07 |
| `transformer.h.1.attn.attention.out_proj` | 128×128 | A | 1.788e-07 | 2.441e-07 | 5.215e-07 | 1.375e-06 |
| `transformer.h.1.mlp.c_fc` | 512×128 | A | 5.364e-07 | 2.010e-07 | 2.019e-06 | 1.403e-06 |
| `transformer.h.1.mlp.c_proj` | 128×512 | A | 4.470e-08 | 2.067e-07 | 2.906e-07 | 1.240e-06 |
| `transformer.h.2.attn.attention.q_proj` | 128×128 | A | 2.384e-06 | 1.872e-07 | 5.245e-06 | 6.397e-07 |
| `transformer.h.2.attn.attention.k_proj` | 128×128 | A | 1.907e-06 | 2.138e-07 | 2.861e-06 | 2.864e-07 |
| `transformer.h.2.attn.attention.v_proj` | 128×128 | A | 5.364e-07 | 2.558e-07 | 1.013e-06 | 1.206e-06 |
| `transformer.h.2.attn.attention.out_proj` | 128×128 | A | 4.843e-08 | 1.781e-07 | 2.310e-07 | 1.273e-06 |
| `transformer.h.2.mlp.c_fc` | 512×128 | A | 3.576e-07 | 2.087e-07 | 2.295e-06 | 1.360e-06 |
| `transformer.h.2.mlp.c_proj` | 128×512 | A | 5.402e-08 | 2.506e-07 | 3.129e-07 | 1.567e-06 |
| `transformer.h.3.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 1.746e-07 | 6.914e-06 | 8.627e-07 |
| `transformer.h.3.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 2.090e-07 | 2.861e-06 | 3.954e-07 |
| `transformer.h.3.attn.attention.v_proj` | 128×128 | A | 2.384e-07 | 2.244e-07 | 1.520e-06 | 1.528e-06 |
| `transformer.h.3.attn.attention.out_proj` | 128×128 | A | 5.215e-08 | 1.980e-07 | 1.490e-07 | 8.287e-07 |
| `transformer.h.3.mlp.c_fc` | 512×128 | A | 4.172e-07 | 2.053e-07 | 2.563e-06 | 1.581e-06 |
| `transformer.h.3.mlp.c_proj` | 128×512 | A | 4.470e-08 | 2.433e-07 | 3.651e-07 | 1.507e-06 |
| `transformer.h.4.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 1.880e-07 | 7.778e-06 | 1.355e-06 |
| `transformer.h.4.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 2.026e-07 | 4.411e-06 | 5.149e-07 |
| `transformer.h.4.attn.attention.v_proj` | 128×128 | A | 2.980e-07 | 2.349e-07 | 1.043e-06 | 1.837e-06 |
| `transformer.h.4.attn.attention.out_proj` | 128×128 | A | 1.863e-08 | 1.463e-07 | 1.118e-07 | 1.090e-06 |
| `transformer.h.4.mlp.c_fc` | 512×128 | A | 4.172e-07 | 2.075e-07 | 2.647e-06 | 1.650e-06 |
| `transformer.h.4.mlp.c_proj` | 128×512 | A | 4.470e-08 | 2.764e-07 | 4.061e-07 | 1.837e-06 |
| `transformer.h.5.attn.attention.q_proj` | 128×128 | A | 1.192e-06 | 1.646e-07 | 7.153e-06 | 1.295e-06 |
| `transformer.h.5.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 2.103e-07 | 2.980e-06 | 6.117e-07 |
| `transformer.h.5.attn.attention.v_proj` | 128×128 | A | 2.086e-07 | 2.466e-07 | 1.073e-06 | 1.791e-06 |
| `transformer.h.5.attn.attention.out_proj` | 128×128 | A | 2.608e-08 | 1.732e-07 | 1.244e-07 | 9.544e-07 |
| `transformer.h.5.mlp.c_fc` | 512×128 | A | 5.960e-07 | 2.064e-07 | 3.099e-06 | 1.604e-06 |
| `transformer.h.5.mlp.c_proj` | 128×512 | A | 5.960e-08 | 2.836e-07 | 4.387e-07 | 2.102e-06 |
| `transformer.h.6.attn.attention.q_proj` | 128×128 | A | 9.537e-07 | 1.920e-07 | 4.888e-06 | 1.092e-06 |
| `transformer.h.6.attn.attention.k_proj` | 128×128 | A | 1.192e-06 | 1.949e-07 | 3.695e-06 | 7.369e-07 |
| `transformer.h.6.attn.attention.v_proj` | 128×128 | A | 1.788e-07 | 2.303e-07 | 1.192e-06 | 1.978e-06 |
| `transformer.h.6.attn.attention.out_proj` | 128×128 | A | 2.235e-08 | 1.703e-07 | 1.006e-07 | 9.265e-07 |
| `transformer.h.6.mlp.c_fc` | 512×128 | A | 4.768e-07 | 1.987e-07 | 3.025e-06 | 1.629e-06 |
| `transformer.h.6.mlp.c_proj` | 128×512 | A | 5.960e-08 | 2.649e-07 | 3.129e-07 | 1.824e-06 |
| `transformer.h.7.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 2.060e-07 | 4.768e-06 | 8.738e-07 |
| `transformer.h.7.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 1.849e-07 | 3.129e-06 | 6.227e-07 |
| `transformer.h.7.attn.attention.v_proj` | 128×128 | A | 1.788e-07 | 2.507e-07 | 1.542e-06 | 2.180e-06 |
| `transformer.h.7.attn.attention.out_proj` | 128×128 | A | 4.470e-08 | 1.776e-07 | 1.751e-07 | 9.174e-07 |
| `transformer.h.7.mlp.c_fc` | 512×128 | A | 4.768e-07 | 1.887e-07 | 3.576e-06 | 1.723e-06 |
| `transformer.h.7.mlp.c_proj` | 128×512 | A | 1.043e-07 | 3.100e-07 | 6.557e-07 | 2.638e-06 |
| `lm_head` | 50257×128 | B | 8.583e-06 | 1.692e-07 | 4.750e-05 | 8.833e-07 |
