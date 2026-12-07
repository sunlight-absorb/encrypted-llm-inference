# Verification Report: `gpu` on `roneneldan/TinyStories-3M`

- **Status:** PASS
- **Timestamp (UTC):** 2026-12-07T00:10:08Z
- **Command:** `uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-3M --tokens 20 --out results/verification_gpu_3M`
- **Host:** N63B44O0 (x86_64, Python 3.12.12)
- **Encrypted layers:** 49 (Method A=48, Method B=1)
- **Setup:** keygen 0.188 s, weight encoding 0.125 s (1232 plaintexts)
- **Tolerances:** encrypted vs reference logit tol `< 0.001`, NumPy vs HF tol `< 0.0001`, near-tie gap threshold `< 0.05`
- **Timing note:** Wall-clock timings were measured on a shared host and may include CPU contention noise.

## Three-Way Prompt Comparison

Each prompt compares (i) Hugging Face `generate(do_sample=False)`, (ii) independent float64 NumPy GPT-Neo (`verify/reference_gptneo.py`), and (iii) the encrypted pipeline via `model.streaming.stream_tokens`. A step is **certified** when `max(|logits_enc - logits_ref|) < (top1_ref - top2_ref) / 2` against both the NumPy and HF references, mathematically guaranteeing greedy argmax equality.

| Prompt | Tokens | 3-Way Identical | Certified | Max |enc-np| | Max |enc-hf| | Max |np-hf| | Min Gap | Max Err/(Gap/2) | Top-5 Exact | Near-Ties | Prefill (s) | Warm Mean (s) | Status |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `Once upon a time` | 20 | yes | yes | 1.030e-04 | 1.097e-04 | 4.397e-05 | 1.369e-01 | 1.180e-03 | 20/20 | none | 0.414 | 0.096 | PASS |
| `The little dog` | 20 | yes | yes | 9.346e-05 | 1.049e-04 | 5.014e-05 | 2.824e-02 | 4.314e-03 | 20/20 | 14 | 0.296 | 0.095 | PASS |
| `Lily wanted to` | 20 | yes | yes | 1.095e-04 | 1.025e-04 | 3.948e-05 | 2.373e-02 | 6.399e-03 | 20/20 | 0 | 0.395 | 0.096 | PASS |
| `One day, Ben found` | 20 | yes | yes | 1.048e-04 | 1.040e-04 | 6.710e-05 | 1.921e-02 | 8.818e-03 | 20/20 | 5 | 0.492 | 0.096 | PASS |
| `Mom smiled and said,` | 20 | yes | yes | 8.398e-05 | 8.798e-05 | 3.622e-05 | 8.702e-02 | 1.193e-03 | 20/20 | none | 0.489 | 0.095 | PASS |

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
- Propagated forward time: 0.374 s; max abs error: `0.00012207`
- Isolated forward time: 0.381 s; max abs error: `8.58307e-06`

| Layer | Shape (out×in) | Method | Isolated max abs | Isolated L2 rel | Propagated max abs | Propagated L2 rel |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| `transformer.h.0.attn.attention.q_proj` | 128×128 | A | 3.576e-07 | 2.240e-07 | 3.874e-07 | 2.302e-07 |
| `transformer.h.0.attn.attention.k_proj` | 128×128 | A | 5.960e-07 | 2.256e-07 | 5.960e-07 | 2.250e-07 |
| `transformer.h.0.attn.attention.v_proj` | 128×128 | A | 2.980e-07 | 2.435e-07 | 1.788e-07 | 2.394e-07 |
| `transformer.h.0.attn.attention.out_proj` | 128×128 | A | 1.490e-07 | 4.244e-07 | 1.490e-07 | 4.381e-07 |
| `transformer.h.0.mlp.c_fc` | 512×128 | A | 3.278e-07 | 2.460e-07 | 3.576e-07 | 4.023e-07 |
| `transformer.h.0.mlp.c_proj` | 128×512 | A | 2.161e-07 | 7.472e-07 | 2.496e-07 | 8.620e-07 |
| `transformer.h.1.attn.attention.q_proj` | 128×128 | A | 1.907e-06 | 1.695e-07 | 3.099e-06 | 4.201e-07 |
| `transformer.h.1.attn.attention.k_proj` | 128×128 | A | 2.861e-06 | 1.837e-07 | 2.384e-06 | 2.122e-07 |
| `transformer.h.1.attn.attention.v_proj` | 128×128 | A | 2.980e-07 | 2.446e-07 | 7.749e-07 | 7.464e-07 |
| `transformer.h.1.attn.attention.out_proj` | 128×128 | A | 2.384e-07 | 4.498e-07 | 5.923e-07 | 1.854e-06 |
| `transformer.h.1.mlp.c_fc` | 512×128 | A | 4.768e-07 | 2.249e-07 | 2.861e-06 | 2.121e-06 |
| `transformer.h.1.mlp.c_proj` | 128×512 | A | 2.086e-07 | 1.158e-06 | 5.402e-07 | 2.253e-06 |
| `transformer.h.2.attn.attention.q_proj` | 128×128 | A | 2.384e-06 | 1.892e-07 | 9.537e-06 | 1.231e-06 |
| `transformer.h.2.attn.attention.k_proj` | 128×128 | A | 1.907e-06 | 2.145e-07 | 3.576e-06 | 3.706e-07 |
| `transformer.h.2.attn.attention.v_proj` | 128×128 | A | 5.364e-07 | 2.981e-07 | 2.116e-06 | 1.901e-06 |
| `transformer.h.2.attn.attention.out_proj` | 128×128 | A | 1.267e-07 | 6.955e-07 | 3.697e-07 | 1.925e-06 |
| `transformer.h.2.mlp.c_fc` | 512×128 | A | 3.874e-07 | 2.310e-07 | 4.262e-06 | 2.261e-06 |
| `transformer.h.2.mlp.c_proj` | 128×512 | A | 2.459e-07 | 1.407e-06 | 7.004e-07 | 2.935e-06 |
| `transformer.h.3.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 1.773e-07 | 9.596e-06 | 1.319e-06 |
| `transformer.h.3.attn.attention.k_proj` | 128×128 | A | 1.192e-06 | 2.120e-07 | 4.381e-06 | 5.930e-07 |
| `transformer.h.3.attn.attention.v_proj` | 128×128 | A | 2.384e-07 | 2.678e-07 | 1.870e-06 | 2.464e-06 |
| `transformer.h.3.attn.attention.out_proj` | 128×128 | A | 1.118e-07 | 8.580e-07 | 2.533e-07 | 1.772e-06 |
| `transformer.h.3.mlp.c_fc` | 512×128 | A | 4.172e-07 | 2.281e-07 | 3.934e-06 | 2.699e-06 |
| `transformer.h.3.mlp.c_proj` | 128×512 | A | 2.235e-07 | 1.414e-06 | 6.333e-07 | 3.079e-06 |
| `transformer.h.4.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 1.927e-07 | 9.537e-06 | 1.927e-06 |
| `transformer.h.4.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 2.057e-07 | 6.437e-06 | 9.523e-07 |
| `transformer.h.4.attn.attention.v_proj` | 128×128 | A | 2.980e-07 | 3.149e-07 | 1.937e-06 | 3.384e-06 |
| `transformer.h.4.attn.attention.out_proj` | 128×128 | A | 1.118e-07 | 1.075e-06 | 2.654e-07 | 2.492e-06 |
| `transformer.h.4.mlp.c_fc` | 512×128 | A | 4.172e-07 | 2.303e-07 | 5.126e-06 | 3.162e-06 |
| `transformer.h.4.mlp.c_proj` | 128×512 | A | 2.123e-07 | 1.533e-06 | 4.917e-07 | 3.527e-06 |
| `transformer.h.5.attn.attention.q_proj` | 128×128 | A | 9.537e-07 | 1.629e-07 | 1.121e-05 | 2.075e-06 |
| `transformer.h.5.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 2.123e-07 | 4.888e-06 | 1.165e-06 |
| `transformer.h.5.attn.attention.v_proj` | 128×128 | A | 2.682e-07 | 3.469e-07 | 2.101e-06 | 3.543e-06 |
| `transformer.h.5.attn.attention.out_proj` | 128×128 | A | 9.604e-08 | 1.036e-06 | 2.347e-07 | 2.128e-06 |
| `transformer.h.5.mlp.c_fc` | 512×128 | A | 5.960e-07 | 2.249e-07 | 6.676e-06 | 3.361e-06 |
| `transformer.h.5.mlp.c_proj` | 128×512 | A | 2.608e-07 | 1.627e-06 | 7.381e-07 | 4.746e-06 |
| `transformer.h.6.attn.attention.q_proj` | 128×128 | A | 9.537e-07 | 1.892e-07 | 1.192e-05 | 2.395e-06 |
| `transformer.h.6.attn.attention.k_proj` | 128×128 | A | 1.192e-06 | 1.957e-07 | 6.795e-06 | 1.664e-06 |
| `transformer.h.6.attn.attention.v_proj` | 128×128 | A | 1.788e-07 | 3.291e-07 | 2.488e-06 | 4.187e-06 |
| `transformer.h.6.attn.attention.out_proj` | 128×128 | A | 1.006e-07 | 1.259e-06 | 2.382e-07 | 2.538e-06 |
| `transformer.h.6.mlp.c_fc` | 512×128 | A | 4.768e-07 | 2.145e-07 | 5.662e-06 | 3.601e-06 |
| `transformer.h.6.mlp.c_proj` | 128×512 | A | 1.937e-07 | 1.367e-06 | 7.367e-07 | 4.143e-06 |
| `transformer.h.7.attn.attention.q_proj` | 128×128 | A | 1.431e-06 | 2.086e-07 | 8.345e-06 | 1.736e-06 |
| `transformer.h.7.attn.attention.k_proj` | 128×128 | A | 1.431e-06 | 1.914e-07 | 6.437e-06 | 1.408e-06 |
| `transformer.h.7.attn.attention.v_proj` | 128×128 | A | 2.384e-07 | 3.402e-07 | 3.897e-06 | 4.890e-06 |
| `transformer.h.7.attn.attention.out_proj` | 128×128 | A | 1.080e-07 | 6.404e-07 | 4.675e-07 | 2.662e-06 |
| `transformer.h.7.mlp.c_fc` | 512×128 | A | 4.768e-07 | 2.010e-07 | 8.047e-06 | 3.886e-06 |
| `transformer.h.7.mlp.c_proj` | 128×512 | A | 2.347e-07 | 1.388e-06 | 1.185e-06 | 5.638e-06 |
| `lm_head` | 50257×128 | B | 8.583e-06 | 1.693e-07 | 1.221e-04 | 2.154e-06 |
