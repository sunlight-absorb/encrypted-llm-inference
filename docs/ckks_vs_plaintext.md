# Transformer inference: CKKS and plaintext

## Summary: the five most important differences

1. **Data.** A 128-value float32 activation takes 512 bytes. As a CKKS ciphertext it takes 1,049,681 bytes (about 2,050 times more). Every weight matrix also becomes encoded plaintexts of about 575 KB each.
2. **Arithmetic.** A matrix-vector product becomes plaintext multiplies, slot rotations (Galois automorphism plus key switching) and additions. One 128 x 128 product took 0.0013 ms in NumPy and 48 ms encrypted, end to end. That is a factor of about 36,000.
3. **Depth.** The scheme has a fixed multiplicative budget. Here the budget is 2 levels. One linear layer uses 1 level. A third multiply on one ciphertext fails when you decrypt it. The client therefore decrypts and re-encrypts after every linear layer.
4. **No data-dependent control flow.** The server cannot compare, branch or look up an index in a secret value. Softmax, LayerNorm, GELU, attention, masks and argmax run on the client. The server only runs linear layers. As a result, the server's work per token does not depend on the context length, and the client's work does.
5. **Approximate and leaky in different ways.** Every CKKS result has noise (about 1e-8 per layer here). Results are never bitwise equal to plaintext results. The server learns sizes, timing, layer order and the number of positions, but not the values.

All measured numbers come from [`results/ckks_analysis.md`](../results/ckks_analysis.md). Each section there names its command. The machine was shared with other jobs, so absolute times are noisy. Where a number is a model or an estimate, this document says so.

| Topic | Plaintext inference | This CKKS design |
| --- | --- | --- |
| Number format | float32 tensors, exact IEEE rounding | Scaled integers in polynomial rings, approximate, noise grows with each operation |
| Size of a 128-value vector | 512 bytes | 1,049,681 bytes (4 RNS limbs, ring dimension 16384) |
| Matrix-vector product | Multiply-add, `d_out x d_in` | `mul_plain` plus rotations; 1 to 63 rotations per call here |
| Cost of one 128 x 128 product | 0.0013 ms | 48 ms (36 ms on the server) |
| Depth limit | None | 2 levels; a layer uses 1 |
| Softmax, LayerNorm, GELU, argmax, masks | On the same device | On the client, in plaintext |
| Position handling | Table lookup and masks inside the model | Client only; server sees how many calls arrive |
| Prefill of T tokens | One batched matmul per layer | About T times the cost of one token |
| Decode cost against context length T | Grows with T (attention) | Server cost is constant in T; client cost grows |
| Parallelism | Batch of positions and sequences on GPU | Slot vector (8192 slots) of one ciphertext; one position per ciphertext today |
| What the server sees | Everything | Ciphertexts, sizes, timing, call pattern |

## What stays the same

The network is the same network. These parts do not change:

- The model math. The routed model computes the same function as the Hugging Face model. With every layer in float64, the routed mock model differs from the float64 reference by 4.6e-14 (max logit difference).
- The weights. The server encodes the same trained weights. It does not train or fine-tune anything.
- Tokenization. The client tokenizes text and detokenizes output in plaintext.
- Greedy decoding semantics. The client picks the argmax of the decrypted logits. In every measured run the argmax matched the plaintext reference.
- Architecture facts. GPT-Neo has learned absolute position embeddings, alternating global and local attention (window 256), LayerNorm and GELU. None of these facts change. Only the place where each one runs changes.

## 1. Data representation

A float32 value has 32 bits. A CKKS ciphertext does not hold 128 separate encrypted floats. It holds a pair of polynomials. Each polynomial has ring dimension $N = 16384$ coefficients, and each coefficient is stored in several residue number system (RNS) limbs.

- **Encoding.** The encoder places up to $N/2 = 8192$ complex values in the canonical embedding of the polynomial ring. This project uses real values only. The encoder multiplies the values by the scale $\Delta \approx 2^{40}$ and rounds them to integers.
- **Slots.** One ciphertext holds 8192 slots. Every operation acts on all slots at the same time (SIMD).
- **Limbs.** The modulus chain has one 60-bit prime and 40-bit primes. The measured fresh ciphertext is 1,049,681 bytes. That is 4.004 limbs of $2 \times 16384 \times 8$ bytes. So a fresh ciphertext has 4 limbs. Our reading of the measurements is that these are the first prime, the 2 levels of the depth budget and one extra limb that the scaling technique uses (see section 2). One more limb is lost at each level, and decryption fails when 1 limb remains.
- **Expansion.** 128 float32 values use 512 bytes. The ciphertext uses 1,049,681 bytes. The factor is about 2,050. A ciphertext uses the same bytes whether it holds 1 value or 8192 values.
- **Weights.** Each encoded weight plaintext uses about 575,616 bytes. This number is the calibration in `RESULTS.md` (growth of process memory per retained plaintext, so it is approximate). It is close to one polynomial with 4 limbs (524,288 bytes). A method-B layer keeps one plaintext per matrix diagonal, so the 1M model's output layer alone holds 448 of them.

Ciphertexts also shrink while the computation proceeds. The measured size is 1,049,681 bytes at level 0, 787,743 at level 1, 525,501 at level 2 and 263,259 at level 3, because each level drops one limb.

## 2. Operations and depth

### Matrix-vector product

The server holds plaintext weights and an encrypted vector. It cannot do an inner product directly. It uses two primitives:

- `mul_plain`: slot-wise product of a ciphertext with an encoded plaintext vector.
- `rotate`: cyclic shift of the slots. A rotation applies a Galois automorphism to the polynomials. The result is encrypted under a permuted secret key. A key-switching step with a rotation key returns it to the original key.

**Why a rotation costs about two plaintext multiplies.** A plaintext multiply is a slot-wise product on every limb. A rotation does the automorphism (cheap) and then key switching, which needs extra number-theoretic transforms and an inner product with the rotation key. Measured at the deployed parameters: `rotate` 2.22 ms, `mul_plain` 1.07 ms (ratio 2.1). The calibration in `RESULTS.md` gives 2.14 ms and 1.12 ms (ratio 1.9). The ratio is a property of these parameters, not a constant.

**Method A.** Each ciphertext holds the input vector repeated in `8192 / d_pad` blocks. One plaintext holds one matrix row per block. One `mul_plain` forms all products of those rows. Then $\log_2 d_{pad}$ rotate-and-add steps sum each block. One output ciphertext holds `8192 / d_pad` output values, one per block.

**Method B.** The server rotates the input by 1, 63 or 255 times. It multiplies each rotation by one matrix diagonal and adds the results. B needs one plaintext per diagonal. The repository picks the method with the lower cost, subject to a 4 GiB memory limit. The 1M model uses A for all layers except the output layer (50257 x 64), which uses B.

### Levels and the depth-2 budget (measured)

The experiment `experiments.ckks_levels` reads `ct.GetLevel()`, `GetNoiseScaleDeg()` and `GetScalingFactor()` after each evaluator call. OpenFHE uses the scaling technique FLEXIBLEAUTOEXT here. It rescales automatically. Results for a 64 x 64 layer with a bias:

| Step | Level before | Level after |
| --- | ---: | ---: |
| Encrypt | | 0 |
| `mul_plain` (method A: 1 call; method B: 64 calls) | 0 | 1 |
| `rotate` (A: 6 calls; B: 63 calls) | 1 (A) or 0 (B) | unchanged |
| `add`, `add_plain` (bias) | | unchanged |

So one linear layer consumes **exactly 1 level**. The only operation that consumes a level is the plaintext multiply. Rotations, additions and the bias add consume none. In method B the rotations run on the fresh ciphertext and the multiplies follow.

The depth budget is 2. Three plaintext multiplies in a row give this result (measured):

| Chain | Level | Bytes | Decrypts? |
| --- | ---: | ---: | --- |
| fresh | 0 | 1,049,681 | yes, error 7e-9 |
| after 1 multiply | 1 | 787,743 | yes, error 9e-9 |
| after 2 multiplies | 2 | 525,501 | yes, error 1e-8 |
| after 3 multiplies | 3 | 263,259 | **no**: "approximation error is too high" |

The evaluator does not raise an exception at the third multiply. The failure shows up only when you decrypt. A silent invalid ciphertext is dangerous, so this is worth testing.

**A second linear layer without a client round trip.** We fed the output ciphertext of layer 1 to layer 2:

- It stays within the depth budget (level 2). Decryption works.
- The answer is wrong. The error is 1.8 (method A) and 1.65 (method B) against a correct value of magnitude up to 1.89. Method A leaves its outputs at stride `d_pad`, with partial sums in the other slots. Method B leaves outputs in the first `d_out` slots and zeros elsewhere. The next layer expects the input vector repeated in every block. The layout does not match.
- For method B we can repair the layout with 7 extra rotate-and-add steps, with no multiply. Then layer 2 gives the right answer (error 1.7e-8, level 2). A third layer then reaches level 3 and fails to decrypt.
- For method A we would need a mask (a plaintext multiply, 1 level) to clear the partial sums before replicating. That uses a third level.

So the depth-2 budget allows **at most two chained linear layers**, and only with a layout repair. A transformer layer has a LayerNorm, an attention block and a GELU between linear layers, so the client round trip is needed anyway.

**ct x ct and square.** A ciphertext-ciphertext product needs a multiplication key. Without `EvalMultKeyGen` OpenFHE raises `Call EvalMultKeyGen() to have EvalMultKey available`. With the key, `EvalMult` and `EvalSquare` behave like `mul_plain` for the depth: level 0 to 1 and 1 to 2 work (error about 1e-8). From level 2 the result is level 3 and cannot be decrypted. A product first creates a 3-element ciphertext. `Relinearize` returns it to 2 elements using key switching.

### Noise and precision

CKKS is an approximate scheme. Encoding rounds, encryption adds random noise, and each operation adds more. The experiments show:

| Quantity | Measured |
| --- | --- |
| Encrypted 128 x 128 product, max error | 6.1e-9 |
| Per-layer error in a 64 x 64 layer | 6.8e-9 (A), 7.5e-9 (B) |
| Error after 0, 1, 2 chained multiplies at scale 40 | 4.4e-9, 1.05e-8, 1.3e-8 |
| The same at scale 35 | 1.5e-7, 2.8e-7, 3.3e-7 |
| The same at scale 30 | 4.8e-6, 7.2e-6, 1.7e-5 |

Each 5 bits of scale remove about 1.5 decimal digits of error. Each extra chained multiply adds only a little in these runs. These runs use separate contexts, so the modulus chain also changes with the scale. They do not isolate the scale alone.

Outputs are **never bitwise equal** to plaintext outputs. Even with a perfect implementation, encryption noise and rounding make each result differ at about the 1e-8 level.

### Error attribution: why the end-to-end difference is about 4e-5

The repository README reports a maximum logit difference of about 4e-5 for OpenFHE and about 4.7e-5 for the mock backend, which has no cryptography. The per-layer CKKS error is about 1e-8. We measured where the difference comes from. The experiment runs TinyStories-1M on "Once upon a" (3 tokens, 50257 logits each). Max |logit| is 20.2.

| Pair | Max abs logit diff |
| --- | ---: |
| float32 reference vs float64 reference (plaintext only) | 5.6e-5 |
| float32 reference vs mock32 (no CKKS) | 2.6e-5 |
| float32 reference vs openfhe32 | 4.5e-5 |
| float64 reference vs mock64 (all float64, no CKKS) | 4.6e-14 |
| float64 reference vs openfhe64 (all float64, real CKKS) | 2.3e-5 |
| two float32 loads of the same model | 0 |

What the table shows:

- **Two plaintext models differ by 5.6e-5.** They have no encryption and no routing. They differ only in the float width. So the README-level difference is mostly the cost of float32 arithmetic.
- **The routing adds nothing.** With all layers in float64 and no CKKS, the difference is 5e-14.
- **CKKS alone gives about 2e-5.** With float64 everywhere, the difference between the plaintext model and real CKKS was 1.4e-5 in one run and 2.3e-5 in another (the noise is random). This is 2.5 to 4 times smaller than the float32 effect.
- **Why 1e-8 becomes 1e-5.** We added Gaussian noise of a chosen size to every decrypted value of the mock backend. Below about 1e-8 the logit difference sits on a plateau of 2e-5 to 4e-5. At 1e-12 it is already 5.7e-6. Above the plateau the difference is linear in the noise, with a gain of about 3,200 (3.2e-3 at 1e-6; 3.2e-2 at 1e-5). A 1e-8 error in each of 49 linear calls, followed by LayerNorm and a 50257-way output layer, reaches the logits as a 1e-5 error.
- **Why the float32 plateau exists.** A perturbation as small as 1e-12 changes some float32 roundings in the client-side layers. Those changes pass through the float32 LayerNorm, attention and GELU.

**Conclusion.** For the float32 routed model, the end-to-end difference is dominated by float32 versus float64 arithmetic. The CKKS noise is a smaller part. The argmax was identical in every run. A close tie between two logits can still flip, because the difference is never zero.

### Overhead of one product

| Quantity | Value |
| --- | ---: |
| NumPy 128 x 128 float32 matvec (mean of 1000) | 0.001344 ms |
| FLOPs for that product (2 x 128 x 128) | 32,768 |
| Encrypted, method A: encrypt + server + decrypt (median of 7) | 48.27 ms |
| Encrypted, server only (median of 7) | 35.69 ms |
| Overhead, end to end | about 36,000 |

This compares one small NumPy matvec with a four-thread OpenFHE call under shared CPU load. Use the number as an order of magnitude.

## 3. Control flow and data-dependent operations

The server evaluates a fixed circuit. A ciphertext reveals nothing, so the server cannot test "is $x > 0$", take a branch on it or use it as an array index. This rules out:

| Operation | Why it fails on a ciphertext | Where it runs here |
| --- | --- | --- |
| argmax, top-k, sampling | Needs comparisons and data-dependent selection | Client |
| Softmax | Needs `exp`, a sum and a division, so not a polynomial | Client |
| LayerNorm | Needs a mean, a variance and `1/sqrt` | Client |
| GELU | Needs `tanh`/`erf` | Client |
| Causal mask | Compares position indices (public), then sets scores to $-\infty$ | Client |
| Embedding lookup | Index into a table | Client |

Polynomial approximations can replace some of these (for example a low-degree polynomial for GELU or `exp`). They cost multiplicative depth and need a known input range. Section 5e estimates what this costs for attention. [`server_nonlinear.md`](server_nonlinear.md) measures server-side GELU, LayerNorm, attention scores and softmax prototypes on real TinyStories-1M activations.

## 4. Why every linear layer needs a round trip

The client decrypts and re-encrypts for two reasons. The nonlinear layers must run in plaintext, and the depth budget would not allow more than 2 chained multiplies anyway. Each token needs 49 encrypted calls (8 layers x 6 linear layers, plus the output layer). Each call has 1 encryption and 1 to 7 decryptions. The mock counters for one decode token of TinyStories-1M are 479 rotations, 512 plaintext multiplies, 49 encryptions and 71 decryptions, for every context length tested (1, 8, 32).

## 5. Position-dependent layers

Positions are the central question: a transformer treats position 3 differently from position 300, but a ciphertext is just a vector.

### (a) Learned absolute position embeddings (GPT-Neo)

GPT-Neo adds `wpe[position_id]` to the token embedding. This is a table lookup by an integer. In this design the client does the lookup in plaintext before the first encrypted call. The server never sees the embedding.

If the server did it, the operation would be `add_plain(ct, row)`, where `row` is a public encoded row. That needs no multiplication and no depth. But the server must know which row to add. It does know a position-like number anyway: the count of calls that arrived. So position leaks regardless, unless the client pads or batches calls.

### (b) Rotary position embedding (RoPE)

RoPE is used in Llama-style models and not in GPT-Neo. For each pair $(x_{2i}, x_{2i+1})$ and position $p$, it applies the rotation by angle $p \theta_i$, with $\theta_i = 10000^{-2i/d}$:

$$x'_{2i} = x_{2i}\cos(p\theta_i) - x_{2i+1}\sin(p\theta_i), \quad x'_{2i+1} = x_{2i+1}\cos(p\theta_i) + x_{2i}\sin(p\theta_i).$$

We implemented this under CKKS in `experiments/ckks_analysis.py::rope_encrypted`. It has three steps: multiply by a cosine vector, rotate the ciphertext by +1 and -1, then multiply by sine vectors that hold zeros in all slots except the neighbours that are needed. The two masks double as the neighbour selection. Cost per call: 2 rotations, 3 plaintext multiplies, 2 additions, 1 level.

Measured on a 128-value vector (the call includes encoding 3 plaintexts):

| Position | Server ms | Max error against plaintext RoPE |
| ---: | ---: | ---: |
| 1 | 12.7 | 7.9e-9 |
| 128 | 12.9 | 8.1e-9 |
| 1024 | 12.5 | 9.2e-9 |

The operation count and the cost are **independent of the position**. The plaintexts are not: they hold $\cos(p\theta_i)$ and $\sin(p\theta_i)$. The server must therefore know $p$, or the client must tell it. Options:

- **Server knows $p$.** It encodes (or caches) the cos/sin plaintexts per position. The cost above applies, and the server learns the position. In a normal sequential session the server learns it anyway.
- **Client applies RoPE.** The client decrypts the query and key projections and rotates them in plaintext. This is the choice that matches this project's design, because attention is on the client. The server then sees no position-specific plaintext.
- **Client pre-rotates.** RoPE is linear. For one position $p$, $R_p W x = (R_p W) x$, so the client could ask for a position-specific weight. That would defeat weight caching, so we do not recommend it. [INFERENCE: not implemented or measured.]

### (c) Causal mask and ALiBi

The causal mask and ALiBi are additive position-dependent terms on the attention scores: the mask adds $-\infty$ for future keys, and ALiBi adds a slope times the key distance. They only matter where scores exist. Here the client computes scores, so they stay in plaintext. In an all-server design, a mask is an `add_plain` of a public vector. ALiBi is also an `add_plain`. The costly part is the softmax that follows, not the bias.

### (d) GPT-Neo local attention

The 1M and 3M models have 8 layers. The layers alternate `global`, `local`, ... with `window_size = 256`. In HF code a local layer uses the causal mask `tril` xor `tril(-window)`, so each query sees only the last 256 keys. On the client this means a local layer's attention cost stops growing at 256 keys. In an all-server design it caps the number of key ciphertexts for local layers. Section 5e uses this.

### (e) KV cache and context length

In plaintext, the cache stores keys and values. One decoded token compares one query to all $T$ cached keys, so attention cost grows linearly with $T$ (the other layers cost the same).

**Current design (measured counters).** The server runs only linear layers, so its work per token does not depend on $T$. The mock backend counted the following for one cached decode token of TinyStories-1M after prefills of 1, 8 and 32 tokens:

| Prefill length | Rotations | Plain multiplies | Adds | Encryptions | Decryptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 479 | 512 | 897 | 49 | 71 |
| 8 | 479 | 512 | 897 | 49 | 71 |
| 32 | 479 | 512 | 897 | 49 | 71 |

The client cost, the cache memory and the prefill still grow with $T$.

**If attention ran on the server (model).** The following is a model built from measured primitive costs. It is not a measurement of a working all-server attention.

Measured primitives at N = 16384, depth 2 (the deployed parameters):

| Primitive | ms |
| --- | ---: |
| ct x ct multiply with relinearization (and rescale) | 3.49 |
| of which `MultNoRelin` | 1.48 |
| of which `Relinearize` | 2.02 |
| `mul_plain` | 1.07 |
| `rotate` | 2.22 |
| `add` | 0.043 |

A ct x ct multiply costs 3.3 times a plaintext multiply and 1.6 times a rotation. Relinearization is 58% of it.

Model assumptions (all estimates): the K and V caches are ciphertexts that each hold `8192 / hidden` key vectors; one score ciphertext per K ciphertext; exp by a degree-15 polynomial at 12 ct x ct per score ciphertext; the softmax denominator inverted by Newton iteration at 6 ct x ct; head sums and key sums by log-step rotations; local layers cap at 256 keys. This design needs about 13 to 14 levels per layer. **The deployed parameters have 2 levels,** so the model is a **lower bound**: it does not include bootstrapping, or the larger ring and costlier primitives that a 14-level chain needs (at N = 32768 and depth 8 the measured ct x ct multiply is 16.7 ms, 4.8 times more).

Modeled server time per decoded token, all 8 layers, attention only, at the deployed primitive costs:

| Model | T = 16 | 64 | 256 | 2048 |
| --- | ---: | ---: | ---: | ---: |
| 1M, ct x ct per token | 168 | 168 | 288 | 1,128 |
| 1M, modeled attention ms | 955 | 955 | 1,472 | 5,092 |
| 3M, ct x ct per token | 168 | 168 | 528 | 2,208 |
| 3M, modeled attention ms | 955 | 955 | 2,615 | 10,362 |
| Plaintext attention FLOPs/token, 1M | 43,008 | 172,032 | 688,128 | 3,096,576 |
| Plaintext attention FLOPs/token, 3M | 75,776 | 303,104 | 1,212,416 | 5,455,872 |
| Plaintext attention measured, 1M, us per layer (torch CPU) | 7.1 | 11.4 | 10.5 | 27.0 |

The existing client-aided design needs about 1,611 ms (1M) and 4,713 ms (3M) of server time per token for the linear layers, at these primitive costs, for any $T$.

What the model says:

- The all-server cost is a **staircase**. It is flat while all keys fit in one ciphertext ($T \le 8192 / \text{hidden}$: 128 for 1M, 64 for 3M) and then grows linearly with $T$.
- At $T = 2048$ the modeled all-server attention is 3.2 times (1M) and 2.2 times (3M) the cost of all the linear layers combined, even at the optimistic 2-level parameters. Plaintext attention is a few microseconds to tens of microseconds per layer.
- Local layers stop growing at $T = 256$, so only the four global layers keep growing.
- Memory also grows. The encrypted KV cache at $T = 2048$ is about 151 MB for 1M (16.8 MB up to $T = 128$), against 4.7 MB in float32. [Model: ciphertext size times the number of ciphertexts.]

## 6. Prefill and decode

Plaintext prefill processes all $T$ prompt tokens in one batched matmul per layer. The time barely changes with $T$. Measured on TinyStories-1M (plaintext medians of 20; OpenFHE single noisy runs on a loaded machine):

| Prompt tokens | Plaintext ms | OpenFHE wall s | Rotations | Plain multiplies | Encryptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.63 | 3.4 | 479 | 512 | 49 |
| 2 | 1.75 | 7.6 | 958 | 1,024 | 98 |
| 4 | 1.64 | 13.2 | 1,916 | 2,048 | 196 |
| 8 | 1.68 | 29.6 | 3,832 | 4,096 | 392 |

The encrypted counts are exactly linear in $T$, because each position makes its own 49 calls. Plaintext prefill stays flat. The README run on 3M took 23.7 s of prefill for 4 tokens against 5.9 s per warm decode token.

**Free saving: skip the output layer for the prompt.** The client needs the logits of the last position only. The HF argument `logits_to_keep=1` skips the vocabulary projection for the others. Exact counts at 8 tokens: 3,391 rotations and 960 multiplies instead of 3,832 and 4,096. With the calibrated costs the modeled server time falls from 12.77 s to 8.32 s (an estimate from counts times calibrated costs). `model/streaming.py::stream_tokens` now passes `logits_to_keep=1`, so the demo and the benchmarks get this saving.

**Packing several positions per ciphertext (estimate).** Under method A a ciphertext has `8192 / d_pad` blocks, and one position needs `d_out` of them. If `d_out` blocks are fewer than the available blocks, the remaining blocks can hold another position at no extra server cost.

| Model | Layer | Positions per ciphertext |
| --- | --- | ---: |
| 1M | 64 x 64 projections (32 calls per token) | 2 |
| 1M | c_fc 256 x 64, c_proj 64 x 256, lm_head (B) | 1 |
| 3M | all layers | 1 |

For 1M the per-token server time would fall from 1,597 ms to 1,374 ms (1.16 times) in the best case. For 3M it would not fall at all (1.00 times). Slot packing along positions therefore gives little for these models, because the weights already fill the slots.

**Position-in-slot layout (measured).** A different layout puts feature $i$ of up to 8192 positions in ciphertext $i$. A layer then needs `d_in x d_out` scalar multiplies and adds and no rotations. For a 64 x 64 layer and 128 positions it took 3.2 s on the server (error 1.8e-8) against 14.4 ms per position for method A. The cost does not depend on $T$, so the break-even is about 220 positions (estimate from these two timings). This layout only helps long prefill. It needs one ciphertext per feature and does not help decode.

## 7. Batching and slot use

A GPU batches positions and sequences in one matmul. In CKKS the unit of parallel work is the slot vector. The current code encrypts one position per ciphertext, so most slots do no useful work.

| Quantity | 1M (hidden 64) | 3M (hidden 128) |
| --- | ---: | ---: |
| Distinct input values in an input ciphertext | 64 of 8192 (0.78%) | 128 of 8192 (1.6%) |
| c_proj input (256 or 512 wide) | 256 of 8192 (3.1%) | 512 of 8192 (6.2%) |
| q/k/v/out projection: weight slots with matrix entries | 4096 of 8192 (50%, 1 chunk) | 100% (2 chunks) |
| c_fc, c_proj (A): weight slots with matrix entries | 100% (2 chunks) | 100% |

Method A replicates the input across all `8192 / d_pad` blocks. The replication is not a batch. It feeds the rows of the matrix. The slots that hold weights are used well. The slots that hold activations are not.

## 8. Security and leakage

| Question | Plaintext serving | This CKKS design |
| --- | --- | --- |
| Does the server see input tokens? | Yes | No (they are embedded and encrypted on the client) |
| Does the server see activations? | Yes | No, under the CKKS assumptions |
| Does the server see the number of tokens? | Yes | Yes (the number of calls and their timing) |
| Does the server see layer order and sizes? | Yes | Yes (layer names and ciphertext sizes) |
| Does the server see outputs? | Yes | No (the client decrypts and samples) |
| Does the client see weights? | No | No (the client sees only decrypted layer outputs; this is not a proof of weight privacy) |

Ciphertext sizes are fixed, so they leak little. Timing can leak the position or sequence length. Key-switching keys allow evaluation but not decryption. The in-process prototype runs both parties in one process, so it has no network isolation, authentication or traffic padding. It is a computational split, not a complete protocol.

Also note that the client sees the decrypted output of each linear layer, which reveals the model's function on its own input. This design does not hide the model from the client.

## Reproduce

Run one section with `uv run --locked python -m experiments.ckks_report <name>`. The names are `analysis`, `levels`, `error`, `prefill` and `attention`. Run the tests with `uv run --locked pytest -q tests/test_ckks_analysis.py`. Each section writes `results/ckks_part_<name>.md`, and `results/ckks_analysis.md` joins them.

## What did not work or is not measured

- Wall-clock times were taken on a machine that other jobs shared. The prefill and attention sections show it: the same operations differed by a factor of two to five between runs. Operation counts are exact and times are not.
- The all-server attention cost here is a model. [`server_nonlinear.md`](server_nonlinear.md) built encrypted attention scores and a softmax for one head of block 0; it fails on deeper blocks without a homomorphic max.
- Slot-packing savings are estimates from operation counts and the calibrated costs in `RESULTS.md`.
- RoPE is a stand-alone demonstration on a random vector. It is not inside a model, because GPT-Neo has no RoPE.
