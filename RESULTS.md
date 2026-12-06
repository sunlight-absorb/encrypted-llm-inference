# Results

## Phase 0 calibration

Command: `python scripts/bench_ops.py` (also called by `python scripts/phase0_smoke.py`).

- CPU: AMD Ryzen 7 7800X3D 8-Core Processor; physical cores: 8; logical CPUs: 16
- RAM: 30.49 GiB; GPU: NVIDIA GeForce RTX 4090
- Python: 3.12.12; OpenFHE: 1.6.1.0.24.4; torch: 2.15.0+cpu; transformers: 5.23.0
- OMP_NUM_THREADS: 8
- CKKS: ring dimension 16384, slots 8192, depth 2, scale bits 40, first modulus bits 60, HEStd_128_classic
- ROT_MS (rotate-and-add, median of 50 after 5 warmups): 2.1373 ms
- MULT_MS (plaintext multiply-and-add, median of 50 after 5 warmups): 1.1188 ms
- Encoded plaintext memory: 575,616 bytes per plaintext (RSS growth amortized over 128 retained encodings); method B limit: 4 GiB per layer.

Predictions include server rotations, plaintext multiplies and their associated adds, but exclude encryption, decryption, bias adds and client work.

| Model | Layer (out × in) | Calls/token | A rotations / multiplies | B rotations / multiplies | B plaintext GiB | Selected | Predicted ms/call |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1M | q/k/v/out projections (64 × 64) | 32 | 6 / 1 | 63 / 64 | 0.034 | A | 13.94 |
| 1M | c_fc (256 × 64) | 8 | 12 / 2 | 63 / 64 | 0.034 | A | 27.88 |
| 1M | c_proj (64 × 256) | 8 | 16 / 2 | 255 / 256 | 0.137 | A | 36.43 |
| 1M | lm_head (50257 × 64) | 1 | 2358 / 393 | 63 / 448 | 0.240 | B | 635.89 |
| 3M | q/k/v/out projections (128 × 128) | 32 | 14 / 2 | 127 / 128 | 0.069 | A | 32.16 |
| 3M | c_fc (512 × 128) | 8 | 56 / 8 | 127 / 128 | 0.069 | A | 128.64 |
| 3M | c_proj (128 × 512) | 8 | 72 / 8 | 511 / 512 | 0.274 | A | 162.83 |
| 3M | lm_head (50257 × 128) | 1 | 5502 / 786 | 127 / 896 | 0.480 | B | 1273.91 |
| 8M | q/k/v/out projections (256 × 256) | 32 | 64 / 8 | 255 / 256 | 0.137 | A | 145.74 |
| 8M | c_fc (1024 × 256) | 8 | 256 / 32 | 255 / 256 | 0.137 | A | 582.94 |
| 8M | c_proj (256 × 1024) | 8 | 320 / 32 | 1023 / 1024 | 0.549 | A | 719.73 |
| 8M | lm_head (50257 × 256) | 1 | 12568 / 1571 | 255 / 1792 | 0.961 | B | 2549.97 |

| Model | Predicted seconds/token | Eligible (≤ 10 s) |
| --- | ---: | --- |
| 1M | 1.597 | yes |
| 3M | 4.635 | yes |
| 8M | 17.635 | no |

Chosen model: `roneneldan/TinyStories-3M` (4.635 predicted seconds/token).

## Phase 2 equivalence: mock

Command: `uv run --locked python scripts/compare.py --backend mock --model roneneldan/TinyStories-3M`

```text
mock | roneneldan/TinyStories-3M | 49 encrypted linear layers (A=48, B=1)
'Once upon a time': prompt top-1 4/4; greedy IDs 20/20; encrypted calls 1127/1127
  max |logit difference|: prompt=4.75049e-05, cached decode=4.19617e-05
  routed model: prefill 0.073 s; cached decode 0.020 s/token
  continuation: ', there was a little girl named Lily. She loved to play outside in the sunshine. One day'
'The little dog': prompt top-1 3/3; greedy IDs 20/20; encrypted calls 1078/1078
  max |logit difference|: prompt=1.23382e-05, cached decode=5.43594e-05
  routed model: prefill 0.056 s; cached decode 0.020 s/token
  continuation: ' was so happy that he ran around the park with the little girl. He was so happy that he'
'Lily wanted to': prompt top-1 4/4; greedy IDs 20/20; encrypted calls 1127/1127
  max |logit difference|: prompt=2.76566e-05, cached decode=5.81741e-05
  routed model: prefill 0.071 s; cached decode 0.020 s/token
  continuation: ' play with her toys. She saw a big box on the floor. She wanted to see what was'
PASS
```

## Phase 2 equivalence: openfhe

Command: `uv run --locked python scripts/compare.py --backend openfhe --model roneneldan/TinyStories-3M`

```text
openfhe | roneneldan/TinyStories-3M | 49 encrypted linear layers (A=48, B=1)
'Once upon a time': prompt top-1 4/4; greedy IDs 5/5; encrypted calls 392/392
  max |logit difference|: prompt=4.33326e-05, cached decode=4.29153e-05
  routed model: prefill 23.480 s; cached decode 5.866 s/token
  continuation: ', there was a little'
PASS
```

## Phase 3 streaming benchmark

Command: `python scripts/write_results.py`

- Backend: OpenFHE; calibrated model: `roneneldan/TinyStories-3M`; CPU only.
- Prompt: "Once upon a time"; requested new tokens: 10.
- Key-pair and rotation-key generation: 0.024001 s; weight/bias packing and encoding: 2.027596 s; setup plaintexts encoded: 1232.
- Setup times are one-time and excluded from token timings.
- Peak process RSS: 1425.45 MiB (10 ms psutil sampling during model selection, runtime setup, and both inference runs; short peaks may be missed).
- GPU unused (CPU execution).
- Greedy token IDs matched: 10/10; continuation text matched: True; benchmark: PASS.

The first emission includes prompt prefill and the first token; later emissions use the KV cache. The 10-token statistics include that first emission; warm statistics exclude it.

| Model | Emissions | Mean (s) | Min (s) | Max (s) | First/prefill (s) | Warm emissions | Warm mean (s) | Warm min (s) | Warm max (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plaintext | 10 | 0.002364 | 0.001670 | 0.006562 | 0.006562 | 9 | 0.001897 | 0.001670 | 0.003419 |
| OpenFHE | 10 | 7.713876 | 5.907258 | 23.684092 | 23.684092 | 9 | 5.939408 | 5.907258 | 5.952830 |

Times below are per emission. Encrypt, server and decrypt are cumulative client-timer deltas; other client/plaintext work is the emission wall time minus those deltas (including framework and token decoding overhead). Counts are backend counter deltas. The first row includes all prompt positions.

| Token | Plaintext ID | OpenFHE ID | Plaintext (s) | OpenFHE (s) | Encrypt (s) | Server (s) | Decrypt (s) | Other (s) | Rotations | Plain multiplies | Encryptions | Decryptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11 | 11 | 0.006562 | 23.684092 | 0.965054 | 19.982200 | 2.719355 | 0.017484 | 6396 | 4352 | 196 | 796 |
| 2 | 612 | 612 | 0.003419 | 5.907258 | 0.240854 | 4.971231 | 0.684969 | 0.010204 | 1599 | 1088 | 49 | 199 |
| 3 | 373 | 373 | 0.001786 | 5.935155 | 0.241885 | 5.000673 | 0.682900 | 0.009697 | 1599 | 1088 | 49 | 199 |
| 4 | 257 | 257 | 0.001724 | 5.947180 | 0.240447 | 5.004074 | 0.694209 | 0.008450 | 1599 | 1088 | 49 | 199 |
| 5 | 1310 | 1310 | 0.001703 | 5.952830 | 0.241670 | 5.005758 | 0.695588 | 0.009814 | 1599 | 1088 | 49 | 199 |
| 6 | 2576 | 2576 | 0.001694 | 5.952564 | 0.242482 | 5.005998 | 0.695477 | 0.008606 | 1599 | 1088 | 49 | 199 |
| 7 | 3706 | 3706 | 0.001678 | 5.942271 | 0.241126 | 5.001275 | 0.690609 | 0.009262 | 1599 | 1088 | 49 | 199 |
| 8 | 20037 | 20037 | 0.001728 | 5.947003 | 0.241643 | 5.001279 | 0.694973 | 0.009108 | 1599 | 1088 | 49 | 199 |
| 9 | 13 | 13 | 0.001676 | 5.943938 | 0.241911 | 5.004039 | 0.688331 | 0.009657 | 1599 | 1088 | 49 | 199 |
| 10 | 1375 | 1375 | 0.001670 | 5.926471 | 0.241667 | 4.989917 | 0.686713 | 0.008174 | 1599 | 1088 | 49 | 199 |

Generated continuations (JSON strings preserve whitespace):

| Plaintext | OpenFHE |
| --- | --- |
| ", there was a little girl named Lily. She" | ", there was a little girl named Lily. She" |

## Phase 4(b): one-token LFM block comparison

Command: `uv run --locked python scripts/phase4_blocks.py`

Checkpoint: 87.371 predicted server seconds; 4.421 GB estimated encoded plaintexts (decimal GB).
Checkpoint revision: `LiquidAI/LFM2.5-350M@9921cd4d82c0e3986887aa4b376f9446729ef8a3`. CPU float32; one BOS token (ID 1); empty context, no cache.
Only the linear layers in these two blocks run under OpenFHE. Hook times include client work and round trips but exclude setup.
Operator and FFN times are nested within block time. Attention mixes one position on the client; this cannot measure context-length scaling.

| Block | Linear calls | Predicted server s | Measured block s | Operator s | FFN s | Rotations | Plain multiplies | Decryptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| layers.0 (conv) | 5 | 42.473 | 50.186 | 7.088 | 43.098 | 17661 | 4224 | 1155 |
| layers.2 (full_attention) | 7 | 44.898 | 54.038 | 10.768 | 43.269 | 19198 | 3456 | 1410 |

Packed plaintexts: 7680. Max absolute output-logit difference from plaintext: 7.62939e-06.

PASS
