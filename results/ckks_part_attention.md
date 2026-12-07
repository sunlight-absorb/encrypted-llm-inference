## 5. Attention on the server: measured primitives and a modeled cost curve

Command: `uv run --locked python -m experiments.ckks_attention`. OpenFHE CPU, 4 OpenMP threads, loaded machine, so each primitive is the best of 40 calls (least affected by other jobs).

| Parameter set | Slots | Fresh ct bytes | ct x ct + relinearize (+ lazy rescale) ms | MultNoRelin ms | Relinearize ms | Square ms | mul_plain ms | rotate ms | add ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N=2^14, depth 2 (deployed) | 8192 | 1,049,681 | 3.49 | 1.48 | 2.02 | 2.82 | 1.07 | 2.22 | 0.043 |
| N=2^15, depth 8 (deeper chain) | 16384 | 5,244,701 | 16.74 | 6.30 | 10.58 | 13.92 | 4.52 | 11.06 | 0.194 |

The ct x ct multiply costs 3.3x a plaintext multiply and 1.6x a rotation at the deployed parameters. Relinearization (key switching) is 58% of it.

### Model (estimate built from the measured primitives)

Assumptions, all estimates: TinyStories layers alternate global and local attention with window 256 (read from the model config); 16 heads; the K and V caches are ciphertexts holding `slots / hidden` key vectors each; one score ciphertext per K ciphertext (no compaction); exp by a polynomial costing 12 ct x ct per score ciphertext (Paterson-Stockmeyer estimate, degree about 15); softmax denominator reciprocal by Newton iteration costing 6 ct x ct on one ciphertext; head-sums and key-sums by log-step rotations. This design needs about 13 to 14 multiplicative levels per layer (1 for scores, about 4 for exp, about 7 for reciprocal and normalization, 1 for the value product). The deployed parameters give 2 levels and the N=2^15 depth-8 set gives 8, so the model is a lower bound: it ignores bootstrapping or a larger chain, and ignores the cost of an extra key-switching tower.

#### TinyStories-1M (hidden 64, head dim 4, 16 heads, 8 layers)

| Context T | Plaintext attention FLOPs/token | Plaintext attention measured us/layer, best of 40 (CPU, torch) | Plaintext KV cache bytes | Server attention ms/token, N=2^14, depth 2 | ct x ct/token | Server attention ms/token, N=2^15, depth 8 | ct x ct/token | Attention / linear layers (deployed) | Encrypted KV cache bytes (deployed ct size) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 43,008 | 7.1 | 65,536 | 955 | 168 | 4,798 | 168 | 0.6x | 16,794,896 |
| 64 | 172,032 | 11.4 | 262,144 | 955 | 168 | 4,798 | 168 | 0.6x | 16,794,896 |
| 256 | 688,128 | 10.5 | 1,048,576 | 1,472 | 288 | 4,798 | 168 | 0.9x | 33,589,792 |
| 2048 | 3,096,576 | 27.0 | 4,718,592 | 5,092 | 1128 | 13,482 | 588 | 3.2x | 151,154,064 |

Current client-aided design, same primitives at the deployed parameters: 479 rotations and 512 plaintext multiplies per token (from `layer_choices`) give about 1,611 ms of server time per token for every T. These are linear layers only, with attention on the client.

#### TinyStories-3M (hidden 128, head dim 8, 16 heads, 8 layers)

| Context T | Plaintext attention FLOPs/token | Plaintext attention measured us/layer, best of 40 (CPU, torch) | Plaintext KV cache bytes | Server attention ms/token, N=2^14, depth 2 | ct x ct/token | Server attention ms/token, N=2^15, depth 8 | ct x ct/token | Attention / linear layers (deployed) | Encrypted KV cache bytes (deployed ct size) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 75,776 | 8.1 | 131,072 | 955 | 168 | 4,798 | 168 | 0.2x | 16,794,896 |
| 64 | 303,104 | 8.7 | 524,288 | 955 | 168 | 4,798 | 168 | 0.2x | 16,794,896 |
| 256 | 1,212,416 | 11.1 | 2,097,152 | 2,615 | 528 | 7,459 | 288 | 0.6x | 67,179,584 |
| 2048 | 5,455,872 | 32.4 | 9,437,184 | 10,362 | 2208 | 26,088 | 1128 | 2.2x | 302,308,128 |

Current client-aided design, same primitives at the deployed parameters: 1599 rotations and 1088 plaintext multiplies per token (from `layer_choices`) give about 4,713 ms of server time per token for every T. These are linear layers only, with attention on the client.

The modeled server-attention cost is a staircase: it is flat while all keys fit in one ciphertext (T up to `slots / hidden`) and then grows linearly in T. Global layers grow with T, local layers stop growing at the window of 256.
