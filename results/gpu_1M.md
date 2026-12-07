# GPU benchmark: TinyStories-1M

Prompt `Once upon a time`. Each variant ran in its own process, one after the other. Other agents shared the CPU, so absolute times are noisy. The `Load` column gives the 1-minute load average at the start of each variant on this 16-thread CPU. Operation medians use warmups, and GPU timings call `synchronize` before the clock stops.

Command: `uv run --locked --extra gpu python scripts/bench_gpu.py --model 1M`. Raw data: `gpu_1M.json`.

Variants:

- `openfhe`: OpenFHE on the CPU
- `gpu`: HEonGPU, lazy rescale (backend gpu)
- `gpu-eager`: HEonGPU, rescale after every product
- `gpu-desilo`: DESILO, compact level 1 and light plaintexts (backend gpu-desilo)
- `desilo-port`: DESILO, compact level 2 and full plaintexts

Parameters. OpenFHE and HEonGPU both use N=2^14, 8192 slots, depth 2, 60-bit first modulus, 40-bit scale, and 128-bit security. DESILO has no such controls: its `max_level=3` preset has N=2^14, 8192 slots, three levels, and log2(q)=430 (documented by DESILO).

## Per-operation cost (median ms)

| Operation | openfhe | gpu | gpu-eager | gpu-desilo | desilo-port |
|---|---:|---:|---:|---:|---:|
| encode | 1.2454 | 0.0389 | 0.0391 | 0.4076 | 0.4141 |
| encrypt | 4.8198 | 0.1427 | 0.1429 | 0.5585 | 0.5718 |
| decrypt | 4.2494 | 0.0457 | 0.0459 | 1.4317 | 0.9854 |
| mul_plain | 1.0892 | 0.0058 | 0.0249 | 0.0550 | 0.0941 |
| add | 0.0557 | 0.0055 | 0.0055 | 0.0121 | 0.0158 |
| rotate | 2.6821 | 0.0502 | 0.0501 | 0.1555 | 0.1850 |

Speedup of each GPU variant over `openfhe`:

| Variant | encode | encrypt | decrypt | mul_plain | add | rotate |
|---|---:|---:|---:|---:|---:|---:|
| gpu | 32.0x | 33.8x | 92.9x | 189.1x | 10.1x | 53.5x |
| gpu-eager | 31.9x | 33.7x | 92.6x | 43.7x | 10.1x | 53.5x |
| gpu-desilo | 3.1x | 8.6x | 3.0x | 19.8x | 4.6x | 17.2x |
| desilo-port | 3.0x | 8.4x | 4.3x | 11.6x | 3.5x | 14.5x |

## One linear layer including client encrypt and decrypt (median s)

Tall method A uses one warmup and one sample. `memory cap` means the packer refuses method B.

| Layer, method | openfhe | gpu | gpu-eager | gpu-desilo | desilo-port |
|---|---:|---:|---:|---:|---:|
| 64x64 A | 0.0267 | 0.0005 | 0.0005 | 0.0029 | 0.0028 |
| 64x64 B | 0.2587 | 0.0032 | 0.0043 | 0.0144 | 0.0191 |
| 64x256 A | 0.0574 | 0.0010 | 0.0010 | 0.0076 | 0.0073 |
| 64x256 B | 1.0461 | 0.0125 | 0.0169 | 0.0529 | 0.0693 |
| 256x64 A | 0.0467 | 0.0008 | 0.0008 | 0.0052 | 0.0050 |
| 256x64 B | 0.2547 | 0.0032 | 0.0043 | 0.0144 | 0.0190 |
| 50257x64 A | 8.1568 | 0.1253 | 0.1254 | 0.9205 | 0.8834 |
| 50257x64 B | 0.7318 | 0.0052 | 0.0126 | 0.0420 | 0.0610 |

- `gpu` over `openfhe`: median 71.8x, range 54.9x to 140.4x.
- `gpu-eager` over `openfhe`: median 59.3x, range 55.7x to 65.1x.
- `gpu-desilo` over `openfhe`: median 13.2x, range 7.6x to 19.8x.
- `desilo-port` over `openfhe`: median 10.8x, range 7.8x to 15.1x.

## Greedy generation

Tokens counts the prefill token plus the cached decode tokens. The CPU generated fewer tokens because it is slow.

| Variant | Tokens | Load | Prefill s | Warm s/token | Warm, synced s/token | Server s/token | Encrypt s/token | Decrypt s/token | Tokens/s | Greedy = plaintext | Weight encode s | Keygen s | GPU MiB after load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openfhe | 8 | 0.6 | 9.743 | 2.4362 | 2.4362 | 1.8973 | 0.2447 | 0.2892 | 0.41 | yes | 0.93 | 0.04 | n/a |
| gpu | 8 | 1.4 | 0.149 | 0.0370 | 0.0384 | 0.0242 | 0.0074 | 0.0035 | 27.04 | yes | 0.05 | 0.23 | 1646 |
| gpu-eager | 8 | 1.3 | 0.182 | 0.0443 | 0.0454 | 0.0314 | 0.0074 | 0.0034 | 22.57 | yes | 0.06 | 0.18 | 1646 |
| gpu-desilo | 8 | 1.3 | 1.059 | 0.2669 | 0.2685 | 0.1116 | 0.0292 | 0.1237 | 3.75 | yes | 0.17 | 0.16 | 556 |
| desilo-port | 8 | 1.2 | 1.115 | 0.2803 | 0.2821 | 0.1261 | 0.0298 | 0.1222 | 3.57 | yes | 0.20 | 0.18 | 940 |

Continuation: `, there was a little girl named Lily`. Prefill and warm come from a free-running pass. The synced pass calls `synchronize` after every encrypt and server call. Its Server, Encrypt, and Decrypt means (over cached tokens) attribute time to each party but remove CPU and GPU overlap. The model also spends a little time in plaintext layers. GPU MiB is the growth of device-wide `nvidia-smi` memory after the keys, all weights, and the model loaded; it includes the CUDA context.

- `gpu` over `openfhe`: prefill 65.4x, warm token 65.9x, server 78.4x, encrypt 33.0x, decrypt 82.5x.
- `gpu-eager` over `openfhe`: prefill 53.4x, warm token 55.0x, server 60.5x, encrypt 33.2x, decrypt 83.9x.
- `gpu-desilo` over `openfhe`: prefill 9.2x, warm token 9.1x, server 17.0x, encrypt 8.4x, decrypt 2.3x.
- `desilo-port` over `openfhe`: prefill 8.7x, warm token 8.7x, server 15.0x, encrypt 8.2x, decrypt 2.4x.

## HEonGPU single-operation experiments (median ms, bytes where named)

| Measurement | Value |
|---|---:|
| rotate x6 sequential | 0.2471 |
| rotate_hoisted x6 | 0.1588 |
| mul_plain, no rescale | 0.0056 |
| mul_plain, then rescale | 0.0249 |
| rescale alone | 0.0243 |
| encode every call, then mul_plain | 0.0383 |
| rotate a rescaled ciphertext | 0.0456 |
| decrypt and decode on the GPU | 0.0456 |
| serialized ciphertext bytes | 786,483 |
| serialized plaintext bytes | 393,257 |

## DESILO single-operation experiments (median ms, bytes where named)

| Measurement | compact level 1 | compact level 2 |
|---|---:|---:|
| rotate x6 sequential | 0.8940 | 1.0596 |
| rotate_many x6 (hoisted) | 0.5170 | 0.6198 |
| mul_plain, cached full plaintext | 0.0571 | 0.0949 |
| mul_plain, cached light plaintext | 0.0564 | 0.0820 |
| mul_plain, raw array (encode every call) | 0.4003 | 0.4250 |
| mul_plain x7, one call on 7 stacked units | 0.7617 | 0.6003 |
| mul_plain x7, seven calls | 0.3459 | 0.6028 |
| decrypt_to_plaintext on the GPU | 0.0319 | 0.0413 |
| decode of the plaintext (CPU) | 1.6445 | 1.6260 |
| decode x7, seven calls | 11.5097 | 11.3634 |
| decode x7, seven threads | 11.6969 | 11.5304 |
| full plaintext bytes | 655,904 | 786,976 |
| light plaintext bytes | 66,064 | 66,064 |
| ciphertext bytes | 1,311,472 | 1,573,616 |
| rotation key bytes | 7,916,217 | 7,391,513 |
