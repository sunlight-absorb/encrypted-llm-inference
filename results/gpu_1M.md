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
| encode | 1.3416 | 0.0390 | 0.0391 | 0.4083 | 0.4142 |
| encrypt | 4.8251 | 0.1427 | 0.1427 | 0.5593 | 0.5715 |
| decrypt | 4.1763 | 0.0457 | 0.0463 | 1.4354 | 0.9785 |
| mul_plain | 1.1027 | 0.0058 | 0.0251 | 0.0545 | 0.0938 |
| add | 0.0566 | 0.0055 | 0.0055 | 0.0119 | 0.0158 |
| rotate | 2.6657 | 0.0501 | 0.0500 | 0.1548 | 0.1849 |

Speedup of each GPU variant over `openfhe`:

| Variant | encode | encrypt | decrypt | mul_plain | add | rotate |
|---|---:|---:|---:|---:|---:|---:|
| gpu | 34.4x | 33.8x | 91.3x | 190.1x | 10.2x | 53.2x |
| gpu-eager | 34.3x | 33.8x | 90.2x | 43.9x | 10.2x | 53.3x |
| gpu-desilo | 3.3x | 8.6x | 2.9x | 20.2x | 4.8x | 17.2x |
| desilo-port | 3.2x | 8.4x | 4.3x | 11.8x | 3.6x | 14.4x |

## One linear layer including client encrypt and decrypt (median s)

Tall method A uses one warmup and one sample. `memory cap` means the packer refuses method B.

| Layer, method | openfhe | gpu | gpu-eager | gpu-desilo | desilo-port |
|---|---:|---:|---:|---:|---:|
| 64x64 A | 0.0258 | 0.0005 | 0.0005 | 0.0029 | 0.0028 |
| 64x64 B | 0.2574 | 0.0032 | 0.0043 | 0.0143 | 0.0186 |
| 64x256 A | 0.0574 | 0.0010 | 0.0010 | 0.0075 | 0.0073 |
| 64x256 B | 1.0173 | 0.0125 | 0.0169 | 0.0528 | 0.0692 |
| 256x64 A | 0.0459 | 0.0008 | 0.0008 | 0.0052 | 0.0051 |
| 256x64 B | 0.2571 | 0.0032 | 0.0043 | 0.0144 | 0.0185 |
| 50257x64 A | 8.0742 | 0.1253 | 0.1255 | 0.9193 | 0.8827 |
| 50257x64 B | 0.7322 | 0.0053 | 0.0126 | 0.0419 | 0.0614 |

- `gpu` over `openfhe`: median 71.8x, range 53.8x to 138.6x.
- `gpu-eager` over `openfhe`: median 59.4x, range 54.2x to 64.3x.
- `gpu-desilo` over `openfhe`: median 13.2x, range 7.6x to 19.3x.
- `desilo-port` over `openfhe`: median 10.6x, range 7.8x to 14.7x.

## Greedy generation

Tokens counts the prefill token plus the cached decode tokens. The CPU generated fewer tokens because it is slow.

| Variant | Tokens | Load | Prefill s | Warm s/token | Warm, synced s/token | Server s/token | Encrypt s/token | Decrypt s/token | Tokens/s | Greedy = plaintext | Weight encode s | Keygen s | GPU MiB after load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openfhe | 4 | 2.3 | 9.708 | 2.4106 | 2.4106 | 1.8780 | 0.2430 | 0.2846 | 0.41 | yes | 0.91 | 0.04 | n/a |
| gpu | 8 | 1.7 | 0.153 | 0.0380 | 0.0385 | 0.0242 | 0.0074 | 0.0035 | 26.29 | yes | 0.06 | 0.22 | 1646 |
| gpu-eager | 8 | 1.7 | 0.179 | 0.0444 | 0.0455 | 0.0314 | 0.0074 | 0.0035 | 22.53 | yes | 0.06 | 0.19 | 1646 |
| gpu-desilo | 8 | 1.5 | 1.060 | 0.2667 | 0.2683 | 0.1115 | 0.0292 | 0.1237 | 3.75 | yes | 0.17 | 0.16 | 556 |
| desilo-port | 8 | 1.4 | 1.113 | 0.2804 | 0.2822 | 0.1261 | 0.0298 | 0.1223 | 3.57 | yes | 0.19 | 0.19 | 940 |

Continuation: `, there was a little girl named Lily`. Prefill and warm come from a free-running pass. The synced pass calls `synchronize` after every encrypt and server call. Its Server, Encrypt, and Decrypt means (over cached tokens) attribute time to each party but remove CPU and GPU overlap. The model also spends a little time in plaintext layers. GPU MiB is the growth of device-wide `nvidia-smi` memory after the keys, all weights, and the model loaded; it includes the CUDA context.

- `gpu` over `openfhe`: prefill 63.3x, warm token 63.4x, server 77.5x, encrypt 32.8x, decrypt 81.3x.
- `gpu-eager` over `openfhe`: prefill 54.3x, warm token 54.3x, server 59.8x, encrypt 32.9x, decrypt 82.1x.
- `gpu-desilo` over `openfhe`: prefill 9.2x, warm token 9.0x, server 16.8x, encrypt 8.3x, decrypt 2.3x.
- `desilo-port` over `openfhe`: prefill 8.7x, warm token 8.6x, server 14.9x, encrypt 8.1x, decrypt 2.3x.

## HEonGPU single-operation experiments (median ms, bytes where named)

| Measurement | Value |
|---|---:|
| rotate x6 sequential | 0.2469 |
| rotate_hoisted x6 | 0.1589 |
| mul_plain, no rescale | 0.0056 |
| mul_plain, then rescale | 0.0248 |
| rescale alone | 0.0242 |
| encode every call, then mul_plain | 0.0381 |
| rotate a rescaled ciphertext | 0.0454 |
| decrypt and decode on the GPU | 0.0456 |
| serialized ciphertext bytes | 786,483 |
| serialized plaintext bytes | 393,257 |

## DESILO single-operation experiments (median ms, bytes where named)

| Measurement | compact level 1 | compact level 2 |
|---|---:|---:|
| rotate x6 sequential | 0.8922 | 1.0605 |
| rotate_many x6 (hoisted) | 0.5163 | 0.6193 |
| mul_plain, cached full plaintext | 0.0567 | 0.0945 |
| mul_plain, cached light plaintext | 0.0559 | 0.0817 |
| mul_plain, raw array (encode every call) | 0.4004 | 0.4250 |
| mul_plain x7, one call on 7 stacked units | 0.7587 | 0.5991 |
| mul_plain x7, seven calls | 0.3458 | 0.6001 |
| decrypt_to_plaintext on the GPU | 0.0317 | 0.0415 |
| decode of the plaintext (CPU) | 1.6437 | 1.6302 |
| decode x7, seven calls | 11.5013 | 11.3658 |
| decode x7, seven threads | 11.6661 | 11.5198 |
| full plaintext bytes | 655,904 | 786,976 |
| light plaintext bytes | 66,064 | 66,064 |
| ciphertext bytes | 1,311,472 | 1,573,616 |
| rotation key bytes | 7,916,217 | 7,391,513 |
