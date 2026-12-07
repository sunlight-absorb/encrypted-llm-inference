# GPU benchmark: TinyStories-3M

Prompt `Once upon a time`. Each variant ran in its own process, one after the other. Other agents shared the CPU, so absolute times are noisy. The `Load` column gives the 1-minute load average at the start of each variant on this 16-thread CPU. Operation medians use warmups, and GPU timings call `synchronize` before the clock stops.

Command: `uv run --locked --extra gpu python scripts/bench_gpu.py --model 3M`. Raw data: `gpu_3M.json`.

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
| encode | 1.2435 | 0.0388 | 0.0390 | 0.4072 | 0.4146 |
| encrypt | 4.9812 | 0.1428 | 0.1432 | 0.5589 | 0.5729 |
| decrypt | 4.2130 | 0.0459 | 0.0458 | 1.4434 | 0.9843 |
| mul_plain | 1.0849 | 0.0058 | 0.0251 | 0.0546 | 0.0944 |
| add | 0.0572 | 0.0056 | 0.0056 | 0.0119 | 0.0159 |
| rotate | 2.5208 | 0.0502 | 0.0502 | 0.1546 | 0.1863 |

Speedup of each GPU variant over `openfhe`:

| Variant | encode | encrypt | decrypt | mul_plain | add | rotate |
|---|---:|---:|---:|---:|---:|---:|
| gpu | 32.1x | 34.9x | 91.8x | 185.7x | 10.3x | 50.2x |
| gpu-eager | 31.9x | 34.8x | 91.9x | 43.2x | 10.3x | 50.2x |
| gpu-desilo | 3.1x | 8.9x | 2.9x | 19.9x | 4.8x | 16.3x |
| desilo-port | 3.0x | 8.7x | 4.3x | 11.5x | 3.6x | 13.5x |

## One linear layer including client encrypt and decrypt (median s)

Tall method A uses one warmup and one sample. `memory cap` means the packer refuses method B.

| Layer, method | openfhe | gpu | gpu-eager | gpu-desilo | desilo-port |
|---|---:|---:|---:|---:|---:|
| 128x128 A | 0.0526 | 0.0009 | 0.0009 | 0.0065 | 0.0063 |
| 128x128 B | 0.4984 | 0.0063 | 0.0085 | 0.0269 | 0.0354 |
| 128x512 A | 0.2386 | 0.0037 | 0.0037 | 0.0306 | 0.0294 |
| 128x512 B | 1.9766 | 0.0248 | 0.0336 | 0.1028 | 0.1368 |
| 512x128 A | 0.1958 | 0.0031 | 0.0031 | 0.0254 | 0.0246 |
| 512x128 B | 0.5005 | 0.0063 | 0.0085 | 0.0275 | 0.0353 |
| 50257x128 A | 18.2584 | 0.2834 | 0.2835 | 2.2481 | 2.1726 |
| 50257x128 B | 1.4338 | 0.0102 | 0.0247 | 0.0772 | 0.1151 |

- `gpu` over `openfhe`: median 71.6x, range 59.1x to 140.8x.
- `gpu-eager` over `openfhe`: median 59.3x, range 58.0x to 64.4x.
- `gpu-desilo` over `openfhe`: median 13.2x, range 7.7x to 19.2x.
- `desilo-port` over `openfhe`: median 10.4x, range 7.9x to 14.5x.

## Greedy generation

Tokens counts the prefill token plus the cached decode tokens. The CPU generated fewer tokens because it is slow.

| Variant | Tokens | Load | Prefill s | Warm s/token | Warm, synced s/token | Server s/token | Encrypt s/token | Decrypt s/token | Tokens/s | Greedy = plaintext | Weight encode s | Keygen s | GPU MiB after load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openfhe | 4 | 1.3 | 26.216 | 6.6242 | 6.6242 | 5.5656 | 0.2440 | 0.8082 | 0.15 | yes | 2.01 | 0.04 | n/a |
| gpu | 8 | 2.3 | 0.390 | 0.0956 | 0.0969 | 0.0761 | 0.0075 | 0.0095 | 10.46 | yes | 0.13 | 0.22 | 1646 |
| gpu-eager | 8 | 2.7 | 0.449 | 0.1103 | 0.1114 | 0.0907 | 0.0075 | 0.0094 | 9.07 | yes | 0.13 | 0.19 | 1646 |
| gpu-desilo | 8 | 2.5 | 2.867 | 0.7194 | 0.7307 | 0.3487 | 0.0303 | 0.3470 | 1.39 | yes | 0.39 | 0.15 | 588 |
| desilo-port | 8 | 1.9 | 2.938 | 0.7373 | 0.7392 | 0.3610 | 0.0300 | 0.3436 | 1.36 | yes | 0.45 | 0.17 | 1452 |

Continuation: `, there was a little girl named Lily`. Prefill and warm come from a free-running pass. The synced pass calls `synchronize` after every encrypt and server call. Its Server, Encrypt, and Decrypt means (over cached tokens) attribute time to each party but remove CPU and GPU overlap. The model also spends a little time in plaintext layers. GPU MiB is the growth of device-wide `nvidia-smi` memory after the keys, all weights, and the model loaded; it includes the CUDA context.

- `gpu` over `openfhe`: prefill 67.2x, warm token 69.3x, server 73.1x, encrypt 32.7x, decrypt 85.4x.
- `gpu-eager` over `openfhe`: prefill 58.4x, warm token 60.1x, server 61.4x, encrypt 32.7x, decrypt 85.9x.
- `gpu-desilo` over `openfhe`: prefill 9.1x, warm token 9.2x, server 16.0x, encrypt 8.0x, decrypt 2.3x.
- `desilo-port` over `openfhe`: prefill 8.9x, warm token 9.0x, server 15.4x, encrypt 8.1x, decrypt 2.4x.

## HEonGPU single-operation experiments (median ms, bytes where named)

| Measurement | Value |
|---|---:|
| rotate x6 sequential | 0.2480 |
| rotate_hoisted x6 | 0.1593 |
| mul_plain, no rescale | 0.0056 |
| mul_plain, then rescale | 0.0250 |
| rescale alone | 0.0244 |
| encode every call, then mul_plain | 0.0382 |
| rotate a rescaled ciphertext | 0.0457 |
| decrypt and decode on the GPU | 0.0458 |
| serialized ciphertext bytes | 786,483 |
| serialized plaintext bytes | 393,257 |

## DESILO single-operation experiments (median ms, bytes where named)

| Measurement | compact level 1 | compact level 2 |
|---|---:|---:|
| rotate x6 sequential | 1.4075 | 1.0612 |
| rotate_many x6 (hoisted) | 1.0312 | 0.6195 |
| mul_plain, cached full plaintext | 0.0567 | 0.0941 |
| mul_plain, cached light plaintext | 0.0556 | 0.0811 |
| mul_plain, raw array (encode every call) | 0.4006 | 0.4250 |
| mul_plain x7, one call on 7 stacked units | 0.9148 | 0.6005 |
| mul_plain x7, seven calls | 0.8567 | 0.5999 |
| decrypt_to_plaintext on the GPU | 0.0318 | 0.0411 |
| decode of the plaintext (CPU) | 1.6459 | 1.6264 |
| decode x7, seven calls | 11.4988 | 11.3718 |
| decode x7, seven threads | 11.7148 | 11.5632 |
| full plaintext bytes | 655,904 | 786,976 |
| light plaintext bytes | 66,064 | 66,064 |
| ciphertext bytes | 1,311,472 | 1,573,616 |
| rotation key bytes | 7,916,217 | 7,391,513 |
