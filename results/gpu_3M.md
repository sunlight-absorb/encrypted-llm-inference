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
| encode | 1.2424 | 0.0389 | 0.0390 | 0.4073 | 0.4143 |
| encrypt | 4.9697 | 0.1429 | 0.1430 | 0.5583 | 0.5715 |
| decrypt | 4.2925 | 0.0464 | 0.0459 | 1.4179 | 0.9846 |
| mul_plain | 1.0962 | 0.0058 | 0.0251 | 0.0543 | 0.0936 |
| add | 0.0566 | 0.0055 | 0.0055 | 0.0120 | 0.0154 |
| rotate | 2.6593 | 0.0502 | 0.0503 | 0.1548 | 0.1851 |

Speedup of each GPU variant over `openfhe`:

| Variant | encode | encrypt | decrypt | mul_plain | add | rotate |
|---|---:|---:|---:|---:|---:|---:|
| gpu | 31.9x | 34.8x | 92.4x | 189.0x | 10.3x | 53.0x |
| gpu-eager | 31.9x | 34.8x | 93.6x | 43.6x | 10.2x | 52.9x |
| gpu-desilo | 3.0x | 8.9x | 3.0x | 20.2x | 4.7x | 17.2x |
| desilo-port | 3.0x | 8.7x | 4.4x | 11.7x | 3.7x | 14.4x |

## One linear layer including client encrypt and decrypt (median s)

Tall method A uses one warmup and one sample. `memory cap` means the packer refuses method B.

| Layer, method | openfhe | gpu | gpu-eager | gpu-desilo | desilo-port |
|---|---:|---:|---:|---:|---:|
| 128x128 A | 0.0517 | 0.0009 | 0.0009 | 0.0065 | 0.0063 |
| 128x128 B | 0.5188 | 0.0063 | 0.0085 | 0.0275 | 0.0354 |
| 128x512 A | 0.2323 | 0.0037 | 0.0037 | 0.0305 | 0.0294 |
| 128x512 B | 1.9821 | 0.0248 | 0.0336 | 0.1027 | 0.1367 |
| 512x128 A | 0.1907 | 0.0030 | 0.0031 | 0.0254 | 0.0247 |
| 512x128 B | 0.5076 | 0.0063 | 0.0085 | 0.0276 | 0.0354 |
| 50257x128 A | 18.2447 | 0.2830 | 0.2822 | 2.2470 | 2.1720 |
| 50257x128 B | 1.4340 | 0.0102 | 0.0246 | 0.0772 | 0.1150 |

- `gpu` over `openfhe`: median 72.2x, range 58.7x to 140.6x.
- `gpu-eager` over `openfhe`: median 60.4x, range 58.2x to 64.6x.
- `gpu-desilo` over `openfhe`: median 13.2x, range 7.5x to 19.3x.
- `desilo-port` over `openfhe`: median 10.4x, range 7.7x to 14.6x.

## Greedy generation

Tokens counts the prefill token plus the cached decode tokens. The CPU generated fewer tokens because it is slow.

| Variant | Tokens | Load | Prefill s | Warm s/token | Warm, synced s/token | Server s/token | Encrypt s/token | Decrypt s/token | Tokens/s | Greedy = plaintext | Weight encode s | Keygen s | GPU MiB after load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openfhe | 4 | 1.2 | 26.225 | 6.5689 | 6.5689 | 5.5167 | 0.2446 | 0.8010 | 0.15 | yes | 2.01 | 0.04 | n/a |
| gpu | 8 | 2.3 | 0.390 | 0.0954 | 0.0965 | 0.0759 | 0.0074 | 0.0094 | 10.48 | yes | 0.13 | 0.22 | 1646 |
| gpu-eager | 8 | 2.1 | 0.456 | 0.1105 | 0.1113 | 0.0906 | 0.0075 | 0.0095 | 9.05 | yes | 0.12 | 0.19 | 1646 |
| gpu-desilo | 8 | 2.0 | 2.867 | 0.7191 | 0.7302 | 0.3483 | 0.0303 | 0.3470 | 1.39 | yes | 0.39 | 0.17 | 588 |
| desilo-port | 8 | 1.6 | 2.936 | 0.7370 | 0.7387 | 0.3608 | 0.0299 | 0.3435 | 1.36 | yes | 0.44 | 0.17 | 1452 |

Continuation: `, there was a little girl named Lily`. Prefill and warm come from a free-running pass. The synced pass calls `synchronize` after every encrypt and server call. Its Server, Encrypt, and Decrypt means (over cached tokens) attribute time to each party but remove CPU and GPU overlap. The model also spends a little time in plaintext layers. GPU MiB is the growth of device-wide `nvidia-smi` memory after the keys, all weights, and the model loaded; it includes the CUDA context.

- `gpu` over `openfhe`: prefill 67.3x, warm token 68.8x, server 72.7x, encrypt 33.0x, decrypt 85.5x.
- `gpu-eager` over `openfhe`: prefill 57.5x, warm token 59.5x, server 60.9x, encrypt 32.8x, decrypt 84.7x.
- `gpu-desilo` over `openfhe`: prefill 9.1x, warm token 9.1x, server 15.8x, encrypt 8.1x, decrypt 2.3x.
- `desilo-port` over `openfhe`: prefill 8.9x, warm token 8.9x, server 15.3x, encrypt 8.2x, decrypt 2.3x.

## HEonGPU single-operation experiments (median ms, bytes where named)

| Measurement | Value |
|---|---:|
| rotate x6 sequential | 0.2479 |
| rotate_hoisted x6 | 0.1591 |
| mul_plain, no rescale | 0.0056 |
| mul_plain, then rescale | 0.0250 |
| rescale alone | 0.0245 |
| encode every call, then mul_plain | 0.0382 |
| rotate a rescaled ciphertext | 0.0457 |
| decrypt and decode on the GPU | 0.0468 |
| serialized ciphertext bytes | 786,483 |
| serialized plaintext bytes | 393,257 |

## DESILO single-operation experiments (median ms, bytes where named)

| Measurement | compact level 1 | compact level 2 |
|---|---:|---:|
| rotate x6 sequential | 1.4095 | 1.0590 |
| rotate_many x6 (hoisted) | 1.0318 | 0.6189 |
| mul_plain, cached full plaintext | 0.0562 | 0.0952 |
| mul_plain, cached light plaintext | 0.0553 | 0.0822 |
| mul_plain, raw array (encode every call) | 0.4002 | 0.4260 |
| mul_plain x7, one call on 7 stacked units | 0.9099 | 0.6017 |
| mul_plain x7, seven calls | 0.8525 | 0.6019 |
| decrypt_to_plaintext on the GPU | 0.0316 | 0.0416 |
| decode of the plaintext (CPU) | 1.6409 | 1.6261 |
| decode x7, seven calls | 11.5027 | 11.3677 |
| decode x7, seven threads | 11.6530 | 11.5370 |
| full plaintext bytes | 655,904 | 786,976 |
| light plaintext bytes | 66,064 | 66,064 |
| ciphertext bytes | 1,311,472 | 1,573,616 |
| rotation key bytes | 7,916,217 | 7,391,513 |
