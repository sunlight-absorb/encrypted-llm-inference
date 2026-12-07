# GPU CKKS backends

This project ran its encrypted linear layers on the CPU with OpenFHE. OpenFHE has no GPU path in its Python wheel. This document describes two GPU backends, what they changed, and what they measured on an RTX 4090.

All numbers come from `results/gpu_1M.md` and `results/gpu_3M.md`. The benchmark script wrote them. Other agents shared the CPU during some runs, so treat absolute times as noisy. Each table lists the machine load.

## Commands

```sh
uv sync --locked --extra gpu
uv run --locked python demo.py --backend gpu --model roneneldan/TinyStories-1M --max-new-tokens 5
uv run --locked python scripts/compare.py --backend gpu --model roneneldan/TinyStories-1M --no-write
uv run --locked --extra gpu python scripts/bench_gpu.py --model 1M
uv run --locked --extra gpu python scripts/bench_gpu.py --model 3M
```

- `--backend gpu` uses HEonGPU. `--backend gpu-desilo` uses DESILO FHE.
- `--no-write` stops `compare.py` from changing `RESULTS.md`.
- `bench_gpu.py --only gpu gpu-eager` reruns some variants. It keeps the stored data for the others in `results/gpu_<model>.json`.
- The `gpu` extra holds both libraries. Torch stays the CPU wheel.
- The GPU rows of `tests/test_matvec.py` skip when the library or a CUDA device is missing. On this machine they run.

## Libraries that were tried

| Library | Result |
|---|---|
| HEonGPU 0.1.0 (`heongpu`, pip wheel, CUDA 13.0) | Installs on Python 3.12. It accepts the OpenFHE parameters. It is the default `gpu` backend. |
| DESILO FHE 2.2.0 (`desilofhe-cu132`, pip wheel) | Installs and works. Its parameter presets differ. It is the `gpu-desilo` backend. |
| FIDESlib | Not tried. It needs a native CUDA build and a patched OpenFHE. It would keep exact OpenFHE interoperability. |
| Phantom, liberate.fhe, custom PyTorch CKKS | Not tried. |

I tried DESILO first, because it has an engine API with documented rotation and plaintext multiplication. A probe of HEonGPU then showed faster operations and exact control over the parameters, so HEonGPU became the default.

## Parameters

| | OpenFHE | HEonGPU (`gpu`) | DESILO (`gpu-desilo`) |
|---|---|---|---|
| Ring dimension | 2^14 | 2^14 | 2^14 |
| Slots | 8192 | 8192 | 8192 |
| Depth | 2 | 2 | 3 levels (preset `max_level=3`) |
| Scale | 40 bit | 40 bit | not set by the user |
| First modulus | 60 bit | 60 bit | not set by the user |
| Security | 128 bit | 128 bit | 128 bit, log2(q) = 430 (DESILO documentation) |

HEonGPU matches OpenFHE in every parameter that this project sets. The key-switching special primes and the noise sampling are library defaults. I did not compare them with OpenFHE. The measured error is larger, see below.

DESILO has no scale control. Its preset is larger than the OpenFHE chain. The DESILO comparison is therefore not apples to apples.

OpenFHE ran with 4 OpenMP threads and passive waiting in the benchmark, because other jobs loaded the CPU. The earlier baseline used 8 threads. The 3M baseline here is 6.57 s/token. The earlier baseline was about 5.9 s/token.

Both backends use rotation keys for powers of two. The client keeps the secret key. The evaluator object holds the context, the encoder, the rotation keys, and cached plaintexts. The ownership test forbids the secret-key and decryptor types in the server object graph.

## How the HEonGPU backend works

- `encode` copies the weights. A plaintext exists only for one depth and one scale. The first encode is for depth 0 and the 40-bit scale, which is what a weight needs. Another fit is encoded on first use and stays cached on the device.
- `mul_plain` does not rescale. Method B sums many products, so one rescale at the end would be enough. The backend goes further and never rescales a sum. The client decrypts a ciphertext at scale 2^80. This works because the level has about 140 bits of modulus. The measured error is the same order as with rescaling.
- `rotate` needs a rescaled input in HEonGPU. It rescales its input in place, if needed. The value does not change, so the caller can still use the ciphertext.
- `add_plain` encodes the bias for the scale and depth of the ciphertext.
- The backend limits the memory pool to 1 GiB at the start and 8 GiB at most. HEonGPU otherwise takes about half of the free GPU memory (about 12 GB measured here).

## Measured results

### One operation, 8192 slots

Median over 100 calls (OpenFHE: 20), after warmups, with a GPU synchronize. Values in ms.

| Operation | OpenFHE CPU | HEonGPU | DESILO (compact level 1, light plaintexts) |
|---|---:|---:|---:|
| encode | 1.245 | 0.039 | 0.408 |
| encrypt | 4.82 | 0.143 | 0.559 |
| decrypt | 4.25 | 0.046 | 1.443 |
| multiply by plaintext | 1.089 | 0.0058 | 0.0546 |
| add | 0.0557 | 0.0055 | 0.0120 |
| rotate | 2.68 | 0.0501 | 0.1549 |

### One linear layer

The time includes encrypt, the server work, and decrypt. TinyStories-1M shapes, in seconds:

| Layer | Method | OpenFHE | HEonGPU | DESILO |
|---|---|---:|---:|---:|
| 64 x 64 | A | 0.0267 | 0.0005 | 0.0029 |
| 64 x 256 | A | 0.0574 | 0.0010 | 0.0076 |
| 256 x 64 | A | 0.0467 | 0.0008 | 0.0052 |
| 50257 x 64 | B | 0.7318 | 0.0052 | 0.0420 |
| 50257 x 64 | A | 8.157 | 0.1252 | 0.920 |

HEonGPU is 56 to 140 times faster than OpenFHE per layer (median 72 times). It is the same for 3M. DESILO is 8 to 20 times faster (median 13 times).

### Greedy generation

The prompt is `Once upon a time`. All variants reproduce the plaintext model tokens.

| Model | Backend | Prefill s | Warm s/token | Server | Encrypt | Decrypt | Tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 1M | OpenFHE CPU | 9.74 | 2.436 | 1.897 | 0.245 | 0.289 | 0.41 |
| 1M | DESILO | 1.06 | 0.267 | 0.112 | 0.029 | 0.124 | 3.75 |
| 1M | HEonGPU | 0.149 | 0.0370 | 0.0242 | 0.0074 | 0.0035 | 27.0 |
| 3M | OpenFHE CPU | 26.2 | 6.569 | 5.517 | 0.245 | 0.801 | 0.15 |
| 3M | DESILO | 2.87 | 0.719 | 0.348 | 0.030 | 0.347 | 1.39 |
| 3M | HEonGPU | 0.390 | 0.0954 | 0.0759 | 0.0074 | 0.0094 | 10.5 |

The split columns come from a second pass that calls synchronize after each call. This pass removes the overlap of CPU and GPU work. The time columns "warm" and "prefill" come from a free-running pass.

The speedup of HEonGPU over OpenFHE is 65 times for a 1M token and 69 times for a 3M token. The speedup of DESILO is 9 times.

### Accuracy

The compare gate passes for HEonGPU, for 1M and 3M. The largest logit difference against the plaintext model is 1.7e-4 for the 1M prompt and 2.0e-4 for 1M cached decode. DESILO measures 5.0e-5 and 5.5e-5. The earlier OpenFHE value for 3M was 4.3e-5. HEonGPU matvec errors for 256-wide layers are about 1e-7, which is below the 1e-6 test tolerance but larger than OpenFHE. A larger noise is a cost of this backend that the speed hides.

## Where the time goes

Counts for one cached 1M token: 479 rotations, 512 plaintext multiplications, 897 additions, 49 encryptions, 71 decryptions.

- **Rotations dominate the HEonGPU server time.** 479 rotations at 0.050 ms are 24 ms, and the measured server time is 24 ms. A rotation is a key switch with NTT work. A multiplication or an addition takes about 5.6 microseconds. At that size the call is limited by the kernel launch and the Python call, not by GPU arithmetic.
- **Decrypt moved from the CPU to the GPU.** HEonGPU decodes on the GPU: 0.046 ms. DESILO decrypts on the GPU in 0.03 ms, but decodes on one CPU thread in about 1.65 ms. In the DESILO runs this decode takes 46% to 48% of the token time (0.124 s of 0.267 s for 1M, 0.347 s of 0.719 s for 3M). Seven decode threads take the same time as seven serial calls, so the library serializes the call.
- **Encrypt** is 0.14 ms for HEonGPU and 4.8 ms for OpenFHE.
- **PCIe transfers.** The client and the server share a process, so ciphertexts stay on the device. A real split would move about 0.79 MB per ciphertext (serialized size, measured). At 16 GB/s that is about 0.05 ms per transfer [INFERENCE, not measured]. This is small compared with the server work per layer, which averages 0.5 ms for 1M and 1.5 ms for 3M, but it grows with the number of chunks.
- **Weights on the device.** A cached plaintext avoids encoding on every call. HEonGPU: 0.0056 ms for a cached multiplication, 0.038 ms if each call encodes. DESILO: 0.057 ms and 0.40 ms. The 3M model holds 2310 encoded plaintexts. The device-wide memory growth after loading it is 1646 MiB, which includes the CUDA context, the keys, and the 1 GiB pool. The `lm_head` in method B needs 896 plaintexts of 393 KB for 3M (352 MB).

## GPU-specific changes and their effect

These changes go beyond swapping primitives. The benchmark ran each as a variant.

| Change | Effect (measured) |
|---|---|
| Lazy rescale (HEonGPU) | 1M: 0.0370 against 0.0443 s/token. 3M: 0.0954 against 0.1105. One multiplication drops from 0.025 ms to 0.0056 ms. The `lm_head` layer takes 0.0052 s instead of 0.0126 s. |
| Plaintexts cached on the device | Multiplication 7 times faster than encoding on every call (both libraries). |
| DESILO compact level 1 | Multiplication 0.055 ms against 0.094 ms. The server part takes 0.112 against 0.126 s/token (1M). |
| DESILO light plaintexts | A plaintext is 66 KB instead of 656 KB. Device memory growth for the 1M model is 556 MiB against 876 MiB. Speed changes by a few percent. The backend uses a full plaintext when a weight is larger than 1 in magnitude. |

These changes did not help, and the backends do not use them.

- **Stacking output chunks.** DESILO accepts a ciphertext made of several chunks. One multiplication call on 7 stacked chunks took 0.76 ms. Seven calls took 0.35 ms. The GPU is already busy, so fewer launches do not help.
- **Hoisted rotations.** `rotate_hoisted` rotates one ciphertext by six shifts in 0.159 ms, against 0.248 ms for six calls (HEonGPU). DESILO `rotate_many` gives 0.52 against 0.89 ms. The packing does not use it. Method A rotates a new ciphertext at every step. Method B rotates by 1 in a chain. A baby-step giant-step version of method B could use hoisting. I did not build it.
- **Threads for decode.** No gain, as described above.
- **CUDA tensors for DESILO decode.** DESILO offers `decode_to_pytorch_tensor`, which needs a CUDA PyTorch build. It was not tried, because the task keeps the CPU wheel.

## What would go further

- A baby-step giant-step method B with hoisted baby rotations. The measured hoisting gain is 1.6 times on six rotations.
- A fused rotate-and-sum for method A. HEonGPU has `sum_slots` and `inner_product`. They sum all slots, and method A needs partial sums over `d_pad` slots.
- Several CUDA streams, so that the output chunks of one layer overlap. HEonGPU takes a stream in every call.
- Packing several prompt positions into one ciphertext. The prefill sends one ciphertext per position and layer now.
- Larger models. The weights then need many more plaintexts, and the pool maximum must grow. A bootstrapping-free design still needs one client round trip per linear layer.
- Equal-parameter checks for noise. HEonGPU has a larger error than OpenFHE at the same nominal parameters.

## What did not work

- DESILO gives no way to choose the scale. The runs are therefore not an equal-parameter comparison.
- HEonGPU rejects a rotation of an unrescaled ciphertext (`Ciphertext can not be rotated! Rescale it first.`), and the automatic rescale mode of its low-level operator does not rescale a product. The backend handles both cases itself.
- The first CPU baseline run happened while the CPU load average was 21. It measured OpenFHE at 31 s/token. I discarded it and measured again with lower load.
