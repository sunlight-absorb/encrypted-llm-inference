## 1. Sizes, one matvec, RoPE, precision, decode counts

Command: `uv run --locked python -m experiments.ckks_analysis`. Random seed 47; synthetic inputs and weights.

| Measurement | Result |
| --- | ---: |
| 128 float32 values | 512 bytes |
| Fresh ciphertext, OpenFHE binary serialization (N=16384, depth 2, scale 40) | 1,049,681 bytes |
| 128 x 128 float32 NumPy matvec, mean of 1000 calls | 0.001344 ms |
| Same shape, method A, encrypt + server + decrypt, median of 7 | 48.27 ms |
| Same call, server part only, median of 7 | 35.69 ms |
| Overhead factor, encrypted end to end / plaintext | 35,904 |
| Max abs error of the encrypted matvec against a float64 reference | 6.11e-09 |

RoPE under CKKS (3 encodes, 2 rotations, 3 plaintext multiplies, 2 adds; excludes encrypt/decrypt):

| Position | Server ms (incl. encoding) | Max abs error |
| ---: | ---: | ---: |
| 1 | 12.74 | 7.90e-09 |
| 128 | 12.92 | 8.08e-09 |
| 1024 | 12.47 | 9.19e-09 |

Precision against scale bits (repeated multiply by 0.9; each row is a separate context, so modulus chain changes with the scale):

| Scale bits | Encrypt/decrypt | One multiply | Two chained multiplies |
| ---: | ---: | ---: | ---: |
| 30 | 4.81e-06 | 7.24e-06 | 1.68e-05 |
| 35 | 1.49e-07 | 2.79e-07 | 3.33e-07 |
| 40 | 4.36e-09 | 1.05e-08 | 1.30e-08 |

Mock backend counters for one cached decode token of TinyStories-1M after a prefill of the given length:

| Prefill length | Rotations | Plain multiplies | Adds | Encryptions | Decryptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 479 | 512 | 897 | 49 | 71 |
| 8 | 479 | 512 | 897 | 49 | 71 |
| 32 | 479 | 512 | 897 | 49 | 71 |

Mock counts show routing only. They do not measure cryptographic error or latency.
