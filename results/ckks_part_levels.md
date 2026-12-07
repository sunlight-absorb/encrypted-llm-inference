## 2. Level and depth accounting (measured with `ct.GetLevel()`, `GetNoiseScaleDeg()`, `GetScalingFactor()`)

Command: `uv run --locked python -m experiments.ckks_levels`. Context: N=16384, depth 2, scale 40, first modulus 60, OpenFHE scaling technique FLEXIBLEAUTOEXT (the binding default; read with `GetScalingTechnique()`).
"Level" is the number of modulus drops used so far; the ciphertext serialized size shrinks accordingly.

A fresh ciphertext reads level 0, noise-scale degree 2, log2 scale 59.1, 1,049,681 bytes (about 4.00 RNS limbs of 2 x 16384 x 8 bytes).

### Layer A: 64 x 64 with bias, 6 rotate-and-add steps

| op | input level(s) | output level | noise-scale degree | log2 scale | count |
| --- | --- | ---: | ---: | ---: | ---: |
| mul_plain | 0 | 1 | 2 | 80.0 | 1 |
| rotate | 1 | 1 | 2 | 80.0 | 6 |
| add | 1, 1 | 1 | 2 | 80.0 | 6 |
| add | 1, 0 | 1 | 2 | 80.0 | 1 |
| add_plain | 1 | 1 | 2 | 80.0 | 1 |

After the full layer: level 1, noise-scale degree 2, log2 scale 80.0, 787,743 bytes. Max abs error against float64: 7.05e-09.

### Layer B: 64 x 64 with bias, 63 rotations and 64 multiplies

| op | input level(s) | output level | noise-scale degree | log2 scale | count |
| --- | --- | ---: | ---: | ---: | ---: |
| mul_plain | 0 | 1 | 2 | 80.0 | 64 |
| rotate | 0 | 0 | 2 | 59.1 | 63 |
| add | 1, 1 | 1 | 2 | 80.0 | 63 |
| add | 1, 0 | 1 | 2 | 80.0 | 1 |
| add_plain | 1 | 1 | 2 | 80.0 | 1 |

After the full layer: level 1, noise-scale degree 2, log2 scale 80.0, 787,743 bytes. Max abs error against float64: 6.57e-09.

### Repeated plaintext multiplies on one ciphertext

| step | level | noise-scale degree | log2 scale | serialized bytes | decryption | max abs error |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| fresh | 0 | 2 | 59.1 | 1,049,681 | ok | 7.57e-09 |
| mul_plain #1 | 1 | 2 | 80.0 | 787,743 | ok | 9.78e-09 |
| mul_plain #2 | 2 | 2 | 80.0 | 525,501 | ok | 1.07e-08 |
| mul_plain #3 | 3 | 2 | nan | 263,259 | decrypt fails: approximation error too high | nan |

The evaluator does not raise at the third multiply. The failure appears only when decrypting.

### ct x ct and square without client re-encryption

Without `EvalMultKeyGen`: `Call EvalMultKeyGen() to have EvalMultKey available`.

Ciphertext element count: fresh 2, after `EvalMultNoRelin` 3, after `Relinearize` 2.

| op | prior plaintext multiplies | level in | level out | decryption | max abs error |
| --- | ---: | ---: | ---: | --- | ---: |
| ct x ct | 0 | 0 | 1 | ok | 1.56e-08 |
| ct x ct | 1 | 1 | 2 | ok | 1.10e-08 |
| ct x ct | 2 | 2 | 3 | decrypt fails: approximation error too high | nan |
| square | 0 | 0 | 1 | ok | 2.00e-08 |
| square | 1 | 1 | 2 | ok | 9.43e-09 |
| square | 2 | 2 | 3 | decrypt fails: approximation error too high | nan |

### Chaining layers on the server

The second layer reads the output ciphertext of the first layer with no decrypt and re-encrypt. Reference value is `W2 @ (W1 @ x)`; for scale, its max abs value is shown.

| method | level after layer 1 | layer 1 error | level after naive layer 2 | naive layer 2 error | max abs of correct value |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 9.17e-09 | 2 | 1.79e+00 | 1.89 |
| B | 1 | 8.26e-09 | 2 | 1.65e+00 | 1.89 |

With method B and 7 extra rotate-and-add steps to rebuild the period-64 layout (no plaintext multiply, so no level): layer 2 ends at level 2 with error 1.25e-08. A third layer ends at level 3 and decrypt fails: approximation error too high.
