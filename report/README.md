# Report

This directory holds the project report: design decisions, measurements, analysis and conclusions. For how to install and run the code, see [`../README.md`](../README.md) and [`../docs/`](../docs/README.md).

| File | Content |
| --- | --- |
| [baseline.md](baseline.md) | Original CPU baseline (OpenFHE, TinyStories-3M): claims, measured results, limitations |
| [extension.md](extension.md) | Extension summary: GPU acceleration, client/server split, verification, CKKS analysis |
| [gpu.md](gpu.md) | (a) GPU backends (HEonGPU, DESILO), measurements, output compaction |
| [split.md](split.md) | (b) Linear-layer split policies, QKV fusion, traffic and network model |
| [server_nonlinear.md](server_nonlinear.md) | (b) Server-side GELU, LayerNorm, softmax and ct × ct attention prototypes |
| [verification.md](verification.md) | (c) Verification method, results, layer traces, integrity against a malicious server |
| [ckks_vs_plaintext.md](ckks_vs_plaintext.md) | (d) What changes at the computational level under CKKS |
| [slides.md](slides.md) | Presenter draft and recording checklist |

Raw measurements stay where the scripts write them: [`../RESULTS.md`](../RESULTS.md) (baseline; the code also reads its calibration) and [`../results/`](../results/).
