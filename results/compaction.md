# Output compaction for method A

Each pair ran serially with `scripts/bench_split.py` in `results/compaction/`. Values are means over the warm (cached) tokens. Down and Up are modeled from ciphertext counts times serialized OpenFHE sizes, as in `bench_split.py`. LAN is 0.5 ms RTT and 1 Gbit/s. WAN is 30 ms RTT and 100 Mbit/s. Each network figure adds the measured warm compute time to the modeled transfer time.

## `gpu` TinyStories-1M, 10 tokens

| Policy | Compact | Decrypts | Rotations | Plain mults | Down MB | Up MB | Warm s | LAN s | WAN s | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | no | 71 | 479 | 512 | 55.9 | 51.4 | 0.037 | 0.921 | 10.096 | 10/10 |
| all | yes | 55 | 495 | 576 | 30.7 | 51.4 | 0.038 | 0.720 | 8.082 | 10/10 |
| all+fuse_qkv | no | 71 | 479 | 512 | 55.9 | 34.6 | 0.034 | 0.775 | 8.270 | 10/10 |
| all+fuse_qkv | yes | 55 | 495 | 576 | 30.7 | 34.6 | 0.035 | 0.574 | 6.255 | 10/10 |
| no_lm_head+fuse_qkv | no | 64 | 416 | 64 | 50.4 | 33.6 | 0.029 | 0.717 | 7.710 | 10/10 |
| no_lm_head+fuse_qkv | yes | 48 | 432 | 128 | 25.2 | 33.6 | 0.030 | 0.516 | 5.695 | 10/10 |

## `gpu` TinyStories-3M, 10 tokens

| Policy | Compact | Decrypts | Rotations | Plain mults | Down MB | Up MB | Warm s | LAN s | WAN s | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | no | 199 | 1599 | 1088 | 156.8 | 51.4 | 0.096 | 1.786 | 18.221 | 10/10 |
| all | yes | 55 | 1743 | 1280 | 30.7 | 51.4 | 0.097 | 0.779 | 8.141 | 10/10 |
| all+fuse_qkv | no | 199 | 1599 | 1088 | 156.8 | 34.6 | 0.093 | 1.641 | 16.395 | 10/10 |
| all+fuse_qkv | yes | 55 | 1743 | 1280 | 30.7 | 34.6 | 0.094 | 0.634 | 6.314 | 10/10 |
| no_lm_head+fuse_qkv | no | 192 | 1472 | 192 | 151.2 | 33.6 | 0.083 | 1.578 | 15.830 | 10/10 |
| no_lm_head+fuse_qkv | yes | 48 | 1616 | 384 | 25.2 | 33.6 | 0.085 | 0.572 | 5.750 | 10/10 |

## `gpu` TinyStories-8M, 10 tokens

| Policy | Compact | Decrypts | Rotations | Plain mults | Down MB | Up MB | Warm s | LAN s | WAN s | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | no | 775 | 6911 | 2560 | 610.5 | 51.4 | 0.364 | 5.684 | 54.789 | 10/10 |
| all | yes | 55 | 7631 | 3328 | 30.7 | 51.4 | 0.368 | 1.050 | 8.412 | 10/10 |
| all+fuse_qkv | no | 775 | 6911 | 2560 | 610.5 | 34.6 | 0.363 | 5.541 | 52.964 | 10/10 |
| all+fuse_qkv | yes | 55 | 7631 | 3328 | 30.7 | 34.6 | 0.364 | 0.903 | 6.584 | 10/10 |
| no_lm_head+fuse_qkv | no | 768 | 6656 | 768 | 605.0 | 33.6 | 0.345 | 5.470 | 52.391 | 10/10 |
| no_lm_head+fuse_qkv | yes | 48 | 7376 | 1536 | 25.2 | 33.6 | 0.346 | 0.833 | 6.011 | 10/10 |

## `gpu-desilo` TinyStories-8M, 5 tokens

| Policy | Compact | Decrypts | Rotations | Plain mults | Down MB | Up MB | Warm s | LAN s | WAN s | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | no | 775 | 6911 | 2560 | 610.5 | 51.4 | 2.773 | 8.093 | 57.198 | 5/5 |
| all | yes | 55 | 7631 | 3328 | 30.7 | 51.4 | 1.646 | 2.328 | 9.690 | 5/5 |

## `openfhe` TinyStories-1M, 5 tokens

| Policy | Compact | Decrypts | Rotations | Plain mults | Down MB | Up MB | Warm s | LAN s | WAN s | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | no | 71 | 479 | 512 | 55.9 | 51.4 | 2.191 | 3.074 | 12.250 | 5/5 |
| all | yes | 55 | 495 | 576 | 30.7 | 51.4 | 2.222 | 2.904 | 10.266 | 5/5 |
