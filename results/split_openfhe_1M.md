# Split Policy Benchmark: `openfhe` on `roneneldan/TinyStories-1M`

Command: `uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M --policies all,attention,mlp,lm_head,no_lm_head,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 5 --prompt "Once upon a time"`

- Backend: `openfhe` | Model: `roneneldan/TinyStories-1M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 5 (1 prefill + 4 warm cached decode)
- Plaintext reference: prefill 0.0045 s, warm 0.0013 s/token, continuation ", there was a little"
- Total linear layers: 49 (7.222 MFLOPs/token, 3,612,736 linear params)
- Traffic note: Ciphertext sizes measured directly with `openfhe.Serialize(..., BINARY)` on ciphertexts produced during the run.
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 479 | 512 | 49 | 71 | 8.673 | 2.170 | 1.689 | 0.237 | 0.239 | 0.005 | 0.000 | 0.0% | 5/5 |
| `attention` | 32 | 32 | 32 | 192 | 32 | 32 | 32 | 2.953 | 0.742 | 0.474 | 0.156 | 0.108 | 0.004 | 6.960 | 96.4% | 5/5 |
| `mlp` | 16 | 16 | 16 | 224 | 32 | 16 | 32 | 2.944 | 0.737 | 0.549 | 0.077 | 0.108 | 0.003 | 6.696 | 92.7% | 5/5 |
| `lm_head` | 1 | 1 | 1 | 63 | 448 | 1 | 7 | 2.758 | 0.688 | 0.657 | 0.005 | 0.024 | 0.002 | 0.790 | 11.0% | 5/5 |
| `no_lm_head` | 48 | 48 | 48 | 416 | 64 | 48 | 64 | 5.845 | 1.467 | 1.013 | 0.233 | 0.216 | 0.005 | 6.433 | 89.0% | 5/5 |
| `all+fuse_qkv` | 49 | 49 | 33 | 479 | 512 | 33 | 71 | 8.393 | 2.088 | 1.682 | 0.160 | 0.242 | 0.005 | 0.000 | 0.0% | 5/5 |
| `no_lm_head+fuse_qkv` | 48 | 48 | 32 | 416 | 64 | 32 | 64 | 5.581 | 1.398 | 1.023 | 0.155 | 0.215 | 0.005 | 6.433 | 89.0% | 5/5 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 55.93 | 107.36 | 2.170 | 3.053 | 12.229 |
| `attention` | 32 | 33.59 | 25.21 | 58.80 | 0.742 | 1.228 | 6.405 |
| `mlp` | 16 | 16.79 | 25.21 | 42.00 | 0.737 | 1.081 | 4.577 |
| `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.688 | 0.741 | 1.243 |
| `no_lm_head` | 48 | 50.38 | 50.42 | 100.80 | 1.467 | 2.297 | 10.971 |
| `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 2.088 | 2.829 | 10.323 |
| `no_lm_head+fuse_qkv` | 32 | 33.59 | 50.42 | 84.01 | 1.398 | 2.086 | 9.078 |
