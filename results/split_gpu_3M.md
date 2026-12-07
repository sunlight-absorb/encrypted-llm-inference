# Split Policy Benchmark: `gpu` on `roneneldan/TinyStories-3M`

Command: `uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-3M --policies all,none,attention,mlp,lm_head,no_lm_head,first:2,last:2,all+fuse_qkv,attention+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --prompt "Once upon a time"`

- Backend: `gpu` | Model: `roneneldan/TinyStories-3M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 10 (1 prefill + 9 warm cached decode)
- Plaintext reference: prefill 0.0057 s, warm 0.0018 s/token, continuation ", there was a little girl named Lily. She"
- Total linear layers: 49 (16.018 MFLOPs/token, 8,011,904 linear params)
- Traffic note: Compute timings are from the `mock` backend (NumPy, NOT encrypted). Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext).
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 1,599 | 1,088 | 49 | 199 | 0.394 | 0.096 | 0.060 | 0.004 | 0.027 | 0.004 | 0.000 | 0.0% | 10/10 |
| `none` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.006 | 0.002 | 0.000 | 0.000 | 0.000 | 0.002 | 16.018 | 100.0% | 10/10 |
| `attention` | 32 | 32 | 32 | 448 | 64 | 32 | 64 | 0.117 | 0.031 | 0.015 | 0.003 | 0.010 | 0.003 | 14.968 | 93.4% | 10/10 |
| `mlp` | 16 | 16 | 16 | 1,024 | 128 | 16 | 128 | 0.225 | 0.058 | 0.036 | 0.001 | 0.017 | 0.003 | 13.915 | 86.8% | 10/10 |
| `lm_head` | 1 | 1 | 1 | 127 | 896 | 1 | 7 | 0.046 | 0.011 | 0.009 | 0.000 | 0.000 | 0.001 | 3.152 | 19.7% | 10/10 |
| `no_lm_head` | 48 | 48 | 48 | 1,472 | 192 | 48 | 192 | 0.339 | 0.086 | 0.052 | 0.004 | 0.026 | 0.005 | 12.866 | 80.3% | 10/10 |
| `first:2` | 12 | 12 | 12 | 368 | 48 | 12 | 48 | 0.088 | 0.023 | 0.013 | 0.001 | 0.007 | 0.003 | 15.230 | 95.1% | 10/10 |
| `last:2` | 12 | 12 | 12 | 368 | 48 | 12 | 48 | 0.088 | 0.023 | 0.013 | 0.001 | 0.007 | 0.003 | 15.230 | 95.1% | 10/10 |
| `all+fuse_qkv` | 49 | 49 | 33 | 1,599 | 1,088 | 33 | 199 | 0.369 | 0.093 | 0.060 | 0.003 | 0.026 | 0.003 | 0.000 | 0.0% | 10/10 |
| `attention+fuse_qkv` | 32 | 32 | 16 | 448 | 64 | 16 | 64 | 0.107 | 0.028 | 0.015 | 0.001 | 0.008 | 0.003 | 14.968 | 93.4% | 10/10 |
| `no_lm_head+fuse_qkv` | 48 | 48 | 32 | 1,472 | 192 | 32 | 192 | 0.331 | 0.084 | 0.051 | 0.003 | 0.026 | 0.004 | 12.866 | 80.3% | 10/10 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 156.76 | 208.20 | 0.096 | 1.786 | 18.221 |
| `none` | 0 | 0.00 | 0.00 | 0.00 | 0.002 | 0.002 | 0.002 |
| `attention` | 32 | 33.59 | 50.42 | 84.01 | 0.031 | 0.719 | 7.712 |
| `mlp` | 16 | 16.79 | 100.83 | 117.63 | 0.058 | 1.007 | 9.948 |
| `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 0.011 | 0.064 | 0.566 |
| `no_lm_head` | 48 | 50.38 | 151.25 | 201.63 | 0.086 | 1.723 | 17.657 |
| `first:2` | 12 | 12.60 | 37.81 | 50.41 | 0.023 | 0.432 | 4.416 |
| `last:2` | 12 | 12.60 | 37.81 | 50.41 | 0.023 | 0.432 | 4.416 |
| `all+fuse_qkv` | 33 | 34.64 | 156.76 | 191.40 | 0.093 | 1.641 | 16.395 |
| `attention+fuse_qkv` | 16 | 16.79 | 50.42 | 67.21 | 0.028 | 0.574 | 5.885 |
| `no_lm_head+fuse_qkv` | 32 | 33.59 | 151.25 | 184.84 | 0.084 | 1.578 | 15.831 |
