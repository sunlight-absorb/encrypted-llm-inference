# Split Policy Benchmark: `gpu` on `roneneldan/TinyStories-1M`

Command: `uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-1M --policies all,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --prompt "Once upon a time"`

- Backend: `gpu` | Model: `roneneldan/TinyStories-1M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 10 (1 prefill + 9 warm cached decode)
- Plaintext reference: prefill 0.0035 s, warm 0.0013 s/token, continuation ", there was a little girl named Lily. She"
- Total linear layers: 49 (7.222 MFLOPs/token, 3,612,736 linear params)
- Traffic note: Compute timings are from the `mock` backend (NumPy, NOT encrypted). Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext).
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 479 | 512 | 49 | 71 | 0.136 | 0.037 | 0.019 | 0.004 | 0.010 | 0.003 | 0.000 | 0.0% | 10/10 |
| `all+fuse_qkv` | 49 | 49 | 33 | 479 | 512 | 33 | 71 | 0.117 | 0.034 | 0.019 | 0.003 | 0.009 | 0.003 | 0.000 | 0.0% | 10/10 |
| `no_lm_head+fuse_qkv` | 48 | 48 | 32 | 416 | 64 | 32 | 64 | 0.113 | 0.029 | 0.015 | 0.003 | 0.009 | 0.003 | 6.433 | 89.0% | 10/10 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 55.93 | 107.36 | 0.037 | 0.921 | 10.096 |
| `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 0.034 | 0.775 | 8.270 |
| `no_lm_head+fuse_qkv` | 32 | 33.59 | 50.42 | 84.01 | 0.029 | 0.717 | 7.710 |
