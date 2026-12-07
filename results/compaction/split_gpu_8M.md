# Split Policy Benchmark: `gpu` on `roneneldan/TinyStories-8M`

Command: `uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-8M --policies all,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --prompt "Once upon a time"`

- Backend: `gpu` | Model: `roneneldan/TinyStories-8M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 10 (1 prefill + 9 warm cached decode)
- Plaintext reference: prefill 0.0111 s, warm 0.0033 s/token, continuation ", there was a little girl named Lily. She"
- Total linear layers: 49 (38.327 MFLOPs/token, 19,169,536 linear params)
- Traffic note: Compute timings are from the `mock` backend (NumPy, NOT encrypted). Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext).
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 6,911 | 2,560 | 49 | 775 | 1.414 | 0.364 | 0.249 | 0.004 | 0.106 | 0.005 | 0.000 | 0.0% | 10/10 |
| `all+fuse_qkv` | 49 | 49 | 33 | 6,911 | 2,560 | 33 | 775 | 1.391 | 0.363 | 0.257 | 0.003 | 0.098 | 0.005 | 0.000 | 0.0% | 10/10 |
| `no_lm_head+fuse_qkv` | 48 | 48 | 32 | 6,656 | 768 | 32 | 768 | 1.382 | 0.345 | 0.241 | 0.003 | 0.094 | 0.007 | 25.732 | 67.1% | 10/10 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 610.50 | 661.94 | 0.364 | 5.684 | 54.789 |
| `all+fuse_qkv` | 33 | 34.64 | 610.50 | 645.14 | 0.363 | 5.541 | 52.964 |
| `no_lm_head+fuse_qkv` | 32 | 33.59 | 604.99 | 638.58 | 0.345 | 5.470 | 52.391 |
