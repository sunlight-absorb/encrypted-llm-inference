# Split Policy Benchmark: `gpu` on `roneneldan/TinyStories-3M`

Command: `uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-3M --policies all,all+fuse_qkv,no_lm_head+fuse_qkv --tokens 10 --prompt "Once upon a time" --compact`

- Backend: `gpu` | Model: `roneneldan/TinyStories-3M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 10 (1 prefill + 9 warm cached decode)
- Plaintext reference: prefill 0.0060 s, warm 0.0020 s/token, continuation ", there was a little girl named Lily. She"
- Total linear layers: 49 (16.018 MFLOPs/token, 8,011,904 linear params)
- Traffic note: Compute timings are from the `mock` backend (NumPy, NOT encrypted). Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext).
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all+compact` | 49 | 49 | 49 | 1,743 | 1,280 | 49 | 55 | 0.368 | 0.097 | 0.069 | 0.004 | 0.021 | 0.004 | 0.000 | 0.0% | 10/10 |
| `all+fuse_qkv+compact` | 49 | 49 | 33 | 1,743 | 1,280 | 33 | 55 | 0.341 | 0.094 | 0.068 | 0.003 | 0.020 | 0.003 | 0.000 | 0.0% | 10/10 |
| `no_lm_head+fuse_qkv+compact` | 48 | 48 | 32 | 1,616 | 384 | 32 | 48 | 0.336 | 0.085 | 0.058 | 0.003 | 0.020 | 0.004 | 12.866 | 80.3% | 10/10 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all+compact` | 49 | 51.43 | 30.74 | 82.17 | 0.097 | 0.779 | 8.141 |
| `all+fuse_qkv+compact` | 33 | 34.64 | 30.74 | 65.38 | 0.094 | 0.634 | 6.314 |
| `no_lm_head+fuse_qkv+compact` | 32 | 33.59 | 25.22 | 58.81 | 0.085 | 0.572 | 5.750 |
