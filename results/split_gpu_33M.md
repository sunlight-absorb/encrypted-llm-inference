# Split Policy Benchmark: `gpu` on `roneneldan/TinyStories-33M`

Command: `uv run --locked python scripts/bench_split.py --backend gpu --model roneneldan/TinyStories-33M --policies no_lm_head+fuse_qkv,all+fuse_qkv --tokens 5 --prompt "Once upon a time"`

- Backend: `gpu` | Model: `roneneldan/TinyStories-33M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 5 (1 prefill + 4 warm cached decode)
- Plaintext reference: prefill 0.0134 s, warm 0.0100 s/token, continuation ", there was a little"
- Total linear layers: 25 (133.836 MFLOPs/token, 66,927,360 linear params)
- Traffic note: Traffic bytes are estimated by multiplying per-token ciphertext counts by measured OpenFHE CKKS serialized ciphertext sizes (1,049,681 B input / 787,743 B output per ciphertext).
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_lm_head+fuse_qkv` | 24 | 24 | 16 | 37,884 | 7,168 | 16 | 3,076 | 7.414 | 1.849 | 1.649 | 0.002 | 0.184 | 0.014 | 77.195 | 57.7% | 5/5 |
| `all+fuse_qkv` | 25 | 25 | 17 | 38,907 | 14,336 | 17 | 3,083 | 9.928 | 2.488 | 2.301 | 0.002 | 0.175 | 0.010 | 0.000 | 0.0% | 5/5 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_lm_head+fuse_qkv` | 16 | 16.79 | 2423.10 | 2439.89 | 1.849 | 21.376 | 197.520 |
| `all+fuse_qkv` | 17 | 17.84 | 2428.61 | 2446.46 | 2.488 | 22.069 | 198.715 |
