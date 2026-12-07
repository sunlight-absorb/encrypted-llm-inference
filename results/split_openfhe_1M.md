# Split Policy Benchmark: `openfhe` on `roneneldan/TinyStories-1M`

Command: `uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M --policies all,attention,mlp,lm_head,no_lm_head,all+fuse_qkv --tokens 5 --prompt "Once upon a time"`

- Backend: `openfhe` | Model: `roneneldan/TinyStories-1M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 5 (1 prefill + 4 warm cached decode)
- Plaintext reference: prefill 0.0135 s, warm 0.0024 s/token, continuation ", there was a little"
- Total linear layers: 49 (7.222 MFLOPs/token, 3,612,736 linear params)
- Traffic note: Ciphertext sizes measured directly with `openfhe.Serialize(..., BINARY)` on ciphertexts produced during the run.
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 49 | 49 | 479 | 512 | 49 | 71 | 48.538 | 12.239 | 10.932 | 0.504 | 0.772 | 0.031 | 0.000 | 0.0% | 5/5 |
| `attention` | 32 | 32 | 32 | 192 | 32 | 32 | 32 | 20.230 | 4.909 | 4.155 | 0.361 | 0.365 | 0.028 | 6.960 | 96.4% | 5/5 |
| `mlp` | 16 | 16 | 16 | 224 | 32 | 16 | 32 | 10.142 | 1.174 | 0.900 | 0.097 | 0.171 | 0.006 | 6.696 | 92.7% | 5/5 |
| `lm_head` | 1 | 1 | 1 | 63 | 448 | 1 | 7 | 6.669 | 1.041 | 0.998 | 0.005 | 0.036 | 0.002 | 0.790 | 11.0% | 5/5 |
| `no_lm_head` | 48 | 48 | 48 | 416 | 64 | 48 | 64 | 22.719 | 9.185 | 8.073 | 0.436 | 0.657 | 0.020 | 6.433 | 89.0% | 5/5 |
| `all+fuse_qkv` | 49 | 49 | 33 | 479 | 512 | 33 | 71 | 39.808 | 8.207 | 7.326 | 0.267 | 0.597 | 0.017 | 0.000 | 0.0% | 5/5 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 49 | 51.43 | 55.93 | 107.36 | 12.239 | 13.122 | 22.298 |
| `attention` | 32 | 33.59 | 25.21 | 58.80 | 4.909 | 5.396 | 10.573 |
| `mlp` | 16 | 16.79 | 25.21 | 42.00 | 1.174 | 1.518 | 5.014 |
| `lm_head` | 1 | 1.05 | 5.51 | 6.56 | 1.041 | 1.094 | 1.596 |
| `no_lm_head` | 48 | 50.38 | 50.42 | 100.80 | 9.185 | 10.016 | 18.689 |
| `all+fuse_qkv` | 33 | 34.64 | 55.93 | 90.57 | 8.207 | 8.948 | 16.442 |
