# Split Policy Benchmark: `openfhe` on `roneneldan/TinyStories-1M`

Command: `uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M --policies all --tokens 5 --prompt "Once upon a time" --compact`

- Backend: `openfhe` | Model: `roneneldan/TinyStories-1M`
- Prompt: "Once upon a time" (4 prompt tokens) | Generated tokens: 5 (1 prefill + 4 warm cached decode)
- Plaintext reference: prefill 0.0039 s, warm 0.0014 s/token, continuation ", there was a little"
- Total linear layers: 49 (7.222 MFLOPs/token, 3,612,736 linear params)
- Traffic note: Ciphertext sizes measured directly with `openfhe.Serialize(..., BINARY)` on ciphertexts produced during the run.
- Timing note: CPU timings may reflect noise from concurrent workloads on this host; operation counts, round trips, ciphertext counts, and serialized byte sizes are deterministic.
- Client FLOPs / privacy note: keeping linear layers on the client runs `2 * d_out * d_in (+ d_out bias)` plaintext FLOPs/token on the client and requires the client to hold those layers' weights in plaintext.

## Compute, Counters, and Client Work (per warm token)

| Policy | Enc layers | Calls | Round trips | Rotations | Plain mults | Encrypts | Decrypts | Prefill (s) | Warm (s) | Server (s) | Encrypt (s) | Decrypt (s) | Client-other (s) | Client MFLOPs | Client linear weights (%) | Greedy match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all+compact` | 49 | 49 | 49 | 495 | 576 | 49 | 55 | 6.818 | 2.222 | 1.807 | 0.233 | 0.177 | 0.005 | 0.000 | 0.0% | 5/5 |

## Traffic and Modeled End-to-End Latency (per warm token)

Modeled latency = `warm_compute_s + round_trips * RTT + (bytes_up + bytes_down) / bandwidth`.
Profiles: localhost (0 ms RTT, inf), LAN (0.5 ms RTT, 1 Gbit/s = 125 MB/s), WAN (30 ms RTT, 100 Mbit/s = 12.5 MB/s).

| Policy | Round trips | Up (MB) | Down (MB) | Total (MB) | Localhost (s) | LAN (s) | WAN (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all+compact` | 49 | 51.43 | 30.74 | 82.17 | 2.222 | 2.904 | 10.266 |
