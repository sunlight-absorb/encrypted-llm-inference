# Client/server split and QKV fusion

A split policy selects which `nn.Linear` layers run encrypted on the server. The other layers stay as `nn.Linear` and run in plaintext on the client. Measurements and recommendations are in [`../report/split.md`](../report/split.md).

**Privacy note:** a layer that runs on the client exposes its weights to the client. `none` gives the client all weights.

## Policies

`model/split.py::classify_linear` gives each GPT-Neo linear layer a role (`q`, `k`, `v`, `attn_out`, `mlp_in`, `mlp_out`, `lm_head`) and a block index (`0..7`, or `None` for `lm_head`). `parse_split_policy` reads the policy string.

| Policy | Encrypted layers (TinyStories, 8 blocks) |
| --- | --- |
| `all` (default) | All 49 linear layers |
| `none` | None. Everything runs in plaintext on the client. |
| `attention` | `q`, `k`, `v`, `attn_out` in all blocks (32) |
| `mlp` | `mlp_in` (`c_fc`) and `mlp_out` (`c_proj`) in all blocks (16) |
| `lm_head` | Only `lm_head` (1) |
| `no_lm_head` | All 48 block layers. `lm_head` runs on the client. |
| `first:K`, `last:K` | All 6 layers in the first or last `K` blocks (`6*K`). `lm_head` runs on the client. |
| `q,k,v`, `mlp_in,attn_out`, ... | A comma-separated list of roles |

Add `+fuse_qkv` to any policy (for example `all+fuse_qkv`), or pass `--fuse-qkv`, to turn on QKV fusion.

## Commands

```sh
uv run --locked python demo.py --backend mock --split attention --max-new-tokens 3
uv run --locked python demo.py --backend openfhe --model roneneldan/TinyStories-1M --split no_lm_head --fuse-qkv --max-new-tokens 5
uv run --locked python scripts/bench_split.py --backend openfhe --model roneneldan/TinyStories-1M \
    --policies all,attention,mlp,lm_head,no_lm_head,all+fuse_qkv --tokens 5
```

`scripts/bench_split.py` options:

| Option | Default | Effect |
| --- | --- | --- |
| `--backend` | `mock` | `mock`, `openfhe`, `gpu` or `gpu-desilo` |
| `--model` | `roneneldan/TinyStories-1M` | Hugging Face model ID |
| `--policies` | `all,none,attention,mlp,lm_head,no_lm_head,first:2,last:2,all+fuse_qkv,attention+fuse_qkv` | Comma-separated list of policies |
| `--fuse-qkv` | off | Turn on QKV fusion for every listed policy |
| `--compact` | off | Output compaction (see [gpu.md](gpu.md#output-compaction)) |
| `--tokens` | 5 | Tokens to generate per policy |
| `--prompt` | `Once upon a time` | Prompt |
| `--out-dir` | `results` | Output directory |

It writes `split_<backend>_<model>[_compact].md` and `.json`. The report includes the compute times, the operation counts, the traffic and a modeled latency (compute + round trips × RTT + bytes / bandwidth) for localhost, LAN (0.5 ms, 1 Gbit/s) and WAN (30 ms, 100 Mbit/s). The traffic is modeled from OpenFHE serialized ciphertext sizes.

## QKV fusion in the code

`q_proj`, `k_proj` and `v_proj` read the same input. With fusion:

- `Server.linear_many(names, ct_x)` evaluates several layers on one uploaded ciphertext in one call.
- `Client.encrypted_linear_many(server, specs, x)` encrypts `x` once and decrypts each layer's outputs.
- `model/build.py` gives each attention block with at least two of `{q, k, v}` encrypted a `FusedLinearGroup`. The projections become `FusedEncryptedLinear` modules (a subclass of `EncryptedLinear`). The first call evaluates all of them and caches the other outputs, keyed by the input tensor. The next calls take their output from the cache. The Hugging Face forward code is not changed.
