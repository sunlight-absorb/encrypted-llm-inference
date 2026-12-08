# Client/server split and QKV fusion

A split policy selects which `nn.Linear` layers run encrypted on the server. The other layers stay as `nn.Linear` and run in plaintext on the client.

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
```

## QKV fusion in the code

`q_proj`, `k_proj` and `v_proj` read the same input. With fusion:

- `Server.linear_many(names, ct_x)` evaluates several layers on one uploaded ciphertext in one call.
- `Client.encrypted_linear_many(server, specs, x)` encrypts `x` once and decrypts each layer's outputs.
- `model/build.py` gives each attention block with at least two of `{q, k, v}` encrypted a `FusedLinearGroup`. The projections become `FusedEncryptedLinear` modules (a subclass of `EncryptedLinear`). The first call evaluates all of them and caches the other outputs, keyed by the input tensor. The next calls take their output from the cache. The Hugging Face forward code is not changed.
