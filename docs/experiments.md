# Stand-alone experiments

The `experiments/` package holds CKKS experiments that are not part of the generation path. The findings are in [`../report/ckks_vs_plaintext.md`](../report/ckks_vs_plaintext.md) and [`../report/server_nonlinear.md`](../report/server_nonlinear.md).

## CKKS analysis (`experiments/ckks_*.py`)

```sh
uv run --locked python -m experiments.ckks_report                  # all sections
uv run --locked python -m experiments.ckks_report levels error     # some sections
uv run --locked pytest -q tests/test_ckks_analysis.py
```

Each section writes `results/ckks_part_<name>.md`. Then `results/ckks_analysis.md` joins all parts that exist.

| Section | Module | Measures |
| --- | --- | --- |
| `analysis` | `experiments/ckks_analysis.py` | Ciphertext sizes, one-product overhead, RoPE under CKKS (`rope_encrypted`), cached-decode counters |
| `levels` | `experiments/ckks_levels.py` | Level use per operation, the depth-2 limit, chained layers |
| `error` | `experiments/ckks_error.py` | Logit error from CKKS noise against float32/float64 arithmetic |
| `prefill` | `experiments/ckks_prefill.py` | Prefill cost against prompt length, slot packing of several positions |
| `attention` | `experiments/ckks_attention.py` | ct × ct primitives and a modeled cost of server-side attention against context length |

## Server-side nonlinear operations (`experiments/server_nonlinear/`)

```sh
uv run --locked python -m experiments.server_nonlinear --exp all
uv run --locked python -m experiments.server_nonlinear --exp gelu --repeats 3
uv run --locked pytest -q tests/test_server_nonlinear.py
```

| Option | Default | Effect |
| --- | --- | --- |
| `--exp` | `all` | `all`, `gelu`, `mlp`, `attention`, `softmax` or `layernorm` |
| `--block` | 0 | Transformer block index |
| `--head` | 0 | Attention head index |
| `--repeats` | 3 | Timed repeats per measurement |
| `--json PATH` | none | Also save the results as JSON |

The command prints the result tables. It uses TinyStories-1M and real activations.

| Module | Content |
| --- | --- |
| `capture.py` | Loads TinyStories-1M, captures activations, checks greedy next-token stability |
| `context.py` | CKKS contexts with larger depth and ring dimension; key size and timing instrumentation |
| `gelu.py` | Chebyshev `gelu_new` and out-of-interval behavior |
| `mlp.py` | Fused `c_fc → GELU → c_proj` (`FusedMLPServer`) against the two-round-trip baseline |
| `attention.py` | ct × ct `q·Kᵀ` and a CKKS softmax |
| `layernorm.py` | Mean and variance by rotations, `1/sqrt` by Chebyshev or Newton iteration |
