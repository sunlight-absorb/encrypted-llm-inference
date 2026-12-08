# Verification suite

The verification suite checks that the encrypted pipeline generates the same tokens as two independent plaintext implementations. The method, the acceptance criteria and the results are in [`../report/verification.md`](../report/verification.md).

## Run

```sh
uv run --locked python scripts/verify.py --backend mock --model roneneldan/TinyStories-1M --tokens 20
uv run --locked python scripts/verify.py --backend gpu --model roneneldan/TinyStories-1M --tokens 20 --out results/verification_gpu_1M
uv run --locked pytest -q tests/test_verification.py
```

OpenFHE on the CPU is slow. Use fewer prompts and tokens, for example `--max-prompts 2 --tokens 8`.

| Option | Default | Effect |
| --- | --- | --- |
| `--backend` | required | `mock`, `openfhe`, `gpu` or `gpu-desilo` |
| `--model` | `roneneldan/TinyStories-1M` | Hugging Face model ID |
| `--tokens` | 20 | Greedy tokens per prompt |
| `--prompts-file` | built-in 5 prompts | Text file with one prompt per line, or a JSON list of strings |
| `--max-prompts` | all | Use only the first N prompts |
| `--trace-prompt` | first prompt | Prompt for the layer trace |
| `--skip-trace` | off | Skip the layer trace |
| `--logit-tol` | `1e-3` | Maximum logit error against each reference |
| `--numpy-hf-tol` | `1e-4` | Maximum logit difference between the NumPy and HF references |
| `--near-tie-gap` | `0.05` | Flag steps with a smaller top-1/top-2 gap |
| `--out` | `results/verification_<backend>_<model>` | Output prefix. Writes `.md` and `.json`. |

The report prints PASS or FAIL for each prompt and for the suite.

## Pass criteria

A prompt passes when all of these are true:

1. HF, NumPy and encrypted greedy token IDs are identical (compared by SHA-256 of the ID list).
2. At every step, the encrypted logit error is less than half of the reference top-1/top-2 gap. Then the argmax cannot change.
3. The maximum logit errors are below `--logit-tol` and `--numpy-hf-tol`.

## Code

| File | Content |
| --- | --- |
| `verify/reference_gptneo.py` | `NumPyGPTNeo`: GPT-Neo in NumPy float64, built from the `state_dict` and config. It does not use the HF modeling code. It recomputes the full sequence at each step, with no KV cache. |
| `verify/compare.py` | `verify_model_swap` (checks that every `nn.Linear` was replaced and registered), `verify_prompt`, `verify_suite`. Captures the encrypted logits with a forward hook on `lm_head`. |
| `verify/trace.py` | `trace_layers`: forward hooks on every linear layer. *Propagated* mode runs both models end to end. *Isolated* mode feeds the reference input of each layer to its `EncryptedLinear`. |
| `verify/integrity.py` | Proofs of concept against a malicious server, tested on the mock backend: `FreivaldsCommitment` (checks `R·y` against a commitment `U = R·W`) and `ChallengeQueryVerifier` (known-answer queries). |
