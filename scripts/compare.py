"""Gate 2: compare native GPT-Neo inference with its encrypted linear layers."""

import argparse
from collections import Counter
from statistics import mean

from fhe.context import configure_threads
from model.selection import calibrated_model
from results import RESULTS, write_section

PROMPTS = ('Once upon a time', 'The little dog', 'Lily wanted to')


def run(backend_name, model_id, *, write=True, compact=False):
    configure_threads()
    from torch import nn
    from model.runtime import build_runtime
    from model.encrypted_linear import EncryptedLinear
    from model.equivalence import compare_prompt

    mock = backend_name == 'mock'
    runtime = build_runtime(backend_name, model_id, include_reference=True, compact_outputs=compact)
    backend, server = runtime.backend, runtime.server
    reference, encrypted, tokenizer = runtime.reference, runtime.model, runtime.tokenizer
    originals = {n for n, m in reference.named_modules() if isinstance(m, nn.Linear)}
    swapped = {n for n, m in encrypted.named_modules() if isinstance(m, EncryptedLinear)}
    if ('lm_head' not in originals or swapped != originals or set(server.layers) != originals
            or any(isinstance(m, nn.Linear) for m in encrypted.modules())):
        raise RuntimeError('The model swap did not cover every reference linear layer and lm_head.')

    lines = []

    def emit(line):
        lines.append(line)
        print(line, flush=True)

    methods = Counter(layer.spec.method for layer in server.layers.values())
    emit(f'{backend_name} | {model_id} | {len(swapped)} encrypted linear layers (A={methods["A"]}, B={methods["B"]})')
    passed = True
    for prompt in PROMPTS if mock else PROMPTS[:1]:
        before = backend.counters['encrypt']
        r = compare_prompt(reference, encrypted, tokenizer, prompt, 20 if mock else 5)
        calls = backend.counters['encrypt'] - before
        expected_calls = len(swapped) * (r.prompt_positions + len(r.reference_token_ids) - 1)
        passed &= r.passed and calls == expected_calls
        emit(f'{prompt!r}: prompt top-1 {r.prompt_top1_matches}/{r.prompt_positions}; greedy IDs {r.greedy_token_matches}/{r.greedy_tokens_compared}; encrypted calls {calls}/{expected_calls}')
        unscored = len(r.reference_token_ids) - r.greedy_tokens_compared
        if unscored:
            emit(f'  {unscored} generated positions not compared (different histories or nonfinite logits)')
        decode_error = 'n/a' if r.decode_max_abs_logit_error is None else f'{r.decode_max_abs_logit_error:.6g}'
        emit(f'  max |logit difference|: prompt={r.prompt_max_abs_logit_error:.6g}, cached decode={decode_error}')
        warm = mean(r.encrypted_decode_seconds_per_token)
        emit(f'  routed model: prefill {r.encrypted_prefill_seconds:.3f} s; cached decode {warm:.3f} s/token')
        emit(f'  continuation: {tokenizer.decode(r.encrypted_token_ids)!r}')
        if r.token_mismatches:
            emit(f'  reference continuation: {tokenizer.decode(r.reference_token_ids)!r}')
        for mismatch in [*r.prompt_mismatches, *r.token_mismatches]:
            emit(f'  {mismatch}')
        if not mock and warm > 30 and model_id != 'roneneldan/TinyStories-1M':
            passed = False
            emit('  Above 30 s/token. Repeat both gates with the next smaller model.')
    emit('PASS' if passed else 'FAIL')
    command = f'uv run --locked python scripts/compare.py --backend {backend_name} --model {model_id}'
    body = f'Command: `{command}`\n\n```text\n' + '\n'.join(lines) + '\n```'
    if write:
        write_section(RESULTS, f'## Phase 2 equivalence: {backend_name}', body)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['mock', 'openfhe', 'gpu', 'gpu-desilo'], required=True)
    parser.add_argument('--model', choices=[f'roneneldan/TinyStories-{s}M' for s in (1, 3, 8)])
    parser.add_argument('--no-write', action='store_true')
    parser.add_argument('--compact', action='store_true', help='compact method A outputs; never writes RESULTS.md')
    args = parser.parse_args()
    try:
        success = run(args.backend, args.model or calibrated_model(), write=not (args.no_write or args.compact), compact=args.compact)
    except Exception as exc:
        print(f'FAIL: {exc}', flush=True)
        raise
    raise SystemExit(0 if success else 1)
