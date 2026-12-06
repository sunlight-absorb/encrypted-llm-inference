"""Run the fixed Phase 3 benchmark and record measured results."""

import json
import statistics
import threading

from fhe.context import configure_threads
from results import RESULTS, write_section

PROMPT = 'Once upon a time'
TOKENS = 10


def run():
    configure_threads()

    import psutil
    from model.runtime import build_runtime
    from model.selection import calibrated_model
    from model.streaming import stream_tokens

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    stop_sampling = threading.Event()

    def sample_rss():
        nonlocal peak_rss
        while not stop_sampling.wait(0.01):
            peak_rss = max(peak_rss, process.memory_info().rss)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        model_id = calibrated_model()
        runtime = build_runtime('openfhe', model_id, include_reference=True)
        if runtime.reference is None:
            raise RuntimeError('Runtime did not provide the plaintext reference model')

        reference = list(stream_tokens(runtime.reference, runtime.tokenizer, PROMPT, TOKENS))
        routed = []
        iterator = iter(stream_tokens(runtime.model, runtime.tokenizer, PROMPT, TOKENS))
        for _ in range(TOKENS):
            timings_before = dict(runtime.client.timings)
            counters_before = dict(runtime.backend.counters)
            try:
                step = next(iterator)
            except StopIteration:
                break
            timings = {key: runtime.client.timings[key] - timings_before[key]
                       for key in ('encrypt', 'server', 'decrypt')}
            counts = {key: runtime.backend.counters[key] - counters_before[key]
                      for key in ('rotate', 'mul_plain', 'encrypt', 'decrypt')}
            routed.append((step, timings, counts))
    finally:
        peak_rss = max(peak_rss, process.memory_info().rss)
        stop_sampling.set()
        sampler.join()

    routed_steps = [step for step, _, _ in routed]
    reference_ids = [step.token_id for step in reference]
    routed_ids = [step.token_id for step in routed_steps]
    reference_text = ''.join(step.text for step in reference)
    routed_text = ''.join(step.text for step in routed_steps)
    matched_ids = sum(a == b for a, b in zip(reference_ids, routed_ids))
    passed = (len(reference) == len(routed_steps) == matched_ids == TOKENS
              and reference_text == routed_text
              and all(all(value > 0 for value in counts.values()) for _, _, counts in routed))

    lines = [
        'Command: `python scripts/write_results.py`',
        '',
        f'- Backend: OpenFHE; calibrated model: `{model_id}`; CPU only.',
        f'- Prompt: {json.dumps(PROMPT)}; requested new tokens: {TOKENS}.',
        f'- Key-pair and rotation-key generation: {runtime.keygen_seconds:.6f} s; weight/bias packing and encoding: {runtime.encoding_seconds:.6f} s; setup plaintexts encoded: {runtime.encoded_plaintexts}.',
        '- Setup times are one-time and excluded from token timings.',
        f'- Peak process RSS: {peak_rss / (1024 ** 2):.2f} MiB (10 ms psutil sampling during model selection, runtime setup, and both inference runs; short peaks may be missed).',
        '- GPU unused (CPU execution).',
        f'- Greedy token IDs matched: {matched_ids}/{TOKENS}; continuation text matched: {reference_text == routed_text}; benchmark: {"PASS" if passed else "FAIL"}.',
        '',
        'The first emission includes prompt prefill and the first token; later emissions use the KV cache. The 10-token statistics include that first emission; warm statistics exclude it.',
        '',
        '| Model | Emissions | Mean (s) | Min (s) | Max (s) | First/prefill (s) | Warm emissions | Warm mean (s) | Warm min (s) | Warm max (s) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]

    def stats_row(name, steps):
        times = [step.seconds for step in steps]
        warm = times[1:]
        def stats(values):
            return (f'{statistics.mean(values):.6f} | {min(values):.6f} | {max(values):.6f}'
                    if values else 'n/a | n/a | n/a')
        first = f'{times[0]:.6f}' if times else 'n/a'
        return f'| {name} | {len(times)} | {stats(times)} | {first} | {len(warm)} | {stats(warm)} |'

    lines.extend((stats_row('Plaintext', reference), stats_row('OpenFHE', routed_steps)))
    lines.extend([
        '',
        'Times below are per emission. Encrypt, server and decrypt are cumulative client-timer deltas; other client/plaintext work is the emission wall time minus those deltas (including framework and token decoding overhead). Counts are backend counter deltas. The first row includes all prompt positions.',
        '',
        '| Token | Plaintext ID | OpenFHE ID | Plaintext (s) | OpenFHE (s) | Encrypt (s) | Server (s) | Decrypt (s) | Other (s) | Rotations | Plain multiplies | Encryptions | Decryptions |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for index in range(max(len(reference), len(routed))):
        ref = reference[index] if index < len(reference) else None
        if index < len(routed):
            step, timing, count = routed[index]
            other = step.seconds - sum(timing.values())
            encrypted_fields = (f'{step.token_id} | {step.seconds:.6f} | {timing["encrypt"]:.6f} | '
                                f'{timing["server"]:.6f} | {timing["decrypt"]:.6f} | {other:.6f} | '
                                f'{count["rotate"]} | {count["mul_plain"]} | {count["encrypt"]} | {count["decrypt"]}')
            encrypted_id, encrypted_rest = encrypted_fields.split(' | ', 1)
        else:
            encrypted_id, encrypted_rest = 'n/a', ' | '.join(['n/a'] * 9)
        ref_id = str(ref.token_id) if ref else 'n/a'
        ref_time = f'{ref.seconds:.6f}' if ref else 'n/a'
        lines.append(f'| {index + 1} | {ref_id} | {encrypted_id} | {ref_time} | {encrypted_rest} |')

    lines.extend([
        '',
        'Generated continuations (JSON strings preserve whitespace):',
        '',
        '| Plaintext | OpenFHE |',
        '| --- | --- |',
        f'| {json.dumps(reference_text, ensure_ascii=True).replace("|", "&#124;")} | {json.dumps(routed_text, ensure_ascii=True).replace("|", "&#124;")} |',
    ])
    write_section(RESULTS, '## Phase 3 streaming benchmark', '\n'.join(lines))
    print('PASS' if passed else 'FAIL', flush=True)
    return passed


if __name__ == '__main__':
    try:
        success = run()
    except Exception as exc:
        print(f'FAIL: {exc}', flush=True)
        raise
    raise SystemExit(0 if success else 1)
