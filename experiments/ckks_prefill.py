"""Prefill cost against prompt length, plus slot-packing arithmetic for several positions per ciphertext."""
import time
from statistics import median

import numpy as np
import torch

from experiments.ckks_analysis import context
from fhe.matvec import OperationCosts, layer_choices, pack_input, pack_linear
from model.runtime import build_runtime

MODEL = 'roneneldan/TinyStories-1M'
TEXT = 'Once upon a time there was a little girl named Lily who loved to play'
LENGTHS = (1, 2, 4, 8)
SLOTS = 8192
SHAPES = {
    '1M': {'hidden': 64, 'calls': {'q/k/v/out': (64, 64, 32), 'c_fc': (256, 64, 8), 'c_proj': (64, 256, 8), 'lm_head': (50257, 64, 1)}},
    '3M': {'hidden': 128, 'calls': {'q/k/v/out': (128, 128, 32), 'c_fc': (512, 128, 8), 'c_proj': (128, 512, 8), 'lm_head': (50257, 128, 1)}},
}


def timed(fn, repeats=1):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return median(samples)


def mock_counts(ids):
    """Operation counts are deterministic and identical on the mock and OpenFHE backends."""
    runtime = build_runtime('mock', MODEL)
    rows = {}
    with torch.inference_mode():
        for n in LENGTHS:
            for label, kwargs in (('all', {}), ('last', {'logits_to_keep': 1})):
                before = runtime.backend.counters.copy()
                runtime.model(input_ids=ids[:, :n], use_cache=True, **kwargs)
                rows[n, label] = {k: runtime.backend.counters[k] - v for k, v in before.items()}
    return rows


def measure_prefill():
    runtime = build_runtime('openfhe', MODEL, include_reference=True)
    ids = runtime.tokenizer(TEXT, return_tensors='pt').input_ids
    counts = mock_counts(ids)
    rows = []
    with torch.inference_mode():
        runtime.model(input_ids=ids[:, :1], use_cache=True)
        for n in LENGTHS:
            prompt = ids[:, :n]
            plain = timed(lambda: runtime.reference(input_ids=prompt, use_cache=True), repeats=20)
            before = runtime.backend.counters.copy()
            runtime.client.timings.update(dict.fromkeys(runtime.client.timings, 0.0))
            full = timed(lambda: runtime.model(input_ids=prompt, use_cache=True))
            observed = {k: runtime.backend.counters[k] - v for k, v in before.items()}
            assert observed['rotate'] == counts[n, 'all']['rotate'] and observed['mul_plain'] == counts[n, 'all']['mul_plain']
            rows.append({'n': n, 'plain_ms': plain * 1000, 'enc_s': full, **dict(runtime.client.timings),
                         'all': counts[n, 'all'], 'last': counts[n, 'last']})
        prefill = runtime.model(input_ids=ids[:, :8], use_cache=True, logits_to_keep=1)
        decode = timed(lambda: runtime.model(input_ids=ids[:, 8:9], past_key_values=prefill.past_key_values, use_cache=True))
        decode_plain = timed(lambda: runtime.reference(input_ids=ids[:, 8:9], use_cache=True), repeats=20)
    return rows, decode, decode_plain


def feature_major(T=128, d=64, seed=9):
    """Position-in-slot layout: ciphertext i holds feature i of T positions. No rotations, d*d scalar multiplies."""
    rng = np.random.default_rng(seed)
    backend, keys = context()
    cc = backend._context
    W = rng.normal(0, 0.1, (d, d))
    X = rng.normal(0, 1, (T, d))
    cts = [keys.encrypt(np.pad(X[:, i], (0, SLOTS - T))) for i in range(d)]
    cc.EvalMult(cts[0], 0.5)

    def layer():
        outputs = []
        for j in range(d):
            acc = cc.EvalMult(cts[0], float(W[j, 0]))
            for i in range(1, d):
                acc = cc.EvalAdd(acc, cc.EvalMult(cts[i], float(W[j, i])))
            outputs.append(acc)
        return outputs

    seconds = timed(layer)
    Y = np.stack([keys.decrypt(o)[:T] for o in layer()], axis=1)
    packed = pack_linear(backend, 'a', W, None, 'A', OperationCosts(2.14, 1.12, 575616))
    ct = keys.encrypt(pack_input(packed.spec, X[0], SLOTS))
    per_position = min(timed(lambda: packed.forward(backend, ct)) for _ in range(5))
    return {'T': T, 'd': d, 'seconds': seconds, 'error': float(np.max(np.abs(Y - X @ W.T))), 'method_a_seconds': per_position}


def packing_estimates(costs):
    rows = []
    for model, spec in SHAPES.items():
        totals = {'now': 0.0, 'packed': 0.0}
        for name, (d_out, d_in, calls) in spec['calls'].items():
            choices, method = layer_choices(d_in, d_out, SLOTS, costs)
            rot, mult, _ = choices[method]
            ms = rot * costs.rot_ms + mult * costs.mult_ms
            d_pad = 1 << (d_in - 1).bit_length()
            rows_per_ct = SLOTS // d_pad
            positions = rows_per_ct // d_out if method == 'A' and d_out <= rows_per_ct else 1
            totals['now'] += calls * ms
            totals['packed'] += calls * ms / positions
            rows.append((model, name, d_out, d_in, method, rot, mult, ms, positions, d_in * positions / SLOTS))
        rows.append((model, 'TOTAL per position', None, None, None, None, None, totals['now'], totals['now'] / totals['packed'], totals['packed']))
    return rows


def section():
    rows, decode, decode_plain = measure_prefill()
    fm = feature_major()
    costs = OperationCosts.from_results()

    def modeled(c):
        return (c['rotate'] * costs.rot_ms + c['mul_plain'] * costs.mult_ms) / 1000

    lines = ['## 4. Prefill against prompt length',
             '', f"Command: `uv run --locked python -m experiments.ckks_prefill`. Model {MODEL}, OpenFHE CPU, 4 OpenMP threads. "
             'The machine was heavily loaded, so the wall-clock columns are single noisy runs. '
             'Operation counts are exact: they were taken from the mock backend and asserted equal to the OpenFHE counters for rotations and plaintext multiplies. '
             f'"Modeled server s" is rotations x {costs.rot_ms:.4f} ms + multiplies x {costs.mult_ms:.4f} ms from the `RESULTS.md` calibration, an estimate. '
             'Plaintext time is the median of 20 reference forwards.', '',
             '| Prompt tokens | Plaintext ms | OpenFHE wall s (measured, noisy) | Rotations | Plain multiplies | Encryptions | Decryptions | Modeled server s | '
             'Rotations / multiplies with `logits_to_keep=1` | Modeled server s with `logits_to_keep=1` |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
    for r in rows:
        a, last = r['all'], r['last']
        lines.append(f"| {r['n']} | {r['plain_ms']:.2f} | {r['enc_s']:.1f} | {a['rotate']} | {a['mul_plain']} | {a['encrypt']} | {a['decrypt']} | "
                     f"{modeled(a):.2f} | {last['rotate']} / {last['mul_plain']} | {modeled(last):.2f} |")
    lines += ['', f"Cached decode token after an 8-token prefill: OpenFHE {decode:.2f} s (noisy), plaintext {decode_plain * 1000:.2f} ms.",
              'Rotations and multiplies grow exactly linearly with the number of prompt positions: each position makes its own 49 encrypted calls. '
              'Plaintext prefill uses one batched matmul per layer, so its time barely changes between 1 and 8 tokens. '
              '`logits_to_keep=1` is a Hugging Face argument that computes the vocabulary projection for the last position only. '
              'The client needs only that row to pick the first token, so skipping the other rows removes most of the multiplies (the 448-multiply method-B output layer).', '']
    lines += ['### Packing several positions into one ciphertext (estimate)', '',
              'Estimate. Operation counts come from `layer_choices`; costs per rotation and per plaintext multiply come from the '
              f'`RESULTS.md` calibration ({costs.rot_ms:.4f} and {costs.mult_ms:.4f} ms, 3M-model calibration at 8 threads). '
              '"Positions per ct" is `slots // d_pad // d_out` for method A when one chunk holds all `d_out` rows, '
              'because each position then needs `d_out` blocks of `d_pad` slots; the weight plaintext is then repeated once per position group. '
              'Method B fills all slots with output rows, so it keeps one position per ciphertext.', '',
              '| Model | Layer | d_out | d_in | Method | Rotations | Multiplies | ms per call | Positions per ct | Input slots holding distinct values |',
              '| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for model, name, d_out, d_in, method, rot, mult, ms, positions, in_use in packing_estimates(costs):
        if name.startswith('TOTAL'):
            lines.append(f"| {model} | **per-token total** | | | | | | {ms:.0f} now, {in_use:.0f} packed | **{positions:.2f}x** server speedup | |")
        else:
            lines.append(f"| {model} | {name} | {d_out} | {d_in} | {method} | {rot} | {mult} | {ms:.1f} | {positions} | {in_use:.1%} |")
    lines += ['', 'The last column is `d_in x positions / 8192`. Method A also replicates each input across the row blocks, which is why a single position wastes slots. '
              'Packing helps only the 64 x 64 projections of the 1M model (2 positions per ciphertext), because every other layer already fills its slots with weight rows. '
              'For the 3M model the estimate is no saving at all.', '']
    breakeven = fm['seconds'] / fm['method_a_seconds']
    lines += ['### Position-in-slot layout (measured)', '',
              f"Layout with one ciphertext per feature and positions along the slots. A {fm['d']} x {fm['d']} layer for {fm['T']} positions "
              f"used {fm['d'] * fm['d']} scalar multiplies and adds, 0 rotations, and took {fm['seconds']:.2f} s on the server. Max abs error {fm['error']:.2e}. "
              f"One position through method A (same layer, same run, best of 5) took {fm['method_a_seconds'] * 1000:.1f} ms. "
              f"The break-even is about {breakeven:.0f} positions (estimate from these two timings). "
              'The cost does not depend on T up to 8192 positions, so this layout can only help long prefill, and it needs the client to send one ciphertext per feature.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    print(section())
