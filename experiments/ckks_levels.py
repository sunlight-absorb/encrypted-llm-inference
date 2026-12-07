"""Measured CKKS level accounting: what consumes the depth budget, and what fails past it."""
from collections import OrderedDict

import numpy as np

from experiments.ckks_analysis import context
from fhe.backend import OpenFHEBackend
from fhe.matvec import OperationCosts, pack_input, pack_linear, unpack_output

D = 64
SLOTS = 8192


def state(ct):
    sf = ct.GetScalingFactor()
    return ct.GetLevel(), ct.GetNoiseScaleDeg(), float(np.log2(sf)) if sf > 0 else float('nan')


class TracingBackend(OpenFHEBackend):
    """Record (operation, level in -> level out, scale log2) for every evaluator call."""

    def __init__(self, backend):
        super().__init__(backend._context)
        self.events = []

    def _log(self, name, inputs, out):
        self.events.append((name, tuple(state(c)[0] for c in inputs), state(out)))
        return out

    def mul_plain(self, ct, pt):
        return self._log('mul_plain', [ct], super().mul_plain(ct, pt))

    def rotate(self, ct, k):
        return self._log('rotate', [ct], super().rotate(ct, k))

    def add(self, a, b):
        return self._log('add', [a, b], super().add(a, b))

    def add_plain(self, ct, pt):
        return self._log('add_plain', [ct], super().add_plain(ct, pt))


def serialized_bytes(ct):
    from openfhe import BINARY, Serialize

    return len(Serialize(ct, BINARY))


def trace_layer(method, d=D, seed=3):
    """Run one d x d layer with a bias through the real PackedLinear and group the events."""
    rng = np.random.default_rng(seed)
    backend, keys = context()
    tracer = TracingBackend(backend)
    W = rng.normal(0, 0.1, (d, d))
    b = rng.normal(0, 0.1, d)
    layer = pack_linear(tracer, f'trace_{method}', W, b, method, OperationCosts(2.14, 1.12, 575616))
    x = rng.normal(0, 1, d)
    ct = keys.encrypt(pack_input(layer.spec, x, SLOTS))
    fresh = state(ct)
    fresh_bytes = serialized_bytes(ct)
    tracer.events.clear()
    outputs = layer.forward(tracer, ct)
    y = unpack_output(layer.spec, (keys.decrypt(o) for o in outputs))
    summary = OrderedDict()
    for name, levels_in, out in tracer.events:
        key = (name, levels_in, out[0], out[1], round(out[2], 1))
        summary[key] = summary.get(key, 0) + 1
    final = state(outputs[0])
    return {
        'method': method, 'fresh': fresh, 'fresh_bytes': fresh_bytes, 'final': final,
        'final_bytes': serialized_bytes(outputs[0]), 'summary': summary,
        'error': float(np.max(np.abs(y - (W @ x + b)))),
    }


def mul_plain_chain(max_steps=3):
    backend, keys = context()
    ct = keys.encrypt(np.full(SLOTS, 0.5))
    pt = backend.encode(np.full(SLOTS, 0.5))
    rows = [('fresh', *state(ct), serialized_bytes(ct), 'ok', float(np.max(np.abs(keys.decrypt(ct) - 0.5))))]
    for step in range(1, max_steps + 1):
        ct = backend.mul_plain(ct, pt)
        try:
            err = float(np.max(np.abs(keys.decrypt(ct) - 0.5 ** (step + 1))))
            status = 'ok'
        except RuntimeError:
            err, status = float('nan'), 'decrypt fails: approximation error too high'
        rows.append((f'mul_plain #{step}', *state(ct), serialized_bytes(ct), status, err))
    return rows


def ct_ct_attempts():
    backend, keys = context(mult_key=False)
    cc = backend._context
    ct = keys.encrypt(np.full(SLOTS, 0.5))
    try:
        cc.EvalMult(ct, ct)
        missing = 'no exception'
    except RuntimeError as exc:
        missing = str(exc).split('GetEvalMultKeyVector(): ')[-1].split(' for ID')[0]
    backend, keys = context(mult_key=True)
    cc = backend._context
    pt = backend.encode(np.full(SLOTS, 0.5))
    rows = []
    for label, op in (('ct x ct', cc.EvalMult), ('square', lambda c, _=None: cc.EvalSquare(c))):
        base = keys.encrypt(np.full(SLOTS, 0.5))
        for start in range(3):
            c = base
            for _ in range(start):
                c = backend.mul_plain(c, pt)
            before = state(c)[0]
            r = op(c, c) if label == 'ct x ct' else op(c)
            try:
                err = float(np.max(np.abs(keys.decrypt(r) - (0.5 ** (start + 1)) ** 2)))
                status = 'ok'
            except RuntimeError:
                err, status = float('nan'), 'decrypt fails: approximation error too high'
            rows.append((label, start, before, state(r)[0], status, err))
    fresh = keys.encrypt(np.full(SLOTS, 0.5))
    elements = cc.EvalMultNoRelin(fresh, fresh).NumberCiphertextElements()
    relinearized = cc.Relinearize(cc.EvalMultNoRelin(fresh, fresh)).NumberCiphertextElements()
    return missing, rows, (fresh.NumberCiphertextElements(), elements, relinearized)


def chained_layers(d=D, seed=5):
    """Feed a layer's output ciphertext to the next layer with no client round trip."""
    rng = np.random.default_rng(seed)
    replicate = [-(d << j) for j in range(int(np.log2(SLOTS // d)))]
    backend, keys = context(extra_rotations=replicate)
    costs = OperationCosts(2.14, 1.12, 575616)
    Ws = [rng.normal(0, 0.1, (d, d)) for _ in range(3)]
    x = rng.normal(0, 1, d)
    results = {}
    for method in ('A', 'B'):
        layers = [pack_linear(backend, f'{method}{i}', W, None, method, costs) for i, W in enumerate(Ws)]
        ct = keys.encrypt(pack_input(layers[0].spec, x, SLOTS))
        ct = layers[0].forward(backend, ct)[0]
        level_after_first = state(ct)[0]
        error_first = float(np.max(np.abs(unpack_output(layers[0].spec, [keys.decrypt(ct)]) - Ws[0] @ x)))
        naive = layers[1].forward(backend, ct)[0]
        want = Ws[1] @ (Ws[0] @ x)
        naive_error = float(np.max(np.abs(unpack_output(layers[1].spec, [keys.decrypt(naive)]) - want)))
        results[method] = {'level_after_first': level_after_first, 'first_error': error_first,
                           'naive_second_level': state(naive)[0], 'naive_second_error': naive_error,
                           'want_scale': float(np.max(np.abs(want)))}
        if method == 'B':
            # B output is zero outside the first d slots, so doubling rotations rebuild the period-d layout.
            rebuilt = ct
            for shift in replicate:
                rebuilt = backend.add(rebuilt, backend.rotate(rebuilt, shift))
            second = layers[1].forward(backend, rebuilt)[0]
            wanted2 = Ws[1] @ (Ws[0] @ x)
            results[method]['replicated_second_level'] = state(second)[0]
            results[method]['replicated_second_error'] = float(
                np.max(np.abs(unpack_output(layers[1].spec, [keys.decrypt(second)]) - wanted2)))
            rebuilt = second
            for shift in replicate:
                rebuilt = backend.add(rebuilt, backend.rotate(rebuilt, shift))
            third = layers[2].forward(backend, rebuilt)[0]
            results[method]['replicated_third_level'] = state(third)[0]
            try:
                keys.decrypt(third)
                results[method]['replicated_third'] = 'decrypts'
            except RuntimeError:
                results[method]['replicated_third'] = 'decrypt fails: approximation error too high'
    return results


def trace_table(trace):
    lines = ['| op | input level(s) | output level | noise-scale degree | log2 scale | count |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for (name, levels_in, level, nsd, sf), count in trace['summary'].items():
        lines.append(f"| {name} | {', '.join(map(str, levels_in))} | {level} | {nsd} | {sf} | {count} |")
    return '\n'.join(lines)


def section():
    a, b = trace_layer('A'), trace_layer('B')
    chain = mul_plain_chain()
    missing, attempts, elements = ct_ct_attempts()
    layers = chained_layers()
    out = ['## 2. Level and depth accounting (measured with `ct.GetLevel()`, `GetNoiseScaleDeg()`, `GetScalingFactor()`)',
           '', 'Command: `uv run --locked python -m experiments.ckks_levels`. Context: N=16384, depth 2, scale 40, first modulus 60, '
           'OpenFHE scaling technique FLEXIBLEAUTOEXT (the binding default; read with `GetScalingTechnique()`).',
           '"Level" is the number of modulus drops used so far; the ciphertext serialized size shrinks accordingly.', '']
    out.append(f"A fresh ciphertext reads level {a['fresh'][0]}, noise-scale degree {a['fresh'][1]}, log2 scale {a['fresh'][2]:.1f}, "
               f"{a['fresh_bytes']:,} bytes (about {a['fresh_bytes'] / (2 * 16384 * 8):.2f} RNS limbs of 2 x 16384 x 8 bytes).")
    out.append('')
    for t, label in ((a, 'A: 64 x 64 with bias, 6 rotate-and-add steps'), (b, 'B: 64 x 64 with bias, 63 rotations and 64 multiplies')):
        out += [f"### Layer {label}", '', trace_table(t), '',
                f"After the full layer: level {t['final'][0]}, noise-scale degree {t['final'][1]}, log2 scale {t['final'][2]:.1f}, "
                f"{t['final_bytes']:,} bytes. Max abs error against float64: {t['error']:.2e}.", '']
    out += ['### Repeated plaintext multiplies on one ciphertext', '',
            '| step | level | noise-scale degree | log2 scale | serialized bytes | decryption | max abs error |',
            '| --- | ---: | ---: | ---: | ---: | --- | ---: |']
    for name, level, nsd, sf, size, status, err in chain:
        out.append(f'| {name} | {level} | {nsd} | {sf:.1f} | {size:,} | {status} | {err:.2e} |')
    out += ['', 'The evaluator does not raise at the third multiply. The failure appears only when decrypting.', '',
            '### ct x ct and square without client re-encryption', '',
            f"Without `EvalMultKeyGen`: `{missing}`.", '',
            f"Ciphertext element count: fresh {elements[0]}, after `EvalMultNoRelin` {elements[1]}, after `Relinearize` {elements[2]}.", '',
            '| op | prior plaintext multiplies | level in | level out | decryption | max abs error |',
            '| --- | ---: | ---: | ---: | --- | ---: |']
    for label, start, before, after, status, err in attempts:
        out.append(f'| {label} | {start} | {before} | {after} | {status} | {err:.2e} |')
    out += ['', '### Chaining layers on the server', '',
            'The second layer reads the output ciphertext of the first layer with no decrypt and re-encrypt. '
            'Reference value is `W2 @ (W1 @ x)`; for scale, its max abs value is shown.', '',
            '| method | level after layer 1 | layer 1 error | level after naive layer 2 | naive layer 2 error | max abs of correct value |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method, r in layers.items():
        out.append(f"| {method} | {r['level_after_first']} | {r['first_error']:.2e} | {r['naive_second_level']} | "
                   f"{r['naive_second_error']:.2e} | {r['want_scale']:.2f} |")
    r = layers['B']
    out += ['', f"With method B and 7 extra rotate-and-add steps to rebuild the period-64 layout (no plaintext multiply, so no level): "
            f"layer 2 ends at level {r['replicated_second_level']} with error {r['replicated_second_error']:.2e}. "
            f"A third layer ends at level {r['replicated_third_level']} and {r['replicated_third']}.", '']
    return '\n'.join(out)


if __name__ == '__main__':
    print(section())
