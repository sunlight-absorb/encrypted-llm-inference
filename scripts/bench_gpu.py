"""Compare OpenFHE on the CPU with DESILO FHE on the GPU: operations, layers, and generation.

The parent process starts one child per variant, so each variant has its own CUDA context,
OpenMP pool, and GPU memory reading. It writes results/gpu_<model>.md.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from fhe.context import configure_threads

PROMPT = 'Once upon a time'
VARIANTS = {
    'openfhe': 'OpenFHE on the CPU',
    'gpu': 'HEonGPU, lazy rescale (backend gpu)',
    'gpu-eager': 'HEonGPU, rescale after every product',
    'gpu-desilo': 'DESILO, compact level 1 and light plaintexts (backend gpu-desilo)',
    'desilo-port': 'DESILO, compact level 2 and full plaintexts',
}


def create(variant):
    if variant == 'openfhe':
        from fhe.backend import OpenFHEBackend

        return OpenFHEBackend.create()
    if variant in ('gpu', 'gpu-eager'):
        from fhe.gpu_backend import GPUBackend

        return GPUBackend.create(lazy_rescale=variant == 'gpu')
    from fhe.desilo_backend import DesiloBackend

    if variant == 'gpu-desilo':
        return DesiloBackend.create()
    return DesiloBackend.create(compact_level=2, light_plaintexts=False)


def sync(backend):
    if hasattr(backend, 'synchronize'):
        backend.synchronize()


def gpu_memory_mib():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    return int(out.strip().splitlines()[0])


def measure(fn, backend, repetitions, warmups=2):
    for _ in range(warmups):
        fn()
        sync(backend)
    times = []
    for _ in range(repetitions):
        sync(backend)
        start = perf_counter()
        fn()
        sync(backend)
        times.append(perf_counter() - start)
    return median(times)


def operations(backend, keys, repetitions):
    x = np.full(backend.slots, 0.01)
    pt = backend.encode(x)
    ct = keys.encrypt(x)
    calls = {
        'encode': lambda: backend.encode(x),
        'encrypt': lambda: keys.encrypt(x),
        'decrypt': lambda: keys.decrypt(ct),
        'mul_plain': lambda: backend.mul_plain(ct, pt),
        'add': lambda: backend.add(ct, ct),
        'rotate': lambda: backend.rotate(ct, 1),
    }
    return {name: measure(fn, backend, repetitions) * 1000 for name, fn in calls.items()}


def layer_times(backend, keys, shapes, cpu):
    from fhe.parties import Client, Server

    rng = np.random.default_rng(42)
    results = {}
    for d_out, d_in in sorted(shapes):
        W = rng.normal(0, .01, (d_out, d_in))
        x = rng.normal(0, .01, d_in)
        for method in ('A', 'B'):
            server = Server(backend)
            before = perf_counter()
            try:
                spec = server.register_linear('layer', W, method=method)
            except ValueError as exc:
                if 'memory cap' not in str(exc):
                    raise
                results[f'{d_out}x{d_in} {method}'] = None
                continue
            sync(backend)
            encode_seconds = perf_counter() - before
            client = Client(backend, keys)
            tall = d_out > 10000 and method == 'A'
            seconds = measure(lambda: client.encrypted_linear(server, spec, x), backend,
                              1 if tall else 3, warmups=int(cpu) if tall else 2 - int(cpu))
            results[f'{d_out}x{d_in} {method}'] = [seconds, encode_seconds]
            del server, client
    return results


def generation(variant, model_id, tokens):
    from model.build import build_models
    from model.streaming import stream_tokens
    from fhe.parties import Client, Server

    memory_before = gpu_memory_mib()
    backend, keys = create(variant)
    client = Client(backend, keys)
    server = Server(backend)
    reference, model, tokenizer = build_models(model_id, client, server, include_reference=True)
    sync(backend)
    encode_seconds = server.encoding_seconds
    memory_loaded = gpu_memory_mib()
    expected = [step.token_id for step in stream_tokens(reference, tokenizer, PROMPT, tokens)]
    gpu = hasattr(backend, 'synchronize')
    free_steps = list(stream_tokens(model, tokenizer, PROMPT, tokens)) if gpu else None
    original_linear, original_encrypt = server.linear, keys.encrypt

    def linear(*args):
        result = original_linear(*args)
        sync(backend)
        return result

    def encrypt(*args):
        result = original_encrypt(*args)
        sync(backend)
        return result

    server.linear, keys.encrypt = linear, encrypt
    client.timings.update(dict.fromkeys(client.timings, 0.0))
    steps, snapshots = [], [dict.fromkeys(client.timings, 0.0)]
    for step in stream_tokens(model, tokenizer, PROMPT, tokens):
        steps.append(step)
        snapshots.append(dict(client.timings))
    free_steps = free_steps or steps
    warm_split = {key: mean(snapshots[i + 1][key] - snapshots[i][key] for i in range(1, len(steps)))
                  for key in client.timings}
    layers = {layer.spec.method for layer in server.layers.values()}
    return {
        'prefill': free_steps[0].seconds,
        'warm': mean(step.seconds for step in free_steps[1:]),
        'warm_synced': mean(step.seconds for step in steps[1:]),
        'split': warm_split,
        'match': [step.token_id for step in free_steps] == expected,
        'text': tokenizer.decode([step.token_id for step in free_steps]),
        'shapes': sorted({(l.spec.d_out, l.spec.d_in) for l in server.layers.values()}),
        'methods': sorted(layers),
        'encode_seconds': encode_seconds,
        'plaintexts': backend.counters['encode'],
        'keygen': backend.keygen_seconds,
        'memory_loaded_mib': memory_loaded - memory_before,
        'memory_end_mib': gpu_memory_mib() - memory_before,
        'counters': dict(backend.counters),
    }, backend, keys


def median_ms(fn, synchronize, repetitions=100):
    for _ in range(5):
        fn()
    synchronize()
    times = []
    for _ in range(repetitions):
        synchronize()
        start = perf_counter()
        fn()
        synchronize()
        times.append(perf_counter() - start)
    return median(times) * 1000


def heongpu_experiments():
    """HEonGPU single operations that decide how the backend orders rescales and rotations."""
    import heongpu
    from fhe.context import DEPTH, FIRST_MOD_BITS, RING_DIM, SCALE_BITS
    from heongpu import ckks

    params = ckks.Params(multiplicative_depth=DEPTH, scale_bit_size=SCALE_BITS, first_modulus_bit_size=FIRST_MOD_BITS,
                         poly_modulus_degree=RING_DIM)
    context = params.make_context()
    context.generate()
    keygen = ckks.KeyGenerator(context)
    secret = keygen.secret_key()
    encoder = ckks.Encoder(context)
    encryptor = ckks.Encryptor(context, keygen.public_key(secret))
    decryptor = ckks.Decryptor(context, secret)
    operator = ckks.ArithmeticOperator(context, encoder)
    shifts = [1 << i for i in range(6)]
    galois = keygen.galois_key(secret, shifts)
    scale = float(1 << SCALE_BITS)
    x = np.random.default_rng(0).normal(0, .1, context.slot_count)
    plain = encoder.encode(x, scale)
    ct = encryptor.encrypt(plain)
    product = operator.multiply_plain(ct, plain)
    rescaled = operator.multiply_plain(ct, plain)
    operator.rescale_inplace(rescaled)

    def mul_rescale():
        out = operator.multiply_plain(ct, plain)
        operator.rescale_inplace(out)

    def ms(fn):
        return median_ms(fn, heongpu.synchronize)

    return {
        'rotate x6 sequential': ms(lambda: [operator.rotate(rescaled, galois, k) for k in shifts]),
        'rotate_hoisted x6': ms(lambda: operator.rotate_hoisted(rescaled, galois, shifts)),
        'mul_plain, no rescale': ms(lambda: operator.multiply_plain(ct, plain)),
        'mul_plain, then rescale': ms(mul_rescale),
        'rescale alone': ms(lambda: operator.rescale(product)),
        'encode every call, then mul_plain': ms(lambda: operator.multiply_plain(ct, encoder.encode(x, scale))),
        'rotate a rescaled ciphertext': ms(lambda: operator.rotate(rescaled, galois, 1)),
        'decrypt and decode on the GPU': ms(lambda: encoder.decode(decryptor.decrypt(rescaled))),
        'serialized ciphertext bytes': len(ct.to_bytes()),
        'serialized plaintext bytes': len(plain.to_bytes()),
    }


def desilo_experiments():
    """DESILO single operations that decide the engine options."""
    from desilofhe import Engine

    out = {}
    for compact in (1, 2):
        engine = Engine(mode='gpu', max_level=3, compact_level=compact)
        secret = engine.create_secret_key()
        public = engine.create_public_key(secret)
        keys = [engine.create_fixed_rotation_key(secret, delta=1 << i) for i in range(6)]
        x = np.random.default_rng(0).normal(0, .1, engine.slot_count)
        ct = engine.encrypt(x, public)
        plain, light = engine.encode(x), engine.encode_to_light_plaintext(x)
        stack = engine.vstack([ct] * 7)
        wide = engine.encode(np.tile(x, 7))
        pt = engine.decrypt_to_plaintext(ct, secret)

        def ms(fn):
            return median_ms(fn, engine.sync)

        with ThreadPoolExecutor(7) as pool:
            out[f'compact level {compact}'] = {
                'rotate x6 sequential': ms(lambda: [engine.rotate(ct, k) for k in keys]),
                'rotate_many x6 (hoisted)': ms(lambda: engine.rotate_many(ct, keys)),
                'mul_plain, cached full plaintext': ms(lambda: engine.multiply(ct, plain)),
                'mul_plain, cached light plaintext': ms(lambda: engine.multiply(ct, light)),
                'mul_plain, raw array (encode every call)': ms(lambda: engine.multiply(ct, x)),
                'mul_plain x7, one call on 7 stacked units': ms(lambda: engine.multiply(stack, wide)),
                'mul_plain x7, seven calls': ms(lambda: [engine.multiply(ct, plain) for _ in range(7)]),
                'decrypt_to_plaintext on the GPU': ms(lambda: engine.decrypt_to_plaintext(ct, secret)),
                'decode of the plaintext (CPU)': ms(lambda: engine.decode(pt)),
                'decode x7, seven calls': ms(lambda: [engine.decode(pt) for _ in range(7)]),
                'decode x7, seven threads': ms(lambda: list(pool.map(lambda _: engine.decode(pt), range(7)))),
                'full plaintext bytes': plain.nbytes,
                'light plaintext bytes': light.nbytes,
                'ciphertext bytes': ct.nbytes,
                'rotation key bytes': keys[0].nbytes,
            }
    return out


def run_variant(variant, model_id, tokens):
    configure_threads()
    reps = 20 if variant == 'openfhe' else 100
    load = os.getloadavg()[0]
    result, backend, keys = generation(variant, model_id, tokens)
    result['tokens'], result['load'] = tokens, load
    result['operations'] = operations(backend, keys, reps)
    result['layers'] = layer_times(backend, keys, result['shapes'], variant == 'openfhe')
    if variant == 'gpu':
        result['experiments'] = heongpu_experiments()
    if variant == 'gpu-desilo':
        result['experiments'] = desilo_experiments()
    print('RESULT ' + json.dumps(result), flush=True)


def table(rows, header):
    return ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' if i == 0 else '---:' for i in range(len(header))) + '|',
            *('| ' + ' | '.join(row) + ' |' for row in rows)]


def write_report(model, data):
    cpu, gpu = data['openfhe'], data['gpu']
    names = list(data)
    lines = [f'# GPU benchmark: TinyStories-{model}', '',
             f'Prompt `{PROMPT}`. Each variant ran in its own process, one after the other. Other agents shared the CPU, so absolute times are noisy. '
             'The `Load` column gives the 1-minute load average at the start of each variant on this 16-thread CPU. '
             'Operation medians use warmups, and GPU timings call `synchronize` before the clock stops.', '',
             f'Command: `uv run --locked --extra gpu python scripts/bench_gpu.py --model {model}`. Raw data: `gpu_{model}.json`.', '',
             'Variants:', '', *[f'- `{v}`: {VARIANTS[v]}' for v in names], '',
             'Parameters. OpenFHE and HEonGPU both use N=2^14, 8192 slots, depth 2, 60-bit first modulus, 40-bit scale, and 128-bit security. '
             'DESILO has no such controls: its `max_level=3` preset has N=2^14, 8192 slots, three levels, and log2(q)=430 (documented by DESILO).', '']
    lines += ['## Per-operation cost (median ms)', '']
    lines += table([[op] + [f'{data[v]["operations"][op]:.4f}' for v in names] for op in cpu['operations']],
                   ['Operation'] + names)
    lines += ['', 'Speedup of each GPU variant over `openfhe`:', '']
    lines += table([[v] + [f'{cpu["operations"][op] / data[v]["operations"][op]:.1f}x' for op in cpu['operations']]
                    for v in names if v != 'openfhe'], ['Variant'] + list(cpu['operations']))
    lines += ['', '## One linear layer including client encrypt and decrypt (median s)', '',
              'Tall method A uses one warmup and one sample. `memory cap` means the packer refuses method B.', '']
    keys = list(cpu['layers'])

    def cell(variant, key):
        value = data[variant]['layers'][key]
        return 'memory cap' if value is None else f'{value[0]:.4f}'

    lines += table([[key] + [cell(v, key) for v in names] for key in keys], ['Layer, method'] + names)
    lines.append('')
    for v in names[1:]:
        speed = [cpu['layers'][k][0] / data[v]['layers'][k][0] for k in keys if cpu['layers'][k] and data[v]['layers'][k]]
        lines.append(f'- `{v}` over `openfhe`: median {median(speed):.1f}x, range {min(speed):.1f}x to {max(speed):.1f}x.')
    lines += ['', '## Greedy generation', '', 'Tokens counts the prefill token plus the cached decode tokens. '
              'The CPU generated fewer tokens because it is slow.', '']
    rows = []
    for v in names:
        d = data[v]
        rows.append([v, str(d['tokens']), f'{d["load"]:.1f}', f'{d["prefill"]:.3f}', f'{d["warm"]:.4f}', f'{d["warm_synced"]:.4f}',
                     f'{d["split"]["server"]:.4f}', f'{d["split"]["encrypt"]:.4f}', f'{d["split"]["decrypt"]:.4f}',
                     f'{1 / d["warm"]:.2f}', 'yes' if d['match'] else 'NO', f'{d["encode_seconds"]:.2f}',
                     f'{d["keygen"]:.2f}', f'{d["memory_loaded_mib"]}' if v != 'openfhe' else 'n/a'])
    lines += table(rows, ['Variant', 'Tokens', 'Load', 'Prefill s', 'Warm s/token', 'Warm, synced s/token', 'Server s/token',
                          'Encrypt s/token', 'Decrypt s/token', 'Tokens/s', 'Greedy = plaintext', 'Weight encode s',
                          'Keygen s', 'GPU MiB after load'])
    lines += ['', f'Continuation: `{gpu["text"]}`. Prefill and warm come from a free-running pass. The synced pass calls `synchronize` '
              'after every encrypt and server call. Its Server, Encrypt, and Decrypt means (over cached tokens) attribute time to each party '
              'but remove CPU and GPU overlap. The model also spends a little time in plaintext layers. '
              'GPU MiB is the growth of device-wide `nvidia-smi` memory after the keys, all weights, and the model loaded; it includes the CUDA context.', '']
    for v in names[1:]:
        d = data[v]
        lines.append(f'- `{v}` over `openfhe`: prefill {cpu["prefill"] / d["prefill"]:.1f}x, warm token {cpu["warm"] / d["warm"]:.1f}x, '
                     f'server {cpu["split"]["server"] / d["split"]["server"]:.1f}x, encrypt {cpu["split"]["encrypt"] / d["split"]["encrypt"]:.1f}x, '
                     f'decrypt {cpu["split"]["decrypt"] / d["split"]["decrypt"]:.1f}x.')
    for v, title in (('gpu', 'HEonGPU'), ('gpu-desilo', 'DESILO')):
        if v not in data or 'experiments' not in data[v]:
            continue
        experiment = data[v]['experiments']
        flat = experiment if all(isinstance(x, (int, float)) for x in experiment.values()) else None
        lines += ['', f'## {title} single-operation experiments (median ms, bytes where named)', '']
        if flat is not None:
            lines += table([[k, f'{x:,}' if 'bytes' in k else f'{x:.4f}'] for k, x in flat.items()], ['Measurement', 'Value'])
        else:
            keys = list(next(iter(experiment.values())))
            lines += table([[k] + [f'{experiment[c][k]:,}' if 'bytes' in k else f'{experiment[c][k]:.4f}' for c in experiment]
                            for k in keys], ['Measurement'] + list(experiment))
    Path('results').mkdir(exist_ok=True)
    path = Path('results') / f'gpu_{model}.md'
    path.write_text('\n'.join(lines) + '\n')
    return path


def child_env(variant):
    env = dict(os.environ)
    if variant == 'openfhe':
        env.setdefault('OMP_NUM_THREADS', '4')
        env.setdefault('OMP_WAIT_POLICY', 'passive')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('1M', '3M'), required=True)
    parser.add_argument('--tokens', type=int, default=8, help='generated tokens on the GPU')
    parser.add_argument('--cpu-tokens', type=int, default=4, help='generated tokens on the CPU, which is slow')
    parser.add_argument('--only', nargs='+', choices=list(VARIANTS), default=list(VARIANTS),
                        help='rerun these variants and keep stored data for the others')
    parser.add_argument('--variant', choices=list(VARIANTS), help='run one variant and print JSON (internal)')
    args = parser.parse_args()
    model_id = f'roneneldan/TinyStories-{args.model}'
    if args.variant:
        run_variant(args.variant, model_id, args.cpu_tokens if args.variant == 'openfhe' else args.tokens)
        return
    store = Path('results') / f'gpu_{args.model}.json'
    data = json.loads(store.read_text()) if store.exists() else {}
    for variant in args.only:
        start = perf_counter()
        proc = subprocess.run([sys.executable, __file__, '--model', args.model, '--tokens', str(args.tokens),
                               '--cpu-tokens', str(args.cpu_tokens), '--variant', variant],
                              capture_output=True, text=True, env=child_env(variant))
        line = next((l for l in proc.stdout.splitlines() if l.startswith('RESULT ')), None)
        if proc.returncode or line is None:
            sys.exit(f'{variant} failed:\n{proc.stderr[-3000:]}')
        data[variant] = json.loads(line[7:])
        print(f'{variant}: {perf_counter() - start:.0f} s', flush=True)
    store.parent.mkdir(exist_ok=True)
    store.write_text(json.dumps(data, indent=1))
    if 'openfhe' in data and 'gpu' in data:
        print(f'wrote {write_report(args.model, {v: data[v] for v in VARIANTS if v in data})}')


if __name__ == '__main__':
    main()
