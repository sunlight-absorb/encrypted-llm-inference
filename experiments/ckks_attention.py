"""Cost of attention if it ran on the server: measured primitives and a modeled curve against context length T."""
import math
import time

import numpy as np
import torch

from experiments.ckks_analysis import context
from experiments.ckks_prefill import SHAPES
from fhe.matvec import OperationCosts, layer_choices

CONTEXTS = (16, 64, 256, 2048)
WINDOW = 256
HEADS = 16
LAYER_TYPES = ('global', 'local') * 4
EXP_MULTS = 12
RECIPROCAL_MULTS = 6
PARAMETER_SETS = {'N=2^14, depth 2 (deployed)': (1 << 14, 2), 'N=2^15, depth 8 (deeper chain)': (1 << 15, 8)}


def best_ms(fn, repeats=40):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return min(samples)


def measure_primitives(ring, depth):
    from openfhe import BINARY, Serialize

    backend, keys = context(ring=ring, depth=depth, mult_key=True)
    cc = backend._context
    slots = ring // 2
    x = np.random.default_rng(1).normal(0, 0.5, slots)
    a, b = keys.encrypt(x), keys.encrypt(x[::-1].copy())
    pt = backend.encode(x)
    prod = cc.EvalMultNoRelin(a, b)
    return {
        'slots': slots, 'ciphertext_bytes': len(Serialize(a, BINARY)),
        'ct_ct_ms': best_ms(lambda: cc.EvalMult(a, b)),
        'ct_ct_norelin_ms': best_ms(lambda: cc.EvalMultNoRelin(a, b)),
        'relin_ms': best_ms(lambda: cc.Relinearize(prod)),
        'square_ms': best_ms(lambda: cc.EvalSquare(a)),
        'mul_plain_ms': best_ms(lambda: backend.mul_plain(a, pt)),
        'rotate_ms': best_ms(lambda: backend.rotate(a, 1)),
        'add_ms': best_ms(lambda: backend.add(a, b)),
    }


def plaintext_attention_us(hidden, T, repeats=200):
    head_dim = hidden // HEADS
    q = torch.randn(1, HEADS, 1, head_dim)
    k = torch.randn(1, HEADS, T, head_dim)
    v = torch.randn(1, HEADS, T, head_dim)

    def step():
        weights = torch.softmax(q @ k.transpose(-1, -2), dim=-1)
        return weights @ v

    with torch.inference_mode():
        return best_ms(step, repeats) * 1000


def server_attention_counts(hidden, T, slots):
    """Operation counts for one layer, one decoded token, attention entirely on the server (estimate model)."""
    head_dim = hidden // HEADS
    keys_per_ct = slots // hidden
    n = math.ceil(T / keys_per_ct)
    head_rot = int(math.log2(head_dim))
    block_rot = int(math.log2(keys_per_ct))
    ct_ct = n * (3 + EXP_MULTS) + RECIPROCAL_MULTS
    rotations = 2 * n * head_rot + 2 * block_rot
    adds = rotations + 2 * n + 2 * EXP_MULTS * n
    mul_plain = 2 + 2 * n
    return {'ciphertexts': n, 'ct_ct': ct_ct, 'rotations': rotations, 'adds': adds, 'mul_plain': mul_plain}


def current_design_counts(model):
    rotations = multiplies = 0
    for d_out, d_in, calls in SHAPES[model]['calls'].values():
        choices, method = layer_choices(d_in, d_out, 8192, OperationCosts(2.14, 1.12, 575616))
        rotations += calls * choices[method][0]
        multiplies += calls * choices[method][1]
    return rotations, multiplies


def modeled_row(model, hidden, T, costs):
    totals = {'ms': 0.0, 'ct_ct': 0, 'kv_bytes': 0}
    for kind in LAYER_TYPES:
        effective = T if kind == 'global' else min(T, WINDOW)
        c = server_attention_counts(hidden, effective, costs['slots'])
        totals['ms'] += (c['ct_ct'] * costs['ct_ct_ms'] + c['rotations'] * costs['rotate_ms']
                         + c['adds'] * costs['add_ms'] + c['mul_plain'] * costs['mul_plain_ms'])
        totals['ct_ct'] += c['ct_ct']
        totals['kv_bytes'] += 2 * c['ciphertexts'] * costs['ciphertext_bytes']
    return totals


def plaintext_row(hidden, T):
    flops = bytes_ = 0
    for kind in LAYER_TYPES:
        effective = T if kind == 'global' else min(T, WINDOW)
        flops += 4 * effective * hidden + 5 * effective * HEADS
        bytes_ += 2 * effective * hidden * 4
    return flops, bytes_


def section():
    primitives = {name: measure_primitives(*params) for name, params in PARAMETER_SETS.items()}
    lines = ['## 5. Attention on the server: measured primitives and a modeled cost curve', '',
             'Command: `uv run --locked python -m experiments.ckks_attention`. OpenFHE CPU, 4 OpenMP threads, loaded machine, so each primitive is the best of 40 calls (least affected by other jobs).', '',
             '| Parameter set | Slots | Fresh ct bytes | ct x ct + relinearize (+ lazy rescale) ms | MultNoRelin ms | Relinearize ms | Square ms | mul_plain ms | rotate ms | add ms |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, p in primitives.items():
        lines.append(f"| {name} | {p['slots']} | {p['ciphertext_bytes']:,} | {p['ct_ct_ms']:.2f} | {p['ct_ct_norelin_ms']:.2f} | "
                     f"{p['relin_ms']:.2f} | {p['square_ms']:.2f} | {p['mul_plain_ms']:.2f} | {p['rotate_ms']:.2f} | {p['add_ms']:.3f} |")
    deployed = primitives['N=2^14, depth 2 (deployed)']
    lines += ['', f"The ct x ct multiply costs {deployed['ct_ct_ms'] / deployed['mul_plain_ms']:.1f}x a plaintext multiply and "
              f"{deployed['ct_ct_ms'] / deployed['rotate_ms']:.1f}x a rotation at the deployed parameters. Relinearization (key switching) is "
              f"{deployed['relin_ms'] / deployed['ct_ct_ms']:.0%} of it.", '']
    lines += ['### Model (estimate built from the measured primitives)', '',
              'Assumptions, all estimates: TinyStories layers alternate global and local attention with window 256 (read from the model config); '
              f'16 heads; the K and V caches are ciphertexts holding `slots / hidden` key vectors each; one score ciphertext per K ciphertext (no compaction); '
              f'exp by a polynomial costing {EXP_MULTS} ct x ct per score ciphertext (Paterson-Stockmeyer estimate, degree about 15); softmax denominator reciprocal by Newton iteration '
              f'costing {RECIPROCAL_MULTS} ct x ct on one ciphertext; head-sums and key-sums by log-step rotations. '
              'This design needs about 13 to 14 multiplicative levels per layer (1 for scores, about 4 for exp, about 7 for reciprocal and normalization, 1 for the value product). '
              'The deployed parameters give 2 levels and the N=2^15 depth-8 set gives 8, so the model is a lower bound: it ignores bootstrapping or a larger chain, and ignores the cost of an extra key-switching tower.', '']
    for model, spec in SHAPES.items():
        hidden = spec['hidden']
        rotations, multiplies = current_design_counts(model)
        lines += [f'#### TinyStories-{model} (hidden {hidden}, head dim {hidden // HEADS}, {HEADS} heads, 8 layers)', '']
        header = ['| Context T | Plaintext attention FLOPs/token | Plaintext attention measured us/layer, best of 40 (CPU, torch) | Plaintext KV cache bytes |']
        header[0] += ''.join(f' Server attention ms/token, {n.split(" (")[0]} | ct x ct/token |' for n in PARAMETER_SETS)
        header[0] += ' Attention / linear layers (deployed) |'
        header[0] += ' Encrypted KV cache bytes (deployed ct size) |'
        cols = 4 + 2 * len(PARAMETER_SETS) + 2
        base = rotations * deployed['rotate_ms'] + multiplies * deployed['mul_plain_ms']
        lines += [header[0], '| ' + ' | '.join(['---:'] * cols) + ' |']
        for T in CONTEXTS:
            flops, kv = plaintext_row(hidden, T)
            measured = plaintext_attention_us(hidden, T)
            row = f'| {T} | {flops:,} | {measured:.1f} | {kv:,} |'
            for name in PARAMETER_SETS:
                m = modeled_row(model, hidden, T, primitives[name])
                row += f" {m['ms']:,.0f} | {m['ct_ct']} |"
                if name.startswith('N=2^14'):
                    ratio = f" {m['ms'] / base:.1f}x |"
            row += ratio + f" {modeled_row(model, hidden, T, primitives['N=2^14, depth 2 (deployed)'])['kv_bytes']:,} |"
            lines.append(row)
        lines += ['', f"Current client-aided design, same primitives at the deployed parameters: {rotations} rotations and {multiplies} plaintext multiplies per token "
                  f"(from `layer_choices`) give about {base:,.0f} ms of server time per token for every T. These are linear layers only, with attention on the client.", '']
    lines += ['The modeled server-attention cost is a staircase: it is flat while all keys fit in one ciphertext (T up to `slots / hidden`) and then grows linearly in T. '
              'Global layers grow with T, local layers stop growing at the window of 256.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    print(section())
