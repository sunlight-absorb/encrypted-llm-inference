"""Small, reproducible CKKS and cached-decode measurements."""
import json
import time

import numpy as np

from fhe.context import configure_threads
from fhe.backend import OpenFHEBackend, _OpenFHEClientKeys
from fhe.matvec import OperationCosts
from fhe.parties import Client, Server


def context(scale=40, depth=2, ring=16384, extra_rotations=(), mult_key=False):
    from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature, SecurityLevel

    configure_threads()
    p = CCParamsCKKSRNS()
    p.SetRingDim(ring)
    p.SetBatchSize(ring // 2)
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(scale)
    p.SetFirstModSize(60)
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    cc = GenCryptoContext(p)
    for f in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE):
        cc.Enable(f)
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, sorted({-1, *extra_rotations, *(1 << i for i in range(ring.bit_length() - 2))}))
    if mult_key:
        cc.EvalMultKeyGen(keys.secretKey)
    backend = OpenFHEBackend(cc)
    return backend, _OpenFHEClientKeys(backend, cc, keys.publicKey, keys.secretKey)


def rope_plain(x, position):
    x = np.asarray(x)
    angles = position / (10000.0 ** (np.arange(0, len(x), 2) / len(x)))
    out = np.empty_like(x, dtype=np.float64)
    out[::2] = x[::2] * np.cos(angles) - x[1::2] * np.sin(angles)
    out[1::2] = x[1::2] * np.cos(angles) + x[::2] * np.sin(angles)
    return out


def rope_encrypted(backend, ct, dimension, position):
    """Interleaved pairs in the first dimension slots; two masked rotations."""
    angles = position / (10000.0 ** (np.arange(0, dimension, 2) / dimension))
    cos = np.zeros(backend.slots)
    even = np.zeros(backend.slots)
    odd = np.zeros(backend.slots)
    cos[:dimension] = np.repeat(np.cos(angles), 2)
    even[:dimension:2] = -np.sin(angles)
    odd[1:dimension:2] = np.sin(angles)
    direct = backend.mul_plain(ct, backend.encode(cos))
    left = backend.mul_plain(backend.rotate(ct, 1), backend.encode(even))
    right = backend.mul_plain(backend.rotate(ct, -1), backend.encode(odd))
    return backend.add(backend.add(direct, left), right)


def decode_counts(lengths=(1, 8, 32)):
    import torch
    from model.runtime import build_runtime

    runtime = build_runtime('mock', 'roneneldan/TinyStories-1M')
    counts = {}
    with torch.inference_mode():
        for length in lengths:
            prefill = runtime.model(input_ids=torch.ones((1, length), dtype=torch.long), use_cache=True)
            before = runtime.backend.counters.copy()
            runtime.model(input_ids=torch.ones((1, 1), dtype=torch.long),
                          past_key_values=prefill.past_key_values, use_cache=True)
            counts[length] = {k: runtime.backend.counters[k] - v for k, v in before.items()}
    return counts


def measure():
    from openfhe import BINARY, Serialize

    rng = np.random.default_rng(47)
    backend, keys = context()
    x = rng.normal(0, 0.2, 128)
    packed = np.zeros(backend.slots)
    packed[:128] = x
    ct = keys.encrypt(packed)
    result = {'ciphertext_bytes': len(Serialize(ct, BINARY)), 'float32_bytes': 128 * 4}
    timings = []
    for p in (1, 128, 1024):
        start = time.perf_counter()
        out = rope_encrypted(backend, ct, 128, p)
        elapsed = (time.perf_counter() - start) * 1000
        error = np.max(np.abs(keys.decrypt(out)[:128] - rope_plain(x, p)))
        timings.append({'position': p, 'ms_including_encoding': elapsed, 'max_error': float(error)})
    result['rope'] = timings
    costs = OperationCosts.from_results()
    server = Server(backend, costs=costs)
    W = rng.normal(0, 0.05, (128, 128)).astype(np.float32)
    spec = server.register_linear('example', W, method='A')
    client = Client(backend, keys)
    samples, server_samples = [], []
    for _ in range(7):
        client.timings['server'] = 0.0
        start = time.perf_counter()
        y = client.encrypted_linear(server, spec, x)
        samples.append((time.perf_counter() - start) * 1000)
        server_samples.append(client.timings['server'] * 1000)
    result['encrypted_matvec_ms'] = float(np.median(samples))
    result['encrypted_server_ms'] = float(np.median(server_samples))
    result['matvec_max_error'] = float(np.max(np.abs(y - W @ x)))
    x32 = x.astype(np.float32)
    start = time.perf_counter()
    for _ in range(1000):
        W @ x32
    result['plaintext_matvec_ms'] = (time.perf_counter() - start) * 1000 / 1000
    result['scale_error'] = {}
    for bits in (30, 35, 40):
        b, k = context(bits)
        c = k.encrypt(packed)
        pt = b.encode(np.full(b.slots, 0.9))
        errors = []
        for n in range(3):
            errors.append(float(np.max(np.abs(k.decrypt(c)[:128] - x * 0.9**n))))
            if n < 2:
                c = b.mul_plain(c, pt)
        result['scale_error'][bits] = errors
    result['decode_counts'] = decode_counts()
    return result


def section(result=None):
    r = result or measure()
    rows = '\n'.join(f"| {p['position']} | {p['ms_including_encoding']:.2f} | {p['max_error']:.2e} |" for p in r['rope'])
    scales = '\n'.join(
        f"| {bits} | {e[0]:.2e} | {e[1]:.2e} | {e[2]:.2e} |" for bits, e in r['scale_error'].items())
    counts = '\n'.join(
        f"| {t} | {c['rotate']} | {c['mul_plain']} | {c['add']} | {c['encrypt']} | {c['decrypt']} |"
        for t, c in r['decode_counts'].items())
    ratio = r['encrypted_matvec_ms'] / r['plaintext_matvec_ms']
    return f"""## 1. Sizes, one matvec, RoPE, precision, decode counts

Command: `uv run --locked python -m experiments.ckks_analysis`. Random seed 47; synthetic inputs and weights.

| Measurement | Result |
| --- | ---: |
| 128 float32 values | {r['float32_bytes']} bytes |
| Fresh ciphertext, OpenFHE binary serialization (N=16384, depth 2, scale 40) | {r['ciphertext_bytes']:,} bytes |
| 128 x 128 float32 NumPy matvec, mean of 1000 calls | {r['plaintext_matvec_ms']:.6f} ms |
| Same shape, method A, encrypt + server + decrypt, median of 7 | {r['encrypted_matvec_ms']:.2f} ms |
| Same call, server part only, median of 7 | {r['encrypted_server_ms']:.2f} ms |
| Overhead factor, encrypted end to end / plaintext | {ratio:,.0f} |
| Max abs error of the encrypted matvec against a float64 reference | {r['matvec_max_error']:.2e} |

RoPE under CKKS (3 encodes, 2 rotations, 3 plaintext multiplies, 2 adds; excludes encrypt/decrypt):

| Position | Server ms (incl. encoding) | Max abs error |
| ---: | ---: | ---: |
{rows}

Precision against scale bits (repeated multiply by 0.9; each row is a separate context, so modulus chain changes with the scale):

| Scale bits | Encrypt/decrypt | One multiply | Two chained multiplies |
| ---: | ---: | ---: | ---: |
{scales}

Mock backend counters for one cached decode token of TinyStories-1M after a prefill of the given length:

| Prefill length | Rotations | Plain multiplies | Adds | Encryptions | Decryptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
{counts}

Mock counts show routing only. They do not measure cryptographic error or latency.
"""


if __name__ == '__main__':
    print(section(measure()))
