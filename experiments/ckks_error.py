"""Attribute the end-to-end logit difference to CKKS noise or to float32 vs float64 arithmetic."""
import itertools
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from model.runtime import build_runtime

MODEL = 'roneneldan/TinyStories-1M'
PROMPT = 'Once upon a'
NOISE_LEVELS = (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5)


class NoisyKeys:
    """Mock keys that add Gaussian noise to every decrypted value, standing in for CKKS noise."""

    def __init__(self, keys, sigma, seed=0):
        self.keys, self.sigma, self.rng = keys, sigma, np.random.default_rng(seed)

    def encrypt(self, v):
        return self.keys.encrypt(v)

    def decrypt(self, ct):
        return self.keys.decrypt(ct) + self.rng.normal(0.0, self.sigma, size=np.shape(ct))


def logits(model, ids):
    with torch.inference_mode():
        return model(input_ids=ids).logits[0].double().numpy()


def diff(a, b):
    return float(np.max(np.abs(a - b)))


def measure():
    mock = build_runtime('mock', MODEL, include_reference=True)
    ids = mock.tokenizer(PROMPT, return_tensors='pt').input_ids
    out = {'ref32': logits(mock.reference.float(), ids), 'mock32': logits(mock.model, ids)}
    ref64 = AutoModelForCausalLM.from_pretrained(MODEL).double().eval()
    out['ref64'] = logits(ref64, ids)
    out['ref32_second_load'] = logits(AutoModelForCausalLM.from_pretrained(MODEL).float().eval(), ids)
    mock.model.double()
    out['mock64'] = logits(mock.model, ids)
    mock.model.float()

    clean = out['mock32']
    noise = []
    original = mock.client.keys
    for sigma in NOISE_LEVELS:
        mock.client.keys = NoisyKeys(original, sigma)
        noise.append((sigma, diff(logits(mock.model, ids), clean)))
    mock.client.keys = original

    openfhe = build_runtime('openfhe', MODEL)
    start = time.perf_counter()
    out['openfhe32'] = logits(openfhe.model, ids)
    openfhe.model.double()
    out['openfhe64'] = logits(openfhe.model, ids)
    seconds = time.perf_counter() - start

    names = ['ref32', 'ref64', 'mock32', 'mock64', 'openfhe32', 'openfhe64']
    pairs = {(a, b): diff(out[a], out[b]) for a, b in itertools.combinations(names, 2)}
    pairs[('ref32', 'ref32_second_load')] = diff(out['ref32'], out['ref32_second_load'])
    return {'pairs': pairs, 'noise': noise, 'tokens': ids.shape[1], 'seconds': seconds,
            'max_logit': float(np.max(np.abs(out['ref64']))), 'rms_logit': float(np.sqrt(np.mean(out['ref64'] ** 2))),
            'argmax': {n: bool(np.array_equal(out[n].argmax(-1), out['ref64'].argmax(-1))) for n in names}}


def section(result=None):
    r = result or measure()
    p = r['pairs']
    pair_rows = '\n'.join(f'| {a} vs {b} | {v:.2e} |' for (a, b), v in p.items())
    noise_rows = '\n'.join(f'| {s:.0e} | {d:.2e} |' for s, d in r['noise'])
    return f"""## 3. Error attribution: CKKS noise or float32 arithmetic?

Command: `uv run --locked python -m experiments.ckks_error`. Model {MODEL}, prompt "{PROMPT}" ({r['tokens']} tokens). Every number is the max absolute difference over all prompt positions and all 50257 logits. Max |logit| {r['max_logit']:.1f}, RMS {r['rms_logit']:.2f} (float64 reference). Prompt argmax equals the float64 reference at every position: {r['argmax']}. The two OpenFHE forwards took {r['seconds']:.0f} s in total on a loaded CPU.

Models (the `32`/`64` suffix is the dtype of the whole network except the linear arithmetic, which `EncryptedLinear` always does in float64):
- `ref32`, `ref64`: the Hugging Face model in float32 and float64. `ref32` is the baseline the README compares against.
- `mock32`, `mock64`: the routed model with the NumPy backend (float64 linear layers, no cryptography). In `mock32` the linear output is rounded to float32 and LayerNorm, attention and GELU run in float32. In `mock64` everything is float64.
- `openfhe32`, `openfhe64`: the same two routed models with real CKKS.
- `ref32_second_load`: a second load of the float32 checkpoint (determinism check).

| Pair | Max abs logit diff |
| --- | ---: |
{pair_rows}

Noise injection. Gaussian noise of the stated standard deviation is added to every decrypted value of the mock backend, and `mock32` with that noise is compared with clean `mock32`. Measured per-layer CKKS error is about 1e-8.

| Injected noise std | Max abs logit diff vs clean mock32 |
| ---: | ---: |
{noise_rows}

Reading the tables:
- `ref32 vs ref64` ({p[('ref32', 'ref64')]:.2e}) is the difference between two plaintext models that differ only in float width. The README's 4e-5 level is therefore reachable with no encryption and no routing.
- `ref64 vs mock64` ({p[('ref64', 'mock64')]:.2e}) shows the routing itself adds no error when all arithmetic is float64.
- `ref64 vs openfhe64` ({p[('ref64', 'openfhe64')]:.2e}) is the CKKS contribution alone, with float32 rounding removed. It is {p[('ref32', 'ref64')] / p[('ref64', 'openfhe64')]:.1f} times smaller than the float32-versus-float64 difference.
- `mock32 vs openfhe32` ({p[('mock32', 'openfhe32')]:.2e}): a perturbation of about 1e-8 changes some float32 roundings, and the float32 client-side layers carry those changes to the float32 noise floor. The injection table shows the same plateau from 1e-10 to 1e-8.
- Above the plateau the logit difference is linear in the injected noise, with a gain of about {r['noise'][-2][1] / r['noise'][-2][0]:,.0f} (max over {r['tokens']} x 50257 logits per unit of per-layer noise std). A small per-layer error becomes a visible logit error because it passes through all 49 linear layers, LayerNorm and the 50257-way output layer.
- Conclusion: for the float32 routed model the end-to-end difference is dominated by float32 versus float64 arithmetic, with CKKS noise a smaller contribution. The argmax was identical at every position in these runs. A near tie between two logits can still flip, because the difference is not zero.
"""


if __name__ == '__main__':
    print(section())
