import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from experiments.ckks_analysis import context, decode_counts, rope_encrypted, rope_plain
from experiments.ckks_attention import server_attention_counts
from experiments.ckks_levels import SLOTS, state, trace_layer


@pytest.mark.parametrize('position', [0, 1, 127, 1024])
def test_rope_encrypted_matches_plaintext(position, ckks_keys):
    backend, keys = ckks_keys
    x = np.random.default_rng(7).normal(size=128)
    packed = np.zeros(backend.slots)
    packed[:len(x)] = x
    actual = keys.decrypt(rope_encrypted(backend, keys.encrypt(packed), len(x), position))[:len(x)]
    np.testing.assert_allclose(actual, rope_plain(x, position), atol=1e-4, rtol=0)


@pytest.fixture(scope='module')
def ckks_keys():
    return context()


def test_cached_decode_server_counts_do_not_depend_on_context():
    counts = decode_counts((1, 8))
    assert counts[1] == counts[8]
    assert counts[1]['encrypt'] > 0
    assert counts[1]['rotate'] > 0


@pytest.mark.parametrize('method', ['A', 'B'])
def test_one_linear_layer_consumes_one_level(method):
    trace = trace_layer(method, d=16)
    assert trace['fresh'][0] == 0
    assert trace['final'][0] == 1
    assert trace['error'] < 1e-6


def test_third_chained_multiply_cannot_be_decrypted(ckks_keys):
    backend, keys = ckks_keys
    ct = keys.encrypt(np.full(SLOTS, 0.5))
    pt = backend.encode(np.full(SLOTS, 0.5))
    for step in (1, 2):
        ct = backend.mul_plain(ct, pt)
        assert state(ct)[0] == step
        np.testing.assert_allclose(keys.decrypt(ct), 0.5 ** (step + 1), atol=1e-6)
    ct = backend.mul_plain(ct, pt)
    with pytest.raises(RuntimeError, match='approximation error is too high'):
        keys.decrypt(ct)


def test_ct_ct_multiply_needs_evaluation_key(ckks_keys):
    backend, keys = ckks_keys
    ct = keys.encrypt(np.full(SLOTS, 0.5))
    with pytest.raises(RuntimeError, match='EvalMultKeyGen'):
        backend._context.EvalMult(ct, ct)


@pytest.mark.parametrize('hidden', [64, 128])
def test_server_attention_cost_is_flat_until_keys_fill_one_ciphertext_then_linear(hidden):
    keys_per_ct = 8192 // hidden
    flat = [server_attention_counts(hidden, t, 8192)['ct_ct'] for t in (1, keys_per_ct // 2, keys_per_ct)]
    assert len(set(flat)) == 1
    one, two, four = (server_attention_counts(hidden, keys_per_ct * k, 8192)['ct_ct'] for k in (1, 2, 4))
    assert four - two == 2 * (two - one)


def test_float64_routing_is_exact_and_logit_error_scales_with_injected_noise():
    from experiments.ckks_error import MODEL, NoisyKeys, diff, logits
    from model.runtime import build_runtime

    runtime = build_runtime('mock', MODEL, include_reference=True)
    ids = runtime.tokenizer('Once upon a', return_tensors='pt').input_ids
    reference = logits(runtime.reference.double(), ids)
    runtime.model.double()
    assert diff(logits(runtime.model, ids), reference) < 1e-9
    clean_keys = runtime.client.keys
    errors = {}
    for sigma in (1e-7, 1e-6):
        runtime.client.keys = NoisyKeys(clean_keys, sigma)
        errors[sigma] = diff(logits(runtime.model, ids), reference)
    assert 5 < errors[1e-6] / errors[1e-7] < 20
    assert errors[1e-7] > 1e3 * 1e-7
