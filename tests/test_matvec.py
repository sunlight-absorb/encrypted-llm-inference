import numpy as np
import pytest

from fhe.matvec import OperationCosts
from fhe.parties import Client, Server


SHAPES = [(2, 4), (5, 3), (256, 256), (1024, 256), (256, 1024), (50257, 256)]
ROT_MS = 6.6
MULT_MS = 2.2
B_MEMORY_CAP = 4 * 1024**3


def cuda_available():
    import ctypes

    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


@pytest.fixture(scope="session", params=["mock", "openfhe", "gpu", "gpu-desilo"])
def backend_and_keys(request):
    if request.param == "mock":
        from fhe.backend import MockBackend

        backend, keys = MockBackend.create(compact_outputs=True)
    elif request.param in ("gpu", "gpu-desilo"):
        pytest.importorskip("heongpu" if request.param == "gpu" else "desilofhe")
        if not cuda_available():
            pytest.skip("CUDA device unavailable")
        if request.param == "gpu":
            from fhe.gpu_backend import GPUBackend

            backend, keys = GPUBackend.create(compact_outputs=True)
        else:
            from fhe.desilo_backend import DesiloBackend

            backend, keys = DesiloBackend.create(compact_outputs=True)
    else:
        from fhe.backend import OpenFHEBackend

        backend, keys = OpenFHEBackend.create(compact_outputs=True)
    return request.param, backend, keys


def expected_method(d_out, d_in, slots, rot_ms, mult_ms, plaintext_bytes):
    d_pad = 1 << (d_in - 1).bit_length()
    chunks_a = (d_out + slots // d_pad - 1) // (slots // d_pad)
    chunks_b = (d_out + slots - 1) // slots
    cost_a = chunks_a * ((d_pad.bit_length() - 1) * rot_ms + mult_ms)
    cost_b = (d_pad - 1) * rot_ms + chunks_b * d_pad * mult_ms
    if chunks_b * d_pad * plaintext_bytes <= B_MEMORY_CAP and cost_b < cost_a:
        return "B"
    return "A"


def assert_evaluation_counts(before, after, method, d_out, d_in, slots, bias, compact=False):
    d_pad = 1 << (d_in - 1).bit_length()
    if method == "A":
        chunks = (d_out + slots // d_pad - 1) // (slots // d_pad)
        rotations = chunks * (d_pad.bit_length() - 1)
        multiplies = chunks
        additions = rotations
        decryptions = chunks
        biases = chunks if bias else 0
        if compact and d_pad > 1:
            # Per chunk one mask product. Per run of d_pad chunks, one merge per extra chunk and one bias.
            decryptions = -(-chunks // d_pad)
            rotations += chunks - decryptions
            additions += chunks - decryptions
            multiplies *= 2
            biases = decryptions if bias else 0
    else:
        chunks = (d_out + slots - 1) // slots
        rotations = d_pad - 1
        multiplies = chunks * d_pad
        additions = chunks * (d_pad - 1)
        decryptions = chunks
        biases = chunks if bias else 0
    expected = {
        "rotate": rotations,
        "mul_plain": multiplies,
        "add": additions + biases,
        "encrypt": 1,
        "decrypt": decryptions,
    }
    assert {key: after[key] - before[key] for key in expected} == expected


def assert_no_client_keys_or_secrets(root, forbidden_types, engine_type=None):
    from fhe.backend import ClientKeys

    seen = set()

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        assert not isinstance(value, forbidden_types)
        assert type(value) is engine_type or not isinstance(value, ClientKeys)
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                visit(item)
        elif type(value).__module__.startswith("fhe."):
            for item in vars(value).values():
                visit(item)

    visit(root)


@pytest.mark.parametrize("d_out,d_in", SHAPES, ids=lambda value: str(value))
@pytest.mark.parametrize("method", ["A", "B", "auto"])
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_matvec(backend_and_keys, d_out, d_in, method, bias):
    backend_name, backend, keys = backend_and_keys
    if backend_name == "openfhe" and method == "A" and d_out == 50257:
        pytest.skip("forced A on the tall OpenFHE matrix is prohibitively slow")

    rng = np.random.default_rng(1701 + d_out + d_in)
    weights = rng.standard_normal((d_out, d_in)) * 0.1
    x = rng.standard_normal(d_in) * 0.1
    b = rng.standard_normal(d_out) * 0.1 if bias else None
    costs = OperationCosts.from_results()
    server = Server(backend)
    client = Client(backend, keys)
    spec = server.register_linear("layer", weights, b, method=method)
    chosen = expected_method(d_out, d_in, backend.slots, costs.rot_ms, costs.mult_ms, costs.plaintext_bytes) if method == "auto" else method
    assert spec.method == chosen
    assert (spec.name, spec.d_in, spec.d_out, spec.d_pad) == (
        "layer", d_in, d_out, 1 << (d_in - 1).bit_length()
    )
    before = dict(backend.counters)
    actual = client.encrypted_linear(server, spec, x)
    expected = weights @ x
    if b is not None:
        expected = expected + b
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9 if backend_name == "mock" else 1e-6)
    assert actual.shape == (d_out,)
    assert_evaluation_counts(before, backend.counters, chosen, d_out, d_in, backend.slots, bias)


@pytest.mark.parametrize("method", ["A", "B", "auto"])
@pytest.mark.parametrize("d_out,d_in", [(17, 3), (9, 1), (5, 5)])
@pytest.mark.parametrize("bias", [False, True])
def test_mock_small_slots_multichunk(method, d_out, d_in, bias):
    from fhe.backend import MockBackend

    backend, keys = MockBackend.create(slots=8)
    costs = OperationCosts(ROT_MS, MULT_MS, 64)
    server = Server(backend, costs=costs)
    client = Client(backend, keys)
    rng = np.random.default_rng(2801 + d_out + d_in)
    weights = rng.standard_normal((d_out, d_in))
    x = rng.standard_normal(d_in)
    b = rng.standard_normal(d_out) if bias else None
    spec = server.register_linear("small", weights, b, method=method)
    chosen = expected_method(d_out, d_in, 8, ROT_MS, MULT_MS, 64) if method == "auto" else method
    assert spec.method == chosen
    before = dict(backend.counters)
    actual = client.encrypted_linear(server, spec, x)
    expected = weights @ x + (b if b is not None else 0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    assert actual.shape == (d_out,)
    assert_evaluation_counts(before, backend.counters, chosen, d_out, d_in, 8, bias)


COMPACT_SHAPES = [(5, 3), (256, 256), (1024, 256), (256, 1024), (12000, 2), (9, 1)]


@pytest.mark.parametrize("d_out,d_in", COMPACT_SHAPES, ids=lambda value: str(value))
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_compact_outputs(backend_and_keys, d_out, d_in, bias):
    backend_name, backend, keys = backend_and_keys
    rng = np.random.default_rng(2024 + d_out + d_in)
    weights = rng.standard_normal((d_out, d_in)) * 0.1
    x = rng.standard_normal(d_in) * 0.1
    b = rng.standard_normal(d_out) * 0.1 if bias else None
    server = Server(backend, compact_outputs=True)
    client = Client(backend, keys)
    spec = server.register_linear("compact", weights, b, method="A")
    d_pad = 1 << (d_in - 1).bit_length()
    assert spec.compact == (d_pad > 1)
    assert spec.n_outputs == (-(-spec.n_chunks // d_pad) if spec.compact else spec.n_chunks)
    before = dict(backend.counters)
    actual = client.encrypted_linear(server, spec, x)
    expected = weights @ x + (b if b is not None else 0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9 if backend_name == "mock" else 1e-6)
    assert_evaluation_counts(before, backend.counters, "A", d_out, d_in, backend.slots, bias, compact=True)
    assert server.stats["downloaded_cts"] == spec.n_outputs


def test_compact_outputs_pack_more_chunks_than_d_pad(backend_and_keys):
    _, backend, _ = backend_and_keys
    server = Server(backend, compact_outputs=True)
    spec = server.register_linear("tall", np.ones((12000, 2)) * 0.01, method="A")
    assert (spec.d_pad, spec.n_chunks, spec.n_outputs) == (2, 3, 2)


def test_compact_outputs_are_opt_in_and_skip_method_b(backend_and_keys):
    _, backend, _ = backend_and_keys
    plain = Server(backend).register_linear("plain", np.ones((5, 3)), method="A")
    assert not plain.compact and plain.n_outputs == plain.n_chunks
    assert not Server(backend, compact_outputs=True).register_linear("b", np.ones((5, 3)), method="B").compact


@pytest.mark.parametrize("d_out,d_in", [(17, 3), (17, 2), (33, 2), (9, 1), (5, 5), (40, 4)])
@pytest.mark.parametrize("bias", [False, True])
def test_mock_compact_outputs_small_slots(d_out, d_in, bias):
    from fhe.backend import MockBackend

    backend, keys = MockBackend.create(slots=8)
    server = Server(backend, costs=OperationCosts(ROT_MS, MULT_MS, 64), compact_outputs=True)
    client = Client(backend, keys)
    rng = np.random.default_rng(77 + d_out + d_in)
    weights = rng.standard_normal((d_out, d_in))
    x = rng.standard_normal(d_in)
    b = rng.standard_normal(d_out) if bias else None
    spec = server.register_linear("small", weights, b, method="A")
    before = dict(backend.counters)
    actual = client.encrypted_linear(server, spec, x)
    np.testing.assert_allclose(actual, weights @ x + (b if b is not None else 0), rtol=0, atol=1e-9)
    assert_evaluation_counts(before, backend.counters, "A", d_out, d_in, 8, bias, compact=True)


@pytest.mark.parametrize("plaintext_bytes,expected", [
    (B_MEMORY_CAP // 12, "B"),
    (B_MEMORY_CAP // 12 + 1, "A"),
])
def test_mock_auto_respects_b_memory_cap(plaintext_bytes, expected):
    from fhe.backend import MockBackend

    backend, keys = MockBackend.create(slots=8)
    costs = OperationCosts(100.0, 0.001, plaintext_bytes)
    server = Server(backend, costs=costs)
    weights = np.arange(51, dtype=np.float64).reshape(17, 3) / 50
    spec = server.register_linear("cap", weights, method="auto")
    assert expected_method(17, 3, 8, 100.0, 0.001, plaintext_bytes) == expected
    assert spec.method == expected
    x = np.array([0.25, -0.5, 0.75])
    before = dict(backend.counters)
    actual = Client(backend, keys).encrypted_linear(server, spec, x)
    np.testing.assert_allclose(actual, weights @ x, rtol=0, atol=1e-9)
    assert_evaluation_counts(before, backend.counters, expected, 17, 3, 8, False)


def test_mock_auto_tie_chooses_a():
    from fhe.backend import MockBackend

    backend = MockBackend(slots=8)
    server = Server(backend, costs=OperationCosts(1.0, 1.0, 64))
    spec = server.register_linear("tie", np.ones((1, 1)), method="auto")
    assert expected_method(1, 1, 8, 1.0, 1.0, 64) == "A"
    assert spec.method == "A"


def test_mock_forced_b_over_memory_cap_rejected():
    from fhe.backend import MockBackend

    backend = MockBackend(slots=8)
    costs = OperationCosts(100.0, 0.001, B_MEMORY_CAP // 12 + 1)
    server = Server(backend, costs=costs)
    with pytest.raises(ValueError):
        server.register_linear("cap", np.ones((17, 3)), method="B")


def test_reuse_and_key_ownership(backend_and_keys):
    name, backend, keys = backend_and_keys
    forbidden = ()
    if name == "openfhe":
        from openfhe import KeyPair, PrivateKey

        forbidden = (KeyPair, PrivateKey)
    engine_type = None
    if name == "gpu":
        from heongpu.ckks import Decryptor, SecretKey

        forbidden = (SecretKey, Decryptor)
    elif name == "gpu-desilo":
        from desilofhe import Engine, SecretKey

        forbidden = (SecretKey,)
        engine_type = Engine
    server = Server(backend)
    client = Client(backend, keys)
    weights = np.array([[1., 2., 3.], [-2., 3., -4.]])
    bias = np.array([0.5, -1.])
    spec = server.register_linear("reused", weights, bias)
    weights.fill(0.)
    bias.fill(0.)
    for x, expected in (([1., 2., -1.], [2.5, 7.]), ([0., 3., 2.], [12.5, 0.])):
        result = client.encrypted_linear(server, spec, x)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9 if name == "mock" else 1e-6)
    assert_no_client_keys_or_secrets(server, forbidden, engine_type)
