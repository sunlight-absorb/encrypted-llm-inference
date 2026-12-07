"""CUDA CKKS evaluator backed by HEonGPU, with the same parameters as the OpenFHE backend."""

from time import perf_counter

import numpy as np

from .backend import _counters, _vector
from .context import DEPTH, FIRST_MOD_BITS, RING_DIM, SCALE_BITS, rotation_shifts

POOL_INITIAL_BYTES = 1 << 30
POOL_MAX_BYTES = 20 << 30


class _Plain:
    """Weights for the evaluator. A CKKS plaintext fits one depth and scale, so other fits are encoded on first use."""

    def __init__(self, backend, values):
        self._backend = backend
        self._values = values
        self._encoded = {}
        self.at(0, backend._scale)

    def at(self, depth, scale):
        plain = self._encoded.get((depth, scale))
        if plain is None:
            plain = self._encoded[depth, scale] = self._backend._encoder.encode(self._values, scale, depth=depth)
        return plain


class GPUBackend:
    """Evaluation context with rotation keys, but no reference to client keys.

    Products stay unrescaled until a rotation needs a rescaled input, so the sum of many products costs one
    rescale. `rotate` and `add` rescale an input in place when they need it: the value is unchanged, so the
    caller can still use it.
    """

    def __init__(self, context, encoder, galois_key, *, lazy_rescale=True):
        from heongpu import ckks

        self._encoder = encoder
        self._scale = float(1 << SCALE_BITS)
        self._galois_key = galois_key
        self._lazy_rescale = lazy_rescale
        self._operator = ckks.ArithmeticOperator(context, encoder)
        self.slots = context.slot_count
        self.counters = _counters()

    @classmethod
    def create(cls, *, lazy_rescale=True, compact_outputs=False):
        try:
            import heongpu
            from heongpu import ckks
        except ImportError as exc:
            raise RuntimeError('The gpu backend needs HEonGPU: uv sync --locked --extra gpu') from exc

        start = perf_counter()
        heongpu.initialize(heongpu.MemoryPoolConfig(initial_device_bytes=POOL_INITIAL_BYTES,
                                                    max_device_bytes=POOL_MAX_BYTES))
        params = ckks.Params(multiplicative_depth=DEPTH, scale_bit_size=SCALE_BITS,
                             first_modulus_bit_size=FIRST_MOD_BITS, poly_modulus_degree=RING_DIM,
                             security_level=heongpu.SecurityLevel.SEC128)
        context = params.make_context()
        context.generate()
        keygen = ckks.KeyGenerator(context)
        secret = keygen.secret_key()
        public = keygen.public_key(secret)
        encoder = ckks.Encoder(context)
        slots = context.slot_count
        galois = keygen.galois_key(secret, rotation_shifts(slots, right=compact_outputs))
        evaluator = cls(context, encoder, galois, lazy_rescale=lazy_rescale)
        heongpu.synchronize()
        evaluator.keygen_seconds = perf_counter() - start
        return evaluator, _GPUClientKeys(evaluator, ckks.Encryptor(context, public),
                                         ckks.Decryptor(context, secret), encoder)

    def synchronize(self):
        import heongpu

        heongpu.synchronize()

    def encode(self, v):
        self.counters['encode'] += 1
        return _Plain(self, _vector(v, self.slots).copy())

    def mul_plain(self, ct, pt):
        self.counters['mul_plain'] += 1
        product = self._operator.multiply_plain(ct, pt.at(ct.depth, self._scale))
        if not self._lazy_rescale:
            self._operator.rescale_inplace(product)
        return product

    def add(self, a, b):
        self.counters['add'] += 1
        if a.rescale_required != b.rescale_required:
            self._operator.rescale_inplace(a if a.rescale_required else b)
        return self._operator.add(a, b)

    def add_plain(self, ct, pt):
        self.counters['add'] += 1
        return self._operator.add_plain(ct, pt.at(ct.depth, ct.scale))

    def rotate(self, ct, k):
        self.counters['rotate'] += 1
        if ct.rescale_required:
            self._operator.rescale_inplace(ct)
        return self._operator.rotate(ct, self._galois_key, k)


class _GPUClientKeys:
    def __init__(self, backend, encryptor, decryptor, encoder):
        self._backend = backend
        self._encryptor = encryptor
        self._decryptor = decryptor
        self._encoder = encoder

    def encrypt(self, v):
        self._backend.counters['encrypt'] += 1
        self._backend.counters['encode'] += 1
        return self._encryptor.encrypt(self._encoder.encode(_vector(v, self._backend.slots), self._backend._scale))

    def decrypt(self, ct):
        self._backend.counters['decrypt'] += 1
        return self._encoder.decode(self._decryptor.decrypt(ct))
