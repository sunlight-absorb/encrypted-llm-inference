"""CUDA CKKS evaluator backed by DESILO FHE (backend name gpu-desilo)."""

from time import perf_counter

import numpy as np

from .backend import _counters, _vector
from .context import rotation_shifts

LIGHT_PLAINTEXT_BOUND = 1.0


class DesiloBackend:
    """Evaluation engine and rotation keys. The secret key lives only in the client keys.

    Weights with magnitude at most 1 become light plaintexts, which DESILO
    documents for multiplication inputs in [-1, 1]. They are 12 times smaller
    than full plaintexts, so cached weights use less device memory.
    """

    def __init__(self, engine, rotation_keys, *, light_plaintexts=True):
        self._engine = engine
        self._rotation_keys = rotation_keys
        self._light_plaintexts = light_plaintexts
        self.slots = engine.slot_count
        self.counters = _counters()

    @classmethod
    def create(cls, *, compact_level=1, light_plaintexts=True, compact_outputs=False):
        try:
            from desilofhe import Engine
        except ImportError as exc:
            raise RuntimeError('The gpu backend needs DESILO FHE: uv sync --locked --extra gpu') from exc

        start = perf_counter()
        engine = Engine(mode='gpu', max_level=3, compact_level=compact_level)
        secret = engine.create_secret_key()
        public = engine.create_public_key(secret)
        slots = engine.slot_count
        rotations = {shift % slots: engine.create_fixed_rotation_key(secret, delta=shift % slots)
                     for shift in rotation_shifts(slots, right=compact_outputs)}
        engine.sync()
        backend = cls(engine, rotations, light_plaintexts=light_plaintexts)
        backend.keygen_seconds = perf_counter() - start
        return backend, _DesiloClientKeys(backend, public, secret)

    def synchronize(self):
        self._engine.sync()

    def encode(self, v):
        self.counters['encode'] += 1
        values = _vector(v, self.slots)
        if self._light_plaintexts and np.abs(values).max() <= LIGHT_PLAINTEXT_BOUND:
            return self._engine.encode_to_light_plaintext(values)
        return self._engine.encode(values)

    def mul_plain(self, ct, pt):
        self.counters['mul_plain'] += 1
        return self._engine.multiply(ct, pt)

    def add(self, a, b):
        self.counters['add'] += 1
        return self._engine.add(a, b)

    def add_plain(self, ct, pt):
        return self.add(ct, pt)

    def rotate(self, ct, k):
        self.counters['rotate'] += 1
        return self._engine.rotate(ct, self._rotation_keys[k % self.slots])


class _DesiloClientKeys:
    def __init__(self, backend, public, secret):
        self._backend = backend
        self._public = public
        self._secret = secret

    def encrypt(self, v):
        backend = self._backend
        backend.counters['encrypt'] += 1
        backend.counters['encode'] += 1
        return backend._engine.encrypt(backend._engine.encode(_vector(v, backend.slots)), self._public)

    def decrypt(self, ct):
        self._backend.counters['decrypt'] += 1
        return np.asarray(self._backend._engine.decrypt(ct, self._secret), dtype=np.float64)
