"""The evaluator handles packed data. Encryption and decryption belong to the client."""

from typing import Protocol, runtime_checkable

import numpy as np


class Backend[CT, PT](Protocol):
    slots: int
    counters: dict[str, int]

    def encode(self, v: np.ndarray) -> PT: ...
    def mul_plain(self, ct: CT, pt: PT) -> CT: ...
    def add(self, a: CT, b: CT) -> CT: ...
    def add_plain(self, ct: CT, pt: PT) -> CT: ...
    def rotate(self, ct: CT, k: int) -> CT: ...


@runtime_checkable
class ClientKeys[CT](Protocol):
    def encrypt(self, v: np.ndarray) -> CT: ...
    def decrypt(self, ct: CT) -> np.ndarray: ...


def _counters():
    return dict.fromkeys(('rotate', 'mul_plain', 'add', 'encrypt', 'decrypt', 'encode'), 0)


def _vector(v, slots):
    array = np.asarray(v, dtype=np.float64)
    if array.shape != (slots,):
        raise ValueError(f'expected {slots} packed slots, got {array.shape}')
    return array


class MockBackend:
    def __init__(self, slots=8192):
        if slots <= 0 or slots & (slots - 1):
            raise ValueError('slots must be a positive power of two')
        self.slots = slots
        self.counters = _counters()
        self.keygen_seconds = 0.0

    @classmethod
    def create(cls, slots=8192, *, compact_outputs=False):
        evaluator = cls(slots)
        return evaluator, _MockClientKeys(evaluator)

    def encode(self, v):
        self.counters['encode'] += 1
        # An encoded weight must survive reuse or mutation of the packing buffer.
        return _vector(v, self.slots).copy()

    def mul_plain(self, ct, pt):
        self.counters['mul_plain'] += 1
        return ct * pt

    def add(self, a, b):
        self.counters['add'] += 1
        return a + b

    def add_plain(self, ct, pt):
        self.counters['add'] += 1
        return ct + pt

    def rotate(self, ct, k):
        self.counters['rotate'] += 1
        return np.roll(ct, -k)


class _MockClientKeys:
    def __init__(self, backend):
        self._backend = backend

    def encrypt(self, v):
        self._backend.counters['encrypt'] += 1
        return _vector(v, self._backend.slots)

    def decrypt(self, ct):
        self._backend.counters['decrypt'] += 1
        return ct


class OpenFHEBackend:
    """Evaluation context with rotation keys, but no reference to client keys."""

    def __init__(self, context):
        self._context = context
        self.slots = context.GetRingDimension() // 2
        self.counters = _counters()

    @classmethod
    def create(cls, *, compact_outputs=False):
        from .context import configure_threads, make_context

        configure_threads()
        context, pair, keygen_seconds = make_context(right_rotations=compact_outputs)
        evaluator = cls(context)
        evaluator.keygen_seconds = keygen_seconds
        return evaluator, _OpenFHEClientKeys(evaluator, context, pair.publicKey, pair.secretKey)

    def encode(self, v):
        self.counters['encode'] += 1
        return self._context.MakeCKKSPackedPlaintext(_vector(v, self.slots).tolist())

    def mul_plain(self, ct, pt):
        self.counters['mul_plain'] += 1
        return self._context.EvalMult(ct, pt)

    def add(self, a, b):
        self.counters['add'] += 1
        return self._context.EvalAdd(a, b)

    def add_plain(self, ct, pt):
        return self.add(ct, pt)

    def rotate(self, ct, k):
        self.counters['rotate'] += 1
        return self._context.EvalRotate(ct, k)


class _OpenFHEClientKeys:
    def __init__(self, backend, context, public_key, secret_key):
        self._backend = backend
        self._context = context
        self._public_key = public_key
        self._secret_key = secret_key

    def encrypt(self, v):
        self._backend.counters['encrypt'] += 1
        return self._context.Encrypt(self._public_key, self._backend.encode(v))

    def decrypt(self, ct):
        self._backend.counters['decrypt'] += 1
        pt = self._context.Decrypt(ct, self._secret_key)
        pt.SetLength(self._backend.slots)
        return np.array(pt.GetRealPackedValue(), dtype=np.float64)
