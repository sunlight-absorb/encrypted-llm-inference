"""In-process client/server boundary for an encrypted linear layer."""

from time import perf_counter

import numpy as np

from .backend import Backend, ClientKeys
from .matvec import LayerSpec, OperationCosts, PackedLinear, pack_input, pack_linear, unpack_output


class Server:
    def __init__(self, backend: Backend, *, costs: OperationCosts | None = None):
        self.backend = backend
        self.costs = OperationCosts.from_results() if costs is None else costs
        self.layers: dict[str, PackedLinear] = {}
        self.encoding_seconds = 0.0

    def register_linear(self, name, W, b=None, *, method='auto') -> LayerSpec:
        if name in self.layers:
            raise ValueError(f'layer already registered: {name}')
        start = perf_counter()
        layer = pack_linear(self.backend, name, W, b, method, self.costs)
        self.encoding_seconds += perf_counter() - start
        self.layers[name] = layer
        return layer.spec

    def linear(self, name, ct_x):
        return self.layers[name].forward(self.backend, ct_x)


class Client:
    def __init__(self, backend: Backend, keys: ClientKeys):
        self.backend = backend
        self.keys = keys
        self.timings = dict.fromkeys(('encrypt', 'server', 'decrypt'), 0.0)

    def _decrypt(self, ct):
        start = perf_counter()
        values = self.keys.decrypt(ct)
        self.timings['decrypt'] += perf_counter() - start
        return values

    def encrypted_linear(self, server: Server, spec: LayerSpec, x: np.ndarray) -> np.ndarray:
        packed = pack_input(spec, x, self.backend.slots)
        start = perf_counter()
        ct_x = self.keys.encrypt(packed)
        encrypted = perf_counter()
        outputs = server.linear(spec.name, ct_x)
        self.timings['server'] += perf_counter() - encrypted
        self.timings['encrypt'] += encrypted - start
        return unpack_output(spec, (self._decrypt(ct) for ct in outputs))
