"""In-process client/server boundary for an encrypted linear layer."""

from time import perf_counter

import numpy as np

from .backend import Backend, ClientKeys
from .matvec import LayerSpec, OperationCosts, PackedLinear, pack_input, pack_linear, unpack_output


class Server:
    def __init__(self, backend: Backend, *, costs: OperationCosts | None = None, compact_outputs=False):
        self.backend = backend
        self.compact_outputs = compact_outputs
        self.costs = OperationCosts.from_results() if costs is None else costs
        self.layers: dict[str, PackedLinear] = {}
        self.encoding_seconds = 0.0
        self.stats = dict.fromkeys(('round_trips', 'layer_calls', 'uploaded_cts', 'downloaded_cts'), 0)

    def register_linear(self, name, W, b=None, *, method='auto') -> LayerSpec:
        if name in self.layers:
            raise ValueError(f'layer already registered: {name}')
        start = perf_counter()
        layer = pack_linear(self.backend, name, W, b, method, self.costs, self.compact_outputs)
        self.encoding_seconds += perf_counter() - start
        self.layers[name] = layer
        return layer.spec

    def linear(self, name, ct_x):
        outputs = self.layers[name].forward(self.backend, ct_x)
        self.stats['round_trips'] += 1
        self.stats['layer_calls'] += 1
        self.stats['uploaded_cts'] += 1
        self.stats['downloaded_cts'] += len(outputs)
        return outputs

    def linear_many(self, names, ct_x):
        if not names:
            raise ValueError('names must not be empty')
        grouped = [self.layers[name].forward(self.backend, ct_x) for name in names]
        self.stats['round_trips'] += 1
        self.stats['layer_calls'] += len(names)
        self.stats['uploaded_cts'] += 1
        self.stats['downloaded_cts'] += sum(len(outputs) for outputs in grouped)
        return grouped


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

    def encrypted_linear_many(self, server: Server, specs: list[LayerSpec], x: np.ndarray) -> list[np.ndarray]:
        if not specs:
            return []
        first = specs[0]
        if any(spec.d_in != first.d_in or spec.d_pad != first.d_pad for spec in specs[1:]):
            raise ValueError('fused layers must share input dimensions')
        packed = pack_input(first, x, self.backend.slots)
        start = perf_counter()
        ct_x = self.keys.encrypt(packed)
        encrypted = perf_counter()
        grouped = server.linear_many([spec.name for spec in specs], ct_x)
        self.timings['server'] += perf_counter() - encrypted
        self.timings['encrypt'] += encrypted - start
        return [unpack_output(spec, (self._decrypt(ct) for ct in outputs))
                for spec, outputs in zip(specs, grouped)]
