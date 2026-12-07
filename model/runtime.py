"""Set up a CPU inference session without loading an unused reference model."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

from torch import nn
from transformers import PreTrainedTokenizerBase

from fhe.backend import Backend, MockBackend, OpenFHEBackend
from fhe.desilo_backend import DesiloBackend
from fhe.gpu_backend import GPUBackend
from fhe.parties import Client, Server
from .build import build_models


@dataclass(frozen=True)
class ServerCall:
    layer: str
    received_at: float
    received_bytes: int
    received_sha256: str
    sent_ciphertexts: int
    sent_bytes: int
    seconds: float


def _fused_label(names):
    parents = {name.rpartition('.')[0] for name in names}
    if len(parents) == 1:
        parent = next(iter(parents))
        children = ','.join(name.rpartition('.')[2] for name in names)
        return f'{parent}.{{{children}}}' if parent else f'{{{children}}}'
    return '+'.join(names)


class ObservedServer(Server):
    """Record each exchange as the serialized bytes a networked server would receive and send."""

    def __init__(self, backend, *, compact_outputs=False):
        super().__init__(backend, compact_outputs=compact_outputs)
        self.calls: list[ServerCall] = []

    def linear(self, name, ct_x):
        from openfhe import BINARY, Serialize

        received_at = perf_counter()
        received = Serialize(ct_x, BINARY)
        outputs = super().linear(name, ct_x)
        seconds = perf_counter() - received_at
        sent_bytes = sum(len(Serialize(ct, BINARY)) for ct in outputs)
        self.calls.append(ServerCall(name, received_at, len(received), sha256(received).hexdigest(),
                                     len(outputs), sent_bytes, seconds))
        return outputs

    def linear_many(self, names, ct_x):
        from openfhe import BINARY, Serialize

        received_at = perf_counter()
        received = Serialize(ct_x, BINARY)
        grouped = super().linear_many(names, ct_x)
        seconds = perf_counter() - received_at
        outputs = [ct for chunk_list in grouped for ct in chunk_list]
        sent_bytes = sum(len(Serialize(ct, BINARY)) for ct in outputs)
        self.calls.append(ServerCall(_fused_label(names), received_at, len(received), sha256(received).hexdigest(),
                                     len(outputs), sent_bytes, seconds))
        return grouped


@dataclass
class Runtime:
    model: nn.Module
    reference: nn.Module | None
    tokenizer: PreTrainedTokenizerBase
    backend: Backend
    client: Client
    server: Server
    keygen_seconds: float
    encoding_seconds: float
    encoded_plaintexts: int


def build_runtime(backend_name, model_id, *, include_reference=False, server_view=False,
                  split=None, fuse_qkv=None, compact_outputs=False):
    if server_view and backend_name != 'openfhe':
        raise ValueError('Server view requires an OpenFHE ciphertext.')
    backend, keys = {'openfhe': OpenFHEBackend, 'mock': MockBackend, 'gpu': GPUBackend,
                     'gpu-desilo': DesiloBackend}[backend_name].create(compact_outputs=compact_outputs)
    client = Client(backend, keys)
    server = (ObservedServer if server_view else Server)(backend, compact_outputs=compact_outputs)
    reference, model, tokenizer = build_models(model_id, client, server, include_reference=include_reference,
                                               split=split, fuse_qkv=fuse_qkv)
    # Snapshot now: encryption of each subsequent input also encodes a plaintext.
    return Runtime(model, reference, tokenizer, backend, client, server, backend.keygen_seconds,
                   server.encoding_seconds, backend.counters['encode'])
