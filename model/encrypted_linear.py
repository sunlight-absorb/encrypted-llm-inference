"""A weightless adapter for encrypted linear operations."""

import numpy as np
import torch
from torch import nn

from fhe.matvec import LayerSpec
from fhe.parties import Client, Server


class EncryptedLinear(nn.Module):
    def __init__(self, spec: LayerSpec, client: Client, server: Server):
        super().__init__()
        self.spec = spec
        self.client = client
        self.server = server

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.shape[-1] != self.spec.d_in:
            raise ValueError(f"expected input with last dimension {self.spec.d_in}, got {tuple(x.shape)}")
        rows = x.detach().reshape(-1, self.spec.d_in).to(device="cpu", dtype=torch.float64).numpy()
        if not len(rows):
            return x.new_empty((*x.shape[:-1], self.spec.d_out))
        output = np.stack([self.client.encrypted_linear(self.server, self.spec, row) for row in rows])
        return torch.from_numpy(output).to(device=x.device, dtype=x.dtype).reshape(
            *x.shape[:-1], self.spec.d_out
        )
