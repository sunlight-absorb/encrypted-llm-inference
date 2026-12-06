"""Packed plaintext matrix-vector products and their measured cost model."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


MEMORY_CAP = 4 * 1024**3
RESULTS = Path(__file__).resolve().parent.parent / "RESULTS.md"


@dataclass(frozen=True)
class OperationCosts:
    rot_ms: float
    mult_ms: float
    plaintext_bytes: float

    @classmethod
    def from_results(cls):
        text = RESULTS.read_text()
        section = re.search(r"(?ms)^## Phase 0 calibration\s*$\n(.*?)(?=^## |\Z)", text)
        if section is None:
            raise ValueError(f"Phase 0 calibration not found in {RESULTS}")
        values = []
        for pattern in (
            r"(?m)^- ROT_MS \([^\n]*\):\s*([\d,.]+)\s*ms\s*$",
            r"(?m)^- MULT_MS \([^\n]*\):\s*([\d,.]+)\s*ms\s*$",
            r"(?m)^- Encoded plaintext memory:\s*([\d,.]+)\s*bytes per plaintext\b",
        ):
            match = re.search(pattern, section.group(1))
            if match is None:
                raise ValueError(f"Incomplete Phase 0 calibration in {RESULTS}")
            values.append(float(match.group(1).replace(",", "")))
        return cls(*values)


@dataclass(frozen=True)
class LayerSpec:
    name: str
    d_in: int
    d_out: int
    d_pad: int
    method: str
    rows_per_ct: int
    n_chunks: int


def layer_choices(d_in, d_out, slots, costs):
    """Return operation counts and the cheapest method within the B memory cap."""
    if d_in <= 0 or d_out <= 0 or slots <= 0:
        raise ValueError("dimensions and slots must be positive")
    d_pad = 1 << (d_in - 1).bit_length()
    if d_pad > slots or slots % d_pad:
        raise ValueError("padded input dimension must divide the slot count")
    rows = slots // d_pad
    chunks_a = (d_out + rows - 1) // rows
    chunks_b = (d_out + slots - 1) // slots
    choices = {
        "A": (chunks_a * (d_pad.bit_length() - 1), chunks_a, chunks_a),
        "B": (d_pad - 1, chunks_b * d_pad, chunks_b * d_pad),
    }
    eligible = ["A"]
    if choices["B"][2] * costs.plaintext_bytes <= MEMORY_CAP:
        eligible.append("B")
    selected = min(eligible, key=lambda m: choices[m][0] * costs.rot_ms + choices[m][1] * costs.mult_ms)
    return choices, selected


@dataclass
class PackedLinear:
    spec: LayerSpec
    weights: list
    biases: list | None

    def forward(self, backend, ct_x):
        spec = self.spec
        outputs = []
        if spec.method == "A":
            for chunk, weight in enumerate(self.weights):
                result = backend.mul_plain(ct_x, weight)
                for shift in (1 << i for i in range(spec.d_pad.bit_length() - 1)):
                    result = backend.add(result, backend.rotate(result, shift))
                if self.biases is not None:
                    result = backend.add_plain(result, self.biases[chunk])
                outputs.append(result)
        else:
            # Consume each shared rotation across all chunks before releasing it.
            rotated = ct_x
            outputs = [backend.mul_plain(rotated, diags[0]) for diags in self.weights]
            for i in range(1, spec.d_pad):
                rotated = backend.rotate(rotated, 1)
                for chunk, diagonals in enumerate(self.weights):
                    term = backend.mul_plain(rotated, diagonals[i])
                    outputs[chunk] = backend.add(outputs[chunk], term)
            if self.biases is not None:
                for chunk, bias in enumerate(self.biases):
                    outputs[chunk] = backend.add_plain(outputs[chunk], bias)
        return outputs


def pack_linear(backend, name, W, b, method, costs):
    W = np.asarray(W)
    if W.ndim != 2:
        raise ValueError("W must be a two-dimensional matrix")
    d_out, d_in = W.shape
    choices, selected = layer_choices(d_in, d_out, backend.slots, costs)
    if method not in ("auto", "A", "B"):
        raise ValueError("method must be 'auto', 'A', or 'B'")
    if method == "auto":
        method = selected
    if method == "B" and choices["B"][2] * costs.plaintext_bytes > MEMORY_CAP:
        raise ValueError("method B exceeds the per-layer plaintext memory cap")
    if b is not None:
        b = np.asarray(b)
        if b.shape != (d_out,):
            raise ValueError("bias must have shape (d_out,)")
    slots = backend.slots
    d_pad = 1 << (d_in - 1).bit_length()
    rows = slots // d_pad if method == "A" else slots
    chunks = (d_out + rows - 1) // rows
    spec = LayerSpec(name, d_in, d_out, d_pad, method, rows, chunks)
    weights = []
    biases = [] if b is not None else None
    for chunk in range(chunks):
        start = chunk * rows
        count = min(rows, d_out - start)
        if method == "A":
            values = np.zeros(slots, dtype=np.float64)
            values.reshape(rows, d_pad)[:count, :d_in] = W[start:start + count]
            weights.append(backend.encode(values))
        else:
            diagonals = []
            row_indices = np.arange(count)
            for i in range(d_pad):
                columns = (row_indices + i) % d_pad
                valid = columns < d_in
                values = np.zeros(slots, dtype=np.float64)
                values[row_indices[valid]] = W[start + row_indices[valid], columns[valid]]
                diagonals.append(backend.encode(values))
            weights.append(diagonals)
        if biases is not None:
            values = np.zeros(slots, dtype=np.float64)
            if method == "A":
                values[:count * d_pad:d_pad] = b[start:start + count]
            else:
                values[:count] = b[start:start + count]
            biases.append(backend.encode(values))
    return PackedLinear(spec, weights, biases)


def pack_input(spec, x, slots):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (spec.d_in,):
        raise ValueError("input must have shape (d_in,)")
    if slots <= 0 or slots % spec.d_pad:
        raise ValueError("slot count must be divisible by d_pad")
    values = np.zeros(slots, dtype=np.float64)
    values.reshape(-1, spec.d_pad)[:, :spec.d_in] = x
    return values


def unpack_output(spec, decoded_chunks):
    output = np.empty(spec.d_out, dtype=np.float64)
    processed = 0
    for chunk, decoded in enumerate(decoded_chunks):
        if chunk >= spec.n_chunks:
            raise ValueError("incorrect number of output chunks")
        start = chunk * spec.rows_per_ct
        count = min(spec.rows_per_ct, spec.d_out - start)
        stride = spec.d_pad if spec.method == "A" else 1
        values = np.asarray(decoded)
        if values.ndim != 1 or values.size < (count - 1) * stride + 1:
            raise ValueError("output chunk has too few slots")
        output[start:start + count] = values[:count * stride:stride]
        processed += 1
    if processed != spec.n_chunks:
        raise ValueError("incorrect number of output chunks")
    return output
