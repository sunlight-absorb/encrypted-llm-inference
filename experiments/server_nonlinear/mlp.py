"""Experiment 2: Fused server-side MLP (c_fc -> GELU -> c_proj) vs two-round-trip baseline."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from fhe.backend import OpenFHEBackend
from fhe.parties import Client, Server

from .capture import CapturedBlock, TokenCheck, check_module_substitution
from .context import CKKSBundle, ContextInfo, make_experiment_context, time_call
from .gelu import chebyshev_depth, eval_chebyshev_gelu, gelu_new_array


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def bsgs_factors(d_pad: int) -> tuple[int, int]:
    """Choose baby-step b and giant-step g with b * g == d_pad minimizing b + g."""
    exp = d_pad.bit_length() - 1
    b = 1 << (exp // 2)
    g = d_pad // b
    return b, g


def fused_mlp_rotation_indices(d_in: int, d_mid: int) -> list[int]:
    """Exact rotation keys needed for BSGS diagonal c_fc + Method A c_proj."""
    d_in_pad = _next_pow2(d_in)
    d_mid_pad = _next_pow2(d_mid)
    b, g = bsgs_factors(d_in_pad)
    indices = set()
    indices.update(range(1, b))
    indices.update(k * b for k in range(1, g))
    indices.update(1 << i for i in range(d_mid_pad.bit_length() - 1))
    return sorted(indices)


class FusedMLPServer:
    """Server-side c_fc (BSGS diagonal, replicated) -> Chebyshev GELU -> c_proj (Method A).

    Why BSGS diagonal for c_fc instead of Method A + re-layout:
    Method A for c_fc places h[j] at stride d_in_pad with partial-sum garbage in the other
    d_in_pad - 1 slots. Feeding Method A c_proj requires h[0..d_mid-1] packed contiguously
    and replicated across blocks of d_mid_pad slots, plus zero garbage before Chebyshev so
    out-of-interval partial sums cannot blow up polynomial evaluation. Using BSGS diagonal
    for c_fc with diagonals tiled across all slots/d_mid_pad blocks produces h ALREADY
    contiguously packed and replicated with zero garbage slots and zero extra multiplicative
    depth, using only (b - 1) + (g - 1) = 14 rotations (for d_in=64, b=g=8).
    """

    def __init__(
        self,
        bundle: CKKSBundle,
        W_fc: np.ndarray,
        b_fc: np.ndarray | None,
        W_proj: np.ndarray,
        b_proj: np.ndarray | None,
        *,
        gelu_interval: tuple[float, float] = (-4.0, 4.0),
        gelu_degree: int = 15,
    ):
        self.bundle = bundle
        self.W_fc = np.asarray(W_fc, dtype=np.float64)
        self.W_proj = np.asarray(W_proj, dtype=np.float64)
        self.d_mid, self.d_in = self.W_fc.shape
        self.d_out, d_mid_check = self.W_proj.shape
        if d_mid_check != self.d_mid:
            raise ValueError("c_fc output dim must match c_proj input dim")

        self.slots = bundle.info.slots
        self.d_in_pad = _next_pow2(self.d_in)
        self.d_mid_pad = _next_pow2(self.d_mid)
        if self.d_mid_pad % self.d_in_pad != 0:
            raise ValueError("d_mid_pad must be a multiple of d_in_pad")
        if self.slots % self.d_mid_pad != 0:
            raise ValueError("slots must be divisible by d_mid_pad")

        self.b, self.g = bsgs_factors(self.d_in_pad)
        self.gelu_interval = (float(gelu_interval[0]), float(gelu_interval[1]))
        self.gelu_degree = int(gelu_degree)

        t0 = perf_counter()
        self._encode_c_fc(b_fc)
        self._encode_c_proj(b_proj)
        self.encoding_seconds = perf_counter() - t0

        self.c_fc_rotations = (self.b - 1) + (self.g - 1)
        self.c_fc_plain_mults = self.d_in_pad
        self.c_proj_rotations = self.c_proj_chunks * (self.d_mid_pad.bit_length() - 1)
        self.c_proj_plain_mults = self.c_proj_chunks

    def _encode_c_fc(self, b_fc):
        reps = self.slots // self.d_mid_pad
        j_idx = np.arange(self.d_mid)
        self.fc_diags = []
        for k in range(self.g):
            giant_shift = k * self.b
            group = []
            for m in range(self.b):
                diag_idx = giant_shift + m
                cols = (j_idx + diag_idx) % self.d_in_pad
                valid = cols < self.d_in
                block = np.zeros(self.d_mid_pad, dtype=np.float64)
                block[j_idx[valid]] = self.W_fc[j_idx[valid], cols[valid]]
                full = np.tile(block, reps)
                # Pre-rotate plaintext by -giant_shift (np.roll by +giant_shift) to match EvalRotate(acc, +giant_shift).
                if giant_shift:
                    full = np.roll(full, giant_shift)
                group.append(self.bundle.encode(full))
            self.fc_diags.append(group)

        if b_fc is not None:
            b_block = np.zeros(self.d_mid_pad, dtype=np.float64)
            b_block[: self.d_mid] = np.asarray(b_fc, dtype=np.float64)
            self.pt_b_fc = self.bundle.encode(np.tile(b_block, reps))
        else:
            self.pt_b_fc = None

    def _encode_c_proj(self, b_proj):
        self.rows_per_ct = self.slots // self.d_mid_pad
        self.c_proj_chunks = (self.d_out + self.rows_per_ct - 1) // self.rows_per_ct
        self.proj_weights = []
        self.proj_biases = [] if b_proj is not None else None
        for chunk in range(self.c_proj_chunks):
            start = chunk * self.rows_per_ct
            count = min(self.rows_per_ct, self.d_out - start)
            w_vals = np.zeros(self.slots, dtype=np.float64)
            w_vals.reshape(self.rows_per_ct, self.d_mid_pad)[:count, : self.d_mid] = self.W_proj[start : start + count]
            self.proj_weights.append(self.bundle.encode(w_vals))
            if b_proj is not None:
                b_vals = np.zeros(self.slots, dtype=np.float64)
                b_vals[: count * self.d_mid_pad : self.d_mid_pad] = b_proj[start : start + count]
                self.proj_biases.append(self.bundle.encode(b_vals))

    def pack_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.d_in,):
            raise ValueError(f"expected shape ({self.d_in},), got {x.shape}")
        vals = np.zeros(self.slots, dtype=np.float64)
        vals.reshape(-1, self.d_in_pad)[:, : self.d_in] = x
        return vals

    def forward_c_fc(self, ct_x):
        cc = self.bundle.cc
        babies = [ct_x]
        for m in range(1, self.b):
            babies.append(cc.EvalRotate(ct_x, m))

        ct_h = None
        for k in range(self.g):
            acc = cc.EvalMult(babies[0], self.fc_diags[k][0])
            for m in range(1, self.b):
                acc = cc.EvalAdd(acc, cc.EvalMult(babies[m], self.fc_diags[k][m]))
            if k > 0:
                acc = cc.EvalRotate(acc, k * self.b)
            ct_h = acc if ct_h is None else cc.EvalAdd(ct_h, acc)

        if self.pt_b_fc is not None:
            ct_h = cc.EvalAdd(ct_h, self.pt_b_fc)
        return ct_h

    def forward_c_proj(self, ct_act):
        cc = self.bundle.cc
        shifts = [1 << i for i in range(self.d_mid_pad.bit_length() - 1)]
        outputs = []
        for chunk, pt_w in enumerate(self.proj_weights):
            res = cc.EvalMult(ct_act, pt_w)
            for shift in shifts:
                res = cc.EvalAdd(res, cc.EvalRotate(res, shift))
            if self.proj_biases is not None:
                res = cc.EvalAdd(res, self.proj_biases[chunk])
            outputs.append(res)
        return outputs

    def forward(self, ct_x):
        ct_h = self.forward_c_fc(ct_x)
        ct_act = eval_chebyshev_gelu(self.bundle, ct_h, self.gelu_interval[0], self.gelu_interval[1], self.gelu_degree)
        return self.forward_c_proj(ct_act)

    def unpack_output(self, decoded_chunks: list[np.ndarray]) -> np.ndarray:
        out = np.empty(self.d_out, dtype=np.float64)
        for chunk, vals in enumerate(decoded_chunks):
            start = chunk * self.rows_per_ct
            count = min(self.rows_per_ct, self.d_out - start)
            out[start : start + count] = vals[: count * self.d_mid_pad : self.d_mid_pad]
        return out


@dataclass(frozen=True)
class BaselineMLPResult:
    ring_dim: int
    depth: int
    keygen_seconds: float
    encoding_seconds: float
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    client_gelu_seconds: float
    total_seconds: float
    round_trips: int
    wire_bytes: int
    rotations: int
    plain_mults: int
    max_abs_error: float
    mean_abs_error: float
    token_check: TokenCheck


@dataclass(frozen=True)
class FusedMLPResult:
    gelu_degree: int
    gelu_interval: tuple[float, float]
    context_info: ContextInfo
    encoding_seconds: float
    levels_consumed: int
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    total_seconds: float
    round_trips: int
    wire_bytes: int
    c_fc_rotations: int
    c_proj_rotations: int
    c_fc_plain_mults: int
    c_proj_plain_mults: int
    max_abs_error: float
    mean_abs_error: float
    token_check: TokenCheck


def run_baseline_mlp(
    model,
    tokenizer,
    input_ids,
    captured: CapturedBlock,
    *,
    repeats: int = 3,
) -> BaselineMLPResult:
    """Measure the current two-round-trip MLP design with fhe.parties.Client/Server."""
    backend, keys = OpenFHEBackend.create()
    server = Server(backend)
    client = Client(backend, keys)
    spec_fc = server.register_linear("c_fc", captured.c_fc_weight, captured.c_fc_bias)
    spec_proj = server.register_linear("c_proj", captured.c_proj_weight, captured.c_proj_bias)

    x = captured.mlp_in
    y_ref = captured.mlp_out

    def one_run():
        before_t = dict(client.timings)
        before_c = dict(backend.counters)
        t0 = perf_counter()
        h = client.encrypted_linear(server, spec_fc, x)
        tg0 = perf_counter()
        a = gelu_new_array(h)
        tg1 = perf_counter()
        y = client.encrypted_linear(server, spec_proj, a)
        total = perf_counter() - t0
        return (
            y,
            client.timings["encrypt"] - before_t["encrypt"],
            client.timings["server"] - before_t["server"],
            client.timings["decrypt"] - before_t["decrypt"],
            tg1 - tg0,
            total,
            backend.counters["rotate"] - before_c["rotate"],
            backend.counters["mul_plain"] - before_c["mul_plain"],
        )

    one_run()  # warmup
    runs = [one_run() for _ in range(repeats)]
    runs.sort(key=lambda r: r[5])
    med = runs[len(runs) // 2]
    y_out, enc_s, srv_s, dec_s, gelu_s, total_s, rots, mults = med

    # Measure total serialized ciphertext bytes across both round trips (excluding serialization from latency).
    from openfhe import BINARY, Serialize
    from fhe.matvec import pack_input

    ct_in1 = keys.encrypt(pack_input(spec_fc, x, backend.slots))
    ct_out1 = server.linear("c_fc", ct_in1)
    ct_in2 = keys.encrypt(pack_input(spec_proj, gelu_new_array(captured.gelu_in), backend.slots))
    ct_out2 = server.linear("c_proj", ct_in2)
    wire_bytes = (
        len(Serialize(ct_in1, BINARY))
        + sum(len(Serialize(ct, BINARY)) for ct in ct_out1)
        + len(Serialize(ct_in2, BINARY))
        + sum(len(Serialize(ct, BINARY)) for ct in ct_out2)
    )

    err = np.abs(y_out - y_ref)
    token_check = check_module_substitution(
        model, tokenizer, input_ids, model.transformer.h[captured.block_idx].mlp, captured.position, y_out
    )

    return BaselineMLPResult(
        ring_dim=backend.slots * 2,
        depth=2,
        keygen_seconds=backend.keygen_seconds,
        encoding_seconds=server.encoding_seconds,
        encrypt_seconds=enc_s,
        server_seconds=srv_s,
        decrypt_seconds=dec_s,
        client_gelu_seconds=gelu_s,
        total_seconds=total_s,
        round_trips=2,
        wire_bytes=wire_bytes,
        rotations=rots,
        plain_mults=mults,
        max_abs_error=float(np.max(err)),
        mean_abs_error=float(np.mean(err)),
        token_check=token_check,
    )


def run_fused_mlp_experiment(
    model,
    tokenizer,
    input_ids,
    captured: CapturedBlock,
    *,
    degrees: tuple[int, ...] = (7, 15, 31),
    interval: tuple[float, float] = (-4.0, 4.0),
    repeats: int = 3,
) -> tuple[BaselineMLPResult, list[FusedMLPResult]]:
    """Compare fused server-side MLP against the two-round-trip baseline."""
    baseline = run_baseline_mlp(model, tokenizer, input_ids, captured, repeats=repeats)

    x = captured.mlp_in
    y_ref = captured.mlp_out
    d_mid, d_in = captured.c_fc_weight.shape
    rot_indices = fused_mlp_rotation_indices(d_in, d_mid)
    mlp_module = model.transformer.h[captured.block_idx].mlp

    fused_results = []
    for deg in degrees:
        depth = 1 + chebyshev_depth(deg) + 1
        bundle = make_experiment_context(depth, need_mult_key=True, rot_indices=rot_indices)
        srv = FusedMLPServer(
            bundle,
            captured.c_fc_weight,
            captured.c_fc_bias,
            captured.c_proj_weight,
            captured.c_proj_bias,
            gelu_interval=interval,
            gelu_degree=deg,
        )

        packed_x = srv.pack_input(x)
        t0 = perf_counter()
        ct_x = bundle.encrypt(packed_x)
        enc_s = perf_counter() - t0

        outputs, srv_s = time_call(lambda: srv.forward(ct_x), warmups=1, repeats=repeats)
        levels_consumed = max(int(ct.GetLevel()) for ct in outputs)

        t1 = perf_counter()
        decoded = [bundle.decrypt(ct) for ct in outputs]
        dec_s = perf_counter() - t1

        from openfhe import BINARY, Serialize

        wire_bytes = len(Serialize(ct_x, BINARY)) + sum(len(Serialize(ct, BINARY)) for ct in outputs)

        y_out = srv.unpack_output(decoded)
        err = np.abs(y_out - y_ref)
        token_check = check_module_substitution(model, tokenizer, input_ids, mlp_module, captured.position, y_out)

        fused_results.append(
            FusedMLPResult(
                gelu_degree=deg,
                gelu_interval=interval,
                context_info=bundle.info,
                encoding_seconds=srv.encoding_seconds,
                levels_consumed=levels_consumed,
                encrypt_seconds=enc_s,
                server_seconds=srv_s,
                decrypt_seconds=dec_s,
                total_seconds=enc_s + srv_s + dec_s,
                round_trips=1,
                wire_bytes=wire_bytes,
                c_fc_rotations=srv.c_fc_rotations,
                c_proj_rotations=srv.c_proj_rotations,
                c_fc_plain_mults=srv.c_fc_plain_mults,
                c_proj_plain_mults=srv.c_proj_plain_mults,
                max_abs_error=float(np.max(err)),
                mean_abs_error=float(np.mean(err)),
                token_check=token_check,
            )
        )

    return baseline, fused_results
