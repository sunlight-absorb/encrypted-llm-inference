"""Experiment 4: Server-side LayerNorm (rotations for mean/var + Chebyshev or Newton 1/sqrt)."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .capture import CapturedBlock, TokenCheck, check_module_substitution
from .context import CKKSBundle, ContextInfo, make_experiment_context, time_call
from .gelu import chebyshev_depth


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def layernorm_rotation_indices(d: int) -> list[int]:
    if not _is_pow2(d):
        raise ValueError("hidden dimension d must be a power of two")
    return [1 << i for i in range(d.bit_length() - 1)]


def pack_replicated(x: np.ndarray, slots: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[0]
    if slots % d != 0:
        raise ValueError("slots must be divisible by vector length")
    return np.tile(x, slots // d)


def layernorm_chebyshev_depth(degree: int) -> int:
    # mu (1) + diff^2 (2) + cheb(1/sqrt(W)) + (diff*gamma)*inv_std (+1)
    return 2 + chebyshev_depth(degree) + 1


def layernorm_newton_depth(n_iters: int) -> int:
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")
    # mu (1) + diff^2 (2) + iter1 (+1) + 3*(n_iters-1) + (diff*gamma)*inv_std (+1)
    inv_depth = 1 + 3 * (n_iters - 1)
    return 2 + inv_depth + 1


def eval_inv_sqrt_newton(bundle: CKKSBundle, ct_w, w_min: float, w_max: float, n_iters: int):
    """Newton-Raphson iteration y_{k+1} = y_k * (1.5 - 0.5 * W * y_k^2) for 1/sqrt(W)."""
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")
    cc = bundle.cc
    # Conservative initial guess guaranteed to satisfy 0 < W * y_0^2 < 3 across [w_min, w_max].
    # Choosing c = 1 / sqrt(w_max) guarantees W * c^2 <= 1, giving monotone convergence everywhere.
    c = 1.0 / math.sqrt(w_max)
    ct_y = cc.EvalAdd(cc.EvalMult(ct_w, -0.5 * (c**3)), 1.5 * c)
    if n_iters == 1:
        return ct_y
    ct_half_w = cc.EvalMult(ct_w, 0.5)
    for _ in range(1, n_iters):
        ct_y_sq = cc.EvalMult(ct_y, ct_y)
        ct_term = cc.EvalAdd(cc.EvalMult(ct_half_w, ct_y_sq), -1.5)
        ct_y = cc.EvalMult(ct_y, cc.EvalNegate(ct_term))
    return ct_y


def eval_ckks_layernorm(
    bundle: CKKSBundle,
    ct_x,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float,
    *,
    var_interval: tuple[float, float],
    method: str = "chebyshev",
    param: int = 15,
):
    """Compute LayerNorm on a replicated ciphertext ct_x (d = len(gamma), power of two).

    Because x is replicated every d slots, log2(d) cyclic rotations broadcast sum(x) and
    sum((x - mu)^2) to every slot with zero masking and zero extra depth. Scaling by
    W = d * (var + eps) keeps W at depth 2 and absorbs sqrt(d) into plaintext gamma.
    """
    cc = bundle.cc
    slots = bundle.info.slots
    d = len(gamma)
    if not _is_pow2(d):
        raise ValueError("d must be a power of two")
    shifts = layernorm_rotation_indices(d)

    ct_sum = ct_x
    for s in shifts:
        ct_sum = cc.EvalAdd(ct_sum, cc.EvalRotate(ct_sum, s))
    ct_mu = cc.EvalMult(ct_sum, 1.0 / d)
    ct_diff = cc.EvalSub(ct_x, ct_mu)

    ct_sq = cc.EvalMult(ct_diff, ct_diff)
    ct_sum_sq = ct_sq
    for s in shifts:
        ct_sum_sq = cc.EvalAdd(ct_sum_sq, cc.EvalRotate(ct_sum_sq, s))
    ct_w = cc.EvalAdd(ct_sum_sq, d * eps)

    w_min = d * (float(var_interval[0]) + eps)
    w_max = d * (float(var_interval[1]) + eps)

    if method == "chebyshev":
        ct_inv_sqrt_w = cc.EvalChebyshevFunction(lambda w: 1.0 / math.sqrt(w), ct_w, w_min, w_max, int(param))
    elif method == "newton":
        ct_inv_sqrt_w = eval_inv_sqrt_newton(bundle, ct_w, w_min, w_max, int(param))
    else:
        raise ValueError(f"unknown method: {method}")

    pt_gamma_scaled = bundle.encode(pack_replicated(np.asarray(gamma, dtype=np.float64) * math.sqrt(d), slots))
    pt_beta = bundle.encode(pack_replicated(np.asarray(beta, dtype=np.float64), slots))

    # Multiply (x - mu) by gamma at level 1 -> 2 in parallel with 1/sqrt(W) to save 1 depth.
    ct_diff_gamma = cc.EvalMult(ct_diff, pt_gamma_scaled)
    return cc.EvalAdd(cc.EvalMult(ct_diff_gamma, ct_inv_sqrt_w), pt_beta)


@dataclass(frozen=True)
class LayerNormResult:
    label: str
    method: str
    param: int
    var_observed: float
    var_interval: tuple[float, float]
    context_info: ContextInfo
    levels_consumed: int
    rotations: int
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    max_abs_error: float
    mean_abs_error: float
    token_check: TokenCheck


def run_layernorm_experiment(
    model,
    tokenizer,
    input_ids,
    captured: CapturedBlock,
    *,
    local_var_interval: tuple[float, float] = (0.005, 0.05),
    global_var_interval: tuple[float, float] = (0.0001, 0.04),
    cheb_degrees: tuple[int, ...] = (7, 15, 31),
    newton_iters: tuple[int, ...] = (2, 3, 4),
    repeats: int = 3,
) -> list[LayerNormResult]:
    """Measure server-side LayerNorm on block 0 ln_1 with Chebyshev and Newton-Raphson."""
    x = captured.ln1_in
    y_ref = captured.ln1_out
    gamma = captured.ln1_weight
    beta = captured.ln1_bias
    eps = captured.ln1_eps
    d = len(x)
    var_obs = float(np.var(x))
    rot_indices = layernorm_rotation_indices(d)
    ln_module = model.transformer.h[captured.block_idx].ln_1

    configs = []
    for deg in cheb_degrees:
        configs.append((f"cheb_deg{deg}_local", "chebyshev", deg, local_var_interval, layernorm_chebyshev_depth(deg)))
    configs.append(("cheb_deg31_global_all_layers", "chebyshev", 31, global_var_interval, layernorm_chebyshev_depth(31)))
    for iters in newton_iters:
        configs.append((f"newton_{iters}iter_local", "newton", iters, local_var_interval, layernorm_newton_depth(iters)))

    results = []
    for label, method, param, v_int, depth in configs:
        bundle = make_experiment_context(depth, need_mult_key=True, rot_indices=rot_indices)
        packed_x = pack_replicated(x, bundle.info.slots)

        t0 = perf_counter()
        ct_x = bundle.encrypt(packed_x)
        enc_s = perf_counter() - t0

        ct_y, srv_s = time_call(
            lambda: eval_ckks_layernorm(
                bundle,
                ct_x,
                gamma,
                beta,
                eps,
                var_interval=v_int,
                method=method,
                param=param,
            ),
            warmups=1,
            repeats=repeats,
        )
        t1 = perf_counter()
        y_dec = bundle.decrypt(ct_y, length=d)
        dec_s = perf_counter() - t1

        err = np.abs(y_dec - y_ref)
        tok_chk = check_module_substitution(model, tokenizer, input_ids, ln_module, captured.position, y_dec)

        results.append(
            LayerNormResult(
                label=label,
                method=method,
                param=param,
                var_observed=var_obs,
                var_interval=v_int,
                context_info=bundle.info,
                levels_consumed=int(ct_y.GetLevel()),
                rotations=2 * len(rot_indices),
                encrypt_seconds=enc_s,
                server_seconds=srv_s,
                decrypt_seconds=dec_s,
                max_abs_error=float(np.max(err)),
                mean_abs_error=float(np.mean(err)),
                token_check=tok_chk,
            )
        )
    return results
