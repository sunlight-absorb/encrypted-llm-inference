"""Experiment 1: Server-side Chebyshev GELU (gelu_new) and out-of-interval behavior."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .capture import CapturedBlock, TokenCheck, check_module_substitution
from .context import CKKSBundle, ContextInfo, make_experiment_context, time_call


def gelu_new_scalar(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def gelu_new_array(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def chebyshev_depth(degree: int) -> int:
    """Multiplicative depth consumed by OpenFHE EvalChebyshevFunction on a non-[-1,1] interval."""
    if degree <= 0:
        raise ValueError("degree must be positive")
    if degree <= 2:
        return 2
    if degree <= 4:
        return 3
    if degree <= 5:
        return 4
    if degree <= 13:
        return 5
    if degree <= 27:
        return 6
    if degree <= 59:
        return 7
    if degree <= 119:
        return 8
    return math.ceil(math.log2(degree)) + 2


@dataclass(frozen=True)
class GeluDegreeResult:
    degree: int
    interval: tuple[float, float]
    context_info: ContextInfo
    levels_consumed: int
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    max_abs_error: float
    mean_abs_error: float
    token_check: TokenCheck
    out_of_interval: list[dict]


def eval_chebyshev_gelu(bundle: CKKSBundle, ct_x, a: float, b: float, degree: int):
    return bundle.cc.EvalChebyshevFunction(gelu_new_scalar, ct_x, float(a), float(b), int(degree))


def run_gelu_experiment(
    model,
    tokenizer,
    input_ids,
    captured: CapturedBlock,
    *,
    degrees: tuple[int, ...] = (7, 15, 31, 59),
    interval: tuple[float, float] = (-4.0, 4.0),
    repeats: int = 3,
    oob_offsets: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> list[GeluDegreeResult]:
    """Run server-side Chebyshev GELU across degrees on real TinyStories-1M activations."""
    a, b = float(interval[0]), float(interval[1])
    x_real = captured.gelu_in
    y_ref = captured.gelu_out
    n = x_real.shape[0]
    module = model.transformer.h[captured.block_idx].mlp.act

    # Out-of-interval probe points on both sides of [a, b].
    probe_xs = [a - off for off in reversed(oob_offsets)] + [b + off for off in oob_offsets]
    probe_ref = [gelu_new_scalar(v) for v in probe_xs]

    results = []
    for deg in degrees:
        depth = chebyshev_depth(deg)
        bundle = make_experiment_context(depth, need_mult_key=True, rot_indices=())

        t0 = perf_counter()
        ct_x = bundle.encrypt(x_real)
        enc_s = perf_counter() - t0

        ct_y, server_s = time_call(lambda: eval_chebyshev_gelu(bundle, ct_x, a, b, deg), warmups=1, repeats=repeats)
        levels_consumed = int(ct_y.GetLevel())

        t1 = perf_counter()
        y_dec = bundle.decrypt(ct_y, length=n)
        dec_s = perf_counter() - t1

        err = np.abs(y_dec - y_ref)
        token_check = check_module_substitution(model, tokenizer, input_ids, module, captured.position, y_dec)

        # Evaluate out-of-interval points individually so one catastrophic explosion
        # cannot corrupt neighboring slots in the same ciphertext.
        oob_rows = []
        for x_val, y_true in zip(probe_xs, probe_ref):
            ct_p = bundle.encrypt([x_val])
            try:
                ct_p_out = eval_chebyshev_gelu(bundle, ct_p, a, b, deg)
                y_approx = float(bundle.decrypt(ct_p_out, length=1)[0])
                abs_err = abs(y_approx - y_true)
                status = "ok"
            except Exception as exc:
                y_approx = float("nan")
                abs_err = float("nan")
                status = f"error: {type(exc).__name__}"
            oob_rows.append(
                {
                    "x": x_val,
                    "true_gelu": y_true,
                    "approx": y_approx,
                    "abs_error": abs_err,
                    "status": status,
                }
            )

        results.append(
            GeluDegreeResult(
                degree=deg,
                interval=(a, b),
                context_info=bundle.info,
                levels_consumed=levels_consumed,
                encrypt_seconds=enc_s,
                server_seconds=server_s,
                decrypt_seconds=dec_s,
                max_abs_error=float(np.max(err)),
                mean_abs_error=float(np.mean(err)),
                token_check=token_check,
                out_of_interval=oob_rows,
            )
        )
    return results
