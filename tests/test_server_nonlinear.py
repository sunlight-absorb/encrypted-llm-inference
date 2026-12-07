"""Fast OpenFHE correctness tests for server-side non-linear and ct x ct operations."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.server_nonlinear.attention import (
    attention_scores_per_token,
    attention_scores_simd_packed,
    goldschmidt_reciprocal,
    softmax_numpy,
)
from experiments.server_nonlinear.context import make_experiment_context
from experiments.server_nonlinear.gelu import (
    chebyshev_depth,
    eval_chebyshev_gelu,
    gelu_new_array,
    gelu_new_scalar,
)
from experiments.server_nonlinear.layernorm import (
    eval_ckks_layernorm,
    layernorm_chebyshev_depth,
    layernorm_newton_depth,
    layernorm_rotation_indices,
    pack_replicated,
)
from experiments.server_nonlinear.mlp import (
    FusedMLPServer,
    fused_mlp_rotation_indices,
)


def test_chebyshev_gelu_error_bounds_and_oob():
    interval = (-4.0, 4.0)
    xs = np.linspace(-2.0, 2.0, 32)
    expected = gelu_new_array(xs)

    for deg, max_tol in ((7, 0.06), (15, 5e-4)):
        bundle = make_experiment_context(
            chebyshev_depth(deg),
            need_mult_key=True,
            rot_indices=(),
            measure_key_sizes=False,
        )
        ct_x = bundle.encrypt(xs)
        ct_y = eval_chebyshev_gelu(bundle, ct_x, interval[0], interval[1], deg)
        actual = bundle.decrypt(ct_y, length=len(xs))
        in_err = float(np.max(np.abs(actual - expected)))
        assert in_err < max_tol

        # Outside the approximation interval [-4, 4], Chebyshev polynomials diverge rapidly.
        oob_x = 6.0
        ct_oob = bundle.encrypt([oob_x])
        ct_oob_out = eval_chebyshev_gelu(bundle, ct_oob, interval[0], interval[1], deg)
        oob_val = float(bundle.decrypt(ct_oob_out, length=1)[0])
        assert abs(oob_val - gelu_new_scalar(oob_x)) > 1.0


@pytest.mark.parametrize("d_in,d_mid,d_out", [(4, 8, 4), (4, 16, 6)])
def test_fused_mlp_relayout_small_dims(d_in, d_mid, d_out):
    rng = np.random.default_rng(42 + d_in + d_mid + d_out)
    W_fc = rng.standard_normal((d_mid, d_in)) * 0.25
    b_fc = rng.standard_normal(d_mid) * 0.1
    W_proj = rng.standard_normal((d_out, d_mid)) * 0.25
    b_proj = rng.standard_normal(d_out) * 0.1
    x = rng.standard_normal(d_in) * 0.5

    deg = 15
    depth = 1 + chebyshev_depth(deg) + 1
    rot_indices = fused_mlp_rotation_indices(d_in, d_mid)
    bundle = make_experiment_context(
        depth,
        need_mult_key=True,
        rot_indices=rot_indices,
        measure_key_sizes=False,
    )
    srv = FusedMLPServer(
        bundle,
        W_fc,
        b_fc,
        W_proj,
        b_proj,
        gelu_interval=(-4.0, 4.0),
        gelu_degree=deg,
    )
    ct_x = bundle.encrypt(srv.pack_input(x))

    # Verify BSGS c_fc produces replicated contiguous outputs with zero garbage slots.
    ct_h = srv.forward_c_fc(ct_x)
    h_ref = W_fc @ x + b_fc
    h_dec = bundle.decrypt(ct_h, length=2 * srv.d_mid_pad)
    np.testing.assert_allclose(h_dec[:d_mid], h_ref, rtol=0, atol=1e-5)
    np.testing.assert_allclose(h_dec[srv.d_mid_pad : srv.d_mid_pad + d_mid], h_ref, rtol=0, atol=1e-5)

    # Verify full fused MLP matches plaintext c_fc -> gelu_new -> c_proj.
    outputs = srv.forward(ct_x)
    y_actual = srv.unpack_output([bundle.decrypt(ct) for ct in outputs])
    y_expected = W_proj @ gelu_new_array(h_ref) + b_proj
    np.testing.assert_allclose(y_actual, y_expected, rtol=0, atol=2e-3)


def test_attention_scores_ct_ct_dot_product():
    rng = np.random.default_rng(101)
    head_dim = 4
    seq_len = 8
    q = rng.standard_normal(head_dim) * 0.5
    K = rng.standard_normal((seq_len, head_dim)) * 0.5
    expected = K @ q

    # Per-token encrypted KV cache (depth 2, Horner packing into slots 0..T-1).
    bundle_pt = make_experiment_context(
        2,
        need_mult_key=True,
        rot_indices=[1, 2, -1],
        measure_key_sizes=False,
    )
    mask0 = np.zeros(bundle_pt.info.slots, dtype=np.float64)
    mask0[0] = 1.0
    pt_mask0 = bundle_pt.encode(mask0)
    ct_q = bundle_pt.encrypt(q)
    ct_keys = [bundle_pt.encrypt(K[t]) for t in range(seq_len)]
    ct_scores = attention_scores_per_token(bundle_pt, ct_q, ct_keys, head_dim, pt_mask0)
    actual_pt = bundle_pt.decrypt(ct_scores, length=seq_len)
    np.testing.assert_allclose(actual_pt, expected, rtol=0, atol=1e-6)

    # Column-packed SIMD KV cache (depth 1, 0 rotations).
    bundle_simd = make_experiment_context(
        1,
        need_mult_key=True,
        rot_indices=(),
        measure_key_sizes=False,
    )
    ct_q_cols = [bundle_simd.encrypt(np.full(seq_len, q[d])) for d in range(head_dim)]
    ct_k_cols = [bundle_simd.encrypt(K[:, d]) for d in range(head_dim)]
    ct_scores_simd = attention_scores_simd_packed(bundle_simd, ct_q_cols, ct_k_cols)
    actual_simd = bundle_simd.decrypt(ct_scores_simd, length=seq_len)
    np.testing.assert_allclose(actual_simd, expected, rtol=0, atol=1e-6)


def test_goldschmidt_reciprocal_accuracy():
    z_min, z_max = 0.5, 4.0
    zs = np.array([0.6, 1.0, 2.0, 3.5], dtype=np.float64)
    n_iters = 5
    bundle = make_experiment_context(
        n_iters + 1,
        need_mult_key=True,
        rot_indices=(),
        measure_key_sizes=False,
    )
    ct_z = bundle.encrypt(zs)
    ct_inv = goldschmidt_reciprocal(bundle, ct_z, z_min, z_max, n_iters)
    actual = bundle.decrypt(ct_inv, length=len(zs))
    np.testing.assert_allclose(actual, 1.0 / zs, rtol=0, atol=2e-3)


def test_layernorm_small_dim_chebyshev_and_newton():
    rng = np.random.default_rng(77)
    d = 8
    x = rng.standard_normal(d) * 0.25
    gamma = rng.standard_normal(d) * 0.5 + 1.0
    beta = rng.standard_normal(d) * 0.1
    eps = 1e-5
    var = float(np.var(x))
    expected = (x - np.mean(x)) / math.sqrt(var + eps) * gamma + beta

    var_interval = (0.25 * var, 4.0 * var)
    rot_indices = layernorm_rotation_indices(d)

    # Share one N=32768 context covering both Chebyshev deg 15 (depth 9) and Newton 3 iters (depth 10).
    bundle = make_experiment_context(
        max(layernorm_chebyshev_depth(15), layernorm_newton_depth(3)),
        need_mult_key=True,
        rot_indices=rot_indices,
        measure_key_sizes=False,
    )
    ct_x = bundle.encrypt(pack_replicated(x, bundle.info.slots))
    ct_y_cheb = eval_ckks_layernorm(
        bundle, ct_x, gamma, beta, eps, var_interval=var_interval, method="chebyshev", param=15
    )
    actual_cheb = bundle.decrypt(ct_y_cheb, length=d)
    np.testing.assert_allclose(actual_cheb, expected, rtol=0, atol=5e-3)

    # Newton-Raphson 3 iterations: verify exact agreement with plaintext 3-step Newton recurrence
    # and bounded approximation error against exact LayerNorm.
    ct_y_newt = eval_ckks_layernorm(
        bundle, ct_x, gamma, beta, eps, var_interval=var_interval, method="newton", param=3
    )
    actual_newt = bundle.decrypt(ct_y_newt, length=d)
    w = d * (var + eps)
    w_max = d * (var_interval[1] + eps)
    y_nr = 1.0 / math.sqrt(w_max)
    for _ in range(3):
        y_nr = y_nr * (1.5 - 0.5 * w * y_nr * y_nr)
    expected_nr = (x - np.mean(x)) * (math.sqrt(d) * y_nr) * gamma + beta
    np.testing.assert_allclose(actual_newt, expected_nr, rtol=0, atol=1e-5)
    np.testing.assert_allclose(actual_newt, expected, rtol=0, atol=0.1)
