"""Experiment 3: Server-side attention scores (ct x ct q.K^T) and CKKS Softmax."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .capture import CapturedBlock, TokenCheck, check_attention_head_substitution
from .context import CKKSBundle, ContextInfo, make_experiment_context, time_call
from .gelu import chebyshev_depth


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def softmax_numpy(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    shifted = s - np.max(s)
    e = np.exp(shifted)
    return e / np.sum(e)


def attention_scores_per_token(
    bundle: CKKSBundle,
    ct_q,
    ct_keys: list,
    head_dim: int,
    pt_mask0,
):
    """Compute q . K^T from per-token encrypted keys and pack into slots [0..T-1].

    Uses T ct x ct multiplications (with relinearization), T * log2(head_dim) inner-product
    rotations, T plaintext masks, and (T - 1) right-shifts by -1 (Horner packing).
    Total multiplicative depth: 2.
    """
    if not _is_pow2(head_dim):
        raise ValueError("head_dim must be a power of two")
    cc = bundle.cc
    inner_shifts = [1 << i for i in range(head_dim.bit_length() - 1)]
    masked_scores = []
    for ct_k in ct_keys:
        prod = cc.EvalMult(ct_q, ct_k)
        for shift in inner_shifts:
            prod = cc.EvalAdd(prod, cc.EvalRotate(prod, shift))
        masked_scores.append(cc.EvalMult(prod, pt_mask0))

    acc = masked_scores[-1]
    for t in range(len(masked_scores) - 2, -1, -1):
        acc = cc.EvalAdd(cc.EvalRotate(acc, -1), masked_scores[t])
    return acc


def attention_scores_simd_packed(bundle: CKKSBundle, ct_q_cols: list, ct_k_cols: list):
    """Compute q . K^T when K is column-packed into head_dim ciphertexts (slots 0..T-1).

    Uses head_dim ct x ct multiplications and 0 rotations, independent of T (for T <= slots),
    at multiplicative depth 1.
    """
    cc = bundle.cc
    acc = cc.EvalMult(ct_q_cols[0], ct_k_cols[0])
    for d in range(1, len(ct_q_cols)):
        acc = cc.EvalAdd(acc, cc.EvalMult(ct_q_cols[d], ct_k_cols[d]))
    return acc


def goldschmidt_reciprocal(bundle: CKKSBundle, ct_z, z_min: float, z_max: float, n_iters: int):
    """Compute 1/Z via Goldschmidt iterations with optimal midpoint initial guess c = 2/(z_min+z_max).

    Multiplicative depth consumed: 1 for n_iters == 1, else n_iters + 1.
    Error after n_iters steps: |1 - Z * y| <= ((z_max - z_min) / (z_max + z_min))^(2^n_iters).
    """
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")
    cc = bundle.cc
    c = 2.0 / (z_min + z_max)
    ct_r = cc.EvalAdd(cc.EvalMult(ct_z, -c), 1.0)
    ct_y = cc.EvalAdd(cc.EvalMult(ct_z, -(c * c)), 2.0 * c)
    for _ in range(1, n_iters):
        ct_r = cc.EvalMult(ct_r, ct_r)
        ct_y = cc.EvalMult(ct_y, cc.EvalAdd(ct_r, 1.0))
    return ct_y


def softmax_depth(exp_degree: int, goldschmidt_iters: int) -> int:
    inv_depth = 1 if goldschmidt_iters == 1 else goldschmidt_iters + 1
    # exp + mask_T + mask_0 + goldschmidt + final (e * inv_Z)
    return chebyshev_depth(exp_degree) + 1 + 1 + inv_depth + 1


def softmax_rotation_indices(seq_len: int) -> list[int]:
    if not _is_pow2(seq_len):
        raise ValueError("seq_len must be a power of two")
    shifts = [1 << i for i in range(seq_len.bit_length() - 1)]
    return sorted(set(shifts + [-s for s in shifts]))


def eval_ckks_softmax(
    bundle: CKKSBundle,
    ct_scores,
    seq_len: int,
    *,
    score_interval: tuple[float, float],
    z_interval: tuple[float, float],
    exp_degree: int = 7,
    goldschmidt_iters: int = 5,
):
    """Evaluate Softmax over slots 0..seq_len-1 of ct_scores.

    Shifts scores by public upper bound b so exp is evaluated on [a - b, 0] -> (0, 1].
    """
    if not _is_pow2(seq_len):
        raise ValueError("seq_len must be a power of two")
    cc = bundle.cc
    slots = bundle.info.slots
    a, b = float(score_interval[0]), float(score_interval[1])
    z_min, z_max = float(z_interval[0]), float(z_interval[1])

    shift_vec = np.zeros(slots, dtype=np.float64)
    shift_vec[:seq_len] = -b
    pt_shift = bundle.encode(shift_vec)

    mask_t_vec = np.zeros(slots, dtype=np.float64)
    mask_t_vec[:seq_len] = 1.0
    pt_mask_t = bundle.encode(mask_t_vec)

    mask0_vec = np.zeros(slots, dtype=np.float64)
    mask0_vec[0] = 1.0
    pt_mask0 = bundle.encode(mask0_vec)

    # Fill unused slots T..slots-1 with z_mid so Goldschmidt never sees 0.
    z_mid = 0.5 * (z_min + z_max)
    fill_vec = np.full(slots, z_mid, dtype=np.float64)
    fill_vec[:seq_len] = 0.0
    pt_fill_unused = bundle.encode(fill_vec)

    ct_shifted = cc.EvalAdd(ct_scores, pt_shift)
    ct_exp = cc.EvalChebyshevFunction(math.exp, ct_shifted, a - b, 0.0, int(exp_degree))
    ct_e = cc.EvalMult(ct_exp, pt_mask_t)

    shifts = [1 << i for i in range(seq_len.bit_length() - 1)]
    ct_sum = ct_e
    for s in shifts:
        ct_sum = cc.EvalAdd(ct_sum, cc.EvalRotate(ct_sum, s))

    ct_z = cc.EvalMult(ct_sum, pt_mask0)
    for s in shifts:
        ct_z = cc.EvalAdd(ct_z, cc.EvalRotate(ct_z, -s))
    ct_z = cc.EvalAdd(ct_z, pt_fill_unused)

    ct_inv_z = goldschmidt_reciprocal(bundle, ct_z, z_min, z_max, goldschmidt_iters)
    return cc.EvalMult(ct_e, ct_inv_z)


@dataclass(frozen=True)
class AttnScoreResult:
    context_len: int
    packing: str
    context_info: ContextInfo
    levels_consumed: int
    ct_ct_mults: int
    rotations: int
    plain_mults: int
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    max_abs_error: float
    mean_abs_error: float
    token_check: TokenCheck


@dataclass(frozen=True)
class SoftmaxResult:
    context_len: int
    block_idx: int
    head_idx: int
    score_range_observed: tuple[float, float]
    score_interval_used: tuple[float, float]
    z_observed: float
    z_interval_used: tuple[float, float]
    exp_degree: int
    goldschmidt_iters: int
    context_info: ContextInfo
    levels_consumed: int
    encrypt_seconds: float
    server_seconds: float
    decrypt_seconds: float
    max_abs_error: float
    mean_abs_error: float
    prob_sum: float
    token_check: TokenCheck


def run_attention_scores_experiment(
    model,
    tokenizer,
    long_prompt: str,
    *,
    context_lengths: tuple[int, ...] = (4, 16, 64),
    block_idx: int = 0,
    head_idx: int = 0,
    repeats: int = 3,
) -> list[AttnScoreResult]:
    """Measure ct x ct attention score computation q.K^T for T = 4, 16, 64 (both packings)."""
    from .capture import capture_block, tokenize_prefix

    head_dim = model.config.hidden_size // model.config.num_heads
    inner_shifts = [1 << i for i in range(head_dim.bit_length() - 1)]

    bundle_pt = make_experiment_context(2, need_mult_key=True, rot_indices=inner_shifts + [-1])
    bundle_simd = make_experiment_context(1, need_mult_key=True, rot_indices=())

    mask0_vec = np.zeros(bundle_pt.info.slots, dtype=np.float64)
    mask0_vec[0] = 1.0
    pt_mask0 = bundle_pt.encode(mask0_vec)

    results = []
    for seq_len in context_lengths:
        ids = tokenize_prefix(tokenizer, long_prompt, max_tokens=seq_len)
        cap = capture_block(model, ids, block_idx=block_idx, position=-1)
        q = cap.q_heads[head_idx, -1]  # (head_dim,)
        K = cap.k_heads[head_idx, :seq_len]  # (T, head_dim)
        # GPT-Neo does NOT scale by 1/sqrt(head_dim).
        ref_scores = K @ q

        # Strategy A: per-token encrypted KV cache (1 ciphertext per cached key).
        t0 = perf_counter()
        ct_q = bundle_pt.encrypt(q)
        ct_keys = [bundle_pt.encrypt(K[t]) for t in range(seq_len)]
        enc_s = perf_counter() - t0

        ct_scores, srv_s = time_call(
            lambda: attention_scores_per_token(bundle_pt, ct_q, ct_keys, head_dim, pt_mask0),
            warmups=1,
            repeats=repeats,
        )
        t1 = perf_counter()
        dec_scores = bundle_pt.decrypt(ct_scores, length=seq_len)
        dec_s = perf_counter() - t1

        err = np.abs(dec_scores - ref_scores)
        tok_chk = check_attention_head_substitution(
            model, tokenizer, ids, block_idx, head_idx, -1, scores_replacement=dec_scores
        )
        results.append(
            AttnScoreResult(
                context_len=seq_len,
                packing="per_token_kv",
                context_info=bundle_pt.info,
                levels_consumed=int(ct_scores.GetLevel()),
                ct_ct_mults=seq_len,
                rotations=seq_len * (head_dim.bit_length() - 1) + (seq_len - 1),
                plain_mults=seq_len,
                encrypt_seconds=enc_s,
                server_seconds=srv_s,
                decrypt_seconds=dec_s,
                max_abs_error=float(np.max(err)),
                mean_abs_error=float(np.mean(err)),
                token_check=tok_chk,
            )
        )

        # Strategy B: column-packed SIMD KV cache (head_dim ciphertexts for all T keys).
        t0 = perf_counter()
        ct_q_cols = [bundle_simd.encrypt(np.full(seq_len, q[d], dtype=np.float64)) for d in range(head_dim)]
        ct_k_cols = [bundle_simd.encrypt(K[:, d]) for d in range(head_dim)]
        enc_simd_s = perf_counter() - t0

        ct_scores_simd, srv_simd_s = time_call(
            lambda: attention_scores_simd_packed(bundle_simd, ct_q_cols, ct_k_cols),
            warmups=1,
            repeats=repeats,
        )
        t1 = perf_counter()
        dec_simd = bundle_simd.decrypt(ct_scores_simd, length=seq_len)
        dec_simd_s = perf_counter() - t1

        err_simd = np.abs(dec_simd - ref_scores)
        tok_chk_simd = check_attention_head_substitution(
            model, tokenizer, ids, block_idx, head_idx, -1, scores_replacement=dec_simd
        )
        results.append(
            AttnScoreResult(
                context_len=seq_len,
                packing="simd_column_packed",
                context_info=bundle_simd.info,
                levels_consumed=int(ct_scores_simd.GetLevel()),
                ct_ct_mults=head_dim,
                rotations=0,
                plain_mults=0,
                encrypt_seconds=enc_simd_s,
                server_seconds=srv_simd_s,
                decrypt_seconds=dec_simd_s,
                max_abs_error=float(np.max(err_simd)),
                mean_abs_error=float(np.mean(err_simd)),
                token_check=tok_chk_simd,
            )
        )

    return results


def run_softmax_experiment(
    model,
    tokenizer,
    long_prompt: str,
    *,
    context_lengths: tuple[int, ...] = (4, 16),
    block_idx: int = 0,
    head_idx: int = 0,
    exp_degree: int = 7,
    goldschmidt_iters: int = 6,
    repeats: int = 2,
) -> list[SoftmaxResult]:
    """Run CKKS Softmax (Chebyshev exp + Goldschmidt 1/Z) for T = 4, 16 on block 0 head 0."""
    from .capture import capture_block, tokenize_prefix

    depth = softmax_depth(exp_degree, goldschmidt_iters)
    results = []
    for seq_len in context_lengths:
        ids = tokenize_prefix(tokenizer, long_prompt, max_tokens=seq_len)
        cap = capture_block(model, ids, block_idx=block_idx, position=-1)
        q = cap.q_heads[head_idx, -1]
        K = cap.k_heads[head_idx, :seq_len]
        scores = K @ q
        probs_ref = softmax_numpy(scores)

        s_min, s_max = float(scores.min()), float(scores.max())
        # Margin around observed score range for this head.
        a = math.floor(s_min - 1.0)
        b = math.ceil(s_max + 1.0)
        z_obs = float(np.sum(np.exp(scores - b)))
        # Conservative positive domain for Z = sum_t exp(s_t - b).
        z_min = max(0.15, 0.25 * z_obs)
        z_max = float(seq_len)

        rot_indices = softmax_rotation_indices(seq_len)
        bundle = make_experiment_context(depth, need_mult_key=True, rot_indices=rot_indices)

        t0 = perf_counter()
        ct_scores = bundle.encrypt(scores)
        enc_s = perf_counter() - t0

        ct_probs, srv_s = time_call(
            lambda: eval_ckks_softmax(
                bundle,
                ct_scores,
                seq_len,
                score_interval=(a, b),
                z_interval=(z_min, z_max),
                exp_degree=exp_degree,
                goldschmidt_iters=goldschmidt_iters,
            ),
            warmups=1,
            repeats=repeats,
        )
        t1 = perf_counter()
        dec_probs = bundle.decrypt(ct_probs, length=seq_len)
        dec_s = perf_counter() - t1

        err = np.abs(dec_probs - probs_ref)
        tok_chk = check_attention_head_substitution(
            model, tokenizer, ids, block_idx, head_idx, -1, probs_replacement=dec_probs
        )
        results.append(
            SoftmaxResult(
                context_len=seq_len,
                block_idx=block_idx,
                head_idx=head_idx,
                score_range_observed=(s_min, s_max),
                score_interval_used=(a, b),
                z_observed=z_obs,
                z_interval_used=(z_min, z_max),
                exp_degree=exp_degree,
                goldschmidt_iters=goldschmidt_iters,
                context_info=bundle.info,
                levels_consumed=int(ct_probs.GetLevel()),
                encrypt_seconds=enc_s,
                server_seconds=srv_s,
                decrypt_seconds=dec_s,
                max_abs_error=float(np.max(err)),
                mean_abs_error=float(np.mean(err)),
                prob_sum=float(np.sum(dec_probs)),
                token_check=tok_chk,
            )
        )
    return results


@dataclass(frozen=True)
class SoftmaxFailureDiagnostic:
    block_idx: int
    head_idx: int
    context_len: int
    head_score_range: tuple[float, float]
    block_score_range: tuple[float, float]
    exp_domain_used: tuple[float, float]
    exp_degree: int
    true_shifted_exp_max: float
    cheb_exp_max_abs_error: float
    cheb_exp_min_val: float
    cheb_exp_max_val: float


def diagnose_hard_block_softmax(
    model,
    tokenizer,
    long_prompt: str,
    *,
    block_idx: int = 2,
    head_idx: int = 0,
    seq_len: int = 16,
    exp_degree: int = 31,
) -> SoftmaxFailureDiagnostic:
    """Measure why unshifted Chebyshev exp breaks on deeper GPT-Neo blocks with wide negative scores."""
    from .capture import capture_block, tokenize_prefix

    ids = tokenize_prefix(tokenizer, long_prompt, max_tokens=seq_len)
    cap = capture_block(model, ids, block_idx=block_idx, position=-1)
    q = cap.q_heads[head_idx, -1]
    K = cap.k_heads[head_idx, :seq_len]
    head_scores = K @ q

    # Compute score range across all heads in this block at position -1.
    all_scores = np.einsum("hd,htd->ht", cap.q_heads[:, -1, :], cap.k_heads[:, :seq_len, :])
    b_min, b_max = float(all_scores.min()), float(all_scores.max())
    dom_low = math.floor(b_min - 5.0)
    dom_high = math.ceil(b_max + 2.0)

    # Shift by public upper bound dom_high so domain is [dom_low - dom_high, 0].
    shifted = head_scores - dom_high
    true_exp = np.exp(shifted)
    bundle = make_experiment_context(chebyshev_depth(exp_degree), need_mult_key=True, rot_indices=(), measure_key_sizes=False)
    ct_s = bundle.encrypt(shifted)
    ct_e = bundle.cc.EvalChebyshevFunction(math.exp, ct_s, dom_low - dom_high, 0.0, exp_degree)
    approx_e = bundle.decrypt(ct_e, length=seq_len)

    return SoftmaxFailureDiagnostic(
        block_idx=block_idx,
        head_idx=head_idx,
        context_len=seq_len,
        head_score_range=(float(head_scores.min()), float(head_scores.max())),
        block_score_range=(b_min, b_max),
        exp_domain_used=(dom_low - dom_high, 0.0),
        exp_degree=exp_degree,
        true_shifted_exp_max=float(np.max(true_exp)),
        cheb_exp_max_abs_error=float(np.max(np.abs(approx_e - true_exp))),
        cheb_exp_min_val=float(np.min(approx_e)),
        cheb_exp_max_val=float(np.max(approx_e)),
    )
