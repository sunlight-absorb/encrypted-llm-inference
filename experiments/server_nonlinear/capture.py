"""Load TinyStories-1M, capture real activations, and verify greedy next-token stability."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from model.build import _load_tokenizer


MODEL_ID = "roneneldan/TinyStories-1M"
SHORT_PROMPT = "Once upon a time"
LONG_PROMPT = (
    "Once upon a time, there was a little girl named Lily. She loved to play outside "
    "in the sunshine with her small brown dog. Every morning they walked down the path "
    "to the park near the big green tree where the birds sang happy songs all day long. "
    "One day Lily found a shiny red ball under the bench and threw it high into the blue sky."
)


@dataclass(frozen=True)
class TokenCheck:
    plaintext_token_id: int
    plaintext_token: str
    plaintext_top2_margin: float
    substituted_token_id: int
    substituted_token: str
    greedy_match: bool
    max_abs_logit_diff: float


@dataclass(frozen=True)
class CapturedBlock:
    block_idx: int
    position: int
    ln1_in: np.ndarray
    ln1_out: np.ndarray
    ln1_weight: np.ndarray
    ln1_bias: np.ndarray
    ln1_eps: float
    ln2_in: np.ndarray
    ln2_out: np.ndarray
    ln2_weight: np.ndarray
    ln2_bias: np.ndarray
    ln2_eps: float
    mlp_in: np.ndarray
    mlp_out: np.ndarray
    gelu_in: np.ndarray
    gelu_out: np.ndarray
    c_fc_weight: np.ndarray
    c_fc_bias: np.ndarray
    c_proj_weight: np.ndarray
    c_proj_bias: np.ndarray
    # Per-head tensors for all tokens in the prompt: shape (num_heads, T, head_dim)
    q_heads: np.ndarray
    k_heads: np.ndarray
    v_heads: np.ndarray


def load_tinystories_1m():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).cpu().eval()
    tokenizer = _load_tokenizer(MODEL_ID)
    return model, tokenizer


def tokenize_prefix(tokenizer, text: str, max_tokens: int | None = None) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    if max_tokens is not None:
        if ids.shape[1] < max_tokens:
            raise ValueError(f"prompt has only {ids.shape[1]} tokens, need {max_tokens}")
        ids = ids[:, :max_tokens]
    return ids


def capture_block(model, input_ids: torch.Tensor, block_idx: int = 0, position: int = -1) -> CapturedBlock:
    """Run one plaintext forward pass and capture inputs/outputs/weights for one block."""
    block = model.transformer.h[block_idx]
    seq_len = input_ids.shape[1]
    pos = seq_len + position if position < 0 else position
    captured = {}

    def save_io(name):
        def hook(_mod, inp, out):
            captured[f"{name}_in"] = inp[0].detach().cpu().to(torch.float64).numpy()
            captured[f"{name}_out"] = out.detach().cpu().to(torch.float64).numpy()
        return hook

    hooks = [
        block.ln_1.register_forward_hook(save_io("ln1")),
        block.ln_2.register_forward_hook(save_io("ln2")),
        block.mlp.register_forward_hook(save_io("mlp")),
        block.mlp.act.register_forward_hook(save_io("gelu")),
        block.attn.attention.q_proj.register_forward_hook(save_io("q")),
        block.attn.attention.k_proj.register_forward_hook(save_io("k")),
        block.attn.attention.v_proj.register_forward_hook(save_io("v")),
    ]
    try:
        with torch.no_grad():
            model(input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    n_heads = model.config.num_heads
    head_dim = model.config.hidden_size // n_heads
    q_heads = captured["q_out"][0].reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    k_heads = captured["k_out"][0].reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    v_heads = captured["v_out"][0].reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)

    return CapturedBlock(
        block_idx=block_idx,
        position=pos,
        ln1_in=captured["ln1_in"][0, pos],
        ln1_out=captured["ln1_out"][0, pos],
        ln1_weight=block.ln_1.weight.detach().cpu().to(torch.float64).numpy(),
        ln1_bias=block.ln_1.bias.detach().cpu().to(torch.float64).numpy(),
        ln1_eps=float(block.ln_1.eps),
        ln2_in=captured["ln2_in"][0, pos],
        ln2_out=captured["ln2_out"][0, pos],
        ln2_weight=block.ln_2.weight.detach().cpu().to(torch.float64).numpy(),
        ln2_bias=block.ln_2.bias.detach().cpu().to(torch.float64).numpy(),
        ln2_eps=float(block.ln_2.eps),
        mlp_in=captured["mlp_in"][0, pos],
        mlp_out=captured["mlp_out"][0, pos],
        gelu_in=captured["gelu_in"][0, pos],
        gelu_out=captured["gelu_out"][0, pos],
        c_fc_weight=block.mlp.c_fc.weight.detach().cpu().to(torch.float64).numpy(),
        c_fc_bias=block.mlp.c_fc.bias.detach().cpu().to(torch.float64).numpy(),
        c_proj_weight=block.mlp.c_proj.weight.detach().cpu().to(torch.float64).numpy(),
        c_proj_bias=block.mlp.c_proj.bias.detach().cpu().to(torch.float64).numpy(),
        q_heads=q_heads,
        k_heads=k_heads,
        v_heads=v_heads,
    )


def capture_global_ranges(model, input_ids: torch.Tensor) -> dict[str, dict]:
    """Measure observed GELU input, LayerNorm variance, and attention score ranges across all blocks."""
    gelu_min, gelu_max = float("inf"), float("-inf")
    ln_var_min, ln_var_max = float("inf"), float("-inf")
    block_ln_vars = {}
    block_score_ranges = {}
    q_all, k_all = {}, {}
    hooks = []

    for i, blk in enumerate(model.transformer.h):
        def gelu_hook(_m, inp, _out):
            nonlocal gelu_min, gelu_max
            x = inp[0].detach().numpy()
            gelu_min = min(gelu_min, float(x.min()))
            gelu_max = max(gelu_max, float(x.max()))

        def make_ln_hook(label):
            def ln_hook(_m, inp, _out):
                nonlocal ln_var_min, ln_var_max
                v = inp[0].detach().to(torch.float64).numpy().var(axis=-1)
                vmin, vmax = float(v.min()), float(v.max())
                ln_var_min = min(ln_var_min, vmin)
                ln_var_max = max(ln_var_max, vmax)
                block_ln_vars[label] = (vmin, vmax)
            return ln_hook

        hooks.append(blk.mlp.act.register_forward_hook(gelu_hook))
        hooks.append(blk.ln_1.register_forward_hook(make_ln_hook(f"h.{i}.ln_1")))
        hooks.append(blk.ln_2.register_forward_hook(make_ln_hook(f"h.{i}.ln_2")))
        hooks.append(blk.attn.attention.q_proj.register_forward_hook(lambda _m, _i, out, i=i: q_all.__setitem__(i, out.detach())))
        hooks.append(blk.attn.attention.k_proj.register_forward_hook(lambda _m, _i, out, i=i: k_all.__setitem__(i, out.detach())))

    try:
        with torch.no_grad():
            model(input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    seq_len = input_ids.shape[1]
    n_heads = model.config.num_heads
    head_dim = model.config.hidden_size // n_heads
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    for i in range(len(model.transformer.h)):
        q = q_all[i].view(1, seq_len, n_heads, head_dim).transpose(1, 2)
        k = k_all[i].view(1, seq_len, n_heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2))[0]
        valid = scores[:, causal]
        block_score_ranges[i] = (float(valid.min()), float(valid.max()))

    return {
        "gelu_input": (gelu_min, gelu_max),
        "ln_var_global": (ln_var_min, ln_var_max),
        "ln_var_per_layer": block_ln_vars,
        "attn_scores_per_block": block_score_ranges,
    }


def check_module_substitution(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    module,
    position: int,
    replacement: np.ndarray,
) -> TokenCheck:
    """Substitute one position of a module's output and check greedy next-token agreement."""
    seq_len = input_ids.shape[1]
    pos = seq_len + position if position < 0 else position

    with torch.no_grad():
        ref_logits = model(input_ids, use_cache=False).logits[0, -1].detach().cpu().to(torch.float64)

    def hook(_mod, _inp, out):
        patched = out.clone()
        patched[0, pos] = torch.from_numpy(np.asarray(replacement, dtype=np.float64)).to(
            device=out.device, dtype=out.dtype
        )
        return patched

    handle = module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            sub_logits = model(input_ids, use_cache=False).logits[0, -1].detach().cpu().to(torch.float64)
    finally:
        handle.remove()

    return _summarize_logits(tokenizer, ref_logits, sub_logits)


def check_attention_head_substitution(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    block_idx: int,
    head_idx: int,
    position: int,
    *,
    scores_replacement: np.ndarray | None = None,
    probs_replacement: np.ndarray | None = None,
) -> TokenCheck:
    """Substitute one head's raw scores or softmax probabilities at one position."""
    if (scores_replacement is None) == (probs_replacement is None):
        raise ValueError("Provide exactly one of scores_replacement or probs_replacement")

    seq_len = input_ids.shape[1]
    pos = seq_len + position if position < 0 else position
    attn = model.transformer.h[block_idx].attn.attention

    with torch.no_grad():
        ref_logits = model(input_ids, use_cache=False).logits[0, -1].detach().cpu().to(torch.float64)

    orig_attn = attn._attn

    def patched_attn(query, key, value, attention_mask=None):
        query_f = query.to(torch.float32)
        key_f = key.to(torch.float32)
        attn_weights = torch.matmul(query_f, key_f.transpose(-1, -2))
        if scores_replacement is not None:
            attn_weights = attn_weights.clone()
            attn_weights[0, head_idx, pos, : len(scores_replacement)] = torch.from_numpy(
                np.asarray(scores_replacement, dtype=np.float32)
            ).to(attn_weights.device)

        query_length, key_length = query_f.size(-2), key_f.size(-2)
        causal_mask = attn.bias[:, :, key_length - query_length : key_length, :key_length]
        mask_value = torch.tensor(torch.finfo(attn_weights.dtype).min, dtype=attn_weights.dtype, device=attn_weights.device)
        attn_weights = torch.where(causal_mask, attn_weights, mask_value)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        if probs_replacement is not None:
            attn_weights = attn_weights.clone()
            attn_weights[0, head_idx, pos, : len(probs_replacement)] = torch.from_numpy(
                np.asarray(probs_replacement, dtype=np.float32)
            ).to(attn_weights.device)

        attn_weights = attn_weights.to(value.dtype)
        attn_weights = attn.attn_dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, value)
        return attn_output, attn_weights

    attn._attn = patched_attn
    try:
        with torch.no_grad():
            sub_logits = model(input_ids, use_cache=False).logits[0, -1].detach().cpu().to(torch.float64)
    finally:
        attn._attn = orig_attn

    return _summarize_logits(tokenizer, ref_logits, sub_logits)


def _summarize_logits(tokenizer, ref_logits: torch.Tensor, sub_logits: torch.Tensor) -> TokenCheck:
    top2 = torch.topk(ref_logits, 2)
    ref_id = int(top2.indices[0].item())
    margin = float((top2.values[0] - top2.values[1]).item())
    sub_id = int(torch.argmax(sub_logits).item())
    max_diff = float(torch.max(torch.abs(ref_logits - sub_logits)).item())
    return TokenCheck(
        plaintext_token_id=ref_id,
        plaintext_token=tokenizer.decode([ref_id]),
        plaintext_top2_margin=margin,
        substituted_token_id=sub_id,
        substituted_token=tokenizer.decode([sub_id]),
        greedy_match=(ref_id == sub_id),
        max_abs_logit_diff=max_diff,
    )
