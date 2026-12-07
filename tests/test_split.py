import pytest
import torch
from torch import nn

from model.encrypted_linear import EncryptedLinear
from model.runtime import build_runtime
from model.split import (
    ALL_ROLES,
    ATTENTION_ROLES,
    FusedEncryptedLinear,
    MLP_ROLES,
    ROLES,
    classify_linear,
    count_blocks,
    parse_split_policy,
)
from model.streaming import stream_tokens


MODEL_ID = "roneneldan/TinyStories-1M"
PROMPT = "Once upon a time"


def _synthetic_gpt_neo_names(num_blocks: int = 8) -> list[str]:
    names = []
    for block in range(num_blocks):
        names.extend([
            f"transformer.h.{block}.attn.attention.k_proj",
            f"transformer.h.{block}.attn.attention.v_proj",
            f"transformer.h.{block}.attn.attention.q_proj",
            f"transformer.h.{block}.attn.attention.out_proj",
            f"transformer.h.{block}.mlp.c_fc",
            f"transformer.h.{block}.mlp.c_proj",
        ])
    names.append("lm_head")
    return names


def test_classify_linear_and_count_blocks_without_model():
    names = _synthetic_gpt_neo_names(8)
    assert count_blocks(names) == 8

    by_role = {role: [] for role in ROLES}
    for name in names:
        info = classify_linear(name)
        by_role[info.role].append(info.block_index)

    for role in ("q", "k", "v", "attn_out", "mlp_in", "mlp_out"):
        assert by_role[role] == list(range(8))
    assert by_role["lm_head"] == [None]

    with pytest.raises(ValueError):
        classify_linear("transformer.h.0.ln_1")
    with pytest.raises(ValueError):
        classify_linear("model.layers.0.self_attn.q_proj")


@pytest.mark.parametrize(
    ("spec", "expected_count", "expected_roles"),
    [
        ("all", 49, ALL_ROLES),
        ("none", 0, frozenset()),
        ("attention", 32, ATTENTION_ROLES),
        ("mlp", 16, MLP_ROLES),
        ("lm_head", 1, frozenset({"lm_head"})),
        ("no_lm_head", 48, ALL_ROLES - {"lm_head"}),
        ("first:2", 12, ALL_ROLES - {"lm_head"}),
        ("last:2", 12, ALL_ROLES - {"lm_head"}),
        ("first:0", 0, ALL_ROLES - {"lm_head"}),
        ("last:0", 0, ALL_ROLES - {"lm_head"}),
        ("q,k,v", 24, frozenset({"q", "k", "v"})),
        ("q,lm_head", 9, frozenset({"q", "lm_head"})),
        ("mlp_in,attn_out", 16, frozenset({"mlp_in", "attn_out"})),
    ],
)
def test_policy_presets_and_custom_roles_without_model(spec, expected_count, expected_roles):
    names = _synthetic_gpt_neo_names(8)
    policy = parse_split_policy(spec)
    assert policy.roles == expected_roles
    assert policy.fuse_qkv is False

    selected = [name for name in names if policy.should_encrypt(name, num_blocks=8)]
    assert len(selected) == expected_count

    if spec == "first:2":
        assert {classify_linear(n).block_index for n in selected} == {0, 1}
        assert "lm_head" not in selected
    elif spec == "last:2":
        assert {classify_linear(n).block_index for n in selected} == {6, 7}
        assert "lm_head" not in selected


def test_policy_validation_and_fuse_option():
    policy = parse_split_policy("all+fuse_qkv")
    assert policy.name == "all"
    assert policy.fuse_qkv is True
    assert policy.label == "all+fuse_qkv"
    assert policy.with_fuse_qkv(False).label == "all"
    assert parse_split_policy(policy, fuse_qkv=None).fuse_qkv is True
    assert parse_split_policy("attention", fuse_qkv=True).label == "attention+fuse_qkv"

    with pytest.raises(ValueError):
        parse_split_policy("last:2").should_encrypt("transformer.h.0.mlp.c_fc")

    for bad in ("", "unknown", "first:-1", "first:abc", "q,", "+fuse_qkv"):
        with pytest.raises(ValueError):
            parse_split_policy(bad)


def test_classify_every_tinystories_linear_and_none_policy():
    runtime = build_runtime("mock", MODEL_ID, include_reference=True, split="none")
    ref_linears = [name for name, mod in runtime.reference.named_modules() if isinstance(mod, nn.Linear)]
    assert len(ref_linears) == 49
    assert count_blocks(ref_linears) == 8

    role_counts = {role: 0 for role in ROLES}
    for name in ref_linears:
        info = classify_linear(name)
        role_counts[info.role] += 1
    assert role_counts == {
        "q": 8,
        "k": 8,
        "v": 8,
        "attn_out": 8,
        "mlp_in": 8,
        "mlp_out": 8,
        "lm_head": 1,
    }

    encrypted_modules = [m for m in runtime.model.modules() if isinstance(m, EncryptedLinear)]
    plaintext_linears = [m for m in runtime.model.modules() if isinstance(m, nn.Linear)]
    assert len(encrypted_modules) == 0
    assert len(plaintext_linears) == 49
    assert len(runtime.server.layers) == 0

    ref_ids = [s.token_id for s in stream_tokens(runtime.reference, runtime.tokenizer, PROMPT, 4)]
    none_ids = [s.token_id for s in stream_tokens(runtime.model, runtime.tokenizer, PROMPT, 4)]
    assert none_ids == ref_ids
    assert runtime.backend.counters["encrypt"] == 0
    assert runtime.server.stats["round_trips"] == 0


@pytest.mark.parametrize(
    ("split", "expected_encrypted"),
    [
        ("attention", 32),
        ("mlp", 16),
        ("lm_head", 1),
        ("no_lm_head", 48),
        ("first:2", 12),
        ("last:2", 12),
        ("q,lm_head", 9),
    ],
)
def test_split_policies_replace_exact_subset_and_match_tokens(split, expected_encrypted):
    runtime = build_runtime("mock", MODEL_ID, include_reference=True, split=split)
    encrypted_names = {n for n, m in runtime.model.named_modules() if isinstance(m, EncryptedLinear)}
    plaintext_names = {n for n, m in runtime.model.named_modules() if isinstance(m, nn.Linear)}

    assert len(encrypted_names) == expected_encrypted
    assert len(plaintext_names) == 49 - expected_encrypted
    assert set(runtime.server.layers) == encrypted_names

    ref_ids = [s.token_id for s in stream_tokens(runtime.reference, runtime.tokenizer, PROMPT, 3)]
    split_ids = [s.token_id for s in stream_tokens(runtime.model, runtime.tokenizer, PROMPT, 3)]
    assert split_ids == ref_ids

    # 4 prompt tokens + 2 cached decode tokens = 6 positions per block layer;
    # lm_head projects only the last position, so it runs once per generated token.
    lm_head_calls = 3 if "lm_head" in encrypted_names else 0
    expected_calls = (expected_encrypted - bool(lm_head_calls)) * 6 + lm_head_calls
    assert runtime.backend.counters["encrypt"] == expected_calls
    assert runtime.server.stats["round_trips"] == expected_calls


def test_fused_qkv_matches_unfused_and_reduces_encryptions_and_round_trips():
    unfused = build_runtime("mock", MODEL_ID, include_reference=True, split="all", fuse_qkv=False)
    fused = build_runtime("mock", MODEL_ID, include_reference=False, split="all", fuse_qkv=True)

    fused_modules = [m for m in fused.model.modules() if isinstance(m, FusedEncryptedLinear)]
    all_encrypted = [m for m in fused.model.modules() if isinstance(m, EncryptedLinear)]
    assert len(fused_modules) == 24
    assert len(all_encrypted) == 49

    ref_ids = [s.token_id for s in stream_tokens(unfused.reference, unfused.tokenizer, PROMPT, 5)]
    unfused_ids = [s.token_id for s in stream_tokens(unfused.model, unfused.tokenizer, PROMPT, 5)]
    fused_ids = [s.token_id for s in stream_tokens(fused.model, fused.tokenizer, PROMPT, 5)]
    assert unfused_ids == ref_ids
    assert fused_ids == unfused_ids

    # 4 prompt tokens + 4 cached decode tokens = 8 positions for the 48 block layers;
    # lm_head runs once per generated token (5). Fused QKV saves 2 of 6 block calls -> 32 per position.
    assert unfused.backend.counters["encrypt"] == 48 * 8 + 5
    assert fused.backend.counters["encrypt"] == 32 * 8 + 5
    assert fused.backend.counters["encrypt"] < unfused.backend.counters["encrypt"]

    assert unfused.server.stats["round_trips"] == 48 * 8 + 5
    assert fused.server.stats["round_trips"] == 32 * 8 + 5
    assert fused.server.stats["layer_calls"] == unfused.server.stats["layer_calls"] == 48 * 8 + 5
    assert fused.backend.counters["rotate"] == unfused.backend.counters["rotate"]
    assert fused.backend.counters["mul_plain"] == unfused.backend.counters["mul_plain"]
    assert fused.backend.counters["decrypt"] == unfused.backend.counters["decrypt"]

    # Ensure no dangling cached input tensor remains after forward finishes.
    for mod in fused_modules:
        assert mod.group._cached_input is None
        assert not mod.group._pending


def test_partial_qkv_fusion_and_logit_equality():
    unfused = build_runtime("mock", MODEL_ID, include_reference=False, split="q,k", fuse_qkv=False)
    fused = build_runtime("mock", MODEL_ID, include_reference=False, split="q,k", fuse_qkv=True)

    inputs = unfused.tokenizer(PROMPT, return_tensors="pt")
    with torch.inference_mode():
        logits_unfused = unfused.model(**inputs).logits
        logits_fused = fused.model(**inputs).logits

    torch.testing.assert_close(logits_fused, logits_unfused, rtol=0, atol=1e-6)
    # 4 positions * 8 blocks: unfused does 16 calls/pos = 64; fused Q+K does 8 round trips/pos = 32.
    assert unfused.backend.counters["encrypt"] == 64
    assert fused.backend.counters["encrypt"] == 32
    assert fused.server.stats["round_trips"] == 32
    assert fused.server.stats["layer_calls"] == 64
