"""Verification suite tests (fast mock tests + opt-in slow OpenFHE test)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoConfig, GPTNeoForCausalLM

from fhe.backend import MockBackend
from fhe.parties import Client, Server
from model.build import _load_tokenizer
from model.runtime import build_runtime
from verify.compare import DEFAULT_PROMPTS, verify_prompt, verify_suite
from verify.integrity import ChallengeQueryVerifier, FreivaldsCommitment
from verify.reference_gptneo import NumPyGPTNeo
from verify.trace import trace_layers


@pytest.fixture(scope="module")
def mock_1m_runtime():
    runtime = build_runtime("mock", "roneneldan/TinyStories-1M", include_reference=True)
    assert runtime.reference is not None
    numpy_ref = NumPyGPTNeo.from_state_dict(
        runtime.reference.config, runtime.reference.state_dict()
    )
    return runtime, numpy_ref


def _require_slow_enabled(request: pytest.FixtureRequest) -> None:
    markexpr = str(request.config.getoption("-m") or "")
    env_flag = os.environ.get("RUN_SLOW_TESTS", "").strip().lower() in ("1", "true", "yes")
    if "slow" not in markexpr and not env_flag:
        pytest.skip("slow OpenFHE test skipped; run with `-m slow` or RUN_SLOW_TESTS=1")


def test_numpy_reference_matches_hf_1m():
    model_id = "roneneldan/TinyStories-1M"
    hf = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval()
    tokenizer = _load_tokenizer(model_id)
    numpy_ref = NumPyGPTNeo.from_pretrained(model_id)

    for prompt in DEFAULT_PROMPTS[:3]:
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            hf_logits = hf(input_ids).logits[0].to(torch.float64).numpy()
        np_logits = numpy_ref.forward(input_ids[0].tolist())
        assert np_logits.shape == hf_logits.shape
        assert float(np.max(np.abs(hf_logits - np_logits))) < 1e-4


def test_numpy_reference_matches_hf_3m():
    model_id = "roneneldan/TinyStories-3M"
    hf = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval()
    tokenizer = _load_tokenizer(model_id)
    numpy_ref = NumPyGPTNeo.from_pretrained(model_id)

    input_ids = tokenizer("Once upon a time", return_tensors="pt")["input_ids"]
    with torch.inference_mode():
        hf_logits = hf(input_ids).logits[0].to(torch.float64).numpy()
    np_logits = numpy_ref.forward(input_ids[0].tolist())
    assert float(np.max(np.abs(hf_logits - np_logits))) < 1e-4


def test_numpy_reference_local_window_attention():
    torch.manual_seed(42)
    cfg = GPTNeoConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        max_position_embeddings=16,
        attention_types=[[["global", "local"], 1]],
        window_size=2,
        activation_function="gelu_new",
        attention_dropout=0.0,
        resid_dropout=0.0,
        embed_dropout=0.0,
    )
    hf = GPTNeoForCausalLM(cfg).cpu().eval()
    np_ref = NumPyGPTNeo.from_state_dict(cfg, hf.state_dict())

    ids = torch.tensor([[1, 5, 3, 9, 2, 7]], dtype=torch.long)
    with torch.inference_mode():
        hf_logits = hf(ids).logits[0].to(torch.float64).numpy()
    np_logits = np_ref.forward(ids[0].tolist())
    assert float(np.max(np.abs(hf_logits - np_logits))) < 1e-5


def test_mock_three_way_token_identity_and_certified_margin(mock_1m_runtime):
    runtime, numpy_ref = mock_1m_runtime
    suite = verify_suite(
        "mock",
        "roneneldan/TinyStories-1M",
        prompts=DEFAULT_PROMPTS[:3],
        n_tokens=8,
        runtime=runtime,
        numpy_ref=numpy_ref,
    )
    assert suite.passed is True
    assert suite.n_encrypted_layers == 49
    assert suite.layout_counts == {"A": 48, "B": 1}

    for p in suite.prompts:
        assert p.passed is True
        assert p.tokens_identical_all_three is True
        assert p.hf_sha256 == p.numpy_sha256 == p.encrypted_sha256
        assert p.first_divergence_hf_vs_numpy is None
        assert p.first_divergence_hf_vs_encrypted is None
        assert p.first_divergence_numpy_vs_encrypted is None
        assert p.all_steps_certified is True
        assert p.max_margin_ratio < 0.05
        assert p.max_abs_err_enc_vs_numpy < 1e-3
        assert p.max_abs_err_enc_vs_hf < 1e-3
        assert p.max_abs_err_numpy_vs_hf < 1e-4
        assert p.top5_exact_matches == p.n_tokens
        assert p.encrypted_calls == p.expected_encrypted_calls


def test_layer_trace_mock_1m(mock_1m_runtime):
    runtime, _ = mock_1m_runtime
    assert runtime.reference is not None
    report = trace_layers(runtime.reference, runtime.model, runtime.tokenizer, DEFAULT_PROMPTS[0])
    assert len(report.propagated) == 49
    assert len(report.isolated) == 49
    assert report.propagated[-1].layer == "lm_head"
    assert report.propagated[-1].method == "B"
    assert all(e.method == "A" for e in report.propagated[:-1])
    assert report.max_isolated_err < 1e-4
    assert report.max_propagated_err < 1e-4


def test_perturbed_encrypted_layer_detected():
    runtime = build_runtime("mock", "roneneldan/TinyStories-1M", include_reference=True)
    assert runtime.reference is not None
    numpy_ref = NumPyGPTNeo.from_state_dict(
        runtime.reference.config, runtime.reference.state_dict()
    )

    # First measure the baseline gap on step 0 so our perturbation is guaranteed > gap.
    baseline = verify_prompt(runtime, numpy_ref, DEFAULT_PROMPTS[0], n_tokens=4)
    assert baseline.passed is True
    gap0 = baseline.steps[0].ref_top1_top2_gap
    assert gap0 is not None
    top1_id = baseline.hf_token_ids[0]
    noise_amp = gap0 + 5.0

    # Inject a perturbation > gap into lm_head that suppresses top-1 on the server side.
    orig_linear = runtime.server.linear
    slots = runtime.backend.slots
    target_chunk, target_slot = divmod(top1_id, slots)

    def tampered_linear(name, ct_x):
        outputs = orig_linear(name, ct_x)
        if name == "lm_head":
            corrupted = [ct.copy() for ct in outputs]
            corrupted[target_chunk][target_slot] -= noise_amp
            return corrupted
        return outputs

    runtime.server.linear = tampered_linear  # type: ignore[method-assign]

    tampered = verify_prompt(runtime, numpy_ref, DEFAULT_PROMPTS[0], n_tokens=4)
    assert tampered.passed is False
    assert tampered.all_steps_certified is False
    assert tampered.max_abs_err_enc_vs_numpy > gap0 / 2.0
    assert tampered.tokens_identical_all_three is False
    assert tampered.first_divergence_numpy_vs_encrypted == 0
    assert tampered.encrypted_sha256 != tampered.numpy_sha256
    assert tampered.failure_reasons

    # Layer trace must isolate the fault specifically to lm_head.
    trace = trace_layers(runtime.reference, runtime.model, runtime.tokenizer, DEFAULT_PROMPTS[0])
    iso_by_name = {e.layer: e.max_abs_err for e in trace.isolated}
    assert iso_by_name["lm_head"] > gap0 / 2.0
    assert max(err for name, err in iso_by_name.items() if name != "lm_head") < 1e-4


def test_trace_distinguishes_isolated_vs_propagated_mid_layer_fault():
    runtime = build_runtime("mock", "roneneldan/TinyStories-1M", include_reference=True)
    assert runtime.reference is not None
    target_layer = "transformer.h.2.mlp.c_proj"
    orig_linear = runtime.server.linear
    # Zero-mean non-constant perturbation so downstream LayerNorm does not cancel it.
    rng = np.random.default_rng(2026)
    delta = rng.standard_normal(runtime.backend.slots) * 0.5

    def tampered_linear(name, ct_x):
        outputs = orig_linear(name, ct_x)
        if name == target_layer:
            return [ct + delta for ct in outputs]
        return outputs

    runtime.server.linear = tampered_linear  # type: ignore[method-assign]
    trace = trace_layers(runtime.reference, runtime.model, runtime.tokenizer, DEFAULT_PROMPTS[0])
    iso = {e.layer: e.max_abs_err for e in trace.isolated}
    prop = {e.layer: e.max_abs_err for e in trace.propagated}

    assert iso[target_layer] > 0.1
    assert max(err for name, err in iso.items() if name != target_layer) < 1e-4
    assert prop["lm_head"] > 1e-2


def test_freivalds_commitment_accepts_honest_and_rejects_tampered():
    rng = np.random.default_rng(7)
    W = rng.standard_normal((128, 64)) * 0.1
    b = rng.standard_normal(128) * 0.1
    x = rng.standard_normal(64) * 0.5

    backend, keys = MockBackend.create()
    server = Server(backend)
    client = Client(backend, keys)
    spec = server.register_linear("test_layer", W, b)
    commitment = FreivaldsCommitment.from_layer(W, b, k=8, seed=99)

    honest_y = client.encrypted_linear(server, spec, x)
    ok = commitment.verify(x, honest_y, tol=1e-4)
    assert ok.passed is True
    assert ok.max_residual < 1e-10

    # Tamper a single logit by 0.05 -> detected.
    tampered_y = honest_y.copy()
    tampered_y[17] += 0.05
    bad = commitment.verify(x, tampered_y, tol=1e-4)
    assert bad.passed is False
    assert bad.max_residual > 1e-4

    # Zeroed response -> detected.
    zero_bad = commitment.verify(x, np.zeros_like(honest_y), tol=1e-4)
    assert zero_bad.passed is False


def test_challenge_query_verifier_accepts_honest_and_rejects_tampered():
    rng = np.random.default_rng(11)
    W = rng.standard_normal((64, 64)) * 0.1
    b = rng.standard_normal(64) * 0.1

    backend, keys = MockBackend.create()
    honest_server = Server(backend)
    client = Client(backend, keys)
    spec = honest_server.register_linear("proj", W, b)
    verifier = ChallengeQueryVerifier.from_layer(W, b, seed=5)

    assert verifier.probe(client, honest_server, spec, tol=1e-4).passed is True

    class MaliciousServer(Server):
        def linear(self, name, ct_x):
            return [ct * 0.95 for ct in super().linear(name, ct_x)]

    evil_server = MaliciousServer(backend)
    evil_spec = evil_server.register_linear("proj", W, b)
    res = verifier.probe(client, evil_server, evil_spec, tol=1e-4)
    assert res.passed is False
    assert res.max_residual > 1e-4


def test_cli_verify_mock_1m(tmp_path: Path):
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify.py"
    spec = importlib.util.spec_from_file_location("verify_cli", script_path)
    assert spec is not None and spec.loader is not None
    verify_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify_cli)

    out_prefix = tmp_path / "verification_mock_1M"
    rc = verify_cli.main([
        "--backend", "mock",
        "--model", "roneneldan/TinyStories-1M",
        "--tokens", "4",
        "--max-prompts", "1",
        "--out", str(out_prefix),
    ])
    assert rc == 0
    md_path = out_prefix.with_suffix(".md")
    json_path = out_prefix.with_suffix(".json")
    assert md_path.exists() and json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["overall_passed"] is True
    assert data["suite"]["passed"] is True
    assert data["trace_passed"] is True
    assert len(data["trace"]["propagated"]) == 49


@pytest.mark.slow
def test_openfhe_end_to_end_1m(request: pytest.FixtureRequest):
    _require_slow_enabled(request)
    suite = verify_suite(
        "openfhe",
        "roneneldan/TinyStories-1M",
        prompts=(DEFAULT_PROMPTS[0],),
        n_tokens=3,
    )
    assert suite.passed is True
    p = suite.prompts[0]
    assert p.tokens_identical_all_three is True
    assert p.hf_sha256 == p.numpy_sha256 == p.encrypted_sha256
    assert p.all_steps_certified is True
    assert p.max_abs_err_enc_vs_numpy < 1e-3
