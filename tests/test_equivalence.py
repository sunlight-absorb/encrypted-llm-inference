from types import SimpleNamespace

import pytest
import torch

from model.equivalence import compare_prompt


@pytest.mark.parametrize(('gap', 'passes'), [(0.0004, True), (0.0012, False)])
def test_first_divergence_decides_tie_on_shared_prefix(gap, passes):
    def model(shift):
        # Token 2 starts the prompt. After the first choice, each branch repeats
        # its own token. Only the shared prompt can measure numerical agreement.
        table = torch.tensor([[1., 0., -1.], [0., 1., -1.], [gap - shift, shift, -1.]])

        def forward(input_ids, **kwargs):
            return SimpleNamespace(logits=table[input_ids], past_key_values=None)

        return forward

    def tokenize(prompt, **kwargs):
        return {'input_ids': torch.tensor([[2]])}

    report = compare_prompt(model(0.), model(0.0008), tokenize, 'start', 3)
    assert report.reference_token_ids == [0, 0, 0]
    assert report.encrypted_token_ids == [1, 1, 1]
    assert report.prompt_max_abs_logit_error < 1e-3
    assert report.greedy_tokens_compared == 1 and report.greedy_token_matches == 0
    assert report.decode_max_abs_logit_error is None
    mismatch, = report.token_mismatches
    assert mismatch.position == 0 and mismatch.reference_top2_gap == pytest.approx(gap)
    assert mismatch.accepted_near_tie is passes
    assert report.passed is passes
