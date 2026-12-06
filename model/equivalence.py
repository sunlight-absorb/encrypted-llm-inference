from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass
class PromptMismatch:
    position: int
    reference_token_id: int
    encrypted_token_id: int
    reference_top2_gap: float
    accepted_near_tie: bool


@dataclass
class TokenMismatch:
    position: int
    reference_token_id: int
    encrypted_token_id: int
    reference_top2_gap: float
    same_prefix: bool
    accepted_near_tie: bool


@dataclass
class ComparisonReport:
    prompt: str
    prompt_token_ids: list[int]
    reference_token_ids: list[int]
    encrypted_token_ids: list[int]
    prompt_max_abs_logit_error: float
    decode_max_abs_logit_error: float | None
    prompt_top1_matches: int
    prompt_positions: int
    greedy_token_matches: int
    prompt_mismatches: list[PromptMismatch]
    greedy_tokens_compared: int
    token_mismatches: list[TokenMismatch]
    encrypted_prefill_seconds: float
    encrypted_decode_seconds_per_token: list[float]
    passed: bool


def _max_error(reference_logits: torch.Tensor, encrypted_logits: torch.Tensor) -> float:
    if not (torch.isfinite(reference_logits).all() and torch.isfinite(encrypted_logits).all()):
        return float("inf")
    return (reference_logits - encrypted_logits).abs().max().item()


def compare_prompt(reference, encrypted, tokenizer, prompt: str, n_tokens: int) -> ComparisonReport:
    if n_tokens < 0:
        raise ValueError("n_tokens must be non-negative")
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].cpu()
    if input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("prompt must tokenize to one non-empty sequence")
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).cpu()

    with torch.inference_mode():
        reference_output = reference(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        start = perf_counter()
        encrypted_output = encrypted(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        prefill_seconds = perf_counter() - start

        reference_logits = reference_output.logits
        encrypted_logits = encrypted_output.logits
        prompt_error = _max_error(reference_logits, encrypted_logits)
        finite_positions = torch.isfinite(reference_logits).all(dim=-1) & torch.isfinite(encrypted_logits).all(dim=-1)
        prompt_matches = ((reference_logits.argmax(dim=-1) == encrypted_logits.argmax(dim=-1)) & finite_positions).sum().item()
        prompt_mismatches = []
        for position in range(input_ids.shape[1]):
            reference_position = reference_logits[0, position]
            encrypted_position = encrypted_logits[0, position]
            reference_id = reference_position.argmax().item()
            encrypted_id = encrypted_position.argmax().item()
            if reference_id != encrypted_id:
                finite = bool(finite_positions[0, position].item())
                if torch.isfinite(reference_position).all() and reference_position.numel() >= 2:
                    top2 = reference_position.topk(2).values
                    gap = (top2[0] - top2[1]).item()
                else:
                    gap = float("inf")
                prompt_mismatches.append(PromptMismatch(
                    position=position,
                    reference_token_id=reference_id,
                    encrypted_token_id=encrypted_id,
                    reference_top2_gap=gap,
                    accepted_near_tie=finite and gap < 1e-3,
                ))
        reference_cache = reference_output.past_key_values
        encrypted_cache = encrypted_output.past_key_values
        reference_next = reference_logits[:, -1, :]
        encrypted_next = encrypted_logits[:, -1, :]
        reference_tokens = []
        encrypted_tokens = []
        mismatches = []
        decode_times = []
        decode_error = None
        same_prefix = True
        all_finite = bool(finite_positions.all().item())
        token_matches = 0
        tokens_compared = 0

        for position in range(n_tokens):
            finite = bool((torch.isfinite(reference_next).all() & torch.isfinite(encrypted_next).all()).item())
            all_finite = all_finite and finite
            if position and same_prefix:
                error = _max_error(reference_next, encrypted_next)
                decode_error = error if decode_error is None else max(decode_error, error)
            reference_token = reference_next.argmax(dim=-1, keepdim=True)
            encrypted_token = encrypted_next.argmax(dim=-1, keepdim=True)
            reference_id = reference_token.item()
            encrypted_id = encrypted_token.item()
            reference_tokens.append(reference_id)
            encrypted_tokens.append(encrypted_id)
            if same_prefix and finite:
                tokens_compared += 1
                token_matches += reference_id == encrypted_id
            # Once histories differ, later predictions answer different questions.
            if same_prefix and reference_id != encrypted_id:
                if torch.isfinite(reference_next).all() and reference_next.shape[-1] >= 2:
                    top2 = reference_next.topk(2, dim=-1).values
                    gap = (top2[0, 0] - top2[0, 1]).item()
                else:
                    gap = float("inf")
                mismatches.append(TokenMismatch(
                    position=position,
                    reference_token_id=reference_id,
                    encrypted_token_id=encrypted_id,
                    reference_top2_gap=gap,
                    same_prefix=same_prefix,
                    accepted_near_tie=same_prefix and finite and gap < 1e-3,
                ))
                same_prefix = False

            if position + 1 < n_tokens:
                attention_mask = torch.cat((attention_mask, attention_mask.new_ones((1, 1))), dim=-1)
                reference_output = reference(input_ids=reference_token, attention_mask=attention_mask, past_key_values=reference_cache, use_cache=True)
                start = perf_counter()
                encrypted_output = encrypted(input_ids=encrypted_token, attention_mask=attention_mask, past_key_values=encrypted_cache, use_cache=True)
                decode_times.append(perf_counter() - start)
                reference_cache = reference_output.past_key_values
                encrypted_cache = encrypted_output.past_key_values
                reference_next = reference_output.logits[:, -1, :]
                encrypted_next = encrypted_output.logits[:, -1, :]

    passed = (
        all_finite
        and prompt_error < 1e-3
        and (decode_error is None or decode_error < 1e-3)
        and all(mismatch.accepted_near_tie for mismatch in prompt_mismatches)
        and all(mismatch.accepted_near_tie for mismatch in mismatches)
    )
    return ComparisonReport(
        prompt=prompt,
        prompt_token_ids=input_ids[0].tolist(),
        reference_token_ids=reference_tokens,
        encrypted_token_ids=encrypted_tokens,
        prompt_max_abs_logit_error=prompt_error,
        decode_max_abs_logit_error=decode_error,
        prompt_top1_matches=prompt_matches,
        prompt_positions=input_ids.shape[1],
        prompt_mismatches=prompt_mismatches,
        greedy_token_matches=token_matches,
        greedy_tokens_compared=tokens_compared,
        token_mismatches=mismatches,
        encrypted_prefill_seconds=prefill_seconds,
        encrypted_decode_seconds_per_token=decode_times,
        passed=passed,
    )
