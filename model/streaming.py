"""Greedy, cached token generation shared by the demo and measurements."""

from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass(frozen=True)
class TokenStep:
    index: int
    token_id: int
    text: str
    seconds: float


def stream_tokens(model, tokenizer, prompt: str, max_new_tokens: int):
    """Yield exactly up to max_new_tokens greedy steps with a fresh KV cache.

    Special tokens are counted as steps but omitted from the displayed text.
    Incomplete UTF-8 sequences are held until they can be decoded, or the last
    step, so a byte-level tokenizer does not emit premature replacement chars.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if max_new_tokens == 0:
        return

    start = perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].cpu()
    if input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("prompt must tokenize to one non-empty sequence")
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).cpu()
    cache = None
    token_ids = []
    emitted = ""

    for index in range(1, max_new_tokens + 1):
        with torch.inference_mode():
            output = model(input_ids=input_ids, attention_mask=attention_mask,
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            if cache is None and index < max_new_tokens:
                raise RuntimeError("model did not return a KV cache")
            input_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(input_ids.item())
        token_ids.append(token_id)
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        stable = decoded if index == max_new_tokens else decoded.rstrip("\ufffd")
        if not stable.startswith(emitted):
            raise ValueError("tokenizer revised previously emitted text")
        text = stable[len(emitted):]
        emitted = stable
        seconds = perf_counter() - start
        yield TokenStep(index, token_id, text, seconds)
        start = perf_counter()
        if index < max_new_tokens:
            attention_mask = torch.cat((attention_mask, attention_mask.new_ones((1, 1))), dim=1)
