"""Load independent reference and encrypted versions of a causal language model."""

from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

from .encrypted_linear import EncryptedLinear


_TINYSTORIES_TOKENIZER = "EleutherAI/gpt-neo-125M"


def _load_tokenizer(model_id):
    if str(model_id).startswith("roneneldan/TinyStories-"):
        files = (
            cached_file(
                model_id,
                filename,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )
            for filename in ("tokenizer.json", "vocab.json")
        )
        if not any(files):
            return AutoTokenizer.from_pretrained(_TINYSTORIES_TOKENIZER)
    return AutoTokenizer.from_pretrained(model_id)


def build_models(model_id, client, server, *, include_reference=True):
    reference = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval() if include_reference else None
    encrypted = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval()
    tokenizer = _load_tokenizer(model_id)

    replacements = {}
    for name, module in list(encrypted.named_modules(remove_duplicate=False)):
        if not isinstance(module, nn.Linear):
            continue
        if id(module) not in replacements:
            weight = module.weight.detach().cpu().numpy()
            bias = None if module.bias is None else module.bias.detach().cpu().numpy()
            spec = server.register_linear(name, weight, bias)
            replacements[id(module)] = EncryptedLinear(spec, client, server).eval()
        parent_name, _, child_name = name.rpartition(".")
        parent = encrypted.get_submodule(parent_name) if parent_name else encrypted
        setattr(parent, child_name, replacements[id(module)])

    return reference, encrypted, tokenizer
