"""Load independent reference and encrypted versions of a causal language model."""

from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

from .encrypted_linear import EncryptedLinear
from .split import (
    FusedEncryptedLinear,
    FusedLinearGroup,
    QKV_ORDER,
    classify_linear,
    count_blocks,
    parse_split_policy,
)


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


def build_models(model_id, client, server, *, include_reference=True, split=None, fuse_qkv=None):
    policy = parse_split_policy(split, fuse_qkv=fuse_qkv)
    reference = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval() if include_reference else None
    encrypted = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval()
    tokenizer = _load_tokenizer(model_id)

    linears = [
        (name, module)
        for name, module in encrypted.named_modules(remove_duplicate=False)
        if isinstance(module, nn.Linear)
    ]
    num_blocks = count_blocks(name for name, _ in linears)
    selected = [
        (name, module)
        for name, module in linears
        if policy.should_encrypt(name, num_blocks=num_blocks)
    ]

    specs_by_id = {}
    selected_specs = []
    for name, module in selected:
        if id(module) not in specs_by_id:
            weight = module.weight.detach().cpu().numpy()
            bias = None if module.bias is None else module.bias.detach().cpu().numpy()
            specs_by_id[id(module)] = server.register_linear(name, weight, bias)
        selected_specs.append((name, module, specs_by_id[id(module)]))

    fused_replacements = {}
    if policy.fuse_qkv:
        qkv_by_block: dict[int, dict[str, tuple[str, object]]] = {}
        for name, _, spec in selected_specs:
            info = classify_linear(name)
            if info.role in QKV_ORDER and info.block_index is not None:
                qkv_by_block.setdefault(info.block_index, {})[info.role] = (name, spec)
        for members in qkv_by_block.values():
            ordered = [members[role] for role in QKV_ORDER if role in members]
            if len(ordered) >= 2:
                group = FusedLinearGroup([spec for _, spec in ordered], client, server)
                for name, spec in ordered:
                    fused_replacements[name] = FusedEncryptedLinear(spec, group).eval()

    replacements_by_id = {}
    for name, module, spec in selected_specs:
        if name in fused_replacements:
            replacement = fused_replacements[name]
        else:
            if id(module) not in replacements_by_id:
                replacements_by_id[id(module)] = EncryptedLinear(spec, client, server).eval()
            replacement = replacements_by_id[id(module)]
        parent_name, _, child_name = name.rpartition(".")
        parent = encrypted.get_submodule(parent_name) if parent_name else encrypted
        setattr(parent, child_name, replacement)

    return reference, encrypted, tokenizer
