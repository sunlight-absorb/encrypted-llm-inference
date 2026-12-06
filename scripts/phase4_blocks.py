"""Measure one token in two LFM2.5 blocks, subject to the Phase 4 resource limits."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

from fhe.context import SLOTS, configure_threads

configure_threads()

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from fhe.matvec import OperationCosts, layer_choices
from fhe.backend import OpenFHEBackend
from fhe.parties import Client, Server
from model.encrypted_linear import EncryptedLinear
from results import RESULTS, write_section

MODEL = 'LiquidAI/LFM2.5-350M'
REVISION = '9921cd4d82c0e3986887aa4b376f9446729ef8a3'
TARGETS = ((0, 'conv'), (2, 'full_attention'))


def target_blocks(model):
    for index, kind in TARGETS:
        if model.config.layer_types[index] != kind:
            raise ValueError(f'Unexpected block type at layers.{index}')
        yield index, kind, model.base_model.layers[index]


@dataclass
class Estimate:
    rotations: int = 0
    multiplies: int = 0
    plaintexts: int = 0
    linears: int = 0

    def seconds(self, costs):
        return (self.rotations * costs.rot_ms + self.multiplies * costs.mult_ms) / 1000


def checkpoint(costs):
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    with torch.device('meta'):
        skeleton = AutoModelForCausalLM.from_config(config)
    estimates = {}
    for index, kind, block in target_blocks(skeleton):
        estimate = estimates[index] = Estimate()
        for layer in block.modules():
            if not isinstance(layer, nn.Linear):
                continue
            d_in, d_out = layer.in_features, layer.out_features
            counts, method = layer_choices(d_in, d_out, SLOTS, costs)
            rotate, multiply, weights = counts[method]
            estimate.rotations += rotate
            estimate.multiplies += multiply
            estimate.plaintexts += weights
            if layer.bias is not None:
                rows = SLOTS if method == 'B' else SLOTS // (1 << (d_in - 1).bit_length())
                estimate.plaintexts += (d_out + rows - 1) // rows
            estimate.linears += 1
        print(f'layers.{index} ({kind}): {estimate.linears} linears, {estimate.plaintexts} packed plaintexts, '
              f'{estimate.seconds(costs):.3f} predicted server seconds', flush=True)
    seconds = sum(e.seconds(costs) for e in estimates.values())
    size = sum(e.plaintexts for e in estimates.values()) * costs.plaintext_bytes
    print(f'Checkpoint: predicted {seconds:.3f} s / 900 s and {size / 1e9:.3f} GB / 8 GB', flush=True)
    if seconds > 900 or size > 8e9:
        print('SKIP: estimated compute or encoded plaintext memory exceeds the Phase 4 limit.')
        return None
    return estimates


def timed_forward(model, token, backend):
    samples = {}

    def watch(index):
        def before(module, args):
            samples[index] = (backend.counters.copy(), perf_counter())

        def after(module, args, output):
            end = perf_counter()
            before_counts, start = samples[index]
            counts = {k: n - before_counts[k] for k, n in backend.counters.items()}
            samples[index] = (end - start, counts)
        return before, after

    with ExitStack() as stack:
        for index, kind, block in target_blocks(model):
            operator = block.conv if kind == 'conv' else block.self_attn
            for label, module in [('block', block), ('operator', operator), ('ffn', block.feed_forward)]:
                before, after = watch((index, label))
                stack.enter_context(module.register_forward_pre_hook(before))
                stack.enter_context(module.register_forward_hook(after))
        logits = model(input_ids=token, use_cache=False).logits
    return logits, samples


@torch.inference_mode()
def measure(costs, estimates):
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).cpu().eval()
    token = torch.tensor([[model.config.bos_token_id]])
    reference = model(input_ids=token, use_cache=False).logits
    backend, keys = OpenFHEBackend.create()
    client, server = Client(backend, keys), Server(backend, costs=costs)
    depthwise = model.base_model.layers[0].conv.conv
    if not isinstance(depthwise, nn.Conv1d) or depthwise.groups != depthwise.in_channels:
        raise RuntimeError('Expected the client-side depthwise convolution at layers.0.conv.conv')
    for index, _, block in target_blocks(model):
        for name, module in list(block.named_modules()):
            if isinstance(module, nn.Linear):
                spec = server.register_linear(f'layers.{index}.{name}', module.weight.detach().numpy(),
                                              None if module.bias is None else module.bias.detach().numpy())
                block.set_submodule(name, EncryptedLinear(spec, client, server).eval())
    encoded = backend.counters['encode']
    logits, samples = timed_forward(model, token, backend)
    error = (logits - reference).abs().max().item()
    passed = (error < 1e-3 and model.base_model.layers[0].conv.conv is depthwise
              and encoded == sum(e.plaintexts for e in estimates.values()))
    predicted_bytes = sum(e.plaintexts for e in estimates.values()) * costs.plaintext_bytes
    lines = [
        'Command: `uv run --locked python scripts/phase4_blocks.py`', '',
        f'Checkpoint: {sum(e.seconds(costs) for e in estimates.values()):.3f} predicted server seconds; '
        f'{predicted_bytes / 1e9:.3f} GB estimated encoded plaintexts (decimal GB).',
        f'Checkpoint revision: `{MODEL}@{REVISION}`. CPU float32; one BOS token (ID {token.item()}); empty context, no cache.',
        'Only the linear layers in these two blocks run under OpenFHE. Hook times include client work and round trips but exclude setup.',
        'Operator and FFN times are nested within block time. Attention mixes one position on the client; this cannot measure context-length scaling.',
        '', '| Block | Linear calls | Predicted server s | Measured block s | Operator s | FFN s | Rotations | Plain multiplies | Decryptions |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for index, kind in TARGETS:
        elapsed, counts = samples[index, 'block']
        operator_s, _ = samples[index, 'operator']
        ffn_s, _ = samples[index, 'ffn']
        e = estimates[index]
        passed &= (counts['encrypt'], counts['rotate'], counts['mul_plain']) == (e.linears, e.rotations, e.multiplies)
        lines.append(f'| layers.{index} ({kind}) | {counts["encrypt"]} | {e.seconds(costs):.3f} | {elapsed:.3f} '
                     f'| {operator_s:.3f} | {ffn_s:.3f} | {counts["rotate"]} | {counts["mul_plain"]} | {counts["decrypt"]} |')
    lines.extend(['', f'Packed plaintexts: {encoded}. Max absolute output-logit difference from plaintext: {error:.6g}.',
                  '', 'PASS' if passed else 'FAIL'])
    print('\n'.join(lines), flush=True)
    write_section(RESULTS, '## Phase 4(b): one-token LFM block comparison', '\n'.join(lines))
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-only', action='store_true', help='Estimate costs without loading weights.')
    args = parser.parse_args()
    try:
        costs = OperationCosts.from_results()
        estimates = checkpoint(costs)
        if estimates is not None and not args.checkpoint_only:
            raise SystemExit(0 if measure(costs, estimates) else 1)
    except Exception as exc:
        print(f'FAIL: {exc}', flush=True)
        raise
