"""Stream greedy TinyStories generation through encrypted linear layers."""

import argparse

from fhe.context import configure_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', default='Once upon a time')
    parser.add_argument('--max-new-tokens', type=int, default=10)
    parser.add_argument('--backend', choices=('openfhe', 'mock', 'gpu', 'gpu-desilo'), default='openfhe')
    parser.add_argument('--model', help='Hugging Face model ID (default: calibrated model)')
    parser.add_argument(
        '--split',
        default='all',
        help='which linear layers to encrypt on the server: all, none, attention, mlp, lm_head, '
             'no_lm_head, first:K, last:K, or comma-separated roles (q,k,v,attn_out,mlp_in,mlp_out,lm_head)',
    )
    parser.add_argument(
        '--fuse-qkv',
        action='store_true',
        help='encrypt shared Q/K/V attention input once and evaluate in one server round trip',
    )
    parser.add_argument(
        '--compact',
        action='store_true',
        help='pack several method A output chunks into one ciphertext before download (needs right-rotation keys)',
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--server-view', action='store_true',
                         help='show client and server views side by side (OpenFHE only)')
    display.add_argument('--compare', action='store_true',
                         help='generate with the plaintext model too; compare tokens and speed')
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error('--max-new-tokens must be non-negative')
    if args.server_view and args.backend != 'openfhe':
        parser.error('--server-view requires --backend openfhe')

    from model.split import parse_split_policy

    try:
        policy = parse_split_policy(args.split, fuse_qkv=True if args.fuse_qkv else None)
    except ValueError as exc:
        parser.error(f'--split: {exc}')

    configure_threads()
    from model.runtime import build_runtime
    from model.selection import calibrated_model
    from model.streaming import stream_tokens

    model_id = args.model or calibrated_model()
    runtime = build_runtime(args.backend, model_id, include_reference=args.compare,
                            server_view=args.server_view, split=policy, compact_outputs=args.compact)
    print(f'Backend: {args.backend} | Model: {model_id} | Split: {policy.label}' + (' | compact outputs' if args.compact else ''), flush=True)
    steps = stream_tokens(runtime.model, runtime.tokenizer, args.prompt, args.max_new_tokens)
    if args.server_view or args.compare:
        from rich.live import Live

        if args.compare:
            from model.compare_view import CompareView

            plaintext_steps = list(stream_tokens(runtime.reference, runtime.tokenizer, args.prompt,
                                                 args.max_new_tokens))
            label = {'openfhe': 'OpenFHE CKKS', 'gpu': 'HEonGPU CKKS', 'gpu-desilo': 'DESILO GPU CKKS', 'mock': 'mock, NOT encrypted'}[args.backend]
            view = CompareView(args.prompt, args.max_new_tokens, plaintext_steps, label)
        else:
            from model.split_view import SplitView

            view = SplitView(args.prompt, args.max_new_tokens, runtime.backend.counters, runtime.server.calls)
        with Live(view, refresh_per_second=4) as live:
            for step in steps:
                view.add_step(step)
                live.refresh()
        return
    print(f'Prompt: {args.prompt}', flush=True)
    for step in steps:
        counters = runtime.backend.counters
        print(step.text, end='', flush=True)
        label = 'prefill' if step.index == 1 else 'cached'
        print(f'\n[token {step.index} | {label} {step.seconds:.3f} s | '
              f'rotations {counters["rotate"]} | multiplies {counters["mul_plain"]} | '
              f'encryptions {counters["encrypt"]} | decryptions {counters["decrypt"]}]',
              flush=True)


if __name__ == '__main__':
    main()
