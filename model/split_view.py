"""Side-by-side panels: what the client sees and what the server sees during generation."""

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .runtime import ServerCall
from .streaming import TokenStep

SIDE_BY_SIDE_MIN_WIDTH = 110


def _megabytes(n_bytes):
    return f'{n_bytes / 1e6:,.1f} MB'


class SplitView:
    """Render from shared state so Live's refresh thread can redraw during a token's computation."""

    def __init__(self, prompt: str, max_new_tokens: int, counters: dict[str, int],
                 server_calls: list[ServerCall], recent_calls: int = 8):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.counters = counters
        self.server_calls = server_calls
        self.recent_calls = recent_calls
        self.steps: list[TokenStep] = []

    def add_step(self, step: TokenStep):
        self.steps.append(step)

    def _client_panel(self):
        generated_tokens = Text(self.prompt, style='bold')
        generated_tokens.append(''.join(step.text for step in self.steps), style='green')
        status = Text(style='dim')
        if self.steps:
            last = self.steps[-1]
            label = 'prefill' if last.index == 1 else 'cached'
            status.append(f'token {last.index}/{self.max_new_tokens} · {label} · {last.seconds:.2f} s\n')
        if len(self.steps) < self.max_new_tokens:
            status.append(f'computing token {len(self.steps) + 1}/{self.max_new_tokens}…\n')
        status.append(f'encryptions {self.counters["encrypt"]:,} · decryptions {self.counters["decrypt"]:,}')
        body = Group(
            Text('Holds the secret key. Sees the prompt, the generated tokens and every layer output.', style='italic'),
            Text(),
            generated_tokens,
            Text(),
            status,
        )
        return Panel(body, title='[bold]Client[/]', border_style='green')

    def _server_panel(self):
        calls = list(self.server_calls)
        holds = Text('Holds the weights and public evaluation keys. No secret key.', style='italic')
        if not calls:
            return Panel(Group(holds, Text(), Text('Waiting for the first ciphertext…', style='dim')),
                         title='[bold]Server[/]', border_style='red')

        transcript = Table(box=None, padding=(0, 1), expand=True, header_style='bold')
        transcript.add_column('#', justify='right')
        transcript.add_column('layer', no_wrap=True, overflow='ellipsis', ratio=1)
        transcript.add_column('received', justify='right')
        transcript.add_column('sha256', style='red')
        transcript.add_column('sent', justify='right')
        transcript.add_column('ms', justify='right')
        first_index = len(calls) - min(self.recent_calls, len(calls))
        for number, call in enumerate(calls[first_index:], start=first_index + 1):
            transcript.add_row(str(number), call.layer.removeprefix('transformer.'),
                               _megabytes(call.received_bytes), call.received_sha256[:12],
                               f'{call.sent_ciphertexts} ct', f'{call.seconds * 1e3:.0f}')

        first_layer = calls[0].layer
        position_times = [call.received_at for call in calls if call.layer == first_layer]
        prompt_length = next((i for i, call in enumerate(calls) if call.layer != first_layer), len(calls))
        leaks = Table.grid(padding=(0, 2))
        leaks.add_column(style='bold')
        leaks.add_column()
        leaks.add_row('prompt length', f'{prompt_length} tokens (consecutive calls to the first layer)')
        leaks.add_row('positions processed', f'{len(position_times)}')
        if len(position_times) > prompt_length + 1:
            leaks.add_row('last position took', f'{position_times[-1] - position_times[-2]:.2f} s')
        leaks.add_row('last layer', f'{calls[-1].layer} (call {len(calls):,})')
        leaks.add_row('traffic', f'received {len(calls):,} ct ({_megabytes(sum(c.received_bytes for c in calls))}) · '
                                 f'sent {sum(c.sent_ciphertexts for c in calls):,} ct '
                                 f'({_megabytes(sum(c.sent_bytes for c in calls))})')
        leaks.add_row('work', f'rotations {self.counters["rotate"]:,} · multiplies {self.counters["mul_plain"]:,}')

        body = Group(holds, Text(), transcript, Text(), Text('Information the server knows', style='bold yellow'), leaks)
        return Panel(body, title='[bold]Server[/]', border_style='red')

    def __rich_console__(self, console, options):
        client, server = self._client_panel(), self._server_panel()
        if options.max_width < SIDE_BY_SIDE_MIN_WIDTH:
            yield client
            yield server
            return
        columns = Table.grid(expand=True)
        columns.add_column(ratio=2)
        columns.add_column(ratio=3)
        columns.add_row(client, server)
        yield columns
