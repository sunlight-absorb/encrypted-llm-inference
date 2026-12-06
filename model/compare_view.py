"""Plaintext and encrypted generation side by side: same tokens, different speed."""

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .streaming import TokenStep

SIDE_BY_SIDE_MIN_WIDTH = 110


def _duration(seconds):
    return f'{seconds * 1e3:.1f} ms' if seconds < 1 else f'{seconds:.2f} s'


def _cached_mean(steps):
    later = [step.seconds for step in steps[1:]]
    return sum(later) / len(later) if later else None


class CompareView:
    """Render from shared state so Live's refresh thread can redraw during a token's computation."""

    def __init__(self, prompt: str, max_new_tokens: int, plaintext_steps: list[TokenStep], encrypted_label: str):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.plaintext_steps = plaintext_steps
        self.encrypted_label = encrypted_label
        self.encrypted_steps: list[TokenStep] = []

    def add_step(self, step: TokenStep):
        self.encrypted_steps.append(step)

    def _generation_panel(self, title, steps, border_style):
        generated_tokens = Text(self.prompt, style='bold')
        generated_tokens.append(''.join(step.text for step in steps), style=border_style)
        speed = Text(style='dim')
        if steps:
            speed.append(f'first token (includes prompt): {_duration(steps[0].seconds)}\n')
        mean = _cached_mean(steps)
        if mean is not None:
            speed.append(f'later tokens: {_duration(mean)} each ({1 / mean:,.2f} tokens/s)\n')
        if len(steps) < self.max_new_tokens:
            speed.append(f'computing token {len(steps) + 1}/{self.max_new_tokens}…')
        else:
            speed.append(f'total: {_duration(sum(step.seconds for step in steps))}')
        return Panel(Group(generated_tokens, Text(), speed), title=f'[bold]{title}[/]', border_style=border_style)

    def _token_table(self):
        table = Table(expand=True, header_style='bold')
        table.add_column('#', justify='right')
        table.add_column('plaintext token')
        table.add_column('encrypted token')
        table.add_column('plaintext time', justify='right')
        table.add_column('encrypted time', justify='right')
        for plain in self.plaintext_steps:
            if plain.index > len(self.encrypted_steps):
                pending = 'computing…' if plain.index == len(self.encrypted_steps) + 1 else ''
                table.add_row(str(plain.index), repr(plain.text), pending, _duration(plain.seconds), '',
                              style='dim')
                continue
            encrypted = self.encrypted_steps[plain.index - 1]
            mismatch_style = '' if plain.token_id == encrypted.token_id else 'bold red'
            table.add_row(str(plain.index), repr(plain.text), Text(repr(encrypted.text), style=mismatch_style),
                          _duration(plain.seconds), _duration(encrypted.seconds))
        return table

    def __rich_console__(self, console, options):
        plaintext = self._generation_panel('Plaintext (PyTorch)', self.plaintext_steps, 'blue')
        encrypted = self._generation_panel(f'Encrypted ({self.encrypted_label})', self.encrypted_steps, 'green')
        if options.max_width < SIDE_BY_SIDE_MIN_WIDTH:
            yield plaintext
            yield encrypted
        else:
            columns = Table.grid(expand=True)
            columns.add_column(ratio=1)
            columns.add_column(ratio=1)
            columns.add_row(plaintext, encrypted)
            yield columns
        yield self._token_table()
