"""Run the measurement sections and assemble results/ckks_analysis.md.

Usage: python -m experiments.ckks_report [section ...]
Each section is written to results/ckks_part_<name>.md, then all parts present are joined in order.
"""
import importlib
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
SECTIONS = {
    'analysis': 'experiments.ckks_analysis',
    'levels': 'experiments.ckks_levels',
    'error': 'experiments.ckks_error',
    'prefill': 'experiments.ckks_prefill',
    'attention': 'experiments.ckks_attention',
}
HEADER = """# CKKS analysis measurements

Every number below was produced by the command named in its section. Machine: Ryzen 7 7800X3D, OpenFHE CPU, `OMP_NUM_THREADS=4`.
Other jobs shared the CPU during these runs (load average above 20 on 16 logical CPUs), so latencies are inflated and noisy and are single runs
or best-of-N. Ratios inside one table are more reliable than absolute milliseconds. Models are estimates where a section says so.
Reproduce one section with `uv run --locked python -m experiments.ckks_report <name>`; names: {names}.

"""


def part_path(name):
    return RESULTS / f'ckks_part_{name}.md'


def assemble():
    parts = [part_path(name).read_text() for name in SECTIONS if part_path(name).exists()]
    (RESULTS / 'ckks_analysis.md').write_text(HEADER.format(names=', '.join(SECTIONS)) + '\n'.join(parts))


def main(names):
    for name in names:
        text = importlib.import_module(SECTIONS[name]).section()
        part_path(name).write_text(text if text.endswith('\n') else text + '\n')
        print(f'wrote {part_path(name).name}')
    assemble()


if __name__ == '__main__':
    main(sys.argv[1:] or list(SECTIONS))
