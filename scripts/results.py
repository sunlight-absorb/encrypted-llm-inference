"""Replace one generated results section without exposing partial file contents."""

from pathlib import Path
from tempfile import NamedTemporaryFile

RESULTS = Path(__file__).resolve().parent.parent / 'RESULTS.md'


def write_section(path: Path, heading: str, body: str):
    lines = path.read_text().splitlines() if path.exists() else ['# Results']
    if heading in lines:
        start = lines.index(heading)
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('## ')), len(lines))
        del lines[start:end]
    text = '\n'.join(lines).rstrip() + f'\n\n{heading}\n\n{body.strip()}\n'
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            tmp.chmod(path.stat().st_mode if path.exists() else 0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
