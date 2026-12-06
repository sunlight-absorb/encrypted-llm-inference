"""Use the model selected by the measured Phase 0 cost model."""

import re
from pathlib import Path


def calibrated_model():
    results = Path(__file__).resolve().parent.parent / 'RESULTS.md'
    match = re.search(r'^Chosen model: `(roneneldan/TinyStories-(?:1|3|8)M)`', results.read_text(), re.M)
    if match is None:
        raise ValueError('No calibrated TinyStories model. Run scripts/bench_ops.py first.')
    return match[1]
