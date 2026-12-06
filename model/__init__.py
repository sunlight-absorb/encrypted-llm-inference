"""TinyStories model integration, equivalence checks, and streaming inference.

Run ``uv run --locked python scripts/compare.py --backend mock`` first.
Then run the same command with ``--backend openfhe``. Both commands read the
model selection from RESULTS.md and write their measurements to that file.
The mock checks packing and model integration. Only OpenFHE uses ciphertexts.

Run ``uv run --locked python demo.py --prompt "Once upon a time" --max-new-tokens 10`` for the live demo.
Add ``--server-view`` to show the client's and the server's views side by side,
or ``--compare`` to show plaintext and encrypted tokens and speeds side by side.
Run ``uv run --locked python scripts/write_results.py`` to record the fixed benchmark.
"""
