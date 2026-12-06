"""Client-aided encrypted linear inference.

Use ``OpenFHEBackend.create()`` to get the evaluator and the client keys.
Give only the evaluator to ``Server``. Register a weight matrix and optional
bias once with ``server.register_linear``. Give the returned spec to the client.
Call ``client.encrypted_linear(server, spec, x)`` for each new input vector.

The server selects a layout from the Phase 0 calibration in RESULTS.md.
MockBackend uses NumPy arrays instead of ciphertexts and offers no privacy.
"""
