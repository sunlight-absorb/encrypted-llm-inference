"""Proof-of-concept integrity checks against a malicious FHE inference server."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhe.matvec import LayerSpec
from fhe.parties import Client, Server


@dataclass(frozen=True)
class IntegrityCheckResult:
    passed: bool
    max_residual: float
    tolerance: float
    method: str


class FreivaldsCommitment:
    """Precomputed random projection U = R @ W, v = R @ b for O(k*(d_out + d_in)) output verification.

    During trusted setup (by the model owner), k secret Rademacher probe vectors
    R in {-1, +1}^{k x d_out} are contracted against (W, b). At inference time,
    the client checks ||R @ y_hat - (U @ x + v)||_inf <= tol without storing W.
    """

    def __init__(self, R: np.ndarray, U: np.ndarray, v: np.ndarray):
        self.R = R
        self.U = U
        self.v = v

    @classmethod
    def from_layer(
        cls,
        W: np.ndarray,
        b: np.ndarray | None = None,
        *,
        k: int = 8,
        seed: int = 0,
    ) -> "FreivaldsCommitment":
        W = np.asarray(W, dtype=np.float64)
        d_out, _ = W.shape
        rng = np.random.default_rng(seed)
        # Normalized Rademacher probes keep residual scale O(sqrt(d_out)) -> O(1) per coordinate.
        R = rng.choice((-1.0, 1.0), size=(k, d_out)) / np.sqrt(d_out)
        U = R @ W
        v = R @ np.asarray(b, dtype=np.float64) if b is not None else np.zeros(k, dtype=np.float64)
        return cls(R=R, U=U, v=v)

    def verify(self, x: np.ndarray, y_hat: np.ndarray, *, tol: float = 1e-4) -> IntegrityCheckResult:
        x = np.asarray(x, dtype=np.float64)
        y_hat = np.asarray(y_hat, dtype=np.float64)
        if not np.isfinite(y_hat).all():
            return IntegrityCheckResult(False, float("inf"), tol, "freivalds")
        expected_proj = self.U @ x + self.v
        actual_proj = self.R @ y_hat
        residual = float(np.max(np.abs(actual_proj - expected_proj)))
        return IntegrityCheckResult(residual <= tol, residual, tol, "freivalds")


class ChallengeQueryVerifier:
    """Interleaved indistinguishable known-answer challenge check over a Client/Server channel.

    Under IND-CPA security of CKKS, the server cannot distinguish an encrypted
    known-answer challenge query Enc(x_chal) from a real activation Enc(x).
    """

    def __init__(self, x_challenge: np.ndarray, y_expected: np.ndarray):
        self.x_challenge = np.asarray(x_challenge, dtype=np.float64)
        self.y_expected = np.asarray(y_expected, dtype=np.float64)

    @classmethod
    def from_layer(
        cls,
        W: np.ndarray,
        b: np.ndarray | None = None,
        *,
        seed: int = 1,
    ) -> "ChallengeQueryVerifier":
        W = np.asarray(W, dtype=np.float64)
        _, d_in = W.shape
        rng = np.random.default_rng(seed)
        x_chal = rng.standard_normal(d_in) * 0.25
        y_exp = W @ x_chal + (np.asarray(b, dtype=np.float64) if b is not None else 0.0)
        return cls(x_challenge=x_chal, y_expected=y_exp)

    def probe(
        self,
        client: Client,
        server: Server,
        spec: LayerSpec,
        *,
        tol: float = 1e-4,
    ) -> IntegrityCheckResult:
        y_hat = client.encrypted_linear(server, spec, self.x_challenge)
        if not np.isfinite(y_hat).all():
            return IntegrityCheckResult(False, float("inf"), tol, "challenge_query")
        residual = float(np.max(np.abs(y_hat - self.y_expected)))
        return IntegrityCheckResult(residual <= tol, residual, tol, "challenge_query")
