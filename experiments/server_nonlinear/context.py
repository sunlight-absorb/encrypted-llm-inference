"""CKKS context builder and key/timing instrumentation for nonlinear server experiments."""

from dataclasses import dataclass
from time import perf_counter
import statistics

import numpy as np

from fhe.context import FIRST_MOD_BITS, SCALE_BITS, configure_threads


@dataclass(frozen=True)
class ContextInfo:
    depth: int
    ring_dim: int
    slots: int
    scale_bits: int
    first_mod_bits: int
    has_mult_key: bool
    rot_indices: tuple[int, ...]
    keygen_seconds: float
    keypair_seconds: float
    mult_keygen_seconds: float
    rot_keygen_seconds: float
    public_key_bytes: int
    mult_key_bytes: int
    rot_key_bytes: int

    @property
    def total_eval_key_bytes(self) -> int:
        return self.mult_key_bytes + self.rot_key_bytes


@dataclass
class CKKSBundle:
    cc: object
    keys: object
    info: ContextInfo

    def encode(self, values: np.ndarray | list[float]):
        arr = np.asarray(values, dtype=np.float64).ravel()
        return self.cc.MakeCKKSPackedPlaintext(arr.tolist())

    def encrypt(self, values: np.ndarray | list[float]):
        return self.cc.Encrypt(self.keys.publicKey, self.encode(values))

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        pt = self.cc.Decrypt(ct, self.keys.secretKey)
        pt.SetLength(self.info.slots if length is None else length)
        return np.array(pt.GetRealPackedValue(), dtype=np.float64)


def make_experiment_context(
    depth: int,
    *,
    need_mult_key: bool = True,
    rot_indices: list[int] | tuple[int, ...] = (),
    scale_bits: int = SCALE_BITS,
    first_mod_bits: int = FIRST_MOD_BITS,
    ring_dim: int | None = None,
    measure_key_sizes: bool = True,
) -> CKKSBundle:
    """Create a 128-bit secure OpenFHE CKKS context for the requested multiplicative depth."""
    configure_threads()
    from openfhe import (
        BINARY,
        CCParamsCKKSRNS,
        GenCryptoContext,
        PKESchemeFeature,
        SecurityLevel,
        Serialize,
        SerializeEvalAutomorphismKeyString,
        SerializeEvalMultKeyString,
    )

    params = CCParamsCKKSRNS()
    if ring_dim is not None:
        params.SetRingDim(ring_dim)
    params.SetMultiplicativeDepth(depth)
    params.SetScalingModSize(scale_bits)
    params.SetFirstModSize(first_mod_bits)
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)

    cc = GenCryptoContext(params)
    for feature in (
        PKESchemeFeature.PKE,
        PKESchemeFeature.KEYSWITCH,
        PKESchemeFeature.LEVELEDSHE,
        PKESchemeFeature.ADVANCEDSHE,
    ):
        cc.Enable(feature)

    unique_rots = tuple(sorted({int(k) for k in rot_indices if int(k) != 0}))

    t0 = perf_counter()
    keys = cc.KeyGen()
    t_kp = perf_counter()

    mult_keygen_s = 0.0
    if need_mult_key:
        t_m0 = perf_counter()
        cc.EvalMultKeyGen(keys.secretKey)
        mult_keygen_s = perf_counter() - t_m0

    rot_keygen_s = 0.0
    if unique_rots:
        t_r0 = perf_counter()
        cc.EvalRotateKeyGen(keys.secretKey, list(unique_rots))
        rot_keygen_s = perf_counter() - t_r0

    total_keygen_s = perf_counter() - t0

    pk_bytes = 0
    mult_bytes = 0
    rot_bytes = 0
    if measure_key_sizes:
        tag = keys.secretKey.GetKeyTag()
        pk_bytes = len(Serialize(keys.publicKey, BINARY))
        if need_mult_key:
            mult_bytes = len(SerializeEvalMultKeyString(BINARY, tag))
        if unique_rots:
            rot_bytes = len(SerializeEvalAutomorphismKeyString(BINARY, tag))

    actual_ring_dim = int(cc.GetRingDimension())
    info = ContextInfo(
        depth=depth,
        ring_dim=actual_ring_dim,
        slots=actual_ring_dim // 2,
        scale_bits=scale_bits,
        first_mod_bits=first_mod_bits,
        has_mult_key=need_mult_key,
        rot_indices=unique_rots,
        keygen_seconds=total_keygen_s,
        keypair_seconds=t_kp - t0,
        mult_keygen_seconds=mult_keygen_s,
        rot_keygen_seconds=rot_keygen_s,
        public_key_bytes=pk_bytes,
        mult_key_bytes=mult_bytes,
        rot_key_bytes=rot_bytes,
    )
    return CKKSBundle(cc=cc, keys=keys, info=info)


def clear_openfhe_caches() -> None:
    """Release OpenFHE static evaluation key caches between independent CLI runs."""
    import openfhe

    openfhe.CryptoContext.ClearEvalAutomorphismKeys()
    openfhe.CryptoContext.ClearStaticMapsAndVectors()


def time_call(fn, *, warmups: int = 1, repeats: int = 3):
    """Run fn with warmups and return (last_result, median_seconds)."""
    result = None
    for _ in range(warmups):
        result = fn()
    samples = []
    for _ in range(repeats):
        t0 = perf_counter()
        result = fn()
        samples.append(perf_counter() - t0)
    return result, statistics.median(samples)
