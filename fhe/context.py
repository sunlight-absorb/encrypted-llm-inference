"""CKKS parameters and rotation keys shared by calibration and inference."""

import os
from time import perf_counter

RING_DIM = 1 << 14
SLOTS = RING_DIM // 2
DEPTH = 2
SCALE_BITS = 40
FIRST_MOD_BITS = 60


def configure_threads():
    import psutil

    physical = psutil.cpu_count(logical=False) or 1
    os.environ.setdefault("OMP_NUM_THREADS", str(min(physical, len(os.sched_getaffinity(0)))))


def make_context():
    from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature, SecurityLevel

    params = CCParamsCKKSRNS()
    params.SetRingDim(RING_DIM)
    params.SetBatchSize(SLOTS)
    params.SetMultiplicativeDepth(DEPTH)
    params.SetScalingModSize(SCALE_BITS)
    params.SetFirstModSize(FIRST_MOD_BITS)
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    cc = GenCryptoContext(params)
    for feature in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE):
        cc.Enable(feature)
    start = perf_counter()
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, [1 << i for i in range(SLOTS.bit_length() - 1)])
    return cc, keys, perf_counter() - start
