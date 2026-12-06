"""Run the complete Phase 0 numerical, calibration, and model smoke gate."""

from time import perf_counter

from fhe.context import SLOTS, configure_threads, make_context



TOLERANCE = 1e-6
DIM = 256


def check_error(name, actual, expected):
    import numpy as np

    error = float(np.max(np.abs(actual - expected)))
    print(f"{name}: max absolute error = {error:.3e} (limit {TOLERANCE:.0e})", flush=True)
    if not np.isfinite(error) or error >= TOLERANCE:
        raise RuntimeError(f"{name} failed numerical gate")


def numerical_checks():
    import numpy as np

    started = perf_counter()
    cc, keys, _ = make_context()
    print(f"CKKS context and keys: {perf_counter() - started:.2f} s; slots = {SLOTS}", flush=True)

    def encode(values):
        return cc.MakeCKKSPackedPlaintext(np.asarray(values, dtype=np.float64).tolist())

    def encrypt(values):
        return cc.Encrypt(keys.publicKey, encode(values))

    def decrypt(ciphertext):
        plaintext = cc.Decrypt(ciphertext, keys.secretKey)
        plaintext.SetLength(SLOTS)
        return np.asarray(plaintext.GetRealPackedValue(), dtype=np.float64)

    rng = np.random.default_rng(0)
    values = rng.standard_normal(SLOTS)
    check_error("CKKS roundtrip", decrypt(encrypt(values)), values)

    sequence = np.arange(SLOTS, dtype=np.float64)
    rotated = decrypt(cc.EvalRotate(encrypt(sequence), 1))
    check_error("Left rotation by 1", rotated, np.roll(sequence, -1))

    weights = rng.standard_normal((DIM, DIM)) / np.sqrt(DIM)
    vector = rng.standard_normal(DIM)
    bias = rng.standard_normal(DIM)
    rows_per_chunk = SLOTS // DIM
    ciphertext = encrypt(np.tile(vector, rows_per_chunk))
    result = np.empty(DIM, dtype=np.float64)
    started = perf_counter()
    for start in range(0, DIM, rows_per_chunk):
        count = min(rows_per_chunk, DIM - start)
        packed_weights = np.zeros((rows_per_chunk, DIM), dtype=np.float64)
        packed_weights[:count] = weights[start:start + count]
        packed_bias = np.zeros(SLOTS, dtype=np.float64)
        packed_bias[:count * DIM:DIM] = bias[start:start + count]
        product = cc.EvalMult(ciphertext, encode(packed_weights.ravel()))
        for shift in (1, 2, 4, 8, 16, 32, 64, 128):
            product = cc.EvalAdd(product, cc.EvalRotate(product, shift))
        product = cc.EvalAdd(product, encode(packed_bias))
        result[start:start + count] = decrypt(product)[:count * DIM:DIM]
    print(f"Method A (256 x 256, including encoding/decryption): {perf_counter() - started:.2f} s", flush=True)
    check_error("Method A with bias", result, weights @ vector + bias)


def plaintext_generation(model_id):
    import torch
    from huggingface_hub import list_repo_files
    from transformers import AutoModelForCausalLM, AutoTokenizer

    files = set(list_repo_files(model_id))
    tokenizer_files = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "spiece.model", "tokenizer.model"}
    tokenizer_id = model_id if files.intersection(tokenizer_files) else "EleutherAI/gpt-neo-125M"
    print(f"Loading model {model_id} and tokenizer {tokenizer_id} on CPU", flush=True)
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to("cpu").eval()
    inputs = tokenizer("Once upon a time", return_tensors="pt").to("cpu")
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    if generated.shape[1] <= inputs["input_ids"].shape[1]:
        raise RuntimeError("Plaintext generation produced no new tokens")
    print(f"Plaintext greedy generation: {perf_counter() - started:.2f} s (including model loading)", flush=True)
    print(tokenizer.decode(generated[0], skip_special_tokens=True), flush=True)


def main():
    configure_threads()
    from importlib.metadata import version

    import openfhe
    import torch
    import transformers

    print(f"Imports OK: OpenFHE {version('openfhe')}, torch {torch.__version__}, "
          f"transformers {transformers.__version__}", flush=True)
    numerical_checks()
    from bench_ops import calibrate

    model_id = calibrate()
    plaintext_generation(model_id)
    print("PASS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", flush=True)
        raise
