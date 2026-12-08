# Code layout

The client holds the secret key. The server holds the weights and the evaluation keys. Each `nn.Linear` that the split policy selects is replaced by `EncryptedLinear`. For each position, the client encrypts the layer input, the server computes a plaintext-weight matrix-vector product on the ciphertext, and the client decrypts the result. Embeddings, LayerNorm, GELU, attention mixing, the KV cache and sampling stay on the client in plaintext. Each layer call is one round trip.

Client and server are two Python objects in one process. There is no network.

## Packages

| Path | Content |
| --- | --- |
| `demo.py` | Terminal demo. See [`../README.md`](../README.md). |
| `fhe/context.py` | CKKS parameters (N = 2^14, 8192 slots, depth 2, 40-bit scale, 60-bit first modulus, `HEStd_128_classic`) and rotation keys. |
| `fhe/backend.py` | `Backend` protocol, `MockBackend` (NumPy, **no privacy**), `OpenFHEBackend`. |
| `fhe/gpu_backend.py` | `GPUBackend` (`--backend gpu`). |
| `fhe/desilo_backend.py` | `DesiloBackend` (`--backend gpu-desilo`). |
| `fhe/matvec.py` | Packing (method A and B), `LayerSpec`, `pack_linear`, `pack_input`, `unpack_output`, and the cost model that reads the calibration from `RESULTS.md`. |
| `fhe/parties.py` | `Server` (evaluator only: `register_linear`, `linear`, `linear_many`) and `Client` (keys: `encrypted_linear`, `encrypted_linear_many`). |
| `model/build.py` | Loads the reference and encrypted models. Swaps `nn.Linear` for `EncryptedLinear` according to the split policy. |
| `model/encrypted_linear.py` | `EncryptedLinear`: a weightless `nn.Module` that sends each input row through `Client.encrypted_linear`. |
| `model/split.py` | Split policies, layer classification, QKV fusion (`FusedLinearGroup`, `FusedEncryptedLinear`). See [split.md](split.md). |
| `model/runtime.py` | `build_runtime(backend_name, model_id, ...)`: creates the backend, the parties and the models. |
| `model/streaming.py` | `stream_tokens`: greedy, cached generation. Projects only the last prompt position onto the vocabulary (`logits_to_keep=1`). |
| `model/selection.py` | Reads the model selected by the Phase 0 calibration in `RESULTS.md`. |
| `model/split_view.py`, `model/compare_view.py` | Terminal panels for `--server-view` and `--compare`. |
| `verify/` | Verification suite. See [verification.md](verification.md). |
| `experiments/` | Stand-alone CKKS experiments. See [experiments.md](experiments.md). |
| `scripts/` | Calibration, gates and benchmarks. See [scripts.md](scripts.md). |
| `tests/` | `pytest` tests. |

## Using the `fhe` package directly

```python
from fhe.backend import OpenFHEBackend
from fhe.parties import Client, Server

backend, keys = OpenFHEBackend.create()      # evaluator and client keys
server = Server(backend)                     # the server gets only the evaluator
client = Client(backend, keys)
spec = server.register_linear("layer", W, b) # W: (d_out, d_in); returns a LayerSpec
y = client.encrypted_linear(server, spec, x) # x: (d_in,) float64
```

The server object graph must not contain the secret key or the decryptor. A test checks this.

## Matrix-vector packing

`fhe/matvec.py` picks one of two layouts per layer, from the calibrated cost model and a 4 GiB plaintext memory limit. `d_pad` is `d_in` rounded up to a power of two.

- **Method A.** The input is replicated in `8192 / d_pad` blocks. One plaintext holds one weight row per block. One `mul_plain`, then `log2(d_pad)` rotate-and-add steps. Output row `j` of a chunk is in slot `j * d_pad`. The other slots hold partial sums.
- **Method B.** The server rotates the input `d_pad - 1` times, multiplies each rotation by one matrix diagonal and adds. Output rows are dense in the first `d_out` slots. One plaintext per diagonal per chunk. Used for the TinyStories `lm_head`.

`unpack_output(spec, chunks)` reads the output values back from either layout, including compacted outputs (see [gpu.md](gpu.md#output-compaction)).

## Depth

The parameters have 2 levels. A linear layer uses 1 level (the plaintext multiply). Output compaction uses the second level. A third multiply gives a ciphertext that does not decrypt, and the evaluator raises no error.
