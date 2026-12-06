# Encrypted LLM Inference POC: Build Plan for Coding Agents

Nov 19, 2026 · @Solidus Snake

## Read this first

Goal: in 6 hours or less, build a demo that streams text from a small pretrained language model while every matrix multiplication runs on CKKS-encrypted data. The server never sees the prompt, the output or any activation in plaintext. This plan is written for coding agents. The human, a CS student, supervises and presents.

**Hard constraints**

- Budget: 6 hours of wall-clock time, including slides and a backup demo recording. Each phase has a timebox. When it runs out, take the fallback instead of pushing on.
- Hardware: one Linux PC with an RTX 4090 (24 GB). The main path runs FHE on the CPU, and the GPU is optional (Phase 4).
- Python 3.12. The OpenFHE and EasyFHE wheels are built for 3.12, and the system Python may be newer, so use a uv virtual environment.
- Speed does not matter. Generation must work and stream live, and GPU memory must stay under 24 GB.

**Rules for agents**

1. Do one phase at a time. Stop at its gate and report: pass or fail, the numbers measured, and any deviation from this plan. Do not start the next phase unless asked.
2. A gate is a script that prints PASS or FAIL. Never mark a gate passed by reading code.
3. No invented numbers. Every figure in RESULTS.md, the README or the slides comes from a script run on this machine, and the script writes it.
4. Do not expand scope. The out-of-scope list below is binding.
5. Do not change anything marked **Decision** without asking the human. Each decision states its reason.
6. If something fails the same way three times in a row, stop and report the error and what you tried.
7. Comment any non-obvious code. The human wants to understand it, not just run it.

**Out of scope for the 6 hours:** bootstrapping, encrypted nonlinearities (GELU, LayerNorm, softmax), networking between machines, training or fine-tuning, batching several prompts, and the Themis packing scheme.

**How to use this doc:** export it as Markdown, save it as `PLAN.md` in the repo root, and start each phase with its kickoff prompt from the end of this doc.

## What we're building

We are building client-aided encrypted inference. The server runs every linear layer on CKKS ciphertexts. The client runs everything else in plaintext and re-encrypts between layers. Client and server are two Python objects in one process, and a real network is out of scope.

&#91;embedded content: Client-server round trip, once per linear layer\]

Each linear layer is one round trip: the client encrypts, the server computes on the ciphertext, and the client decrypts before the next plaintext step.

| Party | Holds | Does |
| --- | --- | --- |
| Client | Secret key, tokenizer, embeddings (`wte`, `wpe`), LayerNorm parameters, KV cache | Tokenize, embed, LayerNorm, attention scores, softmax and mixing, GELU, residual adds, next-token choice |
| Server | Public and rotation keys; weights and biases of every `q_proj`, `k_proj`, `v_proj`, `out_proj`, `c_fc`, `c_proj`, and `lm_head` | Encrypted matrix-vector products plus bias. Nothing else. |

**Per-token loop**

1. The client embeds the current token and applies LayerNorm in plaintext.
2. At every `nn.Linear` in the model, the client encrypts the input vector and sends one ciphertext. The server multiplies it by its plaintext weights, adds the bias and returns ciphertexts. The client decrypts them.
3. The client applies the next nonlinear step in plaintext, and the loop continues at the next linear layer.
4. After the last block, the server computes encrypted logits with `lm_head`. The client decrypts them and picks the next token greedily.
5. The token is appended and the loop repeats. The KV cache stays on the client.

TinyStories models (GPT-Neo) have 6 linear layers per block and 8 blocks, so one token takes 8 × 6 + 1 = 49 round trips.

**Decision: client-aided, no bootstrapping.** Each server step is exactly one plaintext-ciphertext multiplication deep. The client then decrypts and re-encrypts, and a fresh ciphertext has fresh noise. So the noise budget never runs out and bootstrapping is never needed. Bootstrapping is the hardest and slowest part of FHE, and dropping it is what makes 6 hours realistic.

**Decision: nonlinear steps stay exact.** The client computes them in normal floating point, so encrypted generation should match plaintext generation token for token. That gives a sharp, checkable result for the talk.

**Decision: swap modules, never rewrite the model.** We replace each `nn.Linear` in the Hugging Face model with an `EncryptedLinear` that routes through the server. The model's own forward pass stays untouched. GPT-Neo's forward has quirks, for example attention without the usual 1/√d scaling, and a rewrite is where silent bugs hide.

## Claims the demo can and can't make

The demo protects the user's data from the server. It does not protect the model from the user. The README and slides use only the claims below, word for word or weaker.

**Can claim**

- The server computes only on ciphertexts. It never holds the secret key and never sees the prompt, the generated text or any intermediate activation in plaintext.
- Encryption is CKKS via OpenFHE at a 128-bit security setting (`HEStd_128_classic`, ring dimension 2^14). Update this line if Phase 0 changes the parameters.
- Every linear layer in the transformer blocks, plus the output layer, runs on the server under encryption.
- Encrypted generation matches plaintext generation. Make this claim only with the Phase 2 gate numbers next to it.

**Must state as limitations**

- It is not fully homomorphic end to end. Embeddings, LayerNorm, GELU and attention mixing run on the client in plaintext, with one round trip per linear layer.
- The model is not protected from the client. The client sees every layer's output, and method A's unused slots also expose partial sums of weight rows. Real systems mask these.
- The server is assumed semi-honest. Nothing checks that it computed the right thing.
- The server still learns metadata: the number of tokens, timing, and which layer is running.
- The network is simulated in one process. Round-trip latency and bandwidth are not measured unless Phase 3 adds ciphertext sizes.

## Environment and stack

OpenFHE on the CPU is the main path because this plan's algorithm was run on it end to end before writing. EasyFHE on the GPU is a Phase 4 stretch.

| Component | Choice | Notes |
| --- | --- | --- |
| FHE library | [OpenFHE](https://github.com/openfheorg/openfhe-python), `openfhe` 1.6.1 on PyPI | Its wheel contains a CPython 3.12 binary. It exposes the primitives we need: plaintext multiply, rotate, add. |
| Model | `roneneldan/TinyStories-8M`, `-3M` or `-1M` | GPT-Neo, 8 blocks, hidden size 256 / 128 / 64, FFN 4× hidden, vocabulary 50,257. Small pretrained models that write coherent short stories. |
| ML stack | `torch`, `transformers` 5.x | Module names below were checked in transformers 5.23. |
| GPU stretch | [EasyFHE](https://github.com/jizhuoran/EasyFHE) 0.1.1 | Alpha research runtime. Wheels target Python 3.12 and include sm\_89 (RTX 4090). Install it in a separate venv. |
| Last resort | TenSEAL 0.3.18 (cp312 wheel exists) | Different API: use its built-in encrypted vector-matrix product per chunk instead of methods A and B. |

**Decision: CPU OpenFHE first, GPU later.** EasyFHE's quickstart shows no explicit plaintext-ciphertext multiply. It describes itself as alpha and keeps parts of the PyTorch runtime, so it may clash with the torch that transformers needs. Its success is a bonus, never a dependency.

**Install (Phase 0)**

```bash
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install openfhe numpy torch transformers psutil rich pytest
python -c "import openfhe, torch, transformers; print('ok', torch.__version__, transformers.__version__)"
```

**Decision: pick the model by measured cost.** Phase 0 measures the time per rotation and per plaintext multiply on this machine. The cost model then picks the largest model predicted at 10 s per token or less. Estimates measured on a 2-vCPU cloud machine, ring dimension 2^14:

| Model | Hidden | Rotations per token | Plaintext multiplies per token | Estimate on 2 vCPU |
| --- | --- | --- | --- | --- |
| TinyStories-1M | 64 | 479 | 512 | 4.3 s |
| TinyStories-3M | 128 | 1,599 | 1,088 | 12.9 s |
| TinyStories-8M | 256 | 6,911 | 2,560 | 51.2 s |

A desktop CPU with more cores should be faster, but only the Phase 0 measurement counts. Keep prompts short: a prompt of P tokens costs about P times one generated token, because each prompt token is encrypted separately.

**Layers to swap (GPT-Neo, transformers 5.23).** Find them with `model.named_modules()`, for example `transformer.h.0.attn.attention.q_proj`. Never hardcode the paths.

| Module | Shape (out × in), 8M model | Bias |
| --- | --- | --- |
| `q_proj`, `k_proj`, `v_proj` | 256 × 256 | No |
| `out_proj` | 256 × 256 | Yes |
| `c_fc` | 1024 × 256 | Yes |
| `c_proj` | 256 × 1024 | Yes |
| `lm_head` | 50,257 × 256 | No. Its weight is the same tensor as `transformer.wte`. |

GPU memory: the plaintext model is tiny, so VRAM stays far below 24 GB on the main path. The GPU matters only in Phase 4.

## Repo layout and interfaces

Keep the code small and split along the trust boundary: only `Client` ever touches the secret key.

```text
fhe-llm/
  PLAN.md                     # this doc, exported as Markdown
  RESULTS.md                  # written only by scripts, never by hand
  fhe/backend.py              # Backend protocol, OpenFHEBackend, MockBackend
  fhe/matvec.py               # methods A and B: weight packing, server forward, cost model
  fhe/parties.py              # Client (secret key) and Server (eval keys + packed weights)
  model/encrypted_linear.py   # EncryptedLinear nn.Module
  model/build.py              # load TinyStories, plaintext reference copy, module swap
  scripts/phase0_smoke.py     # Gate 0
  scripts/bench_ops.py        # ms per rotation and per multiply -> RESULTS.md
  scripts/compare.py          # Gate 2: encrypted vs plaintext logits and tokens
  demo.py                     # streaming CLI (Phase 3)
  tests/test_matvec.py        # Gate 1
```

```python
class Backend(Protocol):          # evaluation ops: the Server may call these
    slots: int                    # N/2 (8192 at N = 2^14)
    counters: dict[str, int]      # 'rotate', 'mul_plain', 'add', 'encrypt', 'decrypt'
    def encode(self, v: np.ndarray) -> PT: ...        # float64, len(v) == slots
    def mul_plain(self, ct: CT, pt: PT) -> CT: ...
    def add(self, a: CT, b: CT) -> CT: ...
    def add_plain(self, ct: CT, pt: PT) -> CT: ...
    def rotate(self, ct: CT, k: int) -> CT: ...       # LEFT: out[i] = in[(i + k) % slots]

class ClientKeys:                 # only the Client ever holds this
    def encrypt(self, v: np.ndarray) -> CT: ...
    def decrypt(self, ct: CT) -> np.ndarray: ...      # all slots, float64

@dataclass
class LayerSpec:                  # public metadata the Client needs to pack and unpack
    name: str; d_in: int; d_out: int; d_pad: int
    method: str                   # 'A' or 'B', picked by the cost model
    rows_per_ct: int; n_chunks: int

class Server:
    def __init__(self, backend: Backend): ...         # never receives ClientKeys
    def register_linear(self, name, W, b) -> LayerSpec: ...  # W: (d_out, d_in); encodes once
    def linear(self, name: str, ct_x: CT) -> list[CT]: ...

class Client:
    def __init__(self, backend: Backend, keys: ClientKeys): ...
    def encrypted_linear(self, server: Server, spec: LayerSpec, x: np.ndarray) -> np.ndarray: ...
        # pack x -> encrypt -> server.linear -> decrypt -> unpack -> (d_out,)
```

**MockBackend.** CT and PT are plain numpy arrays of length `slots`. `rotate` is `np.roll(v, -k)`, and encrypt and decrypt are the identity. It keeps the same counters.

**Decision: build the mock first.** Most FHE bugs are layout bugs: the wrong slot, the wrong rotation direction, missing padding. On the mock they show up instantly and exactly, with errors near 1e-12 and no encryption noise to hide behind. Once the mock passes, OpenFHE must agree with it to about 1e-6.

**EncryptedLinear**

```python
class EncryptedLinear(nn.Module):
    def __init__(self, spec: LayerSpec, client: Client, server: Server): ...  # stores NO weights
    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (..., d_in)
        rows = x.detach().reshape(-1, self.spec.d_in).double().cpu().numpy()
        out = np.stack([self.client.encrypted_linear(self.server, self.spec, r) for r in rows])
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype).reshape(*x.shape[:-1], self.spec.d_out)
```

**Module swap (`model/build.py`).** Load the model twice: one untouched plaintext reference and one to modify. Walk `named_modules()`. For each `nn.Linear`, call `server.register_linear(name, W, b)`, then replace it on its parent module with an `EncryptedLinear`. `lm_head` shares its weight with `transformer.wte`: copy it to the server and leave `wte` in place, because the client needs it for embedding lookup.

## Core algorithm: encrypted matrix-vector product

The server computes y = Wx + b with W and b in plaintext and x encrypted, using one of two packing methods. Both were run on OpenFHE before this plan was written, with errors near 1e-8.

CKKS packs a vector of `slots` numbers into one ciphertext. Supported operations are slot-wise add, slot-wise multiply by a plaintext vector, and cyclic rotation of the slots. Rotation is the expensive one because it needs key switching. On the test machine, one rotate-and-add took 6.6 ms and one plaintext multiply-and-add took 2.2 ms.

### Method A: replicate, multiply, rotate-and-sum (most layers)

- `d_pad` = next power of two ≥ `d_in`. `R = slots / d_pad` rows fit per ciphertext. `chunks = ceil(d_out / R)`.
- Client: zero-pad x to `d_pad`, tile it R times, and encrypt it as one ciphertext. Every chunk reuses it.
- Server, once at load: chunk c holds rows `c·R … c·R+R−1` of W. Each row is zero-padded to `d_pad` and flattened row-major. Encode each chunk as a plaintext.
- Server, per call and per chunk: `ct = mul_plain(ct_x, W_c)`, then for k = 1, 2, 4, …, d\_pad/2: `ct = add(ct, rotate(ct, k))`, then `ct = add_plain(ct, bias_c)`.
- Result: slot `r·d_pad` of chunk c holds `y[c·R + r]`. The client reads every `d_pad`-th slot and ignores the rest. The bias plaintext has `b[c·R + r]` at slot `r·d_pad` and zeros elsewhere.
- Cost: `chunks × log2(d_pad)` rotations and `chunks` multiplies.

Worked example with d\_in = 4, d\_out = 2, slots = 8. The packed x is `[x0 x1 x2 x3 x0 x1 x2 x3]` and W's chunk is `[w00 w01 w02 w03 w10 w11 w12 w13]`. After the multiply, slot i holds w·x for one term. Rotating by 1 and adding, then by 2 and adding, sums each block of 4. Slot 0 ends up holding y0 = Σ w0k·xk, and slot 4 holds y1.

### Method B: diagonals with shared input rotations (tall matrices such as `lm_head`)

- The output is contiguous: `y[c·slots + s]` lands in slot s of chunk c, with `chunks = ceil(d_out / slots)`.
- The client packs x exactly as in method A.
- Server, per call: `rots[0] = ct_x` and `rots[i] = rotate(rots[i−1], 1)` for i up to `d_pad−1`. That is one chain of rotations shared by every chunk, and it needs only the rotation-by-1 key.
- Server, once at load: diagonal plaintexts `D[c][i][s] = W[c·slots + s, (s + i) mod d_pad]`, with 0 for rows ≥ d\_out or columns ≥ d\_in.
- Per chunk: `y_c = Σ_i mul_plain(rots[i], D[c][i])`, then `add_plain` the bias.
- Why it works: `rots[i][s] = x[(s + i) mod d_pad]`, so as i runs from 0 to d\_pad−1, row s meets every column exactly once.
- Cost: `d_pad − 1` rotations and `chunks × d_pad` multiplies. Memory: `chunks × d_pad` stored plaintexts (1,792 for the 8M model's `lm_head`).

**Decision: choose per layer with the cost model.** Method A spends rotations on every chunk. Method B spends a fixed number of rotations and many cheap multiplies. For `lm_head` (50,257 rows) method A needs 12,568 rotations and method B needs 255. For square 256 × 256 layers method A wins.

```text
chunks_A = ceil(d_out / (slots / d_pad));  A: rotations = chunks_A * log2(d_pad), multiplies = chunks_A
chunks_B = ceil(d_out / slots);            B: rotations = d_pad - 1,              multiplies = chunks_B * d_pad
pick the lower of  rotations * ROT_MS + multiplies * MULT_MS   (ROT_MS, MULT_MS from bench_ops.py)
```

**Measured on the test machine** (OpenFHE 1.6.1, ring dimension 2^14, depth 2, scale 2^40, 2 vCPU):

| Matrix (out × in) | Method | Rotations | Max abs error | Time per call |
| --- | --- | --- | --- | --- |
| 256 × 256 | A | 64 | 9.9e-9 | 0.43 s |
| 1024 × 256 | A | 256 | 1.5e-8 | 1.70 s |
| 256 × 1024 | A | 320 | 1.0e-8 | 2.00 s |
| 50,257 × 256 | B | 255 | 2.2e-8, same argmax | 5.3 s, plus 4.3 s one-time encoding |

### Reference code (tested, raw OpenFHE)

```python
import numpy as np
from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature, SecurityLevel

LOG_N = 14
p = CCParamsCKKSRNS()
p.SetMultiplicativeDepth(2); p.SetScalingModSize(40); p.SetFirstModSize(60)
p.SetRingDim(1 << LOG_N)
p.SetBatchSize(1 << (LOG_N - 1))   # batch = all slots, so rotations wrap at N/2
p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
cc = GenCryptoContext(p)
for f in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE):
    cc.Enable(f)
keys = cc.KeyGen()
slots = 1 << (LOG_N - 1)
cc.EvalRotateKeyGen(keys.secretKey, [1 << i for i in range(LOG_N - 1)])  # 1, 2, ..., slots/2

enc = lambda v: cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(v.tolist()))
def dec(ct):
    pt = cc.Decrypt(ct, keys.secretKey); pt.SetLength(slots)
    return np.array(pt.GetRealPackedValue())
# EvalRotate(ct, k) with k > 0 is a LEFT rotation: out[i] = in[i + k]  (verified)

def method_a_chunk(ct_x, w_pt, b_pt, d_pad):
    ct = cc.EvalMult(ct_x, w_pt)
    k = 1
    while k < d_pad:
        ct = cc.EvalAdd(ct, cc.EvalRotate(ct, k)); k <<= 1
    return cc.EvalAdd(ct, b_pt)        # y[c*R + r] now sits at slot r*d_pad

def method_b(ct_x, diag_pts, d_pad):  # diag_pts[c][i] = encoded D[c][i]
    rots = [ct_x]
    for _ in range(1, d_pad):
        rots.append(cc.EvalRotate(rots[-1], 1))
    outs = []
    for per_i in diag_pts:
        acc = cc.EvalMult(rots[0], per_i[0])
        for i in range(1, d_pad):
            acc = cc.EvalAdd(acc, cc.EvalMult(rots[i], per_i[i]))
        outs.append(acc)               # y[c*slots + s] sits at slot s
    return outs
```

## Phase plan

Six phases, each with a timebox and a gate. Phases 0 to 3 produce the demo, and Phase 4 is optional. Hours are counted from the start.

&#91;embedded content: Phase roadmap: 6 hours, 4 required gates\]

Gates 0 to 3 must pass in order. Everything after Gate 3 is buffer: an optional stretch, then the recording and slides.

### Phase 0: Environment and smoke test (0:00 to 0:40)

1. Create the venv and install (see Environment and stack).
2. Download the chosen TinyStories model and tokenizer, then run plaintext greedy generation once to confirm they work. If the model repo has no tokenizer files, use `EleutherAI/gpt-neo-125M`, which the TinyStories model cards use.
3. `scripts/phase0_smoke.py` checks: imports work; the context builds with the reference parameters; encrypt-decrypt round trip has max error < 1e-6; rotating `arange(slots)` by 1 gives `out[0] == 1` (left rotation); and method A on a random 256 × 256 matrix matches numpy to 1e-6.
4. `scripts/bench_ops.py` measures the median ms of 50 runs for rotate-and-add (`ROT_MS`) and multiply-and-add (`MULT_MS`). It writes them to RESULTS.md with the CPU model, core count and `OMP_NUM_THREADS`. It then runs the cost model for 1M, 3M and 8M and records the chosen model.

**Gate 0:** `phase0_smoke.py` prints PASS, and RESULTS.md shows ROT\_MS, MULT\_MS and the chosen model with its predicted seconds per token.

**Fallback:** if `import openfhe` still fails after 15 minutes, stop and tell the human. The next option is TenSEAL, which changes Phase 1.

### Phase 1: Backends and both methods (0:40 to 1:50)

1. Implement `MockBackend`, `OpenFHEBackend`, `ClientKeys`, `LayerSpec`, `Server` and `Client` as specified in Repo layout and interfaces.
2. Implement methods A and B plus the cost model, which picks a method per layer.
3. `tests/test_matvec.py` is parametrized over backend (mock, openfhe), method (A, B, auto), bias (on, off) and shapes (2 × 4, 5 × 3, 256 × 256, 1024 × 256, 256 × 1024, 50,257 × 256). The 5 × 3 shape is there to catch padding bugs. Tolerance is 1e-9 on mock and 1e-6 on OpenFHE. Build the OpenFHE context once per test session with a pytest fixture. Skip forced method A on the 50,257-row shape for OpenFHE: that case alone takes minutes and teaches nothing new.
4. Also test that the op counters equal the cost model's predicted counts, and that no attribute of `Server` is a `ClientKeys`.

**Gate 1:** `pytest tests/test_matvec.py` passes in full.

**Fallback:** if method B still fails after three attempts, use method A everywhere and note that `lm_head` is slower.

### Phase 2: Model integration and equivalence (1:50 to 3:10)

1. `model/build.py` loads the plaintext reference model and a second copy with every `nn.Linear` swapped.
2. `scripts/compare.py --backend mock` uses the prompts "Once upon a time", "The little dog" and "Lily wanted to". It runs one forward pass, compares logits at every position (max abs difference and top-1 match), then greedily generates 20 new tokens with both models.
3. `scripts/compare.py --backend openfhe` runs the first prompt only, with 5 new tokens, to keep the gate under a few minutes.
4. Debugging rule: if mock and plaintext disagree, it is a wiring or packing bug. If only OpenFHE disagrees, it is a precision issue. On a mismatch, add forward hooks that compare each `EncryptedLinear` output with the reference model's matching `nn.Linear` on the same input, and find the first layer that diverges.

**Gate 2:** PASS when logits differ by less than 1e-3 and the greedy tokens match exactly. A differing token is acceptable only if the plaintext model's top-2 logit gap at that step was below 1e-3 (a genuine tie), and it must be reported.

**Fallback:** if the measured time is above 30 s per token, switch to the next smaller model and rerun the gate.

### Phase 3: Streaming demo and results (3:10 to 4:10)

1. `demo.py --prompt "..." --max-new-tokens N --backend {openfhe,mock} --model ID` streams each token as soon as it is decoded. After each token it prints the token's index, seconds for that token, and cumulative rotations, multiplies, encryptions and decryptions.
2. Optional, only if it takes under 15 minutes: a "server view" line showing the byte size of one serialized ciphertext and its first 32 hex characters.
3. `scripts/write_results.py` runs a fixed benchmark ("Once upon a time", 10 new tokens) and writes RESULTS.md. Fields are listed under Measurements.

**Gate 3:** `python demo.py --prompt "Once upon a time" --max-new-tokens 10` streams 10 tokens with stats, and RESULTS.md was written by the script.

**Fallback:** if Hugging Face's `generate` streaming fights the module swap, write a manual greedy loop that passes `past_key_values`.

### Phase 4: One stretch goal, optional (4:10 to 4:50)

Start only if Gate 3 passed by 4:10. That leaves 40 minutes here and 70 for Phase 5. Pick one.

- **(a) GPU backend with EasyFHE**, in a separate venv `.venv-gpu`. Install with `pip install "easyfhe==0.1.1+cu132" --find-links https://jizhuoran.github.io/EasyFHE/whl/cu132`, choosing the channel that matches the CUDA runtime. Checkpoint at 20 minutes: if plaintext-ciphertext multiply and rotation by k have not been found in its API or the `benchmark` example of [easyfhe-examples](https://github.com/jizhuoran/easyfhe-examples), stop. Gate: `test_matvec.py` passes with `backend=easyfhe` and the demo runs on it. The result is a CPU vs GPU time per token.
- **(b) Conv vs attention on LFM2.5-350M**, one token only. Swap `nn.Linear` modules in just one conv block (`layers.0`) and one attention block (`layers.2`), and time each block with hooks. The depthwise `nn.Conv1d` stays on the client. Needs transformers 5.0 or later. Run the cost model first and skip this if it predicts more than 15 minutes or more than 8 GB of encoded plaintexts. The result is the first measured data point for the report's conv-vs-attention question.

### Phase 5: Freeze, record, present (4:50 to 6:00)

- Agents: tag the commit `demo-v1`. Write README.md with what it is, how to run it, the claims and limitations copied from this doc, and a results table copied from RESULTS.md. Draft slide text using numbers from RESULTS.md verbatim.
- Human: record a backup screen capture of the demo, then build the slides. Suggested 3-minute arc: the problem (servers see your prompts), how this works (diagram), demo, measured results, limitations and next steps.

## Measurements and RESULTS.md

RESULTS.md is the only source of numbers for the README and slides. Scripts write it, and each section names the command that produced it. The talk's four headline numbers are seconds per token, peak memory, token agreement with plaintext, and encrypted operations per token.

| Field | How to measure | Written by |
| --- | --- | --- |
| Hardware and versions | CPU model, cores, RAM, GPU name; Python, OpenFHE, torch and transformers versions | `bench_ops.py` |
| CKKS parameters | Ring dimension, slots, depth, scale bits, security level | `bench_ops.py` |
| ROT\_MS, MULT\_MS | Median of 50 timed ops after 5 warm-up runs | `bench_ops.py` |
| One-time setup | Key generation time, weight encoding time, number of encoded plaintexts | `write_results.py` |
| Time per token | Wall time per generated token: mean, min and max over 10 tokens. Report prompt processing separately. | `write_results.py` |
| Breakdown per token | Encrypt, server compute, decrypt, and client plaintext work, each timed with `time.perf_counter` | `write_results.py` |
| Ops per token | Rotations, plaintext multiplies, encryptions, decryptions, from the backend counters | `write_results.py` |
| Memory | Peak RSS via psutil. Peak GPU memory via `torch.cuda.max_memory_allocated` if CUDA is used, otherwise write "GPU unused". | `write_results.py` |
| Accuracy | Max abs logit difference, top-1 agreement per position, greedy token match | `compare.py` |
| Sample output | Text generated by the plaintext model and the encrypted model, side by side | `write_results.py` |

## Known pitfalls

Check this table before debugging anything. Most failures in this project are layout bugs, and the mock backend catches them fastest.

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Rotation direction | Results land in the wrong slots | OpenFHE `EvalRotate(ct, k)` with k > 0 is a left rotation. The mock must use `np.roll(v, -k)`. |
| Batch size smaller than N/2 | Large chunks come out wrong | `SetBatchSize(N/2)` so rotations wrap over all slots |
| `d_in` not a power of two | Rows bleed into each other | Zero-pad to `d_pad` in both the packed x and the W blocks. The 5 × 3 test shape catches this. |
| Reading the wrong output slots | Output looks like noise | Method A: every `d_pad`-th slot. Method B: contiguous slots. |
| Bias in the wrong layout | Small constant offsets in the output | Strided bias for method A, contiguous for method B |
| Decrypted vector too short | Index errors or missing values | Call `pt.SetLength(slots)` before `GetRealPackedValue()` |
| numpy arrays passed to OpenFHE | Type errors or slow encoding | Pass `v.astype(np.float64).tolist()` |
| Weights re-encoded on every call | Tokens are many times slower than the cost model | Encode once in `register_linear` |
| Tied `lm_head` weight | Embeddings break after the swap | Copy the weight to the server and keep `wte` on the client |
| Prompt processing shapes | Crash on the first generation step | `EncryptedLinear` must accept `(batch, seq, d_in)`. The first call carries the whole prompt, and later calls carry one row each. |
| dtype or device mismatch | Errors inside attention | Use float64 numpy for FHE and return the input's dtype and device |
| Sampling enabled | Encrypted and plaintext text differ at random | Always use greedy decoding (`do_sample=False`) when comparing |
| Thread count | Ops slower than expected | OpenFHE uses OpenMP. Set `OMP_NUM_THREADS` to the physical core count and record it. |
| Method B memory | RAM fills up while encoding | It stores `chunks × d_pad` plaintexts. Measure one plaintext's size in Phase 0 and make the cost model refuse method B above 4 GB. |
| Server holding the secret key | Breaks the whole claim | Phase 1 tests that `Server` never references `ClientKeys` |
| Printing ciphertexts | Huge logs or hangs | Print sizes and counts, never ciphertext objects |
| Wrong Python | `import openfhe` fails | Use the 3.12 venv. The wheel's binary is built for CPython 3.12. |
| "Fixing" GPT-Neo attention | Output diverges from plaintext | GPT-Neo has no 1/√d attention scaling on purpose. Never edit the model's forward. |

## Kickoff prompts

Paste one prompt per phase into a fresh agent session in the repo, with PLAN.md at its root. Do not paste them all at once: a gate between phases is the point.

**Session start**

```text
Read PLAN.md in full before writing any code and follow its rules for agents. Reply with 5 bullets: what we are building, what is out of scope, and how gates work. Then wait.
```

**Phase 0**

```text
Execute Phase 0 of PLAN.md only. Build the OpenFHE context from the reference code in "Core algorithm". Stop when Gate 0 passes or 40 minutes have passed. Report the gate output, ROT_MS, MULT_MS, the chosen model, and anything that differed from the plan.
```

**Phase 1**

```text
Execute Phase 1 of PLAN.md. Build MockBackend first and get every mock test passing before touching OpenFHE. Stop at Gate 1. Report the pytest summary and any test you skipped, with the reason.
```

**Phase 2**

```text
Execute Phase 2 of PLAN.md. Never edit the model's forward code; only swap nn.Linear modules. Run compare.py on mock first, then on OpenFHE. Stop at Gate 2 and paste its full output.
```

**Phase 3**

```text
Execute Phase 3 of PLAN.md. Keep the demo a terminal app. Every number in RESULTS.md must be written by write_results.py. Stop at Gate 3 and paste RESULTS.md.
```

**Phase 4** (replace X with a or b)

```text
Execute Phase 4 option (X) of PLAN.md. Respect its checkpoint and skip rule. If you stop early, revert changes outside the new backend or script and report why.
```

**Phase 5**

```text
Execute the agent tasks in Phase 5 of PLAN.md. Copy the claims and limitations from PLAN.md word for word. Every number in README.md and the slide text must also appear in RESULTS.md.
```

**When an agent is stuck**

```text
Stop. Report the exact error, the three things you tried, and your best guess at the cause. Do not change code until I reply.
```

**For learning** (useful after Phases 1 and 2)

```text
Walk me through fhe/matvec.py line by line. For each step, show what the slots of the ciphertext hold, using the 4 x 2 worked example from PLAN.md.
```

## After the presentation: report extensions

The 3-week report should go deep on one of these rather than touching all of them. Each builds on the demo's code.

- **Encrypt one nonlinear step.** Evaluate GELU on the server with a low-degree polynomial in one layer, then measure the accuracy cost and the extra multiplicative depth. This is the central problem of fully encrypted inference, at a scale you can finish.
- **Conv vs attention, measured.** Extend Phase 4(b) to per-block timings on LFM2.5-350M. It tests the hypothesis that hybrid conv models are cheaper under FHE. Each LFM2 block also has two RMSNorms and a SwiGLU feed-forward, so a conv block skips softmax but not every nonlinear step.
- **GPU backend.** Phase 4(a) with a CPU vs GPU comparison at the same parameters.
- **Faster packing.** Hoisted or baby-step giant-step rotations, and several prompt tokens per ciphertext during prompt processing.
- **Related work for contrast.** The Themis paper runs Llama-3-8B fully encrypted: one 128-token prompt pass takes 366.4 s on an H100, with no token-by-token generation. Compare what full FHE costs with what the client-aided design gives up.

## Sources

- [Themis paper, arXiv 2609.12378v3](https://arxiv.org/html/2609.12378v3)
- [EasyFHE](https://github.com/jizhuoran/EasyFHE) and [easyfhe-examples](https://github.com/jizhuoran/easyfhe-examples)
- [LiquidAI/LFM2.5-350M config.json](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/config.json)
- [roneneldan/TinyStories-8M config.json](https://huggingface.co/roneneldan/TinyStories-8M/raw/864a0a200af9e4696afbfa765b62f95301a4eb6e/config.json)
- Hugging Face transformers 5.23.0 source, `models/gpt_neo/modeling_gpt_neo.py` and `models/lfm2/modeling_lfm2.py`, read locally
- Local test runs on 2026-11-19: OpenFHE 1.6.1 (PyPI wheel), Python 3.12, methods A and B, 2-vCPU cloud machine
