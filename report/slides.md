# Presenter draft: Who gets to see the story?

## The problem

An ordinary inference server can read the user's words. Can it help generate the next word without seeing the prompt or its own intermediate results?

## Who does what?

```mermaid
sequenceDiagram
    participant C as Client with secret key
    participant S as Server with weights
    C->>S: Encrypted activation
    S->>S: Multiply by plaintext weights and add bias
    S->>C: Encrypted layer output
    C->>C: Decrypt and run the next plaintext step
```

- The server computes only on ciphertexts. It never holds the secret key and never sees the prompt, the generated text or any intermediate activation in plaintext.
- Encryption is CKKS via OpenFHE at a 128-bit security setting (`HEStd_128_classic`, ring dimension 2^14).
- Every linear layer in the transformer blocks, plus the output layer, runs on the server under encryption.

Speaker note: Repeat this exchange for each linear layer. The client chooses the token from the final logits.

## Live: continue the story

```sh
uv run --locked python demo.py --prompt "Once upon a time" --max-new-tokens 10 --server-view
```

Left panel: the client's view, with the prompt, the generated tokens and the counts of encryptions and decryptions. Right panel: the server's view. It shows every ciphertext the server receives, by layer, size and SHA-256, and no plaintext. Point out the yellow "Information the server knows" section: even without the key, the server infers the prompt length, the number of positions and the time per token.

## What matched, and at what cost?

- Encrypted generation matches plaintext generation.

```text
'Once upon a time': prompt top-1 4/4; greedy IDs 5/5; encrypted calls 392/392
  max |logit difference|: prompt=4.33326e-05, cached decode=4.29153e-05
```

Fixed benchmark: **10/10** greedy IDs matched. First emission: **23.684092 s**. Mean for the following cached emissions: **5.939408 s**. Peak sampled process RSS: **1425.45 MiB**; GPU unused.

Each cached token used **1599** rotations, **1088** plaintext multiplies, **49** encryptions, and **199** decryptions. The first emission costs more because each linear layer processes all prompt positions.

Live alternative: run the plaintext and encrypted models on the same prompt. The table pairs each token with its timings.

```sh
uv run --locked python demo.py --prompt="Once upon a time" --max-new-tokens 10 --compare
```

Speaker note: the plaintext model finishes before the encrypted model shows its first token. Compare the "later tokens" lines in the two panels for the speed per token.

## What this does not protect

- It is not fully homomorphic end to end. Embeddings, LayerNorm, GELU and attention mixing run on the client in plaintext, with one round trip per linear layer.
- The model is not protected from the client. The client sees every layer's output, and method A's unused slots also expose partial sums of weight rows. Real systems mask these.
- The server is assumed semi-honest. Nothing checks that it computed the right thing.
- The server still learns metadata: the number of tokens, timing, and which layer is running.
- The network is simulated in one process. Round-trip latency and bandwidth are not measured unless Phase 3 adds ciphertext sizes.

Speaker note: Serialization size does not measure network performance. The server and client are separate objects, not isolated processes.

## Next question

How does attention cost change as the context grows? On the single-token LFM run, the convolution operator took **7.088 s** and the attention operator took **10.768 s**. The feed-forward layers took **43.098 s** and **43.269 s**, respectively. These empty-context timings do not measure how attention scales with context length.

## Presenter checklist (not a slide)

- Open a terminal in the project directory. Cache the model before the talk.
- Record the **OpenFHE** command from the live slide in a terminal at least 110 columns wide, so the two panels sit side by side. Capture the finished generated tokens and the server's "Information the server knows" section.
- Play the recording back. Keep it available offline as the backup for the live command.
- Assemble the deck from these headings. Use the diagram and measured results from [RESULTS.md](../RESULTS.md); move detail into speaker notes as needed.
