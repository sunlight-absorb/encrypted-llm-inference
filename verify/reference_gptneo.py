"""Independent float64 NumPy implementation of the GPT-Neo forward pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class GPTNeoNumPyConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    max_position_embeddings: int
    attention_layers: tuple[str, ...]
    window_size: int
    layer_norm_epsilon: float = 1e-5
    activation_function: str = "gelu_new"
    tie_word_embeddings: bool = True

    @classmethod
    def from_hf_config(cls, cfg: Any) -> "GPTNeoNumPyConfig":
        attention_layers = tuple(cfg.attention_layers)
        if len(attention_layers) != int(cfg.num_layers):
            raise ValueError(
                f"attention_layers length ({len(attention_layers)}) != num_layers ({cfg.num_layers})"
            )
        return cls(
            vocab_size=int(cfg.vocab_size),
            hidden_size=int(cfg.hidden_size),
            num_layers=int(cfg.num_layers),
            num_heads=int(cfg.num_heads),
            max_position_embeddings=int(cfg.max_position_embeddings),
            attention_layers=attention_layers,
            window_size=int(cfg.window_size),
            layer_norm_epsilon=float(cfg.layer_norm_epsilon),
            activation_function=str(cfg.activation_function),
            tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", True)),
        )


def _to_float64(tensor_or_array: Any) -> np.ndarray:
    if hasattr(tensor_or_array, "detach"):
        arr = tensor_or_array.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_array)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    return centered / np.sqrt(var + eps) * weight + bias


def _gelu_new(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _causal_mask(seq_len: int, attention_type: str, window_size: int) -> np.ndarray:
    mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    if attention_type == "local":
        mask = np.logical_xor(mask, np.tril(mask, -window_size))
    elif attention_type != "global":
        raise ValueError(f"unsupported attention_type: {attention_type!r}")
    return mask


@dataclass(frozen=True)
class _BlockWeights:
    ln_1_weight: np.ndarray
    ln_1_bias: np.ndarray
    q_weight: np.ndarray
    q_bias: np.ndarray | None
    k_weight: np.ndarray
    k_bias: np.ndarray | None
    v_weight: np.ndarray
    v_bias: np.ndarray | None
    out_weight: np.ndarray
    out_bias: np.ndarray
    ln_2_weight: np.ndarray
    ln_2_bias: np.ndarray
    c_fc_weight: np.ndarray
    c_fc_bias: np.ndarray
    c_proj_weight: np.ndarray
    c_proj_bias: np.ndarray
    attention_type: str


class NumPyGPTNeo:
    """From-scratch NumPy float64 GPT-Neo causal language model."""

    def __init__(
        self,
        config: GPTNeoNumPyConfig,
        wte: np.ndarray,
        wpe: np.ndarray,
        blocks: list[_BlockWeights],
        ln_f_weight: np.ndarray,
        ln_f_bias: np.ndarray,
        lm_head_weight: np.ndarray,
    ):
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if config.activation_function != "gelu_new":
            raise ValueError(f"unsupported activation_function: {config.activation_function!r}")
        self.config = config
        self.head_dim = config.hidden_size // config.num_heads
        self.wte = wte
        self.wpe = wpe
        self.blocks = blocks
        self.ln_f_weight = ln_f_weight
        self.ln_f_bias = ln_f_bias
        self.lm_head_weight = lm_head_weight

    @classmethod
    def from_state_dict(
        cls,
        config: GPTNeoNumPyConfig | Any,
        state_dict: Mapping[str, Any],
    ) -> "NumPyGPTNeo":
        cfg = (
            config
            if isinstance(config, GPTNeoNumPyConfig)
            else GPTNeoNumPyConfig.from_hf_config(config)
        )

        def get(key: str) -> np.ndarray:
            if key not in state_dict:
                raise KeyError(f"missing weight key in state_dict: {key}")
            return _to_float64(state_dict[key])

        def get_opt(key: str) -> np.ndarray | None:
            return _to_float64(state_dict[key]) if key in state_dict else None

        wte = get("transformer.wte.weight")
        wpe = get("transformer.wpe.weight")
        ln_f_weight = get("transformer.ln_f.weight")
        ln_f_bias = get("transformer.ln_f.bias")
        if "lm_head.weight" in state_dict:
            lm_head_weight = get("lm_head.weight")
        elif cfg.tie_word_embeddings:
            lm_head_weight = wte
        else:
            raise KeyError("missing lm_head.weight and tie_word_embeddings is False")

        blocks: list[_BlockWeights] = []
        for idx in range(cfg.num_layers):
            prefix = f"transformer.h.{idx}"
            attn = f"{prefix}.attn.attention"
            mlp = f"{prefix}.mlp"
            blocks.append(
                _BlockWeights(
                    ln_1_weight=get(f"{prefix}.ln_1.weight"),
                    ln_1_bias=get(f"{prefix}.ln_1.bias"),
                    q_weight=get(f"{attn}.q_proj.weight"),
                    q_bias=get_opt(f"{attn}.q_proj.bias"),
                    k_weight=get(f"{attn}.k_proj.weight"),
                    k_bias=get_opt(f"{attn}.k_proj.bias"),
                    v_weight=get(f"{attn}.v_proj.weight"),
                    v_bias=get_opt(f"{attn}.v_proj.bias"),
                    out_weight=get(f"{attn}.out_proj.weight"),
                    out_bias=get(f"{attn}.out_proj.bias"),
                    ln_2_weight=get(f"{prefix}.ln_2.weight"),
                    ln_2_bias=get(f"{prefix}.ln_2.bias"),
                    c_fc_weight=get(f"{mlp}.c_fc.weight"),
                    c_fc_bias=get(f"{mlp}.c_fc.bias"),
                    c_proj_weight=get(f"{mlp}.c_proj.weight"),
                    c_proj_bias=get(f"{mlp}.c_proj.bias"),
                    attention_type=cfg.attention_layers[idx],
                )
            )
        return cls(cfg, wte, wpe, blocks, ln_f_weight, ln_f_bias, lm_head_weight)

    @classmethod
    def from_pretrained(cls, model_id: str) -> "NumPyGPTNeo":
        """Load config and checkpoint tensors without using HF's GPT-Neo modeling forward."""
        import torch
        from transformers import AutoConfig
        from transformers.utils.hub import cached_file

        hf_cfg = AutoConfig.from_pretrained(model_id)
        safetensors_path = cached_file(
            model_id,
            "model.safetensors",
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        if safetensors_path is not None:
            from safetensors.numpy import load_file

            state_dict = load_file(safetensors_path)
            return cls.from_state_dict(hf_cfg, state_dict)

        bin_path = cached_file(
            model_id,
            "pytorch_model.bin",
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        if bin_path is not None:
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
            return cls.from_state_dict(hf_cfg, state_dict)

        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_id).cpu().eval()
        return cls.from_state_dict(hf_cfg, model.state_dict())

    def _linear(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
        out = x @ weight.T
        if bias is not None:
            out = out + bias
        return out

    def _attention(self, hidden: np.ndarray, block: _BlockWeights) -> np.ndarray:
        batch, seq_len, hidden_size = hidden.shape
        q = self._linear(hidden, block.q_weight, block.q_bias)
        k = self._linear(hidden, block.k_weight, block.k_bias)
        v = self._linear(hidden, block.v_weight, block.v_bias)

        q = q.reshape(batch, seq_len, self.config.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, self.config.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, self.config.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # GPT-Neo intentionally omits 1/sqrt(head_dim) scaling in attention scores.
        scores = np.matmul(q, np.swapaxes(k, -1, -2))
        mask = _causal_mask(seq_len, block.attention_type, self.config.window_size)
        scores = np.where(mask[None, None, :, :], scores, -np.inf)
        weights = _softmax(scores, axis=-1)
        attn_out = np.matmul(weights, v)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, hidden_size)
        return self._linear(attn_out, block.out_weight, block.out_bias)

    def _mlp(self, hidden: np.ndarray, block: _BlockWeights) -> np.ndarray:
        h = self._linear(hidden, block.c_fc_weight, block.c_fc_bias)
        h = _gelu_new(h)
        return self._linear(h, block.c_proj_weight, block.c_proj_bias)

    def forward(self, input_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        squeeze = ids.ndim == 1
        if squeeze:
            ids = ids[None, :]
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError(f"expected non-empty 1D or 2D input_ids, got shape {ids.shape}")
        seq_len = ids.shape[1]
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_position_embeddings {self.config.max_position_embeddings}"
            )

        positions = np.arange(seq_len, dtype=np.int64)[None, :]
        hidden = self.wte[ids] + self.wpe[positions]

        eps = self.config.layer_norm_epsilon
        for block in self.blocks:
            attn_out = self._attention(_layer_norm(hidden, block.ln_1_weight, block.ln_1_bias, eps), block)
            hidden = hidden + attn_out
            mlp_out = self._mlp(_layer_norm(hidden, block.ln_2_weight, block.ln_2_bias, eps), block)
            hidden = hidden + mlp_out

        hidden = _layer_norm(hidden, self.ln_f_weight, self.ln_f_bias, eps)
        logits = hidden @ self.lm_head_weight.T
        return logits[0] if squeeze else logits

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
    ) -> tuple[list[int], list[np.ndarray]]:
        """Greedily generate max_new_tokens by recomputing the full sequence each step."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        seq = [int(t) for t in prompt_ids]
        if not seq:
            raise ValueError("prompt_ids must be non-empty")
        generated: list[int] = []
        step_logits: list[np.ndarray] = []
        for _ in range(max_new_tokens):
            logits = self.forward(seq)[-1]
            step_logits.append(logits)
            next_id = int(np.argmax(logits))
            generated.append(next_id)
            seq.append(next_id)
        return generated, step_logits
