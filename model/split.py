"""Configurable client/server split policies and QKV server-call fusion for GPT-Neo."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
import re

import numpy as np
import torch

from fhe.matvec import LayerSpec
from fhe.parties import Client, Server
from .encrypted_linear import EncryptedLinear


ROLES = ("q", "k", "v", "attn_out", "mlp_in", "mlp_out", "lm_head")
ATTENTION_ROLES = frozenset({"q", "k", "v", "attn_out"})
MLP_ROLES = frozenset({"mlp_in", "mlp_out"})
BLOCK_ROLES = frozenset({"q", "k", "v", "attn_out", "mlp_in", "mlp_out"})
ALL_ROLES = frozenset(ROLES)
QKV_ORDER = ("q", "k", "v")

_ATTN_PATTERN = re.compile(r"^(?:transformer\.)?h\.(\d+)\.attn\.attention\.(q_proj|k_proj|v_proj|out_proj)$")
_MLP_PATTERN = re.compile(r"^(?:transformer\.)?h\.(\d+)\.mlp\.(c_fc|c_proj)$")
_ATTN_ROLE_MAP = {
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "attn_out",
}
_MLP_ROLE_MAP = {
    "c_fc": "mlp_in",
    "c_proj": "mlp_out",
}
_PRESET_ROLES = {
    "all": ALL_ROLES,
    "none": frozenset(),
    "attention": ATTENTION_ROLES,
    "mlp": MLP_ROLES,
    "lm_head": frozenset({"lm_head"}),
    "no_lm_head": BLOCK_ROLES,
}
_ROLE_GROUPS = {
    "attention": ATTENTION_ROLES,
    "mlp": MLP_ROLES,
}


@dataclass(frozen=True)
class LayerClassification:
    name: str
    role: str
    block_index: int | None


def classify_linear(name: str) -> LayerClassification:
    """Classify a GPT-Neo linear module name by functional role and block index."""
    if name == "lm_head":
        return LayerClassification(name, "lm_head", None)
    match = _ATTN_PATTERN.match(name)
    if match is not None:
        return LayerClassification(name, _ATTN_ROLE_MAP[match.group(2)], int(match.group(1)))
    match = _MLP_PATTERN.match(name)
    if match is not None:
        return LayerClassification(name, _MLP_ROLE_MAP[match.group(2)], int(match.group(1)))
    raise ValueError(f"unrecognized GPT-Neo linear layer: {name!r}")


def count_blocks(names: Iterable[str]) -> int:
    """Return the number of transformer blocks implied by linear layer names."""
    max_block = -1
    for name in names:
        info = classify_linear(name)
        if info.block_index is not None and info.block_index > max_block:
            max_block = info.block_index
    return max_block + 1


@dataclass(frozen=True)
class SplitPolicy:
    """Decide which GPT-Neo linear layers run encrypted on the server vs plaintext on the client."""

    name: str
    roles: frozenset[str]
    block_mode: str = "all"
    block_count: int | None = None
    fuse_qkv: bool = False

    def __post_init__(self):
        invalid = set(self.roles) - ALL_ROLES
        if invalid:
            raise ValueError(f"unknown linear roles: {sorted(invalid)}")
        if self.block_mode not in ("all", "first", "last"):
            raise ValueError(f"invalid block_mode: {self.block_mode!r}")
        if self.block_mode in ("first", "last"):
            if self.block_count is None or self.block_count < 0:
                raise ValueError(f"block_count must be a non-negative integer for {self.block_mode!r}")

    @property
    def label(self) -> str:
        return f"{self.name}+fuse_qkv" if self.fuse_qkv else self.name

    def with_fuse_qkv(self, fuse_qkv: bool = True) -> "SplitPolicy":
        return replace(self, fuse_qkv=bool(fuse_qkv))

    def should_encrypt(self, name: str, *, num_blocks: int | None = None) -> bool:
        info = classify_linear(name)
        if info.role not in self.roles:
            return False
        if info.block_index is None:
            return self.block_mode == "all"
        if self.block_mode == "all":
            return True
        if self.block_mode == "first":
            return info.block_index < self.block_count
        if num_blocks is None:
            raise ValueError(f"num_blocks is required to evaluate policy {self.name!r}")
        return info.block_index >= num_blocks - self.block_count


def parse_split_policy(spec: str | SplitPolicy | None = None, *, fuse_qkv: bool | None = None) -> SplitPolicy:
    """Parse a preset name, block slice ('first:K'/'last:K'), or comma-separated role list."""
    if spec is None:
        return SplitPolicy("all", ALL_ROLES, fuse_qkv=bool(fuse_qkv))
    if isinstance(spec, SplitPolicy):
        return spec if fuse_qkv is None else spec.with_fuse_qkv(fuse_qkv)

    raw = spec.strip()
    if not raw:
        raise ValueError("split policy must not be empty")

    parsed_fuse = False
    if raw.endswith("+fuse_qkv"):
        parsed_fuse = True
        raw = raw[:-len("+fuse_qkv")].strip()
        if not raw:
            raise ValueError("missing policy name before '+fuse_qkv'")

    effective_fuse = parsed_fuse if fuse_qkv is None else bool(fuse_qkv)

    if raw in _PRESET_ROLES:
        return SplitPolicy(raw, _PRESET_ROLES[raw], fuse_qkv=effective_fuse)

    block_match = re.fullmatch(r"(first|last):(\d+)", raw)
    if block_match is not None:
        mode, count_text = block_match.groups()
        count = int(count_text)
        return SplitPolicy(f"{mode}:{count}", BLOCK_ROLES, block_mode=mode, block_count=count,
                           fuse_qkv=effective_fuse)

    tokens = [token.strip() for token in raw.split(",")]
    if any(not token for token in tokens):
        raise ValueError(f"invalid split policy {spec!r}")
    roles: set[str] = set()
    for token in tokens:
        if token in ALL_ROLES:
            roles.add(token)
        elif token in _ROLE_GROUPS:
            roles.update(_ROLE_GROUPS[token])
        else:
            raise ValueError(
                f"unknown split policy or role {token!r}; expected preset "
                f"({', '.join((*_PRESET_ROLES, 'first:K', 'last:K'))}) or roles ({', '.join(ROLES)})"
            )
    canonical = ",".join(role for role in ROLES if role in roles)
    return SplitPolicy(canonical, frozenset(roles), fuse_qkv=effective_fuse)


class FusedLinearGroup:
    """Evaluate sibling linear layers that share one input tensor in a single round trip."""

    def __init__(self, specs: list[LayerSpec], client: Client, server: Server):
        if len(specs) < 2:
            raise ValueError("FusedLinearGroup requires at least two layers")
        self.specs = list(specs)
        self.client = client
        self.server = server
        self._cached_input: torch.Tensor | None = None
        self._cached_version: int | None = None
        self._cached_snapshot: torch.Tensor | None = None
        self._pending: dict[str, torch.Tensor] = {}

    def _matches_cached(self, x: torch.Tensor) -> bool:
        if self._cached_input is not x:
            return False
        if self._cached_version is not None:
            return not x.is_inference() and x._version == self._cached_version
        return self._cached_snapshot is not None and torch.equal(x, self._cached_snapshot)

    def forward_for(self, spec: LayerSpec, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.shape[-1] != spec.d_in:
            raise ValueError(f"expected input with last dimension {spec.d_in}, got {tuple(x.shape)}")
        if spec.name in self._pending and self._matches_cached(x):
            result = self._pending.pop(spec.name)
            if not self._pending:
                self._cached_input = None
                self._cached_version = None
                self._cached_snapshot = None
            return result

        rows = x.detach().reshape(-1, spec.d_in).to(device="cpu", dtype=torch.float64).numpy()
        if not len(rows):
            return x.new_empty((*x.shape[:-1], spec.d_out))

        per_row = [self.client.encrypted_linear_many(self.server, self.specs, row) for row in rows]
        results = {}
        for index, member in enumerate(self.specs):
            stacked = np.stack([row_outputs[index] for row_outputs in per_row])
            results[member.name] = torch.from_numpy(stacked).to(
                device=x.device, dtype=x.dtype
            ).reshape(*x.shape[:-1], member.d_out)

        result = results.pop(spec.name)
        self._pending = results
        if results:
            self._cached_input = x
            if x.is_inference():
                self._cached_version = None
                self._cached_snapshot = x.detach().clone()
            else:
                self._cached_version = x._version
                self._cached_snapshot = None
        else:
            self._cached_input = None
            self._cached_version = None
            self._cached_snapshot = None
        return result


class FusedEncryptedLinear(EncryptedLinear):
    """EncryptedLinear member backed by a shared FusedLinearGroup."""

    def __init__(self, spec: LayerSpec, group: FusedLinearGroup):
        super().__init__(spec, group.client, group.server)
        self.group = group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group.forward_for(self.spec, x)
