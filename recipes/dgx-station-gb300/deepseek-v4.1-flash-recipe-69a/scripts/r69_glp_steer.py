# SPDX-License-Identifier: Apache-2.0
"""Recipe 69 clean native GLP v3 runtime steering for DeepSeek-V4.1-Flash on vLLM.

Implements the msuiche/weightless GGUF Layer Projection (GLP) specification
(`glp.spec_version=3` `hc_fold_pre_engram`, plus `spec_version=1`
`residual_stream_post_layer`) using pure zero-sync PyTorch tensor operations
that are 100% CUDA-graph safe, preserve `aux_hidden_states` for DSpark, keep
`pre_mix` intact across layers, and take the literal unmodified stock path when
disabled or when `alpha == 0`.

Credits:
- GLP v3 format & vectors: Matt Suiche (`msuiche/weightless`, `docs/spec/GLP.md`)
- Fail-closed GGUF v3 reader & content_sha256 verification pattern:
  Christopher Owen (`christopherowen/spark-ds41f`, Apache-2.0)
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)

HOOK_POST_LAYER = "residual_stream_post_layer"
HOOK_FOLD_PRE_ENGRAM = "hc_fold_pre_engram"
HOOK_VERSIONS = {
    HOOK_POST_LAYER: 1,
    HOOK_FOLD_PRE_ENGRAM: 3,
}
UNIT_NORM_TOLERANCE = 1e-3

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_F32 = 0
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"direction\.(\d+)")


class _Cursor:
    def __init__(self, path: str, data: bytes) -> None:
        self.path = path
        self.data = data
        self.offset = 0

    def take_bytes(self, size: int) -> bytes:
        if self.offset + size > len(self.data):
            raise ValueError(f"{self.path}: truncated GGUF at byte {self.offset}")
        raw = self.data[self.offset : self.offset + size]
        self.offset += size
        return raw

    def take(self, fmt: str) -> Any:
        values = struct.unpack(fmt, self.take_bytes(struct.calcsize(fmt)))
        return values[0] if len(values) == 1 else values

    def take_string(self) -> str:
        n = self.take("<Q")
        try:
            return self.take_bytes(n).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{self.path}: non-UTF-8 string in GGUF") from exc

    def take_value(self, kind: int) -> Any:
        if kind == _GGUF_STRING:
            return self.take_string()
        if kind == _GGUF_ARRAY:
            item_kind, count = self.take("<IQ")
            if item_kind == _GGUF_ARRAY:
                raise ValueError(f"{self.path}: nested GGUF arrays unsupported")
            return [self.take_value(item_kind) for _ in range(count)]
        if kind not in _GGUF_SCALARS:
            raise ValueError(f"{self.path}: unknown GGUF value type {kind}")
        return self.take(_GGUF_SCALARS[kind])


def read_gguf_f32(path: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fail-closed reader for GGUF v3 files containing 1-D float32 direction tensors."""
    data = Path(path).read_bytes()
    cur = _Cursor(path, data)
    if cur.take_bytes(4) != _GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    version = cur.take("<I")
    if version != _GGUF_VERSION:
        raise ValueError(f"{path}: GGUF version {version}, expected {_GGUF_VERSION}")
    tensor_count, key_count = cur.take("<QQ")

    metadata: dict[str, Any] = {}
    for _ in range(key_count):
        key = cur.take_string()
        if key in metadata:
            raise ValueError(f"{path}: duplicate GGUF metadata key {key!r}")
        metadata[key] = cur.take_value(cur.take("<I"))

    infos: list[tuple[str, int, int]] = []
    for _ in range(tensor_count):
        name = cur.take_string()
        ndims = cur.take("<I")
        dims = cur.take(f"<{ndims}Q")
        dims = (dims,) if isinstance(dims, int) else dims
        kind, offset = cur.take("<IQ")
        if kind != _GGUF_F32:
            raise ValueError(f"{path}: tensor {name} has type {kind}, expected F32 (0)")
        if len(dims) != 1:
            raise ValueError(f"{path}: tensor {name} has dims {dims}, expected 1-D")
        infos.append((name, int(dims[0]), int(offset)))

    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or alignment <= 0:
        raise ValueError(f"{path}: invalid general.alignment {alignment!r}")
    base = -(-cur.offset // alignment) * alignment

    tensors: dict[str, np.ndarray] = {}
    end = base
    for name, count, offset in infos:
        if name in tensors:
            raise ValueError(f"{path}: duplicate tensor {name}")
        start = base + offset
        if start % alignment != 0 or start + 4 * count > len(data):
            raise ValueError(f"{path}: tensor {name} out of bounds or misaligned")
        tensors[name] = np.frombuffer(data, dtype="<f4", count=count, offset=start).copy()
        end = max(end, start + 4 * count)
    if len(data) - end >= alignment:
        raise ValueError(
            f"{path}: {len(data) - end} unexpected trailing bytes after last tensor"
        )
    return metadata, tensors


def load_glp_spec(
    path: str,
    num_layers: int,
    hidden_size: int,
) -> tuple[dict[int, np.ndarray], float, str, dict[str, Any]]:
    """Validate and load a GLP GGUF file against model dimensions (fail-closed)."""
    metadata, tensors = read_gguf_f32(path)

    mode = metadata.get("glp.mode")
    if mode != "project":
        raise ValueError(
            f"{path}: glp.mode is {mode!r}; Recipe 69 GLP requires 'project'"
        )
    spec_version = metadata.get("glp.spec_version")
    if type(spec_version) is not int or spec_version not in (1, 3):
        raise ValueError(
            f"{path}: unsupported glp.spec_version={spec_version!r} (expected 1 or 3)"
        )
    rank = metadata.get("glp.rank", 1)
    if type(rank) is not int or rank != 1:
        raise ValueError(f"{path}: unsupported glp.rank={rank!r} (expected 1)")
    for forbidden in ("glp.dir_scales", "glp.layer_scales"):
        if forbidden in metadata:
            raise ValueError(f"{path}: unsupported key {forbidden!r}")

    hook_point = metadata.get("glp.hook_point")
    if not isinstance(hook_point, str) or hook_point not in HOOK_VERSIONS:
        raise ValueError(f"{path}: unsupported glp.hook_point={hook_point!r}")
    if HOOK_VERSIONS[hook_point] != spec_version:
        raise ValueError(
            f"{path}: hook_point={hook_point!r} requires spec_version="
            f"{HOOK_VERSIONS[hook_point]}, got {spec_version!r}"
        )

    alpha_default = metadata.get("glp.alpha_default")
    if not isinstance(alpha_default, (int, float)) or not math.isfinite(alpha_default):
        raise ValueError(f"{path}: invalid glp.alpha_default={alpha_default!r}")

    directions: dict[int, np.ndarray] = {}
    for name, vec in tensors.items():
        m = _DIRECTION_RE.fullmatch(name)
        if m is None:
            raise ValueError(f"{path}: unexpected tensor name {name!r}")
        layer = int(m.group(1))
        if not (1 <= layer < num_layers):
            raise ValueError(
                f"{path}: {name} outside valid layer range 1..{num_layers - 1}"
            )
        if vec.size != hidden_size:
            raise ValueError(
                f"{path}: {name} width {vec.size} != hidden_size {hidden_size}"
            )
        if not np.isfinite(vec).all():
            raise ValueError(f"{path}: {name} contains NaN/Inf")
        norm = float(np.linalg.norm(vec.astype(np.float64)))
        if abs(norm - 1.0) > UNIT_NORM_TOLERANCE:
            raise ValueError(f"{path}: {name} norm {norm:.6f} not unit within 1e-3")
        directions[layer] = (vec.astype(np.float64) / norm).astype(np.float32)

    if not directions:
        raise ValueError(f"{path}: zero direction tensors")

    declared = metadata.get("glp.layer_ids_zero_based")
    if declared is not None:
        parsed_ids = sorted(int(x) for x in str(declared).split(",") if x.strip())
        if parsed_ids != sorted(directions):
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based {parsed_ids} != tensors {sorted(directions)}"
            )

    content_sha256 = metadata.get("glp.content_sha256")
    if content_sha256 is not None:
        h = hashlib.sha256()
        for layer in sorted(directions):
            h.update(tensors[f"direction.{layer}"].tobytes())
        actual = h.hexdigest()
        if actual != str(content_sha256).lower():
            raise ValueError(
                f"{path}: glp.content_sha256 mismatch: expected {content_sha256}, got {actual}"
            )

    file_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    info = {
        "file_sha256": file_sha256,
        "content_sha256": str(content_sha256).lower() if content_sha256 else None,
        "spec_version": spec_version,
        "hook_point": hook_point,
        "alpha_default": float(alpha_default),
        "layers": sorted(directions),
    }
    return directions, float(alpha_default), hook_point, info


class R69GLPSteering(nn.Module):
    """Zero-sync, CUDA-graph-safe GLP v3 / v1 projector for DeepSeek-V4.1-Flash."""

    def __init__(
        self,
        directions: torch.Tensor,
        alpha: float,
        layers: list[int],
        hook_point: str,
        info: dict[str, Any],
    ) -> None:
        super().__init__()
        self.layers = frozenset(layers)
        self.hook_point = hook_point
        self.mean_streams = hook_point == HOOK_FOLD_PRE_ENGRAM
        self.alpha_value = float(alpha)
        self.info = dict(info)
        # Keep directions in FP32 so dot products stay accurate and zero-sync.
        self.register_buffer("directions", directions.to(torch.float32), persistent=False)
        self.register_buffer(
            "alpha", torch.tensor(float(alpha), dtype=torch.float32), persistent=False
        )

    def project_attn_write(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Project attention write `[T, H]` in FP32 before its mHC fold (spec v3)."""
        if not self.mean_streams or layer_idx not in self.layers:
            return x
        d = self.directions[layer_idx]  # [H] fp32
        xf = x.float()
        coeff = (xf * d).sum(dim=-1, keepdim=True) * self.alpha  # [T, 1]
        return (xf - coeff * d).to(x.dtype)

    def project_folded_stream(
        self, layer_idx: int, folded: torch.Tensor
    ) -> torch.Tensor:
        """Project folded hyper-connection stream `[T, hc_mult, H]` pre-Engram."""
        if layer_idx not in self.layers:
            return folded
        d = self.directions[layer_idx]  # [H] fp32
        ff = folded.float()
        if self.mean_streams:
            # spec v3 (hc_fold_pre_engram): dot product of stream mean against d,
            # subtracted uniformly from every hyper-connection stream.
            mean_h = ff.mean(dim=1)  # [T, H]
            coeff = (mean_h * d).sum(dim=-1, keepdim=True) * self.alpha  # [T, 1]
            return (ff - coeff.unsqueeze(1) * d.view(1, 1, -1)).to(folded.dtype)
        # spec v1 (residual_stream_post_layer): per-stream dot product.
        coeff = (ff * d.view(1, 1, -1)).sum(dim=-1, keepdim=True) * self.alpha
        return (ff - coeff * d.view(1, 1, -1)).to(folded.dtype)


def maybe_build_r69_glp(
    num_layers: int,
    hidden_size: int,
    device: torch.device | str | None = None,
) -> R69GLPSteering | None:
    """Build R69GLPSteering from env vars, or return None (literal stock path).

    Environment variables:
      R69_GLP_PATH         Path to GGUF v3 GLP vector file (unset -> None).
      R69_GLP_ALPHA        Optional finite float override (`0` -> literal stock path).
      R69_GLP_KV_ISOLATED  Must be set to a non-empty namespace tag (e.g.
                           `r69-1214-weightless`) whenever active (alpha != 0),
                           enforcing Round 3's mandatory L3 KV isolation lock.
    """
    path = os.environ.get("R69_GLP_PATH", "").strip()
    if not path:
        return None

    directions, alpha_default, hook_point, info = load_glp_spec(
        path, num_layers=num_layers, hidden_size=hidden_size
    )

    raw_alpha = os.environ.get("R69_GLP_ALPHA")
    if raw_alpha is not None and raw_alpha.strip() != "":
        try:
            alpha = float(raw_alpha)
        except ValueError as exc:
            raise ValueError(f"R69_GLP_ALPHA is not a float: {raw_alpha!r}") from exc
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(
                f"R69_GLP_ALPHA must be finite and >= 0, got {raw_alpha!r}"
            )
    else:
        alpha = alpha_default

    if alpha == 0.0:
        logger.info(
            "R69 GLP: R69_GLP_ALPHA=0.0 for %s -> taking literal unmodified stock path.",
            path,
        )
        return None

    # Round 3 unanimous lock: fail closed if L3 KV isolation namespace is missing
    # or explicitly points to the stock namespace.
    kv_ns = os.environ.get("R69_GLP_KV_ISOLATED", "").strip()
    if not kv_ns or "stock" in kv_ns.lower():
        raise ValueError(
            "R69 GLP steering requires R69_GLP_KV_ISOLATED to be set to a "
            "dedicated non-stock L3 KV namespace (e.g. 'r69-1214-weightless') "
            f"to prevent silent KV cache poisoning; got {kv_ns!r}."
        )

    stack = torch.zeros((num_layers, hidden_size), dtype=torch.float32)
    for layer_id, vec in directions.items():
        stack[layer_id] = torch.from_numpy(vec)
    if device is not None:
        stack = stack.to(device)

    mod = R69GLPSteering(
        directions=stack,
        alpha=alpha,
        layers=sorted(directions),
        hook_point=hook_point,
        info=info,
    )
    if device is not None:
        mod = mod.to(device)
    logger.info(
        "R69 GLP active: hook=%s spec_v=%d alpha=%s layers=%d (%d..%d) "
        "file_sha=%s content_sha=%s kv_ns=%s",
        hook_point,
        info["spec_version"],
        alpha,
        len(directions),
        min(directions),
        max(directions),
        info["file_sha256"][:16],
        (info["content_sha256"] or "none")[:16],
        kv_ns,
    )
    return mod
