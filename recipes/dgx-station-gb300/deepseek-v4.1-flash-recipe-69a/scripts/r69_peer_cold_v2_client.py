# SPDX-License-Identifier: Apache-2.0
"""Recipe 69 Phase 3 v2 Client (`PeerColdBucketV2`) — Drop-in ColdBucket seam.

Exact match to the `ColdBucket` contract in `vllm/.../trtllm_mxfp4_moe.py`:
  - `__init__(layer_name, num_hot, num_cold, owner, **kwargs)`
  - `begin(x_quant, x_scale, remapped_ids, topk_weights, chunk_idx=0)` -> ticket
    (runs GPU-1 fused active-row compaction + MXFP8 wire pack + doorbell inside
    captured CUDA graphs; skips GPU 0 in 6.2 us when n_active == 0!)
  - `finish(ticket, out_slice, cold_slice, ...)` -> None
    (waits on GPU-0 done_seq + %globaltimer telemetry + scatter-adds directly
    into out_slice inside the same captured CUDA graph!)
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from r69_peer_cold_v2_shm import (
    OFF_PLAN_SHA_HI,
    OFF_PLAN_SHA_LO,
    OFF_SERVER_READY,
    OFF_WATCHDOG_ERR,
    PeerColdShmRegionV2,
)

_SINGLETON_SHM: PeerColdShmRegionV2 | None = None
_SINGLETON_SHM_PATH: str | None = None


def get_peer_cold_shm_v2(
    shm_path: str | None = None,
    plan_path: str | None = None,
    wait_ready_s: float = 240.0,
) -> PeerColdShmRegionV2:
    global _SINGLETON_SHM, _SINGLETON_SHM_PATH
    path = shm_path or os.environ.get("R69_PEER_COLD_SHM", "")
    if not path:
        raise RuntimeError("R69_PEER_COLD_SHM is not set")
    if _SINGLETON_SHM is not None and _SINGLETON_SHM_PATH == path:
        return _SINGLETON_SHM

    deadline = time.monotonic() + wait_ready_s
    while not Path(path).exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Peer cold v2 SHM not found after {wait_ready_s}s: {path}")
        time.sleep(0.25)

    shm = PeerColdShmRegionV2(path, create=False, register_cuda=True)
    while int(shm.ctrl_u32[OFF_SERVER_READY // 4]) == 0:
        if time.monotonic() > deadline:
            shm.close()
            raise TimeoutError(f"Peer cold v2 server not ready after {wait_ready_s}s")
        time.sleep(0.25)

    ready = int(shm.ctrl_u32[OFF_SERVER_READY // 4])
    if ready != 1:
        shm.close()
        raise RuntimeError(f"Peer cold v2 server failed readiness (state={ready})")

    p_path = plan_path or os.environ.get("R69_PEER_COLD_PLAN", "")
    if p_path and Path(p_path).is_file():
        local_sha = hashlib.sha256(Path(p_path).read_bytes()).hexdigest()
        expected_int = int(local_sha[:16], 16)
        srv_lo = int(shm.ctrl_u32[OFF_PLAN_SHA_LO // 4])
        srv_hi = int(shm.ctrl_u32[OFF_PLAN_SHA_HI // 4])
        srv_int = srv_lo | (srv_hi << 32)
        if srv_int != expected_int:
            shm.close()
            raise RuntimeError(
                f"FAIL-CLOSED: Peer cold plan SHA mismatch: "
                f"server={srv_int:016x} vs local={expected_int:016x}"
            )

    _SINGLETON_SHM = shm
    _SINGLETON_SHM_PATH = path
    return shm


class PeerColdBucketV2:
    """Drop-in ColdBucket implementation backed by RTX PRO 6000 sidecar v2."""

    def __init__(
        self,
        *,
        layer_name: str,
        num_hot: int,
        num_cold: int,
        owner: dict[str, Any] | None = None,
        timeout_ms: int = 15000,
        **_unused: Any,
    ) -> None:
        m = re.search(r"layers\.(\d+)\.", layer_name)
        if m is None:
            raise ValueError(f"Cannot parse layer index from layer_name={layer_name!r}")
        self.layer_name = layer_name
        self.layer_idx = int(m.group(1))
        self.num_hot = num_hot
        self.num_cold = num_cold
        self.owner = owner or {}
        self.timeout_ms = timeout_ms
        self.shm = get_peer_cold_shm_v2()

    def begin(
        self,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        chunk_idx: int = 0,
    ) -> Any:
        assert x_scale is not None, "PeerColdBucketV2 requires MXFP8 x_scale"
        self.shm.pack_mxfp8_and_signal(
            xq_fp8=x_quant,
            xs_u8=x_scale,
            remapped_ids=remapped_ids,
            topk_weights=topk_weights,
            layer_id=self.layer_idx,
            num_hot=self.num_hot,
        )
        return chunk_idx

    def finish(
        self,
        ticket: Any,
        out_slice: torch.Tensor,
        cold_slice: torch.Tensor,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: Any,
        global_num_experts: int,
        topk: int,
        invoke_kernel_fn: Any,
    ) -> None:
        self.shm.wait_and_scatter_add(out_slice, timeout_ms=self.timeout_ms)

    def check_health_eager(self) -> None:
        err = int(self.shm.ctrl_u32[OFF_WATCHDOG_ERR // 4])
        if err != 0:
            raise RuntimeError(
                f"FAIL-CLOSED: RTX PRO 6000 peer cold sidecar watchdog timed out at seq={err}"
            )

    def telemetry(self) -> dict[str, Any]:
        return self.shm.telemetry()
