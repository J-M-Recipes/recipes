#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recipe 69 Phase 3 v2 RTX PRO 6000 (SM120 / GPU 0) Sidecar Server.

Upgrades from hosted DeepSeek-1214 SM120 crowd audit + Fable 5.2 review:
1. Supports BOTH `--backend cutlass` (`FlashInferExperts` MXFP4xMXFP8, 100/100
   deterministic, fastest >=M128) AND `--backend marlin` (`MarlinExperts` W4A16
   BF16, fastest <=M32 & 10x closer to FP32).
2. Pre-captures GPU-0 CUDA graphs per `(layer, bucket)` for decode buckets
   `[1, 2, 4, 8, 16, 32, 64]` (zero Python launch overhead on GPU 0!) with
   chunked eager path for large prefill batches (`M > 64`).
3. Consumes ONLY active compacted rows (`n_active`) written by GPU 1's fused
   `r69_v2_pack_and_signal`, padding unused rows in the bucket with `id=0, w=0.0`
   and copying ONLY `n_active` output rows back to mapped `/dev/shm`.
4. Parallel CPU shard reading (loads 40 layers / ~65 GiB into RTX PRO 6000 GDDR7
   in ~35-50s) and tight ctypes pointer polling (< 0.5 us wake).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import safetensors
import torch

from r69_peer_cold_v2_shm import (
    OFF_DONE_SEQ,
    OFF_DONE_STATUS,
    OFF_REQ_ACTIVE_M,
    OFF_REQ_LAYER,
    OFF_REQ_SEQ,
    OFF_REQ_TOPK,
    OFF_SERVER_READY,
    PeerColdShmRegionV2,
)

GRAPH_BUCKETS = (1, 2, 4, 8, 16, 32, 64)


def _read_cold_layer_cpu(
    model_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    cold_ids: list[int],
) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    C = len(cold_ids)
    H, I = 5120, 2304
    prefix = f"layers.{layer_idx}.ffn.experts"
    if f"{prefix}.{cold_ids[0]}.w1.weight" not in weight_map:
        prefix = f"model.layers.{layer_idx}.ffn.experts"

    shard_to_keys: dict[str, list[tuple[int, str, str]]] = {}
    for slot, eid in enumerate(cold_ids):
        for suffix in ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"):
            full_k = f"{prefix}.{eid}.{suffix}"
            shard = weight_map[full_k]
            shard_to_keys.setdefault(shard, []).append((slot, suffix, full_k))

    w13 = torch.empty((C, 2 * I, H // 2), dtype=torch.uint8, device="cpu")
    s13 = torch.empty((C, 2 * I, H // 32), dtype=torch.uint8, device="cpu")
    w2 = torch.empty((C, H, I // 2), dtype=torch.uint8, device="cpu")
    s2 = torch.empty((C, H, I // 32), dtype=torch.uint8, device="cpu")

    for shard_name, items in shard_to_keys.items():
        with safetensors.safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as sf:
            for slot, suffix, full_k in items:
                t = sf.get_tensor(full_k)
                if suffix == "w1.weight":
                    w13[slot, :I, :] = t
                elif suffix == "w3.weight":
                    w13[slot, I:, :] = t
                elif suffix == "w1.scale":
                    s13[slot, :I, :] = t.view(torch.uint8)
                elif suffix == "w3.scale":
                    s13[slot, I:, :] = t.view(torch.uint8)
                elif suffix == "w2.weight":
                    w2[slot] = t
                elif suffix == "w2.scale":
                    s2[slot] = t.view(torch.uint8)
    return layer_idx, C, w13, s13, w2, s2


def _pack_cold_layer_gpu(
    layer_idx: int,
    C: int,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    backend_name: str,
    max_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    H, I = 5120, 2304
    if backend_name == "cutlass":
        backend = Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8
        experts_cls = FlashInferExperts
        act_key = kMxfp8Dynamic
    elif backend_name == "marlin":
        backend = Mxfp4MoeBackend.MARLIN
        experts_cls = MarlinExperts
        act_key = None
    else:
        raise ValueError(f"Unsupported SM120 backend: {backend_name!r}")

    pc = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=C,
        experts_per_token=6,
        hidden_dim=H,
        intermediate_size=I,
        intermediate_size_per_partition=I,
        num_logical_experts=C,
        num_local_experts=C,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=pc,
        in_dtype=torch.bfloat16,
        max_num_tokens=max_tokens,
        has_bias=False,
    )

    class _DummyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.swiglu_limit = 10.0
            self.orig_dtype = torch.bfloat16
            self.params_dtype = torch.bfloat16
            self.apply_router_weight_on_input = False
            self.activation = MoEActivation.SILU
            self.moe_config = moe_cfg
            self.quant_method = None

    dummy_layer = _DummyLayer()
    w13_g = w13.to(device)
    w2_g = w2.to(device)
    s13_g = s13.view(torch.uint8).to(device)
    s2_g = s2.view(torch.uint8).to(device)

    w13_p, w2_p, s13_p, s2_p, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=backend,
        experts_cls=experts_cls,
        layer=dummy_layer,
        w13_weight=w13_g,
        w2_weight=w2_g,
        w13_weight_scale=s13_g,
        w2_weight_scale=s2_g,
        w13_bias=None,
        w2_bias=None,
        activation_quant_key=act_key,
    )
    del w13_g, w2_g, s13_g, s2_g

    dummy_layer.register_parameter("w13_weight", torch.nn.Parameter(w13_p, requires_grad=False))
    dummy_layer.register_parameter("w2_weight", torch.nn.Parameter(w2_p, requires_grad=False))
    dummy_layer.register_parameter("w13_weight_scale", torch.nn.Parameter(s13_p, requires_grad=False))
    dummy_layer.register_parameter("w2_weight_scale", torch.nn.Parameter(s2_p, requires_grad=False))

    qcfg = make_mxfp4_moe_quant_config(
        mxfp4_backend=backend,
        w1_scale=s13_p,
        w2_scale=s2_p,
        swiglu_limit=10.0,
        layer=dummy_layer,
        moe_config=moe_cfg,
        activation_key=act_key,
    )
    dummy_layer.quant_method = SimpleNamespace(get_fused_moe_quant_config=lambda _l: qcfg)
    kernel = make_mxfp4_moe_kernel(
        moe_quant_config=qcfg,
        moe_config=moe_cfg,
        mxfp4_backend=backend,
        experts_cls=experts_cls,
    )
    kernel.fused_experts.keep_constants(dummy_layer)
    kernel.fused_experts.process_weights_after_loading(dummy_layer)

    return {
        "layer_idx": layer_idx,
        "num_cold": C,
        "w13": w13_p,
        "w2": w2_p,
        "kernel": kernel,
        "dummy_layer": dummy_layer,
        "activation": MoEActivation.SILU,
        "graphs": {},
    }


def _dequant_mxfp8_to_bf16(xq: torch.Tensor, xs_u8: torch.Tensor) -> torch.Tensor:
    m, h = xq.shape
    s_cols = h // 32
    s_f32 = torch.bitwise_left_shift(xs_u8.to(torch.int32), 23).view(torch.float32)
    return (xq.to(torch.float32).view(m, s_cols, 32) * s_f32.unsqueeze(-1)).view(m, h).to(
        torch.bfloat16
    )


def _apply_safe_mxfp8(
    layer: dict[str, Any],
    xq: torch.Tensor,
    xs_u8: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    x_bf16 = _dequant_mxfp8_to_bf16(xq, xs_u8)
    valid = ids >= 0
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    safe_w = torch.where(valid, weights, torch.zeros_like(weights))
    res = layer["kernel"].apply(
        hidden_states=x_bf16,
        w1=layer["w13"],
        w2=layer["w2"],
        topk_weights=safe_w,
        topk_ids=safe_ids,
        activation=layer["activation"],
        global_num_experts=layer["num_cold"],
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    if out_buf is not None:
        out_buf.copy_(res)
        return out_buf
    return res


def _select_bucket(m: int) -> int | None:
    for b in GRAPH_BUCKETS:
        if m <= b:
            return b
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Recipe 69 Phase 3 v2 RTX PRO 6000 sidecar")
    parser.add_argument("--model", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--shm", default="/dev/shm/r69_peer_cold_v2.shm")
    parser.add_argument("--backend", choices=("cutlass", "marlin"), default="cutlass")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--self-test-layers", type=int, default=0)
    args = parser.parse_args()

    # Ensure FlashInfer targets SM120a explicitly (FlashInfer ignores TORCH_CUDA_ARCH_LIST)
    os.environ.setdefault("FLASHINFER_CUDA_ARCH_LIST", "12.0a")

    assert torch.cuda.is_available(), "CUDA unavailable on GPU 0"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(
        f"[r69-peer-v2] GPU 0: {props.name} (cc {props.major}.{props.minor}, "
        f"{props.total_memory / 1024**3:.2f} GiB) backend={args.backend}",
        flush=True,
    )

    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(device)

    plan_bytes = Path(args.plan).read_bytes()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    plan = json.loads(plan_bytes)
    model_dir = Path(args.model)
    weight_map: dict[str, str] = json.loads(
        (model_dir / "model.safetensors.index.json").read_text()
    )["weight_map"]

    layer_entries: list[tuple[int, list[int]]] = []
    for prefix_key, cfg in plan["layers"].items():
        m = re.search(r"layers\.(\d+)\.", prefix_key)
        assert m is not None
        layer_entries.append((int(m.group(1)), list(cfg["cold_expert_ids"])))
    layer_entries.sort(key=lambda t: t[0])
    if args.self_test_layers > 0:
        layer_entries = layer_entries[: args.self_test_layers]

    shm = PeerColdShmRegionV2(
        args.shm,
        create=True,
        max_tokens=args.max_tokens,
        hidden_size=5120,
        max_topk=8,
        num_layers=len(plan["layers"]),
        plan_sha_hex=plan_sha,
        register_cuda=True,
    )

    stop_flag = False

    def _handle_sig(_sig, _frame) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        t0 = time.perf_counter()
        loaded: dict[int, dict[str, Any]] = {}
        # Pipeline parallel CPU safetensors reads with sequential GPU packing
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(_read_cold_layer_cpu, model_dir, weight_map, lid, cids)
                for lid, cids in layer_entries
            ]
            for fut in futs:
                lid, C, w13, s13, w2, s2 = fut.result()
                loaded[lid] = _pack_cold_layer_gpu(
                    lid, C, w13, s13, w2, s2, args.backend, args.max_tokens, device
                )
        torch.cuda.synchronize()
        alloc_gib = torch.cuda.memory_allocated(0) / 1024**3
        print(
            f"[r69-peer-v2] Loaded {len(loaded)} cold layers in {time.perf_counter() - t0:.1f}s "
            f"(VRAM: {alloc_gib:.2f} GiB, plan={plan['plan_name']}, sha={plan_sha[:12]})",
            flush=True,
        )

        # Shared static GPU-0 buffers (MXFP8 wire input + BF16 output)
        xq_g = torch.zeros((args.max_tokens, 5120), dtype=torch.float8_e4m3fn, device=device)
        xs_g = torch.full((args.max_tokens, 160), 127, dtype=torch.uint8, device=device)
        ids_g = torch.full((args.max_tokens, 6), -1, dtype=torch.int32, device=device)
        w_g = torch.zeros((args.max_tokens, 6), dtype=torch.float32, device=device)
        out_g = torch.zeros((args.max_tokens, 5120), dtype=torch.bfloat16, device=device)

        # Pre-capture GPU-0 CUDA graphs per (layer, bucket) for M <= 64!
        # CRITICAL: warm up max eager chunk (2048) FIRST so vLLM's WorkspaceManager
        # allocates its peak workspace BEFORE graph capture and NEVER frees/reallocates
        # workspace pointers captured inside the graphs!
        if not args.no_cuda_graphs:
            tg0 = time.perf_counter()
            s_cap = torch.cuda.Stream()
            first_layer = next(iter(loaded.values()))
            with torch.cuda.stream(s_cap):
                warm_max = min(2048, args.max_tokens)
                ids_g[:warm_max].fill_(0)
                w_g[:warm_max].fill_(0.0)
                _apply_safe_mxfp8(
                    first_layer,
                    xq_g[:warm_max],
                    xs_g[:warm_max],
                    ids_g[:warm_max],
                    w_g[:warm_max],
                )
                for b in GRAPH_BUCKETS:
                    ids_g[:b].fill_(0)
                    w_g[:b].fill_(0.0)
                    _apply_safe_mxfp8(first_layer, xq_g[:b], xs_g[:b], ids_g[:b], w_g[:b], out_g[:b])
            s_cap.synchronize()

            for lid, layer in loaded.items():
                for b in GRAPH_BUCKETS:
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, stream=s_cap):
                        _apply_safe_mxfp8(layer, xq_g[:b], xs_g[:b], ids_g[:b], w_g[:b], out_g[:b])
                    layer["graphs"][b] = cg
            s_cap.synchronize()
            print(
                f"[r69-peer-v2] Captured {len(loaded) * len(GRAPH_BUCKETS)} GPU-0 CUDA graphs "
                f"(buckets={GRAPH_BUCKETS}) in {time.perf_counter() - tg0:.1f}s "
                f"(VRAM: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB)",
                flush=True,
            )

        def execute_request(lid: int, m: int, k: int) -> None:
            layer = loaded[lid]
            b = None if args.no_cuda_graphs else _select_bucket(m)
            if b is not None and k == 6 and b in layer["graphs"]:
                xq_g[:m].copy_(shm.xq_cpu[:m], non_blocking=True)
                xs_g[:m].copy_(shm.xs_cpu[:m], non_blocking=True)
                ids_g[:m, :6].copy_(shm.topk_ids_cpu[:m, :6], non_blocking=True)
                w_g[:m, :6].copy_(shm.topk_weights_cpu[:m, :6], non_blocking=True)
                if m < b:
                    ids_g[m:b].fill_(-1)
                    w_g[m:b].zero_()
                layer["graphs"][b].replay()
                shm.out_cpu[:m].copy_(out_g[:m], non_blocking=True)
            else:
                chunk = 2048
                for start in range(0, m, chunk):
                    end = min(m, start + chunk)
                    cm = end - start
                    xq_g[:cm].copy_(shm.xq_cpu[start:end], non_blocking=True)
                    xs_g[:cm].copy_(shm.xs_cpu[start:end], non_blocking=True)
                    ids_g[:cm, :k].copy_(shm.topk_ids_cpu[start:end, :k], non_blocking=True)
                    w_g[:cm, :k].copy_(shm.topk_weights_cpu[start:end, :k], non_blocking=True)
                    res = _apply_safe_mxfp8(layer, xq_g[:cm], xs_g[:cm], ids_g[:cm, :k], w_g[:cm, :k])
                    shm.out_cpu[start:end].copy_(res, non_blocking=True)
            torch.cuda.synchronize()

        if args.self_test_layers > 0:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            test_lid = next(iter(loaded))
            C = loaded[test_lid]["num_cold"]
            print(f"[r69-peer-v2] Running MXFP8-wire v2 self-test (backend={args.backend}, layer={test_lid}, C={C})...")
            for m in (1, 4, 16, 32, 64, 192):
                torch.manual_seed(69 + m)
                x_tmp = torch.randn((m, 5120), dtype=torch.bfloat16, device=device) * 0.05
                xq_tmp, xs_tmp = mxfp8_e4m3_quantize(x_tmp, is_sf_swizzled_layout=False, alignment=256)
                shm.xq_cpu[:m].copy_(xq_tmp.cpu())
                shm.xs_cpu[:m].copy_(xs_tmp.cpu())
                ids = torch.full((m, 6), -1, dtype=torch.int32)
                ids[:, 0] = torch.randint(0, C, (m,), dtype=torch.int32)
                w = torch.zeros((m, 6), dtype=torch.float32)
                w[:, 0] = 0.25
                shm.topk_ids_cpu[:m, :6].copy_(ids)
                shm.topk_weights_cpu[:m, :6].copy_(w)
                for _ in range(5):
                    execute_request(test_lid, m, 6)
                ref = shm.out_cpu[:m].clone()
                t1 = time.perf_counter()
                for _ in range(50):
                    execute_request(test_lid, m, 6)
                dt_us = (time.perf_counter() - t1) * 1e6 / 50
                det = torch.equal(shm.out_cpu[:m], ref)
                assert torch.isfinite(ref).all()
                print(
                    f"  [v2-mxfp8 {args.backend} M={m:3d}] mean={dt_us:7.1f} us "
                    f"(graph={'YES' if (_select_bucket(m) and not args.no_cuda_graphs) else 'NO '}, "
                    f"det={det}, norm={float(ref.float().norm().item()):.3f})"
                )
            print("[r69-peer-v2] SELF-TEST PASS!")
            return

        # ARM64-safe acquire/release doorbell polling (zero store/load reordering)
        req_seq_addr = shm.host_ptr + OFF_REQ_SEQ
        done_seq_addr = shm.host_ptr + OFF_DONE_SEQ
        p_req_lid = ctypes.c_uint32.from_address(shm.host_ptr + OFF_REQ_LAYER)
        p_req_m = ctypes.c_uint32.from_address(shm.host_ptr + OFF_REQ_ACTIVE_M)
        p_req_k = ctypes.c_uint32.from_address(shm.host_ptr + OFF_REQ_TOPK)
        p_done_status = ctypes.c_uint32.from_address(shm.host_ptr + OFF_DONE_STATUS)
        load_acq = shm.ext.r69_v3_host_load_acquire_u32
        store_rel = shm.ext.r69_v3_host_store_release_u32

        store_rel(shm.host_ptr + OFF_SERVER_READY, 1)
        last_seq = 0
        print(f"[r69-peer-v2] READY on {args.shm}, polling (ARM64 acq/rel fast-path)...", flush=True)
        while not stop_flag:
            seq = load_acq(req_seq_addr)
            if seq == last_seq:
                continue
            lid = p_req_lid.value
            m = p_req_m.value
            k = p_req_k.value
            try:
                execute_request(lid, m, k)
                p_done_status.value = 0
                store_rel(done_seq_addr, seq)
            except Exception as exc:
                print(
                    f"[r69-peer-v2] FATAL ERROR seq={seq} lid={lid} m={m}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                p_done_status.value = 1
                store_rel(shm.host_ptr + OFF_SERVER_READY, 3)
                raise
            last_seq = seq
    finally:
        shm.ctrl_u32[OFF_SERVER_READY // 4] = 2
        shm.close()


if __name__ == "__main__":
    main()
