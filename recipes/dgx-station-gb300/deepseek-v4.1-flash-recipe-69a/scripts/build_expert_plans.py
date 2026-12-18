#!/usr/bin/env python3
"""Generate explicit, schema-validated per-expert Split-Bucket UVA placement plans.

Reads `trace-1214-counts.npz` + model `config.json` and emits versioned JSON plans
with exact 16.875 MiB packed-only byte accounting, model fingerprint, per-layer
cold expert IDs keyed by full `RoutedExperts.layer_name`, and content SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PACKED_SLAB_BYTES = 3 * 5120 * 2304 // 2  # 17,694,720 B = 16.875 MiB


def solve_dp_quantized(train_norm: np.ndarray, target_slabs: int, allowed_c: list[int]) -> np.ndarray:
    L, E = train_norm.shape
    prefix = np.zeros((L, E + 1), dtype=np.float64)
    for l in range(L):
        prefix[l, 1:] = np.cumsum(np.sort(train_norm[l]))
    INF = 1e18
    dp = np.full((L + 1, target_slabs + 1), INF, dtype=np.float64)
    choice = np.full((L + 1, target_slabs + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    for l in range(L):
        for s in range(target_slabs + 1):
            base = dp[l, s]
            if base >= INF * 0.5:
                continue
            for c in allowed_c:
                ns = s + c
                if ns <= target_slabs:
                    val = base + prefix[l, c]
                    if val < dp[l + 1, ns]:
                        dp[l + 1, ns] = val
                        choice[l + 1, ns] = c
    if dp[L, target_slabs] >= INF * 0.5:
        raise ValueError(f"target_slabs={target_slabs} infeasible for {allowed_c}")
    C = np.zeros(L, dtype=np.int32)
    cur = target_slabs
    for l in range(L, 0, -1):
        c = int(choice[l, cur])
        C[l - 1] = c
        cur -= c
    return C


def model_fingerprint(model_dir: str) -> str:
    cfg_bytes = (Path(model_dir) / "config.json").read_bytes()
    return hashlib.sha256(cfg_bytes).hexdigest()


def make_plan(
    name: str,
    model_dir: str,
    layer_prefix_fmt: str,
    train_cnt: np.ndarray,
    test_dec: np.ndarray,
    C_per_layer: np.ndarray,
    provenance: str,
) -> dict:
    L, E = train_cnt.shape
    layers: dict[str, dict] = {}
    cold_hits = 0
    total_test = int(test_dec.sum())

    for l in range(L):
        # Deterministic tie-breaking: stable sort descending by train count, then ascending expert id
        order = np.argsort(-train_cnt[l], kind="stable")
        c = int(C_per_layer[l])
        h = E - c
        cold_ids = sorted(int(x) for x in order[h:])
        hot_ids = sorted(int(x) for x in order[:h])
        assert len(hot_ids) + len(cold_ids) == E
        assert len(set(hot_ids) | set(cold_ids)) == E
        cold_hits += int(test_dec[l, cold_ids].sum())
        layer_name = layer_prefix_fmt.format(l=l)
        layers[layer_name] = {
            "num_experts": E,
            "num_hot": h,
            "num_cold": c,
            "cold_expert_ids": cold_ids,
        }

    total_slabs = int(C_per_layer.sum())
    packed_bytes = total_slabs * PACKED_SLAB_BYTES
    body = {
        "schema_version": 1,
        "plan_name": name,
        "model_config_sha256": model_fingerprint(model_dir),
        "num_layers": L,
        "num_experts": E,
        "packed_slab_bytes": PACKED_SLAB_BYTES,
        "total_cold_slabs": total_slabs,
        "total_packed_offload_bytes": packed_bytes,
        "total_packed_offload_gib": round(packed_bytes / 1024**3, 6),
        "distinct_cold_counts": sorted(set(int(x) for x in C_per_layer)),
        "held_out_decode_cold_share": round(cold_hits / max(1, total_test), 6),
        "provenance": provenance,
        "layers": layers,
    }
    canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["content_sha256"] = hashlib.sha256(canon).hexdigest()
    return body


def main() -> int:
    model_dir = sys.argv[1]
    npz_path = sys.argv[2]
    out_dir = Path(sys.argv[3])
    layer_prefix_fmt = (
        sys.argv[4]
        if len(sys.argv) > 4
        else "language_model.model.layers.{l}.ffn.experts"
    )

    z = np.load(npz_path)
    train_dec, test_dec = z["train_dec"], z["test_dec"]
    L, E = train_dec.shape
    tr_norm = train_dec / np.maximum(1, train_dec.sum(axis=1, keepdims=True))

    plans = [
        (
            "dsv41-1214-uniform-291-93",
            np.full(L, 93, dtype=np.int32),
            "trace-1214-counts.npz train_dec (12 train / 12 held-out test, 6 domains), uniform 291/93 (2 shapes)",
        ),
        (
            "dsv41-1214-dp-q32-3712",
            solve_dp_quantized(tr_norm, 3712, [32, 64, 96, 128, 160]),
            "trace-1214-counts.npz train_dec (12 train / 12 held-out test, 6 domains), DP-quantized {32,64,96,128,160} @ 3712 slabs (61.17 GiB HBM-neutral)",
        ),
        (
            "dsv41-1214-dp-q32-3840",
            solve_dp_quantized(tr_norm, 3840, [32, 64, 96, 128, 160]),
            "trace-1214-counts.npz train_dec (12 train / 12 held-out test, 6 domains), DP-quantized {32,64,96,128,160} @ 3840 slabs (63.28 GiB, +2.1 GiB KV)",
        ),
        (
            "dsv41-1214-uniform-269-115",
            np.full(L, 115, dtype=np.int32),
            "trace-1214-counts.npz train_dec (12 train / 12 held-out test, 6 domains), uniform 269/115 (4600 cold slabs = 80.5 GiB on RTX PRO 6000, ~36 GiB HBM KV on GB300)",
        ),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, C_arr, prov in plans:
        plan = make_plan(name, model_dir, layer_prefix_fmt, train_dec, test_dec, C_arr, prov)
        fp = out_dir / f"{name}.json"
        fp.write_text(json.dumps(plan, indent=2))
        print(
            f"Wrote {fp}: slabs={plan['total_cold_slabs']} ({plan['total_packed_offload_gib']:.3f} GiB) "
            f"shapes={len(plan['distinct_cold_counts'])*2} held_out_dec={plan['held_out_decode_cold_share']*100:.2f}% "
            f"sha={plan['content_sha256'][:12]}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
