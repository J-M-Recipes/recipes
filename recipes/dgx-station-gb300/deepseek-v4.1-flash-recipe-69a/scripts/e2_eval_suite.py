#!/usr/bin/env python3
"""Recipe 69 E2 Quality Parity, Prefill, Tool-JSON, and Non-Trace Bit-Flip Probe.

Pure stdlib (runs on GB300 host Python 3.12).
Modes:
  - parity   : runs 10 diverse greedy prompts (code, math, reasoning, JSON, 16K needle)
               with temperature=0, logprobs=True, top_logprobs=5; saves full outputs+logprobs
               and optionally compares against a `--baseline` JSON!
  - prefill  : cold 114K chat prefill TTFT + throughput
  - tool     : structured JSON tool-call test
  - bitflip  : sends a deterministic 32K needle prompt (`R69-BITFLIP-32K`) and records
               exact TTFT, text, token logprobs, needle hit, and Prometheus hit metrics
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

BASE_MODEL = "DeepSeek-V4.1-Flash-1214"


def post_json(base: str, path: str, payload: dict, timeout: int = 600) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def fetch_metrics(base: str) -> tuple[dict[str, float], dict[str, float]]:
    """Return (summed_by_base_name, raw_labeled_series) from /metrics.

    Prometheus counters include `{engine="0",...}` label sets; summing by the
    base metric name before `{` avoids missing-series false zeros.
    """
    summed: dict[str, float] = {}
    raw: dict[str, float] = {}
    tracked = (
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:kv_offload_load_size_sum",
        "vllm:kv_offload_store_size_sum",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    )
    with urllib.request.urlopen(base.rstrip("/") + "/metrics", timeout=30) as r:
        for line in r.read().decode("utf-8", "ignore").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            series = parts[0]
            base_name = series.split("{", 1)[0]
            if base_name in tracked:
                try:
                    val = float(parts[-1])
                except ValueError:
                    continue
                raw[series] = val
                summed[base_name] = summed.get(base_name, 0.0) + val
    return summed, raw


def build_parity_prompts() -> list[dict]:
    # 16K needle document (deterministic)
    hay_unit = (
        "Quarterly reliability logs document voltage margin, bus bandwidth, cooling loop "
        "pressure, NVMe queue depth, and cache eviction histograms across lab stations. "
    )
    needle = "The secret calibration checksum for Station-9B is COBALT-7491-DELTA."
    doc_16k = (hay_unit * 320) + "\n" + needle + "\n" + (hay_unit * 320)
    return [
        {"id": "p01_code", "needle": None, "max_tokens": 96, "prompt": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted. Output code only."},
        {"id": "p02_math", "needle": "42", "max_tokens": 64, "prompt": "Compute (17 * 13 - 11) // 5 cleanly step by step, and end with FINAL: <number>."},
        {"id": "p03_cuda", "needle": None, "max_tokens": 96, "prompt": "Explain in 3 concise bullet points why CUDA Unified Virtual Addressing (UVA) pinned memory outperforms managed page-fault memory for sparse MoE expert streaming on Grace-Blackwell."},
        {"id": "p04_json", "needle": None, "max_tokens": 80, "prompt": 'Return ONLY valid minified JSON with keys "host", "gpu_hbm_gib", "nvme_raid" for values "gb300", 250.7, "raid0".'},
        {"id": "p05_logic", "needle": None, "max_tokens": 96, "prompt": "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You pick one fruit from the box labeled Mixed and get an Apple. Identify all three boxes in 3 short lines."},
        {"id": "p06_rust", "needle": None, "max_tokens": 96, "prompt": "Write a minimal Rust function `fn crc_xor(bytes: &[u8]) -> u8` that XOR-folds all bytes without unsafe code."},
        {"id": "p07_sql", "needle": None, "max_tokens": 80, "prompt": "Write a single SQL query returning the top 3 departments by average salary from table `employees(id, dept, salary)` having at least 5 employees."},
        {"id": "p08_systems", "needle": None, "max_tokens": 96, "prompt": "Why does O_DIRECT require both buffer address and file offset/length alignment to the block device logical sector size? Answer in 3 sentences."},
        {"id": "p09_fact", "needle": None, "max_tokens": 80, "prompt": "Summarize the difference between TCP Reno and BBR congestion control in 3 crisp sentences."},
        {"id": "p10_needle16k", "needle": "COBALT-7491-DELTA", "max_tokens": 48, "prompt": doc_16k + "\nQuestion: What is the exact secret calibration checksum for Station-9B? Reply with ONLY the checksum string."},
    ]


def run_parity(base: str, model: str, out_path: str, baseline_path: str | None) -> None:
    prompts = build_parity_prompts()
    results = []
    for p in prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": p["prompt"]}],
            "max_tokens": p["max_tokens"],
            "temperature": 0.0,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 5,
            "chat_template_kwargs": {"thinking": False},
        }
        resp, ms = post_json(base, "/v1/chat/completions", payload)
        ch = resp["choices"][0]
        text = ch["message"].get("content") or ""
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        tokens = [it.get("token", "") for it in lp_items]
        logprobs = [float(it.get("logprob", 0.0)) for it in lp_items]
        needle_ok = True if p["needle"] is None else (p["needle"] in text)
        results.append({
            "id": p["id"],
            "elapsed_ms": round(ms, 2),
            "prompt_tokens": resp["usage"]["prompt_tokens"],
            "completion_tokens": resp["usage"]["completion_tokens"],
            "text": text,
            "tokens": tokens,
            "logprobs": logprobs,
            "needle_ok": needle_ok,
        })
        print(
            f"  [parity {p['id']:13s}] ptok={resp['usage']['prompt_tokens']:5d} "
            f"ctok={resp['usage']['completion_tokens']:3d} needle={needle_ok} {ms:.1f}ms",
            flush=True,
        )

    summary = {"prompts": results, "all_needles_ok": all(r["needle_ok"] for r in results)}
    if baseline_path and Path(baseline_path).is_file():
        base_data = json.loads(Path(baseline_path).read_text())
        base_by_id = {r["id"]: r for r in base_data["prompts"]}
        cmp = []
        tot_tok = exact_tok = 0
        lp_diffs = []
        exact_text = 0
        for r in results:
            b = base_by_id[r["id"]]
            same_txt = (r["text"] == b["text"])
            if same_txt:
                exact_text += 1
            n = min(len(r["tokens"]), len(b["tokens"]))
            m = sum(1 for i in range(n) if r["tokens"][i] == b["tokens"][i])
            tot_tok += max(len(r["tokens"]), len(b["tokens"]))
            exact_tok += m
            # Compare logprobs across the common prefix where tokens match
            prefix_diffs = []
            for i in range(n):
                if r["tokens"][i] != b["tokens"][i]:
                    break
                d = abs(r["logprobs"][i] - b["logprobs"][i])
                prefix_diffs.append(d)
                lp_diffs.append(d)
            cmp.append({
                "id": r["id"],
                "exact_text": same_txt,
                "token_match": f"{m}/{max(len(r['tokens']), len(b['tokens']))}",
                "first_diverge_idx": next((i for i in range(n) if r["tokens"][i] != b["tokens"][i]), None),
                "prefix_lp_mean_diff": round(sum(prefix_diffs) / max(1, len(prefix_diffs)), 5),
                "prefix_lp_max_diff": round(max(prefix_diffs) if prefix_diffs else 0.0, 5),
            })
        summary["comparison_vs_baseline"] = {
            "exact_text_prompts": f"{exact_text}/{len(results)}",
            "token_agreement_pct": round(exact_tok / max(1, tot_tok) * 100.0, 2),
            "common_prefix_lp_mean_abs_diff": round(sum(lp_diffs) / max(1, len(lp_diffs)), 5),
            "common_prefix_lp_max_abs_diff": round(max(lp_diffs) if lp_diffs else 0.0, 5),
            "per_prompt": cmp,
        }
        print("  [PARITY SUMMARY]", json.dumps(summary["comparison_vs_baseline"], indent=2), flush=True)

    Path(out_path).write_text(json.dumps(summary, indent=2))


def run_prefill(base: str, model: str, out_path: str, tag: str) -> None:
    # Frozen unit body so prompt token count is identical across arms;
    # unique 12-char tag appears ONLY in the 1-line preamble & needle so cold cache never hits.
    unit = (
        "Station diagnostic stream R69: PCIe Gen6 link status nominal, C2C coherent window "
        "active, HBM3e temperature 44C, RAID0 XFS stripe alignment verified across NVMe lanes. "
    )
    needle = f"FINAL-PASSCODE-{tag}-88421"
    doc = f"RUN-HEADER:{tag}\n" + (unit * 2030) + "\n" + needle + "\n" + (unit * 2030)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": doc + "\nWhat is the exact FINAL-PASSCODE string? Reply with ONLY the string."}],
        "max_tokens": 24,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    ttft_ms = None
    text_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data_s = line[6:]
            if data_s == "[DONE]":
                break
            obj = json.loads(data_s)
            if obj.get("usage"):
                usage = obj["usage"]
            chs = obj.get("choices") or []
            if chs:
                delta = (chs[0].get("delta") or {}).get("content")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(delta)
    total_ms = (time.perf_counter() - t0) * 1000.0
    txt = "".join(text_parts)
    ptok = int(usage.get("prompt_tokens", 0))
    prefill_tps = ptok / max(1e-6, (ttft_ms or total_ms) / 1000.0)
    res = {
        "tag": tag,
        "prompt_tokens": ptok,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "ttft_ms": round(ttft_ms or total_ms, 2),
        "total_ms": round(total_ms, 2),
        "prefill_tok_s": round(prefill_tps, 1),
        "needle_ok": needle in txt,
        "text": txt,
    }
    print(f"  [prefill {tag}] ptok={ptok} ttft={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) needle={res['needle_ok']}", flush=True)
    Path(out_path).write_text(json.dumps(res, indent=2))


def run_tool(base: str, model: str, out_path: str) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Check disk health on host gb300 for mount /models."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "check_disk_health",
                    "description": "Inspect NVMe SMART and filesystem free space.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "host": {"type": "string"},
                            "mount": {"type": "string"},
                        },
                        "required": ["host", "mount"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
        "chat_template_kwargs": {"thinking": False},
    }
    resp, ms = post_json(base, "/v1/chat/completions", payload)
    msg = resp["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    ok = False
    args_parsed = None
    if tcs and tcs[0]["function"]["name"] == "check_disk_health":
        args_parsed = json.loads(tcs[0]["function"]["arguments"])
        ok = args_parsed.get("host") == "gb300" and args_parsed.get("mount") == "/models"
    res = {"ok": ok, "elapsed_ms": round(ms, 2), "tool_calls": tcs, "args": args_parsed}
    print(f"  [tool_json] ok={ok} {ms:.1f}ms args={args_parsed}", flush=True)
    Path(out_path).write_text(json.dumps(res, indent=2))


def run_bitflip(base: str, model: str, out_path: str, phase: str) -> None:
    unit = (
        "System audit record R69-BITFLIP-32K: telemetry verified across Grace-Blackwell C2C "
        "links, coherent page tables locked, NVMe direct IO alignment clean across stripes. "
    )
    needle = "BITFLIP-SENTINEL-AMBER-30947"
    doc = (unit * 560) + "\n" + needle + "\n" + (unit * 560)
    m_before, raw_before = fetch_metrics(base)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": doc + "\nWhat is the exact BITFLIP-SENTINEL code and summarize the record in one sentence?"}],
        "max_tokens": 48,
        "temperature": 0.0,
        "seed": 123,
        "logprobs": True,
        "chat_template_kwargs": {"thinking": False},
    }
    resp, ms = post_json(base, "/v1/chat/completions", payload)
    m_after, raw_after = fetch_metrics(base)
    ch = resp["choices"][0]
    text = ch["message"].get("content") or ""
    lp_items = (ch.get("logprobs") or {}).get("content") or []
    res = {
        "phase": phase,
        "elapsed_ms": round(ms, 2),
        "prompt_tokens": resp["usage"]["prompt_tokens"],
        "completion_tokens": resp["usage"]["completion_tokens"],
        "needle_ok": needle in text,
        "text": text,
        "tokens": [it.get("token", "") for it in lp_items],
        "logprobs": [float(it.get("logprob", 0.0)) for it in lp_items],
        "metrics_before": m_before,
        "metrics_after": m_after,
        "metrics_raw_before": raw_before,
        "metrics_raw_after": raw_after,
        "ext_hits_delta": round(
            m_after.get("vllm:external_prefix_cache_hits_total", 0.0)
            - m_before.get("vllm:external_prefix_cache_hits_total", 0.0),
            1,
        ),
        "load_bytes_delta": round(
            m_after.get("vllm:kv_offload_load_size_sum", 0.0)
            - m_before.get("vllm:kv_offload_load_size_sum", 0.0),
            1,
        ),
    }
    print(
        f"  [bitflip {phase:10s}] ptok={res['prompt_tokens']} {ms:.1f}ms "
        f"ext_hits={res['ext_hits_delta']} load_B={res['load_bytes_delta']} "
        f"needle={res['needle_ok']} text={text[:90]!r}",
        flush=True,
    )
    Path(out_path).write_text(json.dumps(res, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parity", "prefill", "tool", "bitflip"])
    ap.add_argument("--base", default="http://127.0.0.1:30016")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--tag", default="cold114k")
    ap.add_argument("--phase", default="cold")
    args = ap.parse_args()

    if args.mode == "parity":
        run_parity(args.base, args.model, args.out, args.baseline)
    elif args.mode == "prefill":
        run_prefill(args.base, args.model, args.out, args.tag)
    elif args.mode == "tool":
        run_tool(args.base, args.model, args.out)
    elif args.mode == "bitflip":
        run_bitflip(args.base, args.model, args.out, args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
