# DeepSeek-V4.1-Flash-1214 · Recipe 69a on DGX Station GB300 (upstream vLLM + L3 NVMe KV + Dual-GPU Peer Sidecar)

Recipe 69a is our from-scratch, lossless, upstream-first **vLLM** (`vllm@124544149d`) foundation for
**DeepSeek-V4.1-Flash-1214** on a DGX Station GB300 (`250.7 GiB` HBM3e + `494.5 GiB` Grace LPDDR5X) with an optional
in-chassis **RTX PRO 6000 Blackwell Max-Q** (`95.6 GiB` GDDR7) cold-expert peer sidecar.

> **Explicit North-Star Goal — Soundly Beat Pg67c:** Recipe 69a is an **experimental** milestone, **not promoted to
> `:30006`**. Our explicit goal for Recipe 69 (`69b → 69c → ...`) is to **soundly beat our old
> [Pg67c sidecar recipe](../deepseek-v4.1-flash-vllm-uva-dspark-sidecar/README.md)** across single-stream decode,
> high-concurrency throughput, prefill latency, and KV capacity — while staying on clean upstream vLLM with native L3
> NVMe SSD KV persistence and contributing real wins upstream.

## Status

**Research update (December 20):** [Inside a 69b decoding round](../../../research/recipe-69b-gb300/README.md) covers the Grace experiment, draft regressions and timing data. It does not change the 69a launch or its results.

![Recipe 69a card: DeepSeek-V4.1-Flash-1214 on DGX Station GB300](card.png)

- **Version:** `69a` (`experimental`, published `2026-12-18`, **NOT serving `:30006`**).
- **What 69a proves today:**
  - Clean upstream `vllm/vllm-openai:r69-nightly-124544149d` (`0.36.0rc1`, PyTorch `2.14.0+cu132`, FlashInfer `0.7.7`, Triton `3.8.0`) on lossless `DeepSeek-V4.1-Flash-1214` weights (`8108c1f4`).
  - Native **L3 NVMe SSD `O_DIRECT` KV persistence** (`TieringOffloadingSpec`) with mandatory per-variant namespace isolation: **225.3 ms** cross-restart warm restore of a **170.6K-token** prompt (`757K tok/s` effective, `324 MB` on disk, `needle=True`) — even across a GPU-0 Marlin → CUTLASS backend swap.
  - **Dual-Mode split-bucket MoE** behind one `ColdBucket` (`begin`/`finish`) seam:
    - **1× GB300 (`single-u291`):** `291` hot / `93` cold with cold scales in Grace UVA → `20.51 GiB` active HBM KV (`+22.9%` vs stock), `810.6 tok/s` C32, `150.3 tok/s` C1, `36.9K` cold prefill, `0 MiB` GPU 0.
    - **Dual-GPU `u291` (`dual-u291`):** `3,720` cold slabs (`65.5 GiB`) computed on RTX PRO 6000 via `r69-peer-cold` v2 (`MXFP8` wire, `6.20 µs` HBM skip fast-path, 280 pre-captured GPU-0 CUDA graphs) → **`1,618.8 tok/s` C32 (`3.57×` stock / `2.00×` 1× UVA)**, `1,099.3` C16, `745.6` C8, `0 GiB` Grace cold RAM.
    - **Dual-GPU Stretch `u269` (`dual-u269`):** `4,600` cold slabs (`80.9 GiB`) on GPU 0 → **`36.19 GiB` active HBM KV (`2.17×` stock)**, **`1,403.0 tok/s` C32 (`3.10×` stock)**, `883.8 W` peak, `104,411` cross-GPU calls, `0` errors.
  - **Upstream vLLM PR open:** [vllm-project/vllm#75483](https://github.com/vllm-project/vllm/pull/75483) (`Fixes #58031`) skips FlashInfer FP4 MoE autotune benchmarking on UVA host-resident layers (`11m 24s` cold / `1.8s` warm vs `>100m` timeout unpatched, beating `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS` at every concurrency).
  - **Opt-in variants verified:** `msuiche/weightless` GLP v3 (`alpha=0` `10/10` exact parity; `alpha=1.0` `+80 MiB` VRAM with isolated L3 KV) and `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`aa419736`, byte-identical `config.json`, `1.7s` warm cache reuse).
- **Related write-up:** [Recipe 69 living lab post on al-engr.com](https://al-engr.com/recipe-69-vllm-gb300.html).

## At a glance

### Honest Standing vs Old Champion Pg67c (Target to Soundly Beat)

| Metric | Old Champion **Pg67c** (`v0.31.0` + 26 Garner hacks, 1017) | **Recipe 69a** (clean `vllm@124544149d`, 1214) | Status / Gap |
|---|---:|---:|---|
| **C1 decode** | **`389.4`** (`lil-bench`) / **`498.9`** (`5-class T=1`, `7.21 ms/step`) | `139.6` (`2G u291`) / `150.3` (`1G u291`) (`distinct_bench T=0`) | **69a ~2.6× behind** *(primary 69b target)* |
| **C8 decode** | **`1,266.8`** (`lil-bench`) / `1,091` (`gt_mix`) | `745.6` (`2G u291 Marlin`) | **69a ~1.7× behind** |
| **C16 decode** | **`2,401–2,455`** (`v41bench_tf`) | `1,099.3` (`2G u291 Marlin`) | **69a ~2.2× behind** |
| **C32 decode** | **`2,405–2,431`** (`lil-bench`) / **`3,909–3,966`** (`v41bench_tf` warmed) | `1,618.8` (`2G u291 Marlin`) / `1,403.0` (`2G u269`) | **69a ~1.5–2.4× behind** |
| **Cold prefill** | **`45.5K`** (32K) · **`43.7K`** (131K) · **`41.2K`** (300K) | `33.7K` (`2G CUTLASS`) · `36.9K` (`1G E2 v2`) · `40.1K` (`1G E2`) | **69a ~1.2× behind on 2G** |
| **Active HBM KV** | `11.81M` tok (`h255`, 129 cold on GPU 0) | `20.80 GiB` (`u291`) / **`36.19 GiB`** (`u269`, `2.17×` stock) | **Competitive & scaling** |
| **Persistent L3 NVMe SSD KV** | None (`48 GiB` RAM only) | **Native `O_DIRECT` (`225.3 ms` 170.6K warm restore = `757K/s`)** | **69a WINS** |
| **Codebase / Upstream** | Frozen `v0.31.0` + 20 patches + 26 fastpath hacks | Clean upstream `vllm@124544149d` + **PR `#75483` open** | **69a WINS** |

## What this runs

- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`), `510.3 GB`, lossless unmodified MXFP4 routed experts + FP8 attention & Engram, in-checkpoint DSpark (`mtp.{0,1,2}`), full `1,048,576`-token context, `fp8_ds_mla` KV cache.
- **Engine:** Upstream `vllm/vllm-openai:r69-nightly-124544149d` (`0.36.0rc1.dev217+g124544149`, PyTorch `2.14.0+cu132`, FlashInfer `0.7.7`, Triton `3.8.0`) on both GPUs.
- **Split-Bucket MoE Overlay (`scripts/apply_e2_overlay.py`):** Splits each of the 40 MoE layers into HBM-resident hot experts (FlashInfer `trtllm_fp4_block_scale_moe`) and a pluggable `ColdBucket` (`begin`/`finish`) routed either to pinned Grace UVA (`single-u291`) or to the RTX PRO 6000 peer sidecar (`dual-u291` / `dual-u269`).
- **Dual-GPU Peer Sidecar (`scripts/r69_peer_cold_v2_{shm,server,client}.py`):** Out-of-tree two-process worker on GPU 0 over zero-copy `/dev/shm` using MXFP8 activation transport (`-48%` PCIe bytes), an HBM-resident active-row scan (`6.20 µs` skip fast-path when a layer hits zero cold experts), PTX `st.release.sys.global`/`ld.acquire.sys`/`__ldcv` barriers + ARM64 acquire/release host atomics, `M=2048` pre-warm before capturing 280 GPU-0 CUDA graphs (40 layers × `[1,2,4,8,16,32,64]`), and fail-closed server exit (`OFF_SERVER_READY = 3`). Supports both `Marlin` W4A16 and `CUTLASS` MXFP4×MXFP8 backends.
- **Persistent L3 NVMe SSD KV (`TieringOffloadingSpec`):** `24 GiB` CPU tier + `100 GiB` `fs` `O_DIRECT` tier on `/models/r69-kvcache/<ns>/` with distinct `PYTHONHASHSEED` per mode/model variant.

## Hardware

- **Compute GPU (GPU 1):** NVIDIA GB300 (`250.7 GiB` visible HBM3e, `1,300 W` cap, `SM103a`, coherent NVLink-C2C to Grace).
- **Optional Sidecar GPU (GPU 0):** NVIDIA RTX PRO 6000 Blackwell Max-Q (`95.6 GiB` visible GDDR7, `300 W` cap, `SM120`, PCIe via Grace root complex, P2P unsupported).
- **Host:** 72-core NVIDIA Grace Neoverse-V2 (`aarch64`), `494.5 GiB` LPDDR5X (no swap), local NVMe RAID0 `/models` (`FDP` disabled).
- **Observed snapshot (`2026-12-18`):** Ubuntu `24.04.5 LTS`, kernel `7.0.0-1027-nvidia-64k`, NVIDIA driver `595.112.07`, CUDA `13.2`, Docker `29.1.3` (`results/2026-12-18-69a-initial/system.json`).

## Software

- **Image:** `vllm/vllm-openai:r69-nightly-124544149d` (`sha256:4fbf3183cc7328f6992864f48360ef4367100f039b8ac32ecb4bd74c6275ba6a`).
- **Libraries:** `vllm 0.36.0rc1.dev217+g124544149`, `torch 2.14.0+cu132`, `flashinfer 0.7.7`, `triton 3.8.0`.
- **Upstream patch:** `patches/vllm-pr75483-uva-skip-fp4-moe-autotune.patch` (`sha256: 7569c95844b55374564f8558badf78db602f7d72ae96a3a6211a18ed90a63e09`), open as [vllm-project/vllm#75483](https://github.com/vllm-project/vllm/pull/75483).
- **Recipe scripts (`scripts/`):**
  - `launch-69a.sh` / `rollback-69a.sh` — unified dual-mode launcher (`dual-u291`, `dual-u269`, `single-u291`) and clean teardown.
  - `build_expert_plans.py` — builds uniform `291/93` and `269/115` split-bucket plans (`language_model.model.layers.{l}.ffn.experts`).
  - `apply_e2_overlay.py`, `r69_peer_cold_v2_{shm,server,client}.py` — split-bucket MoE overlay + dual-GPU sidecar protocol.
  - `apply_weightless_overlay.py`, `r69_glp_steer.py` — opt-in `msuiche/weightless` GLP v3 hook.
  - `e2_eval_suite.py`, `run_phase3_dual_gpu_gate.sh`, `run_phase3_u269_stretch.sh`, `run_phaseW_glp_gate.sh`, `run_gate4_blackfrost_smoke.sh` — reproducible silicon gate scripts.

## Launch

1. Generate the split-bucket residency plans (once per checkpoint):
   ```bash
   python3 scripts/build_expert_plans.py \
     --trace /models/r69-plans/trace_1214.json \
     --out-dir /models/r69-plans
   ```
2. Start Recipe 69a on an isolated test port (`30016` — does **not** touch `:30006`):
   ```bash
   # Dual-GPU peak throughput (291 hot / 93 cold, Marlin W4A16 on GPU 0)
   MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe \
   R69_MODE=dual-u291 PORT=30016 bash scripts/launch-69a.sh up

   # Dual-GPU stretch KV (269 hot / 115 cold, 36.19 GiB active HBM KV)
   R69_MODE=dual-u269 R69_PEER_BACKEND=marlin PORT=30016 bash scripts/launch-69a.sh up

   # Single-GPU 1x GB300 UVA only (0 MiB on GPU 0)
   R69_MODE=single-u291 PORT=30016 bash scripts/launch-69a.sh up
   ```

## Verify

```bash
PORT=30016 bash scripts/launch-69a.sh verify
```

Verify in boot logs:
1. Sidecar logs `PEER_V2_READY` (in `dual-*` modes) after `M=2048` pre-warm and 280 GPU-0 CUDA graph captures.
2. Server logs `E2` split-bucket counts (`291 hot / 93 cold` or `269 / 115`), `OffloadingConnector` with `TieringOffloadingSpec`, and active GPU KV pool (`20.51` / `20.80` / `36.19 GiB`).
3. Run `python3 scripts/e2_eval_suite.py --base-url http://127.0.0.1:30016/v1 --model dsv41-r69a` to check greedy parity, tool-call JSON validity, 170.6K needle recall, and C1/C8/C16/C32 throughput.

## Results

All raw JSON receipts live under [`results/2026-12-18-69a-initial/raw/`](results/2026-12-18-69a-initial/README.md).

### 1. Recipe 69a Dual-Mode & Opt-In Scoreboard (`DeepSeek-V4.1-Flash-1214`, `vllm@124544149d`, `--max-num-seqs 32`, `e2_eval_suite.py`)

| Arm / Mode | Active HBM KV | Prefill / Warm L3 | C1 | C8 | C16 | C32 | Notes / Power |
|---|---:|---|---:|---:|---:|---:|---|
| **2-GPU `u291-93` Marlin** *(65.5G GPU0)* | `20.80 GiB` | `22.6K` (`True`) | `139.6` | **`745.6`** | **`1,099.3`** | **`1,618.8`** | `3.57×` stock / `2.00×` 1× UVA, `0 GiB` Grace cold RAM, peak `1,049.5 W` |
| **2-GPU `u291-93` CUTLASS** *(65.5G GPU0)* | `20.80 GiB` | **`33.7K`** (`True`) | `119.7` | `676.8` | `1,048.9` | `1,536.7` | `+49%` prefill vs Marlin, peak `940.7 W` |
| **2-GPU `u269-115` Marlin** *(80.9G GPU0)* | **`36.19 GiB`** | `19.9K` (`True`, `324 MB` L3) | `127.6` | `669.1` | `946.1` | **`1,403.0`** | **`2.17×` HBM KV** + `3.10×` stock C32, peak `883.8 W` |
| **2-GPU `u269-115` CUTLASS + Warm L3** | **`36.19 GiB`** | **`225.3 ms` warm (`757K/s`, `True`)** | `129.6` | `601.7` | `871.9` | `1,302.8` | Cross-restart 170.6K L3 NVMe restore across backend swap, peak `844.5 W` |
| **1× GB300 E2 v2 `W0` (`alpha=0.0`)** | `20.51 GiB` | `36.9K` (`True`) | `150.3` | `368.4` | `514.6` | `810.6` | `10/10` exact parity (`0.00000` LP diff), `0 MiB` GPU 0 |
| **1× GB300 E2 v2 `W1` (GLP v3 `alpha=1.0`)** | `20.43 GiB` | `32.2K` (`True`) | `126.4` | `366.5` | `519.4` | `772.3` | `+80 MiB` VRAM, isolated L3 KV, CUDA graphs + DSpark + `tool_json` PASS |
| **1× GB300 E2 v2 Blackfrost `aa419736`** | `20.51 GiB` | `36.5K` (`88421` suffix*) | **`154.4`** | `376.1` | `515.6` | `824.3` | Byte-identical `config.json`, `1.7s` warm autotune hit, 16K `10/10` exact |

### 2. Matched Upstream PR `#75483` (`Fixes #58031`) A/B/D Control (DSpark OFF, `61.17 GiB` offloaded, `24.77 GiB` KV, 3-run median)

| Arm | MoE Cold Tune | Warm Reuse | C1 | C8 | C32 |
|---|---:|---:|---:|---:|---:|
| **Arm A (unpatched control)** | Timed out (`13/21`, `>100m`) | — | — | — | — |
| **Arm B (`VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS`)** | skipped (`260.6s` boot) | — | `102.8` | `218.3` | `360.7` |
| **Arm D (PR `#75483`)** | **`11m 24s` (`21/21` HBM)** | **`1.8 s`** | **`104.4` (`+1.6%`)** | **`224.5` (`+2.8%`)** | **`372.9` (`+3.4%`)** |

## Known limits

1. **Does not yet beat Pg67c on decode throughput or single-stream latency:** Pg67c (`389.4` `lil-bench` C1 / `498.9` 5-class T=1 / `7.21 ms` step / `2,405–3,966` C32) remains significantly faster than Recipe 69a (`139.6–150.3` C1 / `1,618.8` C32 on `distinct_bench`). Closing this gap and soundly beating Pg67c is the explicit goal of Recipe 69b+.
2. **Peer doorbell poll overhead:** `r69-peer-cold` v2 polls `/dev/shm` from a Python loop on Grace (`~526 µs` mean wait per active cold layer), adding heavy serial stall on C1 steps whenever cold experts fire. Moving polling into a persistent GPU-0 kernel and optimizing attention/drafting/scheduling are required.
3. **No full T2/T3 quality battery or 48 h soak yet:** GSM8K-1319, BFCL held-out, MMLU-Pro-1000, teacher-forced bracket, `llm-inference-bench` yardstick, and 48 h soak are pending; `:30006` stays dark.
4. **No scheduler interleaving overlays yet:** Pg63/Pg64 prefill cadence + prefill yield and Pg67c capture rung 384 are not yet included in 69a.
5. **Blackfrost 171K needle prefix quirk:** Blackfrost `1214-DERISKED-FP8` recalled the exact 5-digit suffix (`blackfrost-cold-171k-88421`) from 170.6K tokens but omitted `R69-NEEDLE-`, causing strict substring `needle_ok=false`.

## Rollback

```bash
bash scripts/rollback-69a.sh
```

Stops and removes `r69a-gb300` and `r69a-peer-gpu0` (`docker stop -t 25`), scrubs `/dev/shm/r69_*` and
`/dev/shm/vllm_offload_*.mmap*`, and verifies `0 MiB` compute VRAM. Production lane `:30006` is never touched by
Recipe 69a; to restore Pg67c explicitly, use the [Pg67c recipe launcher](../deepseek-v4.1-flash-vllm-uva-dspark-sidecar/README.md).

## Credits

- **Upstream vLLM, FlashInfer, and FlashMLA communities** for native `TieringOffloadingSpec`, `trtllm_fp4_block_scale_moe`, and `DeepSeek-V4.1-Flash` support.
- **Garner McCloud (`garnermccloud/dgx-station-recipes`), `original-el8`, and `RonanLabsAI`** for pioneering the GB300 + RTX PRO 6000 peer-sidecar architecture that set our Pg67c benchmark target.
- **Local Inference Lab (`local-inference-lab`)** for `b12x` / SM120 Blackwell kernel engineering and `llm-inference-bench`.
- **`msuiche` (`msuiche/weightless`)** for GLP v3 steering and **Blackfrost Research** for `DeepSeek-V4.1-Flash-1214-DERISKED-FP8`.
- **Advisory review:** Claude Fable 5.2 (adversarial code/patch review on PR `#75483`) and GPT-6.3 Astra 5.3 (systems/upstream design review).
