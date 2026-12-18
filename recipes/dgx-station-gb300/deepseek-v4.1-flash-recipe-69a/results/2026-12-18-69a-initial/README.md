# Recipe 69a Initial Verification Bundle (`2026-12-18-69a-initial`)

Raw JSON receipts and live hardware snapshot collected on `2026-12-18` on the DGX Station GB300 (`1× GB300` + `1× RTX PRO 6000 Blackwell Max-Q`, driver `595.112.07`, kernel `7.0.0-1027-nvidia-64k`, `vllm/vllm-openai:r69-nightly-124544149d`).

## Contents
- `system.json` — live hardware snapshot collected via `scripts/collect_system_snapshot.sh` (serial hostname sanitized).
- `raw/pr58031-abd/` — matched 3-run A/B/D control for upstream PR `#75483` (`Fixes #58031`, DSpark OFF, `61.17 GiB` offloaded, `24.77 GiB` KV).
- `raw/phaseW-glp/` — 1× GB300 E2 v2 `W0 (alpha=0)` stock-parity arm and `W1 (alpha=1.0)` GLP v3 steering arm.
- `raw/phase3-dual-gpu/` — Dual-GPU `uniform-291-93` Marlin W4A16 (`1,618.8 tok/s` C32) and CUTLASS MXFP4×MXFP8 (`33.7K` prefill, `1,536.7 tok/s` C32) arms with power logs and peer telemetry.
- `raw/phase3-u269-stretch/` — Dual-GPU stretch `uniform-269-115` (`36.19 GiB` active HBM KV, `1,403.0 tok/s` C32 Marlin, `225.3 ms` cross-restart 170.6K L3 NVMe SSD KV restore).
- `raw/gate4-blackfrost/` — Opt-in `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`aa419736`) 1× GB300 smoke receipts.
