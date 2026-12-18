#!/usr/bin/env bash
# Phase 3 Dual-GPU Gate: GB300 (GPU 1, SM103a) + RTX PRO 6000 (GPU 0, SM120)
# Isolated two-process Option B sidecar (`r69-peer-cold` v2 MXFP8 wire):
#   - Zero cross-architecture CUDA contexts (GPU 0 & GPU 1 in separate containers)
#   - Fused active-row compaction + 6.2 us HBM skip fast-path inside GPU-1 CUDA graphs
#   - Pre-captured per-(layer, bucket) CUDA graphs on GPU 0 (buckets 1..64)
#   - Reuses persisted 252-entry E2 v2 uniform-291-93 hot autotune cache (~1.8s tune!)
#   - Arm P1: uniform-291-93 + Marlin W4A16 (GPU 0)
#   - Arm P2: uniform-291-93 + CUTLASS MXFP4xMXFP8 (GPU 0)
set -euo pipefail

IMAGE="vllm/vllm-openai:r69-nightly-124544149d"
MODEL="/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe"
E2_SRC="/models/recipe69-src/vllm-e2"
PLANS="/models/r69-plans"
PLAN_FILE="$PLANS/dsv41-1214-uniform-291-93.json"
CACHE_U291="/models/r69-cache/vllm-e2v2-u291-124544149d"
KV_DIR="/models/r69-kvcache/r69-1214-phase3-peer"
BENCH="/home/milo/dsv41/bridge-runs/20261216-86-pg67c-on-1214-calibration/job/payload/scripts/distinct_bench.py"
PARITY_BASE="/models/r69-e2-runs/step7a/parity_s7_u291_e2v2_fulltune.json"
OUT="/models/r69-e2-runs/phase3-dual-gpu"
SHM_FILE="/dev/shm/r69_peer_cold_v2.shm"
CTR_SRV="r69-peer-gpu0"
CTR_VLLM="r69-peer-gpu1"
PORT=30016
BASE="http://127.0.0.1:${PORT}"

mkdir -p "$OUT" "$KV_DIR" /models/r69-cache/torch-ext-gpu0 /models/r69-cache/torch-ext-gpu1

stop_clean() {
  for c in "$CTR_VLLM" "$CTR_SRV"; do
    if docker ps -a --format '{{.Names}}' | grep -qx "$c"; then
      docker stop -t 25 "$c" >/dev/null 2>&1 || true
      docker rm -f "$c" >/dev/null 2>&1 || true
    fi
  done
  sudo -n rm -f "$SHM_FILE" /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
}
trap stop_clean EXIT

precheck() {
  stop_clean
  local running
  running=$(docker ps --format '{{.Names}}')
  [ -z "$running" ] || { echo "ABORT: active containers: $running" >&2; exit 1; }
  local root_avail
  root_avail=$(df -BG / | awk 'NR==2{gsub("G","",$4); print $4}')
  [ "$root_avail" -ge 400 ] || { echo "ABORT: / < 400 GiB free"; exit 1; }
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw --format=csv,noheader
  df -h /dev/shm /models /
}

wait_peer_ready() {
  local tag="$1"
  local t0=$(date +%s)
  for _ in $(seq 1 120); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$CTR_SRV"; then
      echo "ERROR: GPU-0 sidecar $CTR_SRV exited early during $tag!"
      docker logs "$CTR_SRV" > "$OUT/${tag}.gpu0.log" 2>&1 || true
      tail -n 40 "$OUT/${tag}.gpu0.log"
      return 1
    fi
    if docker logs "$CTR_SRV" 2>&1 | grep -q "READY on"; then
      echo "[gpu0-ready $tag] RTX PRO 6000 sidecar READY in $(( $(date +%s) - t0 ))s"
      docker logs "$CTR_SRV" > "$OUT/${tag}.gpu0.log" 2>&1 || true
      grep -E "Loaded|Captured|READY" "$OUT/${tag}.gpu0.log"
      return 0
    fi
    sleep 3
  done
  echo "ERROR: GPU-0 sidecar $CTR_SRV timed out waiting for READY!"
  docker logs "$CTR_SRV" > "$OUT/${tag}.gpu0.log" 2>&1 || true
  tail -n 40 "$OUT/${tag}.gpu0.log"
  return 1
}

wait_vllm_ready() {
  local tag="$1" max_wait="$2"
  local t0=$(date +%s) ready=0
  for _ in $(seq 1 $((max_wait / 5))); do
    if curl -sf "$BASE/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CTR_VLLM"; then
      echo "ERROR: GPU-1 $CTR_VLLM exited early during $tag!"
      docker logs "$CTR_VLLM" > "$OUT/${tag}.gpu1.log" 2>&1 || true
      tail -n 60 "$OUT/${tag}.gpu1.log"
      return 1
    fi
    sleep 5
  done
  local elapsed=$(( $(date +%s) - t0 ))
  docker logs "$CTR_VLLM" > "$OUT/${tag}.gpu1.log" 2>&1 || true
  if [ "$ready" -ne 1 ]; then
    echo "ERROR: $tag did not become ready within ${max_wait}s"
    return 1
  fi
  echo "[gpu1-ready $tag] vLLM healthy in ${elapsed}s"
  grep -E "Sealed UVA|Model loading took|Available KV cache|Worker startup took" "$OUT/${tag}.gpu1.log" | tail -10 | tee "$OUT/${tag}.gates.txt"
}

dump_shm_telemetry() {
  local tag="$1"
  python3 - "$SHM_FILE" "$OUT/telemetry_${tag}.json" <<'PY'
import json, mmap, os, struct, sys
shm_path, out_path = sys.argv[1], sys.argv[2]
fd = os.open(shm_path, os.O_RDONLY)
mm = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ)
req_seq = struct.unpack_from("<I", mm, 64)[0]
done_seq, done_status, watchdog_err = struct.unpack_from("<III", mm, 128)
wait_ns, calls, skips, act, inp = struct.unpack_from("<QQQQQ", mm, 192)
data = {
    "req_seq": req_seq,
    "done_seq": done_seq,
    "done_status": done_status,
    "watchdog_err": watchdog_err,
    "peer_calls": calls,
    "active_rows": act,
    "input_rows_on_calls": inp,
    "active_row_pct_on_calls": round(100.0 * act / max(1, inp), 2),
    "mean_wait_us": round(wait_ns / 1000.0 / max(1, calls), 2),
    "total_wait_ms": round(wait_ns / 1e6, 2),
}
mm.close()
os.close(fd)
with open(out_path, "w") as f:
    json.dump(data, f, indent=2)
print(f"[telemetry {os.path.basename(out_path)}] {json.dumps(data)}")
PY
}

run_dual_arm() {
  local tag="$1" backend="$2"
  echo "============================================================"
  echo "[$tag] DUAL-GPU GB300 + RTX PRO 6000 (backend=$backend)"
  echo "============================================================"
  stop_clean

  # 1. Boot isolated RTX PRO 6000 (GPU 0, SM120) sidecar container
  docker run -d --name "$CTR_SRV" \
    --device nvidia.com/gpu=0 --ipc=host \
    --ulimit core=0 --ulimit memlock=-1 \
    -e FLASHINFER_CUDA_ARCH_LIST=12.0a \
    -e PYTHONPATH=/r69 \
    -v /home/milo/r69:/r69:ro \
    -v /models/r69-cache/torch-ext-gpu0:/root/.cache/torch_extensions \
    -v "$MODEL:/model:ro" \
    -v "$PLANS:/plans:ro" \
    --entrypoint python3 \
    "$IMAGE" \
    /r69/r69_peer_cold_v2_server.py \
    --model /model \
    --plan /plans/dsv41-1214-uniform-291-93.json \
    --shm "$SHM_FILE" \
    --backend "$backend" \
    >/dev/null

  wait_peer_ready "$tag"

  # 2. Boot isolated GB300 (GPU 1, SM103a) vLLM container talking via zero-copy SHM
  docker run -d --name "$CTR_VLLM" \
    --device nvidia.com/gpu=1 --ipc=host --network=host \
    --ulimit core=0 --ulimit memlock=-1 --ulimit stack=67108864 \
    -e VLLM_CACHE_ROOT=/cache/vllm \
    -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/cache/fi-autotune \
    -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
    -e PYTHONHASHSEED=69071 \
    -e R69_SKIP_COLD_AUTOTUNE=1 \
    -e R69_PEER_COLD_SHM="$SHM_FILE" \
    -e R69_PEER_COLD_PLAN=/plans/dsv41-1214-uniform-291-93.json \
    -v "$MODEL:/model:ro" \
    -v "$PLANS:/plans:ro" \
    -v "$KV_DIR:/kvcache" \
    -v "$CACHE_U291:/cache" \
    -v /models/r69-cache/torch-ext-gpu1:/root/.cache/torch_extensions \
    -v /home/milo/r69/r69_peer_cold_v2_shm.py:/usr/local/lib/python3.14/dist-packages/r69_peer_cold_v2_shm.py:ro \
    -v /home/milo/r69/r69_peer_cold_v2_client.py:/usr/local/lib/python3.14/dist-packages/r69_peer_cold_v2_client.py:ro \
    -v "$E2_SRC/vllm/config/offload.py:/usr/local/lib/python3.14/dist-packages/vllm/config/offload.py:ro" \
    -v "$E2_SRC/vllm/engine/arg_utils.py:/usr/local/lib/python3.14/dist-packages/vllm/engine/arg_utils.py:ro" \
    -v "$E2_SRC/vllm/model_executor/offloader/base.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/offloader/base.py:ro" \
    -v "$E2_SRC/vllm/model_executor/offloader/uva.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/offloader/uva.py:ro" \
    -v "$E2_SRC/vllm/v1/worker/gpu/model_runner.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/fused_moe/routed_experts.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/routed_experts.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/quantization/mxfp4.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/mxfp4.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py:ro" \
    "$IMAGE" \
    /model \
    --served-model-name DeepSeek-V4.1-Flash-1214 \
    --host 127.0.0.1 --port "$PORT" \
    --language-model-only \
    --kv-cache-dtype fp8_ds_mla \
    --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41"}' \
    --enable-prefix-caching \
    --cpu-offload-gb 66 \
    --cpu-offload-expert-map /plans/dsv41-1214-uniform-291-93.json \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --long-prefill-token-threshold 6144 \
    --kernel-config '{"enable_flashinfer_autotune":true}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,16,5],[17,32,3]]}' \
    --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":17179869184,"blocks_per_chunk":2,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kvcache","n_read_threads":16,"n_write_threads":16}]}}' \
    --enable-auto-tool-choice \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    >/dev/null

  wait_vllm_ready "$tag" 900
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw --format=csv,noheader | tee "$OUT/gpus_${tag}.txt"

  # 3. Full verification + power sampling during C32
  python3 /home/milo/r69/e2_eval_suite.py tool --base "$BASE" --out "$OUT/tool_${tag}.json"
  python3 /home/milo/r69/e2_eval_suite.py parity --base "$BASE" --out "$OUT/parity_${tag}.json" --baseline "$PARITY_BASE"
  python3 /home/milo/r69/e2_eval_suite.py prefill --base "$BASE" --tag "${tag}-cold" --out "$OUT/prefill_${tag}_cold.json"

  # Sample dual-GPU power during C1..C32 decode
  (
    for _ in $(seq 1 60); do
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader >> "$OUT/power_${tag}.csv" 2>/dev/null || true
      sleep 1
    done
  ) &
  local mon_pid=$!

  for c in 1 8 16 32; do
    python3 "$BENCH" \
      --base "$BASE" \
      --model DeepSeek-V4.1-Flash-1214 \
      --engine vllm \
      --conc "$c" \
      --ctx 0 \
      --seed 202 \
      --max-tokens 256 \
      --out "$OUT/bench_${tag}_c${c}.json"
  done
  kill "$mon_pid" 2>/dev/null || true
  wait "$mon_pid" 2>/dev/null || true

  dump_shm_telemetry "$tag"
  docker logs "$CTR_SRV" > "$OUT/${tag}.gpu0.log" 2>&1 || true
  docker logs "$CTR_VLLM" > "$OUT/${tag}.gpu1.log" 2>&1 || true
  stop_clean
}

precheck

# Refresh E2 v2 overlay with peer_mode hook
git -C "$E2_SRC" checkout -- .
python3 /home/milo/r69/apply_e2_overlay.py "$E2_SRC"
sudo -n rm -rf "$KV_DIR"/*

# Arm P1: Marlin W4A16 (127.9 us at M=1, 0.45% L2!)
run_dual_arm "p1_u291_peer_marlin" "marlin"

# Arm P2: CUTLASS MXFP4xMXFP8 (100/100 deterministic!)
sudo -n rm -rf "$KV_DIR"/*
run_dual_arm "p2_u291_peer_cutlass" "cutlass"

echo "=== PHASE 3 DUAL-GPU GATE COMPLETE ==="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
docker ps
