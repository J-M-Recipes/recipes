#!/usr/bin/env bash
# Phase W Live GB300 Gate: Native vllm@124544149d msuiche GLP v3 Steering
#   Reuses persisted 252-entry E2 v2 uniform-291-93 autotune cache (~1.8s autotune!)
#   Arm W0 (w0_alpha0_stock_path): R69_GLP_ALPHA=0 -> literal stock path parity & speed
#   Arm W1 (w1_alpha1_glp_v3):     R69_GLP_ALPHA=1.0 + isolated L3 KV namespace
#                                  -> proves CUDA-graph safety, DSpark, tool_json,
#                                     171K cold+warm L3 KV, C1/C8/C16/C32 overhead,
#                                     and steering behavioral delta vs W0!
set -euo pipefail

IMAGE="vllm/vllm-openai:r69-nightly-124544149d"
MODEL="/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe"
E2_SRC="/models/recipe69-src/vllm-e2"
W_SRC="/models/recipe69-src/vllm-glp"
PLANS="/models/r69-plans"
VECTORS="/models/r69-vectors"
CACHE_U291="/models/r69-cache/vllm-e2v2-u291-124544149d"
KV_STOCK="/models/r69-kvcache/r69-1214-phaseW-alpha0"
KV_STEER="/models/r69-kvcache/r69-1214-weightless"
BENCH="/home/milo/dsv41/bridge-runs/20261216-86-pg67c-on-1214-calibration/job/payload/scripts/distinct_bench.py"
PARITY_BASE="/models/r69-e2-runs/step7a/parity_s7_u291_e2v2_fulltune.json"
OUT="/models/r69-e2-runs/phaseW-glp"
CTR="r69-phaseW"
PORT=30016
BASE="http://127.0.0.1:${PORT}"

mkdir -p "$OUT" "$KV_STOCK" "$KV_STEER"

stop_clean() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CTR"; then
    docker stop -t 25 "$CTR" >/dev/null 2>&1 || true
    docker rm -f "$CTR" >/dev/null 2>&1 || true
  fi
  sudo -n rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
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
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  df -h /dev/shm /models /
}

wait_ready() {
  local tag="$1" max_wait="$2"
  local t0=$(date +%s) ready=0
  for _ in $(seq 1 $((max_wait / 5))); do
    if curl -sf "$BASE/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CTR"; then
      echo "ERROR: $CTR exited early during $tag!"
      docker logs "$CTR" > "$OUT/${tag}.docker.log" 2>&1 || true
      tail -n 60 "$OUT/${tag}.docker.log"
      return 1
    fi
    sleep 5
  done
  local elapsed=$(( $(date +%s) - t0 ))
  docker logs "$CTR" > "$OUT/${tag}.docker.log" 2>&1 || true
  if [ "$ready" -ne 1 ]; then
    echo "ERROR: $tag did not become ready within ${max_wait}s"
    return 1
  fi
  echo "[ready $tag] healthy in ${elapsed}s"
  grep -E "R69 GLP|Sealed UVA|Model loading took|Available KV cache|Worker startup took" "$OUT/${tag}.docker.log" | tail -12 | tee "$OUT/${tag}.gates.txt"
}

run_arm() {
  local tag="$1" alpha="$2" kv_dir="$3" kv_ns="$4" seed="$5"
  echo "============================================================"
  echo "[$tag] alpha=$alpha kv_ns=$kv_ns seed=$seed"
  echo "============================================================"
  docker run -d --name "$CTR" \
    --device nvidia.com/gpu=1 --ipc=host --network=host \
    --ulimit core=0 --ulimit memlock=-1 --ulimit stack=67108864 \
    -e VLLM_CACHE_ROOT=/cache/vllm \
    -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/cache/fi-autotune \
    -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
    -e PYTHONHASHSEED="$seed" \
    -e R69_SKIP_COLD_AUTOTUNE=0 \
    -e R69_GLP_PATH=/vectors/glp.dsv41-flash-1214-GLP-40-L1-30.gguf \
    -e R69_GLP_ALPHA="$alpha" \
    -e R69_GLP_KV_ISOLATED="$kv_ns" \
    -v "$MODEL:/model:ro" \
    -v "$PLANS:/plans:ro" \
    -v "$VECTORS:/vectors:ro" \
    -v "$kv_dir:/kvcache" \
    -v "$CACHE_U291:/cache" \
    -v "$E2_SRC/vllm/config/offload.py:/usr/local/lib/python3.14/dist-packages/vllm/config/offload.py:ro" \
    -v "$E2_SRC/vllm/engine/arg_utils.py:/usr/local/lib/python3.14/dist-packages/vllm/engine/arg_utils.py:ro" \
    -v "$E2_SRC/vllm/model_executor/offloader/base.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/offloader/base.py:ro" \
    -v "$E2_SRC/vllm/model_executor/offloader/uva.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/offloader/uva.py:ro" \
    -v "$E2_SRC/vllm/v1/worker/gpu/model_runner.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/fused_moe/routed_experts.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/routed_experts.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/quantization/mxfp4.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/mxfp4.py:ro" \
    -v "$E2_SRC/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py:ro" \
    -v "$W_SRC/vllm/models/deepseek_v41/nvidia/model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia/model.py:ro" \
    -v "$W_SRC/vllm/models/deepseek_v41/nvidia/r69_glp_steer.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia/r69_glp_steer.py:ro" \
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

  wait_ready "$tag" 900
  python3 /home/milo/r69/e2_eval_suite.py tool --base "$BASE" --out "$OUT/tool_${tag}.json"
  python3 /home/milo/r69/e2_eval_suite.py parity --base "$BASE" --out "$OUT/parity_${tag}.json" --baseline "$PARITY_BASE"
  python3 /home/milo/r69/e2_eval_suite.py prefill --base "$BASE" --tag "${tag}-cold" --out "$OUT/prefill_${tag}_cold.json"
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
  docker logs "$CTR" > "$OUT/${tag}.docker.log" 2>&1 || true
  stop_clean
}

precheck

# Refresh clean overlays
git -C "$E2_SRC" checkout -- .
python3 /home/milo/r69/apply_e2_overlay.py "$E2_SRC"
git -C "$W_SRC" checkout -- .
rm -f "$W_SRC/vllm/models/deepseek_v41/nvidia/r69_glp_steer.py"
python3 /home/milo/r69/apply_weightless_overlay.py "$W_SRC"

# Clean isolated L3 dirs before test
sudo -n rm -rf "$KV_STOCK"/* "$KV_STEER"/*

# Arm W0: alpha=0 (literal stock path)
run_arm "w0_alpha0_stock_path" "0" "$KV_STOCK" "" "69071"

# Arm W1: alpha=1.0 (active GLP v3 hc_fold_pre_engram steering)
run_arm "w1_alpha1_glp_v3" "1.0" "$KV_STEER" "r69-1214-weightless" "69099"

echo "=== PHASE W LIVE GB300 GATE COMPLETE ==="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
docker ps
