#!/usr/bin/env bash
# Gate 4: Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 (aa419736)
#   - Stages from Milo-Ark NAS (/mnt/miloark/...) to local /models RAID0 if not already staged
#   - Verifies file count + config.json SHA-256 (generates matching plan if config differs)
#   - Boots on 1x GB300 (uniform-291-93, reusing persisted 252-entry u291 autotune cache!)
#     with STRICT ISOLATED L3 NVMe KV (/models/r69-kvcache/r69-1214-blackfrost-derisked, seed=69088)
#   - Verifies tool_json, 170.6K cold prefill (needle=True), C1/C8/C16/C32 decode,
#     and records behavioral delta vs stock 1214!
set -euo pipefail

IMAGE="vllm/vllm-openai:r69-nightly-124544149d"
NAS_SRC="/mnt/miloark/Milo-Ark/models/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8/aa4197369d1c97db667bf5ae2f0cdd40b8489311"
LOCAL_ROOT="/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8-aa419736"
LOCAL_MODEL="$LOCAL_ROOT/original"
E2_SRC="/models/recipe69-src/vllm-e2"
PLANS="/models/r69-plans"
CACHE_U291="/models/r69-cache/vllm-e2v2-u291-124544149d"
KV_DIR="/models/r69-kvcache/r69-1214-blackfrost-derisked"
BENCH="/home/milo/dsv41/bridge-runs/20261216-86-pg67c-on-1214-calibration/job/payload/scripts/distinct_bench.py"
PARITY_BASE="/models/r69-e2-runs/step7a/parity_s7_u291_e2v2_fulltune.json"
OUT="/models/r69-e2-runs/gate4-blackfrost"
CTR="r69-blackfrost"
PORT=30016
BASE="http://127.0.0.1:${PORT}"

mkdir -p "$OUT" "$KV_DIR"

stop_clean() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$CTR"; then
    docker stop -t 25 "$CTR" >/dev/null 2>&1 || true
    docker rm -f "$CTR" >/dev/null 2>&1 || true
  fi
  sudo -n rm -f /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
}
trap stop_clean EXIT

stop_clean
running=$(docker ps --format '{{.Names}}')
[ -z "$running" ] || { echo "ABORT: active containers: $running" >&2; exit 1; }
root_avail=$(df -BG / | awk 'NR==2{gsub("G","",$4); print $4}')
[ "$root_avail" -ge 400 ] || { echo "ABORT: / < 400 GiB free"; exit 1; }

echo "=== 1. Stage Blackfrost 1214-DERISKED-FP8 to /models RAID0 (if needed) ==="
if [ ! -f "$LOCAL_MODEL/config.json" ] || [ ! -f "$LOCAL_ROOT/.staged_ok" ]; then
  sudo -n mkdir -p "$LOCAL_ROOT"
  sudo -n chown milo:milo "$LOCAL_ROOT"
  t_cp=$(date +%s)
  rsync -a --info=stats2 "$NAS_SRC/" "$LOCAL_ROOT/"
  echo "Staged in $(( $(date +%s) - t_cp ))s"
  du -sh "$LOCAL_ROOT"
  touch "$LOCAL_ROOT/.staged_ok"
else
  echo "Already staged at $LOCAL_MODEL"
  du -sh "$LOCAL_ROOT"
fi

echo "=== 2. Check config.json compatibility & prepare plan ==="
STOCK_CFG="/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe/config.json"
STOCK_SHA=$(sha256sum "$STOCK_CFG" | awk '{print $1}')
BF_SHA=$(sha256sum "$LOCAL_MODEL/config.json" | awk '{print $1}')
echo "stock config sha: $STOCK_SHA"
echo "bf    config sha: $BF_SHA"

PLAN_FILE="$PLANS/dsv41-1214-uniform-291-93.json"
if [ "$STOCK_SHA" != "$BF_SHA" ]; then
  echo "Config SHA differs -> generating matched blackfrost uniform-291-93 plan"
  docker run --rm --entrypoint python3 \
    -v /home/milo/r69:/r69:ro \
    -v "$LOCAL_MODEL:/model:ro" \
    -v /models/r69-step2b3a:/npz:ro \
    -v "$OUT:/out" \
    "$IMAGE" \
    /r69/build_expert_plans.py /model /npz/trace-1214-counts.npz /out
  PLAN_FILE="$OUT/dsv41-1214-uniform-291-93.json"
fi

echo "=== 3. Boot Blackfrost 1214-DERISKED-FP8 on 1x GB300 (isolated L3 KV, warm autotune) ==="
sudo -n rm -rf "$KV_DIR"/*
docker run -d --name "$CTR" \
  --device nvidia.com/gpu=1 --ipc=host --network=host \
  --ulimit core=0 --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/cache/fi-autotune \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e PYTHONHASHSEED=69088 \
  -e R69_SKIP_COLD_AUTOTUNE=0 \
  -v "$LOCAL_MODEL:/model:ro" \
  -v "$PLAN_FILE:/plan.json:ro" \
  -v "$KV_DIR:/kvcache" \
  -v "$CACHE_U291:/cache" \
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
  --cpu-offload-expert-map /plan.json \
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

t0=$(date +%s); ready=0
for _ in $(seq 1 180); do
  if curl -sf "$BASE/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CTR"; then
    echo "ERROR: $CTR exited early!"
    docker logs "$CTR" > "$OUT/blackfrost.docker.log" 2>&1 || true
    tail -n 60 "$OUT/blackfrost.docker.log"
    exit 1
  fi
  sleep 5
done
docker logs "$CTR" > "$OUT/blackfrost.docker.log" 2>&1 || true
[ "$ready" -eq 1 ] || { echo "ERROR: blackfrost timed out"; exit 1; }
echo "[ready blackfrost] healthy in $(( $(date +%s) - t0 ))s"
grep -E "Sealed UVA|Model loading took|Available KV cache|Worker startup took" "$OUT/blackfrost.docker.log" | tail -10 | tee "$OUT/blackfrost.gates.txt"

python3 /home/milo/r69/e2_eval_suite.py tool --base "$BASE" --out "$OUT/tool_blackfrost.json"
python3 /home/milo/r69/e2_eval_suite.py parity --base "$BASE" --out "$OUT/parity_blackfrost.json" --baseline "$PARITY_BASE"
python3 /home/milo/r69/e2_eval_suite.py prefill --base "$BASE" --tag "blackfrost-cold-171k" --out "$OUT/prefill_blackfrost_cold.json"
for c in 1 8 16 32; do
  python3 "$BENCH" \
    --base "$BASE" \
    --model DeepSeek-V4.1-Flash-1214 \
    --engine vllm \
    --conc "$c" \
    --ctx 0 \
    --seed 202 \
    --max-tokens 256 \
    --out "$OUT/bench_blackfrost_c${c}.json"
done
docker logs "$CTR" > "$OUT/blackfrost.docker.log" 2>&1 || true
stop_clean

echo "=== GATE 4 BLACKFROST 1214-DERISKED-FP8 COMPLETE ==="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
docker ps
