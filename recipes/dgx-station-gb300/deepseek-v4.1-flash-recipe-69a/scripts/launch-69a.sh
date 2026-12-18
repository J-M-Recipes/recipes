#!/usr/bin/env bash
# launch-69a.sh — Recipe 69a dual-mode launcher for DeepSeek-V4.1-Flash-1214 on DGX Station GB300.
#
# Modes (R69_MODE):
#   dual-u291   (default) GB300 + RTX PRO 6000 peer sidecar, 291 hot / 93 cold, Marlin W4A16 (1,618.8 tok/s C32, 20.80 GiB KV)
#   dual-u269   GB300 + RTX PRO 6000 peer sidecar, 269 hot / 115 cold, Marlin or CUTLASS (36.19 GiB KV, 1,403.0 tok/s C32)
#   single-u291 1x GB300 E2 v2 UVA offload, 291 hot / 93 cold, 0 GPU 0 VRAM (810.6 tok/s C32, 20.51 GiB KV)
#
# Usage:
#   MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe \
#   R69_MODE=dual-u291 PORT=30016 bash scripts/launch-69a.sh up
#   bash scripts/launch-69a.sh verify
#   bash scripts/launch-69a.sh down
set -euo pipefail

CMD="${1:-up}"
R69_MODE="${R69_MODE:-dual-u291}"
BACKEND="${R69_PEER_BACKEND:-marlin}"
IMAGE="${R69_IMAGE:-vllm/vllm-openai:r69-nightly-124544149d}"
MODEL_DIR="${MODEL_DIR:-/models/DeepSeek-V4.1-Flash-1214-8108c1f477ea07125394e8be834696f6f9b13cfe}"
PLAN_DIR="${PLAN_DIR:-/models/r69-plans}"
KV_ROOT="${KV_ROOT:-/models/r69-kvcache}"
CACHE_ROOT="${CACHE_ROOT:-/models/r69-cache}"
PORT="${PORT:-30016}"
SERVED_NAME="${SERVED_NAME:-dsv41-r69a}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CTR_SERVER="${R69_CTR_SERVER:-r69a-gb300}"
CTR_PEER="${R69_CTR_PEER:-r69a-peer-gpu0}"
SHM_NAME="${R69_SHM_NAME:-/r69a_peer_v2_shm}"

case "$R69_MODE" in
  dual-u291)
    PLAN_FILE="$PLAN_DIR/dsv41-1214-uniform-291-93.json"
    KV_NS="r69a-1214-dual-u291"
    HASH_SEED="69091"
    USE_PEER=1
    ;;
  dual-u269)
    PLAN_FILE="$PLAN_DIR/dsv41-1214-uniform-269-115.json"
    KV_NS="r69a-1214-dual-u269"
    HASH_SEED="69069"
    USE_PEER=1
    ;;
  single-u291)
    PLAN_FILE="$PLAN_DIR/dsv41-1214-uniform-291-93.json"
    KV_NS="r69a-1214-single-u291"
    HASH_SEED="69011"
    USE_PEER=0
    ;;
  *)
    echo "ERROR: unknown R69_MODE=$R69_MODE (expected dual-u291 | dual-u269 | single-u291)" >&2
    exit 2
    ;;
esac

stop_all() {
  for c in "$CTR_SERVER" "$CTR_PEER"; do
    if docker ps -a --format '{{.Names}}' | grep -qx "$c"; then
      docker stop -t 25 "$c" >/dev/null 2>&1 || true
      docker rm "$c" >/dev/null 2>&1 || true
    fi
  done
  rm -f "/dev/shm${SHM_NAME}" /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true
}

case "$CMD" in
  down)
    stop_all
    echo "Recipe 69a containers stopped and /dev/shm cleaned."
    exit 0
    ;;
  verify)
    curl -fsS "http://${HOST_BIND}:${PORT}/v1/models" | python3 -m json.tool
    docker ps --filter "name=r69a" --format "table {{.Names}}\t{{.Status}}"
    exit 0
    ;;
  up)
    ;;
  *)
    echo "Usage: $0 [up|verify|down]" >&2
    exit 2
    ;;
esac

stop_all
mkdir -p "${KV_ROOT}/${KV_NS}" "${CACHE_ROOT}/flashinfer" "${CACHE_ROOT}/vllm" \
         "${CACHE_ROOT}/torch-ext-gpu0" "${CACHE_ROOT}/torch-ext-gpu1"

if [[ ! -f "$PLAN_FILE" ]]; then
  echo "ERROR: missing expert residency plan $PLAN_FILE (generate with scripts/build_expert_plans.py)" >&2
  exit 2
fi

PEER_ENV=()
if [[ "$USE_PEER" == "1" ]]; then
  # Guard GPU 0 headroom (<2048 MiB before launch)
  GPU0_USED=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if (( GPU0_USED >= 2048 )); then
    echo "ERROR: GPU 0 already holds ${GPU0_USED} MiB (>= 2048 MiB guard)" >&2
    exit 3
  fi

  docker run -d --name "$CTR_PEER" \
    --device nvidia.com/gpu=0 \
    --ipc=host --ulimit memlock=-1 --shm-size=16g \
    -v "$MODEL_DIR:/model:ro" \
    -v "$PLAN_DIR:/plans:ro" \
    -v "$SCRIPT_DIR:/r69:ro" \
    -v "${CACHE_ROOT}/torch-ext-gpu0:/root/.cache/torch_extensions" \
    -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions \
    --entrypoint python3 "$IMAGE" \
    /r69/r69_peer_cold_v2_server.py \
      --model /model --plan "/plans/$(basename "$PLAN_FILE")" \
      --shm-name "$SHM_NAME" --backend "$BACKEND" --max-tokens 2048

  echo "Waiting for GPU 0 peer sidecar ($CTR_PEER, backend=$BACKEND)..."
  for _ in $(seq 1 180); do
    if docker logs "$CTR_PEER" 2>&1 | grep -q "PEER_V2_READY"; then
      break
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CTR_PEER"; then
      docker logs --tail 60 "$CTR_PEER" >&2 || true
      echo "ERROR: peer sidecar exited before PEER_V2_READY" >&2
      exit 4
    fi
    sleep 2
  done
  PEER_ENV=(-e "R69_PEER_COLD_SHM=${SHM_NAME}" -e "R69_E2_COLD_SCALES_UVA=0")
else
  PEER_ENV=(-e "R69_E2_COLD_SCALES_UVA=1")
fi

# Start GB300 vLLM server on GPU 1 via CDI with E2 overlay + isolated L3 NVMe KV
KV_CFG=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","tiers":[{"backend":"cpu","cpu_bytes_to_use":25769803776},{"backend":"fs","fs_root":"%s","fs_bytes_to_use":107374182400,"direct_io":true}]}}' "/kvcache/${KV_NS}")

docker run -d --name "$CTR_SERVER" \
  --device nvidia.com/gpu=1 \
  --ipc=host --ulimit memlock=-1 --shm-size=64g \
  -p "${HOST_BIND}:${PORT}:8000" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$PLAN_DIR:/plans:ro" \
  -v "$SCRIPT_DIR:/r69:ro" \
  -v "${KV_ROOT}:/kvcache" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${CACHE_ROOT}/vllm:/root/.cache/vllm" \
  -v "${CACHE_ROOT}/torch-ext-gpu1:/root/.cache/torch_extensions" \
  -e "PYTHONHASHSEED=${HASH_SEED}" \
  -e "R69_E2_PLAN=/plans/$(basename "$PLAN_FILE")" \
  -e "R69_E2_ENABLE=1" \
  -e "TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions" \
  "${PEER_ENV[@]}" \
  --entrypoint bash "$IMAGE" -lc "
    python3 /r69/apply_e2_overlay.py && \
    exec vllm serve /model \
      --served-model-name '${SERVED_NAME}' \
      --host 0.0.0.0 --port 8000 \
      --language-model-only \
      --max-model-len 1048576 \
      --max-num-seqs 32 \
      --kv-cache-dtype fp8_ds_mla \
      --enable-prefix-caching \
      --kv-transfer-config '${KV_CFG}' \
      --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"num_speculative_tokens_per_batch_size\":[[1,4,5],[5,8,3],[9,32,3]]}'
  "

echo "Recipe 69a ($R69_MODE) launched on http://${HOST_BIND}:${PORT} (container=$CTR_SERVER)"
