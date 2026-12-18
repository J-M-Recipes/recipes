#!/usr/bin/env bash
# rollback-69a.sh — Stop Recipe 69a containers cleanly and scrub /dev/shm without modifying Pg67c.
set -euo pipefail

CTR_SERVER="${R69_CTR_SERVER:-r69a-gb300}"
CTR_PEER="${R69_CTR_PEER:-r69a-peer-gpu0}"
SHM_NAME="${R69_SHM_NAME:-/r69a_peer_v2_shm}"

for c in "$CTR_SERVER" "$CTR_PEER"; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$c"; then
    docker stop -t 25 "$c" >/dev/null 2>&1 || true
    docker rm "$c" >/dev/null 2>&1 || true
  fi
done

rm -f "/dev/shm${SHM_NAME}" /dev/shm/r69_* /dev/shm/vllm_offload_*.mmap* 2>/dev/null || true

echo "Recipe 69a stopped cleanly. GPU memory:"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
echo "To restore the prior Pg67c lane on :30006, run the Pg67c recipe launcher explicitly."
