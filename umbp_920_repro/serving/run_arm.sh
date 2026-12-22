#!/bin/bash
# One TP4 arm, inside container sgl920-<arm>: pure-SSD UMBP tier + GLM-5.2-MXFP4 EAGLE(5) on GPUs 0-3.
# usage: run_arm.sh <base|patch> <run-tag> [replay args...]
# env: MORI_BASE / MORI_PATCH (mori trees installed in the containers, see build_mori.sh)
#      MODEL (model snapshot dir; the PR used GLM-5.2-MXFP4, GLM-5.3 and GLM-5.3-Flash) ; results go to $REPRO/serving/results/<run-tag>
# env: GPUS (default 0,1,2,3)  PORT (30000)  TP (4)  SSD_CAPACITY (720000000000)
#      SERVER_ENV ("K=V K=V" extra env for the UMBP server, e.g. UMBP_SSD_EXTENT_SPLIT_MIN_GAP=0)
#      SSD_READ_LEASE_MS (SSD read lease; 30000 for the PR's tables, the UMBP default is 3000)
#      METRICS_PORT (UMBP server Prometheus port, 0=off)
#      CLIENT_CMD (run this instead of replay.py; $PORT, $out and $METRICS_PORT are exported)
#      LINKER_ENV ("K=V ..." extra env for SGLang, e.g. UMBP_KV_VERIFY=1 UMBP_LAYER_GROUP=4)
#      SPEC_ARGS (default EAGLE 5-1-6; set to "none" to run without a draft model)
set -u
arm=$1; tag=$2; shift 2
T=$(cd "$(dirname "$0")" && pwd)
src=${MORI_PATCH:?}; [ "$arm" = base ] && src=${MORI_BASE:?}
out=$T/results/$tag; mkdir -p $out
MODEL=${MODEL:?set MODEL to the model snapshot directory}
GPUS=${GPUS:-0,1,2,3}; PORT=${PORT:-30000}; TP=${TP:-4}
SOCK=unix:///tmp/umbp/standalone_$PORT.grpc.sock
mkdir -p /tmp/umbp

cleanup() {
  pkill -f "sglang.launch_server|sglang serve" 2>/dev/null; sleep 5
  pkill -9 -f "sglang" 2>/dev/null
  pkill -f umbp_standalone_server 2>/dev/null; sleep 3; pkill -9 -f umbp_standalone_server 2>/dev/null
}
trap cleanup EXIT
cleanup

# --- record exactly what runs ---
{
  echo "arm=$arm tag=$tag date=$(date -Is)"
  echo "mori=$(git -C $src log -1 --format='%H %s')"
  echo "sglang=$(git -C /sgl-workspace/sglang log -1 --format='%H')"
  echo "model=$MODEL"
  python3 -c "import mori,os;print('mori_pkg', os.path.dirname(mori.__file__))"
  echo "gpus=$GPUS port=$PORT tp=$TP server_env=${SERVER_ENV:-} linker_env=${LINKER_ENV:-} spec=${SPEC_ARGS:-default}"
} > $out/versions.txt

# --- the instrumented linker (identical file in both arms) ---
cp ${LINKER_FILE:-$T/linker/umbp_direct_linker.py} /sgl-workspace/sglang/python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py

# --- pure-SSD tier: two shard dirs, 720 GB ---
rm -rf /nvme/tp4_$arm; mkdir -p /nvme/tp4_$arm/d0 /nvme/tp4_$arm/d1
# A single-medium SSD server refuses GPU IPC registration, so the tier is a
# backend policy whose only (and entry) tier is SSD -- the issue's "entry_tier: ssd".
cat > $out/policy.json <<EOF
{
  "schema_version": 1,
  "entry_tier": "ssd",
  "backends": {
    "ssd": {"type": "ssd", "capacity": "${SSD_CAPACITY:-720000000000}B",
            "path": "/nvme/tp4_$arm/d0,/nvme/tp4_$arm/d1"}
  },
  "tiers": [ {"name": "ssd", "backends": {"ssd": 100}} ]
}
EOF
export LD_LIBRARY_PATH=$src/python/mori:${LD_LIBRARY_PATH:-}
# Splitting is off by default in the PR; turn it on for both arms (main ignores it). SERVER_ENV,
# placed after it, can override (e.g. UMBP_SSD_EXTENT_SPLIT_MIN_GAP=0).
env UMBP_BACKEND_POLICY=$out/policy.json UMBP_STANDALONE_METRICS_PORT=${METRICS_PORT:-0} \
    UMBP_SSD_EXTENT_SPLIT_MIN_GAP=262144 ${SERVER_ENV:-} \
    UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES=268435456 \
    UMBP_SSD_VERIFY_CRC=0 UMBP_SSD_TIER_IO_THREADS=4 UMBP_SSD_DURABILITY=strict \
    UMBP_SSD_READ_LEASE_MS=${SSD_READ_LEASE_MS:-30000} MORI_UMBP_LOG_LEVEL=info \
    HIP_VISIBLE_DEVICES=$GPUS \
    $src/python/mori/umbp_standalone_server $SOCK > $out/umbp_server.log 2>&1 &
for i in $(seq 1 120); do grep -q "running on" $out/umbp_server.log && break; sleep 1; done
grep -E "SsdBackend\] Init|SSDTier\]|running on|error" $out/umbp_server.log | head -8

# --- SGLang TP4, EAGLE 5-1-6, direct UMBP linker ---
SPEC=${SPEC_ARGS:---speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6}
[ "$SPEC" = none ] && SPEC=""
export HIP_VISIBLE_DEVICES=$GPUS UMBP_STANDALONE_ADDRESS=$SOCK UMBP_LAYER_GROUP=8 \
       SGLANG_OPT_USE_TOPK_V2=1 UMBP_LOAD_TIMING_LOG=$out/load_timing UMBP_KV_VERIFY_LOG=$out/kv_verify
[ -n "${LINKER_ENV:-}" ] && export ${LINKER_ENV}
python3 -m sglang.launch_server \
  --trust-remote-code --model-path $MODEL --tp $TP \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  $SPEC \
  --chunked-prefill-size 32768 --mem-fraction-static 0.80 \
  --max-running-requests 32 --cuda-graph-max-bs-decode 32 \
  --max-total-tokens ${MAX_TOTAL_TOKENS:-300000} \
  --enable-unified-cache-external-linker --unified-cache-external-linker-backend mori \
  --watchdog-timeout 1800 --host 127.0.0.1 --port $PORT ${EXTRA_SERVER_ARGS:-} > $out/sglang.log 2>&1 &
for i in $(seq 1 1800); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break
  if ! pgrep -f sglang.launch_server >/dev/null; then echo "sglang died"; tail -30 $out/sglang.log; exit 1; fi
  sleep 2
done
curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo "sglang not healthy"; tail -30 $out/sglang.log; exit 1; }
grep -E "UMBPDirectLinker|HiCacheDraftMode|draft.*PACKED|packed" $out/sglang.log | head -5
echo "$(date +%T) server ready"

if [ -n "${CLIENT_CMD:-}" ]; then
  export PORT out MODEL METRICS_PORT=${METRICS_PORT:-0}
  bash -c "$CLIENT_CMD" 2>&1 | tee $out/client.log
  [ "${METRICS_PORT:-0}" != 0 ] && curl -s http://127.0.0.1:$METRICS_PORT/metrics > $out/umbp_metrics.txt
  echo "$(date +%T) client done"; exit 0
fi
python3 $T/replay.py --url http://127.0.0.1:$PORT --out $out/replay.jsonl "$@" 2>&1 | tee $out/replay.log
echo "$(date +%T) replay done"
