#!/bin/bash
# One server launch per arm: base on port 30000, patch on 31000. By default they run side by
# side on GPUs 0-3 and 4-7; ab_key_cells.sh runs one arm at a time on GPUs 0-3 (ONLY, GPUS_*).
# Each launch writes logs/<tag>_<arm>.log and appends '<arm> exit=<code>' to logs/<tag>.exit.
# usage (on the host): run_pair.sh <tag> <client-cmd>
#   env passed through: LINKER_ENV SERVER_ENV SSD_CAPACITY SPEC_ARGS EXTRA_SERVER_ARGS
#                       MAX_TOTAL_TOKENS TP
#   ONLY=base|patch runs one arm; GPUS_BASE / GPUS_PATCH override the GPU sets (e.g. TP8)
# client-cmd sees $PORT, $out, $METRICS_PORT, $MODEL.
tag=$1; cmd=$2
T=$(cd "$(dirname "$0")" && pwd)
L=$T/logs; mkdir -p $L
pass_env() {
  for v in LINKER_ENV SERVER_ENV SSD_CAPACITY SPEC_ARGS EXTRA_SERVER_ARGS MAX_TOTAL_TOKENS TP LINKER_FILE \
           MORI_BASE MORI_PATCH MODEL SSD_READ_LEASE_MS; do
    [ -n "${!v:-}" ] && printf -- '-e %s=%q ' "$v" "${!v}"
  done
}
run() {  # arm gpus port metrics
  eval docker exec $(pass_env) -e GPUS=$2 -e PORT=$3 -e METRICS_PORT=$4 -e CLIENT_CMD=$(printf %q "$cmd") \
    sgl920-$1 bash $T/run_arm.sh $1 ${tag}_$1 > $L/${tag}_$1.log 2>&1
  echo "$1 exit=$?" >> $L/${tag}.exit
}
rm -f $L/${tag}.exit
[ "${ONLY:-}" != patch ] && run base ${GPUS_BASE:-0,1,2,3} 30000 19400 &
[ "${ONLY:-}" != base ] && run patch ${GPUS_PATCH:-4,5,6,7} 31000 19401 &
wait
echo ALL_DONE >> $L/${tag}.exit
