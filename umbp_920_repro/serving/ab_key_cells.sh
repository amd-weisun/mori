#!/bin/bash
# Key A/B cells for the #920 split PR: stock loader (single-prefix cells at concurrency 1, and
# the mixed replay at concurrency 16) and pipelined loader (128K c1, mixed c16). Base vs patch,
# one arm at a time on GPUs 0-3, two repeats with alternating order. Run on the host; needs
# MORI_BASE, MORI_PATCH and MODEL exported and the sgl920-base / sgl920-patch containers
# (make_containers.sh, with the same MODEL).
# Knobs (defaults reproduce the PR's GLM-5.2 tables at the 30 s lease):
#   TAG             result-tag prefix (default rk): results/<TAG>_{stock,stockmix,ord,ordmix}_r<rep>_<arm>
#   MIXED_ONLY=1    run only the two mixed-replay cells
#   STOCK_PREFIXES  single-prefix lengths for the stock loader (default "65536 131072")
#   MAX_TOKENS_LONG SGLang --max-total-tokens for the single-prefix cells (default 600000)
#   plus SSD_READ_LEASE_MS, SPEC_ARGS, EXTRA_SERVER_ARGS (see run_arm.sh), passed through.
E=$(cd "$(dirname "$0")" && pwd); B=$E
TAG=${TAG:-rk}; STOCK_PREFIXES=${STOCK_PREFIXES:-65536 131072}; MAX_TOKENS_LONG=${MAX_TOKENS_LONG:-600000}
export GPUS_BASE=0,1,2,3 GPUS_PATCH=0,1,2,3
DISK="python3 $B/disk_sampler.py --out \$out/disk.jsonl & S=\$!;"
STOCK="$DISK"; for p in $STOCK_PREFIXES; do STOCK="$STOCK bash $B/grid_row.sh $p 1;"; done; STOCK="$STOCK kill \$S"
ORD128="$DISK bash $B/grid_row.sh 131072 1; kill \$S"
MIXED="$DISK python3 $E/replay.py --url http://127.0.0.1:\$PORT --out \$out/cell_mixed_c16.jsonl --sessions 48 --turns 4 --prefix-lens 8192 16384 32768 65536 --concurrency 16 --seed 777; kill \$S"
ORD="UMBP_LOAD_CHUNK_ORDERED=1 UMBP_LOAD_CHUNK_WORKERS=8"
rm -f $E/logs/${TAG}_*.exit
for rep in 1 2; do
  order="base patch"; [ $rep = 2 ] && order="patch base"
  for arm in $order; do
    echo "$(date +%T) rep $rep arm $arm"
    [ -z "$MIXED_ONLY" ] && MAX_TOTAL_TOKENS=$MAX_TOKENS_LONG ONLY=$arm bash $E/run_pair.sh ${TAG}_stock_r$rep "$STOCK"
    MAX_TOTAL_TOKENS=300000 ONLY=$arm bash $E/run_pair.sh ${TAG}_stockmix_r$rep "$MIXED"
    [ -z "$MIXED_ONLY" ] && MAX_TOTAL_TOKENS=$MAX_TOKENS_LONG LINKER_ENV="$ORD" ONLY=$arm bash $E/run_pair.sh ${TAG}_ord_r$rep "$ORD128"
    MAX_TOTAL_TOKENS=300000 LINKER_ENV="$ORD" ONLY=$arm bash $E/run_pair.sh ${TAG}_ordmix_r$rep "$MIXED"
  done
done
fails=$(grep -l "exit=[1-9]" $E/logs/${TAG}_*.exit 2>/dev/null)
[ -n "$fails" ] && { echo "FAILED launches (see $E/logs/<tag>_<arm>.log):"; grep -H "exit=[1-9]" $fails; exit 1; }
echo AB_KEY_CELLS_DONE
