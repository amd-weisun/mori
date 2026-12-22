#!/bin/bash
# Base vs patch: two rounds, patch-first then base-first (patch, base, base, patch); 30 trials per
# configuration per round, so 60 per arm.
# usage: run_ab.sh <bench_base> <bench_patch> <scratch-dir-on-the-ssd> <results-dir>
# Then: python3 analyze.py <results-dir>
BASE=$1; PATCH=$2; DIR=$3; OUT=$4
mkdir -p "$OUT"
# Splitting is off by default in the PR: turn it on (main ignores the variable).
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} MORI_UMBP_LOG_LEVEL=warn \
  UMBP_SSD_EXTENT_SPLIT_MIN_GAP=${UMBP_SSD_EXTENT_SPLIT_MIN_GAP:-262144}
for round in 1 2; do
  if [ $round = 1 ]; then arms="patch base"; else arms="base patch"; fi
  for arm in $arms; do
    bin=$BASE; [ $arm = patch ] && bin=$PATCH
    echo "$(date +%T) round $round arm $arm"
    timeout 3600 "$bin" --arm $arm --plan full --pairs 4096 --trials 30 \
      --dir "$DIR/pilot_$arm" --out "$OUT/${arm}_r${round}.csv" > "$OUT/${arm}_r${round}.log" 2>&1
    echo "$(date +%T) exit=$?"
  done
done
