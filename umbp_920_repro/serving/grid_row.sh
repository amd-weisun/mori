#!/bin/bash
# Client side of one server launch: every concurrency cell of one prefix length.
# usage (CLIENT_CMD): grid_row.sh <prefix_tokens> <conc...>   ($PORT and $out from run_arm.sh)
P=$1; shift
for C in "$@"; do
  S=$(( 3 * C )); [ $S -lt 12 ] && S=12
  python3 "$(dirname "$0")/replay.py" --url http://127.0.0.1:$PORT \
    --out $out/cell_p${P}_c${C}.jsonl --sessions $S --turns 3 --prefix-lens $P \
    --concurrency $C --max-new-tokens 128 --seed $(( P / 1024 * 100 + C )) --flush-between-turns
done
