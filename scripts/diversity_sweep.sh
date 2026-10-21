#!/usr/bin/env bash
# Cross-seed A/B of the diversity mechanics: a baseline headless binary vs the
# current build, same seeds, same generations. Writes one CSV per run and a
# summary table (python) of the window means that matter for diversity.
#
# Usage: scripts/diversity_sweep.sh <baseline_bin> <new_bin> [out_dir] [gens] [seeds...]
# Default out_dir: data/diversity_sweep, gens: 100, seeds: 1 2 3 4 5.
#
# Runs sequentially on purpose — two GPU sims on one card just halve each
# other's tick rate (and starve any open renderer).
set -euo pipefail

BASE_BIN=${1:?baseline headless binary}
NEW_BIN=${2:?new headless binary}
OUT=${3:-data/diversity_sweep}
GENS=${4:-100}
shift $(( $# >= 4 ? 4 : $# ))
SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then SEEDS=(1 2 3 4 5); fi

mkdir -p "$OUT"
for seed in "${SEEDS[@]}"; do
  for variant in base new; do
    bin=$BASE_BIN; [ "$variant" = new ] && bin=$NEW_BIN
    csv="$OUT/${variant}_seed${seed}.csv"
    if [ -s "$csv" ]; then echo "skip $csv (exists)"; continue; fi
    echo "== $variant seed=$seed gens=$GENS → $csv"
    "$bin" "$seed" "$GENS" "$csv" > "$OUT/${variant}_seed${seed}.log" 2>&1 || echo "run failed: see $OUT/${variant}_seed${seed}.log"
  done
done

python3 "$(dirname "$0")/diversity_summary.py" "$OUT"
