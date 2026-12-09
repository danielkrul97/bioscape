#!/usr/bin/env bash
# Cross-seed sweep of headless arms that differ only in CLI flags. One CSV +
# log per arm x seed, resumable, each run under a slow/stall watchdog.
#
# Usage: scripts/complexity_sweep.sh <out_dir> <gens> <seeds...>
# Env:   ARMS="BASE= R0=--elite-reinject-fraction 0 ..." (name=flags, ';' separates arms)
#        BIN=target/release/headless  JOBS=2  SLOW_TPS=8  MAX_RETRIES=2
#        STALL_SECS=900  POLL_SECS=15  SLOW_GEN_SECS=150  EXTRA_ARGS=""
#
# Unlike ab_sex_vs_division.sh this runner does not pause for a running
# renderer: contention only slows the runs, results are deterministic.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?out_dir}
GENS=${2:?gens}
shift 2
SEEDS=("$@")
[ ${#SEEDS[@]} -gt 0 ] || { echo "error: no seeds" >&2; exit 1; }

BIN=${BIN:-$ROOT/target/release/headless}
JOBS=${JOBS:-2}
SLOW_TPS=${SLOW_TPS:-8}
MAX_RETRIES=${MAX_RETRIES:-2}
STALL_SECS=${STALL_SECS:-900}
POLL_SECS=${POLL_SECS:-15}
# Wall-clock seconds per generation above which a run (gen >= 3) is treated as
# stuck in the CPU-bound slow mode; `ticks_per_sec` in the CSV stays normal
# there, so only the row cadence reveals it.
SLOW_GEN_SECS=${SLOW_GEN_SECS:-150}
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
ARMS_SPEC=${ARMS:?"ARMS spec required, e.g. ARMS='BASE=;R0=--elite-reinject-fraction 0'"}

declare -A ARM_FLAGS
ARM_LIST=()
IFS=';' read -r -a arm_items <<< "$ARMS_SPEC"
for item in "${arm_items[@]}"; do
  item=${item#"${item%%[![:space:]]*}"}
  [ -n "$item" ] || continue
  name=${item%%=*}; flags=${item#*=}
  [ "$name" != "$item" ] || { echo "error: arm '$item' needs name=flags" >&2; exit 1; }
  ARM_LIST+=("$name"); ARM_FLAGS[$name]=$flags
done

[ -x "$BIN" ] || { echo "error: headless binary not found: $BIN" >&2; exit 1; }
mkdir -p "$OUT"
STATE=$(mktemp -d "${TMPDIR:-/tmp}/complexity_sweep.XXXXXX")

kill_pid() {
  local p=$1 i
  kill -TERM "$p" 2>/dev/null || return 0
  for i in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$p" 2>/dev/null || true
  wait "$p" 2>/dev/null || true
}

WORKERS=()
cleanup() {
  trap - EXIT INT TERM
  local f w
  for w in "${WORKERS[@]}"; do kill -TERM "$w" 2>/dev/null || true; done
  for f in "$STATE"/*.pid; do [ -e "$f" ] && kill_pid "$(cat "$f")"; done
  wait 2>/dev/null || true
  rm -rf "$STATE"
}
trap cleanup EXIT
trap 'echo "interrupted — killing runs" >&2; exit 130' INT
trap 'exit 143' TERM

nap() { sleep "$1" & wait $! || true; }

csv_probe() {
  local csv=$1 n
  if [ ! -f "$csv" ]; then echo "0 -1 0"; return; fi
  n=$(wc -l < "$csv")
  head -n "$n" "$csv" | awk -F, -v thr="$SLOW_TPS" '
    BEGIN { g = 1; t = 0; rows = 0; last = -1; slow = 0 }
    NR == 1 { for (i = 1; i <= NF; i++) { if ($i == "gen") g = i; if ($i == "ticks_per_sec") t = i } next }
    { rows++; last = $g + 0; slow = (t && $g + 0 > 0 && $t + 0 < thr + 0) ? slow + 1 : 0 }
    END { printf "%d %d %d\n", rows, last, slow }'
}
last_gen() { local r l s; read -r r l s < <(csv_probe "$1") || true; echo "${l:--1}"; }
is_complete() {
  [ -s "$1" ] || return 1
  grep -qs 'extinction at gen' "$2" && return 0
  (( $(last_gen "$1") >= GENS ))
}
hms() { printf '%d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }

attempt() {
  local csv=$1 log=$2 pid rows last slow prev_rows=-1 last_change rc
  local -a flags
  read -r -a flags <<< "${ARM_FLAGS[$ARM]}"
  rm -f "$csv"
  ATTEMPTS=$(( ATTEMPTS + 1 ))
  echo "=== attempt $ATTEMPTS $(date '+%F %T'): $BIN $SEED $GENS $csv ${flags[*]} ${EXTRA[*]}" >> "$log"
  "$BIN" "$SEED" "$GENS" "$csv" "${flags[@]}" "${EXTRA[@]}" >> "$log" 2>&1 &
  pid=$!
  echo "$pid" > "$STATE/$ARM.$SEED.pid"
  last_change=$SECONDS
  REASON=
  while kill -0 "$pid" 2>/dev/null; do
    nap "$POLL_SECS"
    kill -0 "$pid" 2>/dev/null || break
    read -r rows last slow < <(csv_probe "$csv") || true
    if [ "${rows:-0}" != "$prev_rows" ]; then
      prev_rows=${rows:-0}; last_change=$SECONDS
    elif (( SECONDS - last_change >= STALL_SECS )); then
      REASON=stall; break
    elif (( ${last:--1} >= 3 && SECONDS - last_change >= SLOW_GEN_SECS )); then
      REASON=slow; break
    fi
    if (( ${last:--1} >= 3 && ${slow:-0} >= 3 )); then REASON=slow; break; fi
  done
  if [ -n "$REASON" ]; then
    kill_pid "$pid"
    echo "=== watchdog: killed ($REASON) at $(date '+%F %T')" >> "$log"
  else
    if wait "$pid"; then rc=0; else rc=$?; fi
    if is_complete "$csv" "$log"; then REASON=done; else REASON="crash (exit $rc)"; fi
  fi
  rm -f "$STATE/$ARM.$SEED.pid"
}

run_one() {
  ARM=$1 SEED=$2 TAG="$1 s$2" FAILURES=0 ATTEMPTS=0
  local csv="$OUT/${ARM}_s${SEED}.csv" log="$OUT/${ARM}_s${SEED}.log"
  local status_file="$STATE/$ARM.$SEED.status" start t0 retries=0 status=complete ext=
  trap 'for p in $(jobs -p); do kill_pid "$p"; done' EXIT
  trap 'exit 143' TERM
  if is_complete "$csv" "$log"; then
    echo "[$TAG] skip: already complete (final gen $(last_gen "$csv"))"
    echo skip > "$status_file"; return 0
  fi
  rm -f "$csv" "$log"
  start=$(date '+%F %T'); t0=$SECONDS
  echo "[$TAG] start $start"
  while :; do
    attempt "$csv" "$log"
    case $REASON in
      done) break ;;
      *)
        FAILURES=$(( FAILURES + 1 ))
        if (( FAILURES > MAX_RETRIES )); then
          echo "[$TAG] WARNING: $REASON after $MAX_RETRIES retries — giving up (see $log)" >&2
          status=failed; break
        fi
        retries=$FAILURES
        echo "[$TAG] $REASON at gen $(last_gen "$csv") — retry $retries/$MAX_RETRIES from scratch"
        ;;
    esac
  done
  if [ "$status" = complete ] && grep -qs 'extinction at gen' "$log"; then status=extinct; ext=" (extinct)"; fi
  echo "[$TAG] $status: start $start, elapsed $(hms $(( SECONDS - t0 ))), final gen $(last_gen "$csv")$ext, retries $retries"
  echo "$status" > "$status_file"
}

echo "complexity_sweep: arms=${ARM_LIST[*]} seeds=${SEEDS[*]} gens=$GENS jobs=$JOBS out=$OUT"
for a in "${ARM_LIST[@]}"; do echo "  $a: ${ARM_FLAGS[$a]:-(baseline)}"; done
active=0
for seed in "${SEEDS[@]}"; do
  for arm in "${ARM_LIST[@]}"; do
    if (( active >= JOBS )); then wait -n || true; active=$(( active - 1 )); fi
    run_one "$arm" "$seed" &
    WORKERS+=($!)
    active=$(( active + 1 ))
  done
done
wait || true
count() { grep -lx "$1" "$STATE"/*.status 2>/dev/null | wc -l; }
total=$(( ${#SEEDS[@]} * ${#ARM_LIST[@]} ))
echo "summary: $total runs — $(count complete) completed, $(count extinct) extinct, $(count skip) skipped, $(count failed) failed; out=$OUT"
