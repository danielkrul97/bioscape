#!/usr/bin/env bash
# Cross-seed A/B/C of the reproduction mode: FACULT (evolved sexual_pref),
# SEX (--sexual-pref-lock 1.0), DIV (--sexual-pref-lock 0.0). One CSV + log
# per arm x seed, resumable, each run under a watchdog.
#
# Usage: scripts/ab_sex_vs_division.sh [out_dir=data/ab_sex_vs_division] [gens=100] [seeds...=1 2 3 4 5]
# Env:   ARMS="FACULT SEX DIV"  BIN=target/release/headless  SKIP_BUILD=1
#        JOBS=1  SLOW_TPS=12  MAX_RETRIES=2  EXTRA_ARGS=""
#        STALL_SECS=600  POLL_SECS=10
#
# A run is complete when its CSV's last full row has gen >= gens, or its log
# contains "extinction at gen". Any other CSV/log for that run is deleted and
# the run redone from scratch.
#
# Watchdog: a running renderer (process `bioscape`) kills the run, waits for
# the renderer to exit and restarts it (not counted as a retry); slow mode
# (last 3 rows ticks_per_sec < SLOW_TPS once gen >= 3) and stalls (no new CSV
# row for STALL_SECS) kill and rerun it, up to MAX_RETRIES times.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-data/ab_sex_vs_division}
GENS=${2:-100}
shift $(( $# >= 2 ? 2 : $# ))
SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then SEEDS=(1 2 3 4 5); fi

read -r -a ARM_LIST <<< "${ARMS:-FACULT SEX DIV}"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
BIN=${BIN:-$ROOT/target/release/headless}
JOBS=${JOBS:-1}
SLOW_TPS=${SLOW_TPS:-12}
MAX_RETRIES=${MAX_RETRIES:-2}
STALL_SECS=${STALL_SECS:-600}
POLL_SECS=${POLL_SECS:-10}
RENDERER=bioscape

die() { echo "error: $*" >&2; exit 1; }

[[ $GENS =~ ^[0-9]+$ ]] || die "gens must be a non-negative integer, got '$GENS'"
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || die "JOBS must be >= 1, got '$JOBS'"
for s in "${SEEDS[@]}"; do [[ $s =~ ^[0-9]+$ ]] || die "seed must be an integer, got '$s'"; done

arm_flags() {
  case $1 in
    FACULT) ;;
    SEX) echo "--sexual-pref-lock 1.0" ;;
    DIV) echo "--sexual-pref-lock 0.0" ;;
    *) return 1 ;;
  esac
}
for arm in "${ARM_LIST[@]}"; do arm_flags "$arm" > /dev/null || die "unknown arm '$arm' (known: FACULT SEX DIV)"; done

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  cargo build --release --no-default-features --bin headless --manifest-path "$ROOT/Cargo.toml"
fi
[ -x "$BIN" ] || die "headless binary not found or not executable: $BIN"
mkdir -p "$OUT"

STATE=$(mktemp -d "${TMPDIR:-/tmp}/ab_sex_vs_division.XXXXXX")

kill_pid() {
  local p=$1 i
  kill -TERM "$p" 2>/dev/null || return 0
  for i in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$p" 2>/dev/null || true
  wait "$p" 2>/dev/null || true
}

kill_children() {
  local p
  for p in $(jobs -p); do kill_pid "$p"; done
  if [ -e "$STATE/$ARM.$SEED.pid" ]; then kill_pid "$(cat "$STATE/$ARM.$SEED.pid")"; rm -f "$STATE/$ARM.$SEED.pid"; fi
}

WORKERS=()
cleanup() {
  trap - EXIT INT TERM
  local f w
  for w in "${WORKERS[@]}"; do kill -TERM "$w" 2>/dev/null || true; done
  # Workers kill their own headless on exit; this sweep covers a worker that
  # died without running its trap (SIGKILL), which would orphan a GPU process.
  for f in "$STATE"/*.pid; do [ -e "$f" ] && kill_pid "$(cat "$f")"; done
  wait 2>/dev/null || true
  rm -rf "$STATE"
}
trap cleanup EXIT
trap 'echo "interrupted — killing runs" >&2; exit 130' INT
trap 'exit 143' TERM

renderer_running() { pgrep -x "$RENDERER" > /dev/null 2>&1; }

# `sleep` in the background + `wait` so a TERM trap fires immediately.
nap() { sleep "$1" & wait $! || true; }

# Prints "<data_rows> <last_gen> <trailing_slow_rows>" over newline-terminated
# rows only: headless writes through a BufWriter, so the tail may be a partial line.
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

wait_renderer_gone() {
  renderer_running || return 0
  echo "[$TAG] renderer '$RENDERER' is running — waiting for it to exit"
  while renderer_running; do nap "$POLL_SECS"; done
  nap "$POLL_SECS"
}

# One headless attempt under the watchdog; sets REASON to
# done | renderer | slow | stall | "crash (exit N)".
attempt() {
  local csv=$1 log=$2 pid rows last slow prev_rows=-1 last_change rc
  local -a flags
  read -r -a flags <<< "$(arm_flags "$ARM")"
  rm -f "$csv"
  wait_renderer_gone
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
    if renderer_running; then REASON=renderer; break; fi
    read -r rows last slow < <(csv_probe "$csv") || true
    if [ "${rows:-0}" != "$prev_rows" ]; then
      prev_rows=${rows:-0}; last_change=$SECONDS
    elif (( SECONDS - last_change >= STALL_SECS )); then
      REASON=stall; break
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
  local csv="$OUT/ab_${ARM}_s${SEED}.csv" log="$OUT/ab_${ARM}_s${SEED}.log"
  local status_file="$STATE/$ARM.$SEED.status" start t0 retries=0 status=complete ext=
  trap kill_children EXIT
  trap 'exit 143' TERM

  if is_complete "$csv" "$log"; then
    grep -qs 'extinction at gen' "$log" && ext=", extinct"
    echo "[$TAG] skip: already complete (final gen $(last_gen "$csv")$ext)"
    echo skip > "$status_file"
    return 0
  fi
  if [ -e "$csv" ] || [ -e "$log" ]; then
    if [ -s "$csv" ]; then
      echo "[$TAG] incomplete (last gen $(last_gen "$csv") < $GENS) — deleting and redoing"
    else
      echo "[$TAG] leftover log/empty CSV without data — deleting and redoing"
    fi
    rm -f "$csv" "$log"
  fi

  start=$(date '+%F %T'); t0=$SECONDS
  echo "[$TAG] start $start"
  while :; do
    attempt "$csv" "$log"
    case $REASON in
      done) break ;;
      renderer)
        echo "[$TAG] renderer detected — run killed, will restart from scratch"
        ;;
      *)
        FAILURES=$(( FAILURES + 1 ))
        if (( FAILURES > MAX_RETRIES )); then
          echo "[$TAG] WARNING: $REASON after $MAX_RETRIES retries — giving up (see $log)" >&2
          status=failed
          break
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

echo "ab_sex_vs_division: arms=${ARM_LIST[*]} seeds=${SEEDS[*]} gens=$GENS jobs=$JOBS out=$OUT bin=$BIN"
active=0
for seed in "${SEEDS[@]}"; do
  for arm in "${ARM_LIST[@]}"; do
    if (( active >= JOBS )); then
      wait -n || true
      active=$(( active - 1 ))
    fi
    run_one "$arm" "$seed" &
    WORKERS+=($!)
    active=$(( active + 1 ))
  done
done
wait || true

count() { grep -lx "$1" "$STATE"/*.status 2>/dev/null | wc -l; }
total=$(( ${#SEEDS[@]} * ${#ARM_LIST[@]} ))
echo "summary: $total runs — $(count complete) completed, $(count extinct) extinct, $(count skip) already complete, $(count failed) failed; out=$OUT"

if [ -f "$ROOT/scripts/ab_summary.py" ]; then
  checkpoints=$GENS
  (( GENS > 30 )) && checkpoints="30,$GENS"
  python3 "$ROOT/scripts/ab_summary.py" "$OUT" --gens "$checkpoints" || echo "ab_summary.py failed" >&2
fi
