#!/bin/bash
# Stream the Bioscape renderer to YouTube Live from an Xvfb display. The
# virtual display isolates the capture from the desktop: x11grab of the real
# desktop returns black frames under the NVIDIA compositor and would leak
# other windows into the stream. A watchdog restarts whatever dies or hangs
# (renderer, camera director, encoder); a restarted sim begins at generation 0.
#
# Sound is the renderer's vibration sonification, so build it with
#   cargo build --release --features audio --bin bioscape
# It plays into a private null sink; desktop sounds never reach the stream.
#
# Usage: scripts/stream_youtube.sh start|stop|status|test
# Stream key: $YT_STREAM_KEY or ~/.config/bioscape/youtube_stream_key (never commit it).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DISP="${BIOSCAPE_DISPLAY:-:99}"
SIZE="${BIOSCAPE_STREAM_SIZE:-1920x1080}"
FPS="${BIOSCAPE_STREAM_FPS:-30}"
VBITRATE="${BIOSCAPE_STREAM_BITRATE:-4500k}"
BUFSIZE="${BIOSCAPE_STREAM_BUFSIZE:-9000k}"
RTMP_URL="${YT_RTMP_URL:-rtmp://a.rtmp.youtube.com/live2}"
MCP_PORT="${BIOSCAPE_MCP_PORT:-7433}"
STATE_DIR="${BIOSCAPE_STREAM_STATE:-$HOME/.cache/bioscape}"
KEY_FILE="$HOME/.config/bioscape/youtube_stream_key"
PID_FILE="$STATE_DIR/stream.pid"
WATCH_FILE="$STATE_DIR/watch.pid"
DIRECTOR="$ROOT/scripts/camera_director.py"
CHECK_EVERY=15
SINK="bioscape_stream_${DISP#:}"
mkdir -p "$STATE_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

running() { [ -r "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

# The renderer on our display; another one may run on the desktop.
renderer_pid() {
  local p
  for p in $(pgrep -x bioscape); do
    if grep -qzx "DISPLAY=$DISP" "/proc/$p/environ" 2>/dev/null; then echo "$p"; return; fi
  done
}

encoder_pid() {
  local p
  for p in $(pgrep -x ffmpeg); do
    if tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null | grep -qF -- "-i $DISP.0 " \
      && tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null | grep -qF "$RTMP_URL/"; then echo "$p"; return; fi
  done
}

acked_bytes() { ss -tnpi 2>/dev/null | grep -A1 "pid=$1," | grep -oE 'bytes_acked:[0-9]+' | head -1 || true; }

ensure_display() {
  DISPLAY="$DISP" xdotool getdisplaygeometry >/dev/null 2>&1 && return
  log "starting Xvfb $DISP ($SIZE)"
  setsid nohup Xvfb "$DISP" -screen 0 "${SIZE}x24" -nolisten tcp >"$STATE_DIR/xvfb.log" 2>&1 </dev/null &
  sleep 2
}

ensure_sound() {
  pactl list short sinks | grep -w "$SINK" >/dev/null && return
  local default
  default=$(LC_ALL=C pactl info | sed -n 's/^Default Sink: //p')
  log "creating audio sink $SINK"
  pactl load-module module-null-sink sink_name="$SINK" sink_properties=device.description="$SINK" >/dev/null
  # Pulse may promote a new sink to default, which would put the desktop on air.
  [ -z "$default" ] || pactl set-default-sink "$default"
}

renderer_audible() {
  local pid; pid=$(renderer_pid)
  [ -n "$pid" ] && LC_ALL=C pactl list sink-inputs | grep "application.process.id = \"$pid\"" >/dev/null
}

ensure_renderer() {
  if [ -z "$(renderer_pid)" ]; then
    log "starting renderer on $DISP"
    [ -e "$STATE_DIR/renderer.log" ] && mv "$STATE_DIR/renderer.log" "$STATE_DIR/renderer.prev.log"
    (cd "$ROOT" && exec env PULSE_SINK="$SINK" BIOSCAPE_NO_FOOD=1 BEVY_ASSET_ROOT="$ROOT" DISPLAY="$DISP" \
      setsid nohup target/release/bioscape --mcp-port="$MCP_PORT") >"$STATE_DIR/renderer.log" 2>&1 </dev/null &
  fi
  local wid=""
  for _ in $(seq 1 30); do
    wid=$(DISPLAY="$DISP" xdotool search --name Bioscape 2>/dev/null | head -1 || true)
    [ -n "$wid" ] && break
    sleep 1
  done
  [ -n "$wid" ] || { log "renderer window not found on $DISP"; return 1; }
  DISPLAY="$DISP" xdotool windowmove "$wid" 0 0 windowsize "$wid" "${SIZE%x*}" "${SIZE#*x}"
}

# YouTube Live recommendations for 1080p30: 3000-6000 kbps, 2 s keyframes,
# AAC audio present even when silent (the sink's monitor never stops).
encode_args=(
  -f x11grab -draw_mouse 0 -thread_queue_size 512 -framerate "$FPS" -video_size "$SIZE" -i "$DISP.0"
  -f pulse -thread_queue_size 1024 -i "$SINK.monitor"
  -c:v libx264 -preset veryfast -pix_fmt yuv420p
  -b:v "$VBITRATE" -maxrate "$VBITRATE" -bufsize "$BUFSIZE"
  -g "$((FPS * 2))" -keyint_min "$((FPS * 2))"
  -af "volume=3dB,alimiter=limit=0.8:level=0"
  -c:a aac -b:a 128k -ar 44100
  -f flv
)

read_key() {
  local key="${YT_STREAM_KEY:-}"
  if [ -z "$key" ] && [ -r "$KEY_FILE" ]; then key=$(tr -d '[:space:]' <"$KEY_FILE"); fi
  [ -n "$key" ] || { log "no stream key: export YT_STREAM_KEY or write $KEY_FILE"; exit 1; }
  echo "$key"
}

stream_loop() {
  local key; key=$(read_key)
  while true; do
    ensure_sound || true
    log "ffmpeg -> $RTMP_URL/<key>"
    ffmpeg -hide_banner -loglevel warning -stats -stats_period 30 "${encode_args[@]}" "$RTMP_URL/$key" 2>&1 \
      | stdbuf -oL tr '\r' '\n' >>"$STATE_DIR/ffmpeg.log" || true
    log "ffmpeg exited, reconnecting in 5 s"
    sleep 5
  done
}

start_loop() {
  setsid nohup "$ROOT/scripts/stream_youtube.sh" _loop >>"$STATE_DIR/stream.log" 2>&1 </dev/null &
  echo $! >"$PID_FILE"
  log "stream loop started (pid $!), logs in $STATE_DIR"
}

watch_loop() {
  local unhealthy=0 director="" encoder sent before="" pid
  while true; do
    if python3 "$DIRECTOR" --port "$MCP_PORT" --health >/dev/null 2>&1; then unhealthy=0; else unhealthy=$((unhealthy + 1)); fi
    pid=$(renderer_pid)
    if [ -z "$pid" ] || [ "$unhealthy" -ge 4 ]; then
      if [ -n "$pid" ]; then
        log "renderer $pid frozen or extinct, restarting"
        kill -9 "$pid" || true
        sleep 2
      else
        log "renderer gone, restarting"
      fi
      ensure_display
      ensure_sound || true
      ensure_renderer || true
      unhealthy=0
    fi
    if [ -z "$director" ] || ! kill -0 "$director" 2>/dev/null; then
      log "starting camera director"
      python3 "$DIRECTOR" --port "$MCP_PORT" >>"$STATE_DIR/director.log" 2>&1 </dev/null &
      director=$!
    fi
    encoder=$(encoder_pid)
    if ! running "$PID_FILE"; then
      log "stream loop gone, restarting"
      # Its orphaned encoder would fight the new one over the stream key.
      if [ -n "$encoder" ]; then kill -9 "$encoder" || true; encoder=""; fi
      start_loop
    fi
    sent=""
    [ -z "$encoder" ] || sent=$(acked_bytes "$encoder")
    if [ -n "$encoder" ] && [ "$encoder $sent" = "$before" ]; then
      log "encoder sent nothing for $CHECK_EVERY s, reconnecting"
      kill -9 "$encoder" || true
    fi
    before="$encoder $sent"
    sleep "$CHECK_EVERY"
  done
}

case "${1:-}" in
  start)
    read_key >/dev/null
    ensure_display
    ensure_sound
    ensure_renderer
    if running "$PID_FILE"; then log "already streaming (pid $(cat "$PID_FILE"))"; else start_loop; fi
    if ! running "$WATCH_FILE"; then
      setsid nohup "$ROOT/scripts/stream_youtube.sh" _watch >>"$STATE_DIR/stream.log" 2>&1 </dev/null &
      echo $! >"$WATCH_FILE"
      log "watchdog started (pid $!)"
    fi
    ;;
  _loop) stream_loop ;;
  _watch) watch_loop ;;
  stop)
    # The watchdog first, or it would revive the rest.
    if running "$WATCH_FILE"; then
      watcher=$(cat "$WATCH_FILE")
      helpers=$(pgrep -P "$watcher" || true)
      kill "$watcher" $helpers 2>/dev/null || true
      log "watchdog and camera director stopped"
    fi
    if running "$PID_FILE"; then kill "$(cat "$PID_FILE")"; log "stream loop stopped"; fi
    encoder=$(encoder_pid)
    if [ -n "$encoder" ]; then kill "$encoder"; log "ffmpeg stopped"; fi
    rm -f "$PID_FILE" "$WATCH_FILE"
    sim=$(renderer_pid)
    [ -z "$sim" ] || log "renderer and Xvfb left running; stop the sim with: kill $sim"
    ;;
  status)
    running "$PID_FILE" && echo "loop:     running (pid $(cat "$PID_FILE"))" || echo "loop:     stopped"
    running "$WATCH_FILE" && echo "watchdog: running (pid $(cat "$WATCH_FILE"))" || echo "watchdog: stopped"
    [ -n "$(encoder_pid)" ] && echo "ffmpeg:   running" || echo "ffmpeg:   stopped"
    [ -n "$(renderer_pid)" ] && echo "renderer: running" || echo "renderer: stopped"
    renderer_audible && echo "sound:    playing" || echo "sound:    silent (built without --features audio?)"
    [ -r "$STATE_DIR/ffmpeg.log" ] && { echo "last:     $(grep -E 'frame=' "$STATE_DIR/ffmpeg.log" | tail -1)"; grep -vE '^frame=|^$' "$STATE_DIR/ffmpeg.log" | tail -3; }
    ;;
  test)
    ensure_display
    ensure_sound
    ensure_renderer
    out="$STATE_DIR/stream_test.flv"
    log "encoding 10 s to $out with the stream settings"
    ffmpeg -hide_banner -loglevel warning -stats -stats_period 5 -y "${encode_args[@]}" -t 10 "$out" 2>&1 | tr '\r' '\n' | tail -3
    ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration,bit_rate -of default=nw=1 "$out"
    ;;
  *) echo "usage: $0 start|stop|status|test"; exit 2 ;;
esac
