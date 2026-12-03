#!/usr/bin/env bash
# GPU-only work window, no headless Claude rounds (used when the author works with Claude interactively and the GPU
# must keep running even if the editor session ends). Started by launchd so it does not die with the editor:
#   launchctl bootstrap gui/$(id -u) scripts/com.ishrak.gpu-window.plist      (start; runs once)
#   launchctl bootout gui/$(id -u)/com.ishrak.gpu-window                     (stop early; jobs pause via results/PAUSE)
# Until END_AT (file .gpu_end_at, "YYYY-MM-DD HH:MM", default today 16:00) it (re)starts the queue runner whenever
# results/queue.txt has pending lines, so jobs appended later are picked up. At END_AT it sets results/PAUSE.
cd "$(dirname "$0")/.." || exit 1
END_STR="$(cat .gpu_end_at 2>/dev/null || date '+%Y-%m-%d 16:00')"
END=$(date -j -f "%Y-%m-%d %H:%M" "$END_STR" +%s) || exit 1
LOG=logs/gpu_window.log
log() { echo "$(date '+%a %d %b %H:%M') $*" >> "$LOG"; }
rm -f results/PAUSE
printf 'SHIFT_START=%s\nSHIFT_END=%s\nSHIFT_END_EPOCH=%s\nWRAP_UP_FROM=%s\n' "$(date '+%a %d %b %Y %H:%M')" \
  "$(date -r "$END" '+%a %d %b %Y %H:%M')" "$END" "$(date -r $((END - 2700)) '+%H:%M')" > results/SHIFT
log "window started, ends $(date -r "$END" '+%a %d %b %H:%M')"
trap 'touch results/PAUSE; log "stopped early: PAUSE set"; exit 0' INT TERM
pending() { .venv/bin/python -c "from src.run_queue import pending; print(len(pending()))" 2>/dev/null || echo 0; }
low_battery() { pmset -g batt | grep -q "Battery Power" && [ "$(pmset -g batt | grep -o '[0-9]*%' | tr -d %)" -lt 25 ]; }
while [ "$(date +%s)" -lt "$END" ]; do
  if low_battery; then
    [ -f results/PAUSE ] || log "battery below 25% on battery power: PAUSE set until AC returns"
    touch results/PAUSE; sleep 60; continue
  fi
  if [ -f results/PAUSE ] && grep -q "PAUSE set until AC" "$LOG" && ! pmset -g batt | grep -q "Battery Power"; then
    rm -f results/PAUSE; log "on AC again: PAUSE cleared"
  fi
  if [ "$(pending)" != "0" ] && ! pgrep -f "src.run_queue" >/dev/null; then
    log "starting queue runner"
    .venv/bin/python -m src.run_queue >> logs/queue_runner.log 2>&1 &
    echo $! > results/.pids
  fi
  sleep 60
done
touch results/PAUSE
log "window over: PAUSE set (jobs checkpoint at their next epoch)"
