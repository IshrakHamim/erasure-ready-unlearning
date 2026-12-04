#!/usr/bin/env bash
# Thermal duty cycle (author's requests: 30-min rest after every 8 h, 25 Nov; plus a 5-min rest about every hour, 5 Dec).
# After WORK_MIN minutes of work a SHORT_MIN-minute rest is requested; when LONG_H hours have passed since the last long
# rest, that request is a LONG_MIN-minute rest instead. A rest starts only at a SAFE point (a finished experiment, between
# queue jobs, or between slices of an untimed original build; see common.cooldown_wait and system.build), so no task is
# cut off and no time-to-compliance measurement is touched. WORK_MIN=45 so that, with the wait for the current
# experiment to finish (typically 5-35 min), rests land roughly every hour. The next WORK_MIN counts from the end of a rest.
# Started by run_queue.py (ensure_cooldown_watcher) or by launchd (scripts/com.ishrak.cooldown.plist).
# Options: WORK_MIN=45 SHORT_MIN=5 LONG_H=8 LONG_MIN=30 LONG_ANCHOR=<epoch of the last long rest's end; default now>
cd "$(dirname "$0")/.." || exit 1
WORK_MIN="${WORK_MIN:-45}"; SHORT_MIN="${SHORT_MIN:-5}"; LONG_H="${LONG_H:-8}"; LONG_MIN="${LONG_MIN:-30}"
F=results/COOLDOWN
end_epoch() { grep SHIFT_END_EPOCH results/SHIFT 2>/dev/null | cut -d= -f2; }
log() { echo "$(date '+%a %H:%M') $*"; }
N=results/COOLDOWN_NEXT                         # epoch of the next rest request (shown on the phone page)
H=logs/rest_history.txt                         # "<rest start epoch> <rest end epoch>" per finished rest
trap 'rm -f "$F" "$N"; log "watcher stopped"; exit 0' INT TERM
anchor="${LONG_ANCHOR:-$(date +%s)}"
rest_len() { if [ $(( $(date +%s) - anchor )) -ge $(( LONG_H * 3600 - WORK_MIN * 60 )) ]; then echo "$LONG_MIN"; else echo "$SHORT_MIN"; fi; }
plan() {  # write the next request time for the phone page
  next=$(( $(date +%s) + WORK_MIN * 60 ))
  printf 'NEXT_AT=%s\nWORK_H=1\nREST_MIN=%s\nCYCLE_START=%s\n' "$next" "$SHORT_MIN" "$(date +%s)" > "$N"
}
plan
log "watcher started: ${SHORT_MIN}-min rest after every ${WORK_MIN} min of work (starts at the next safe point),"
log "  ${LONG_MIN} min instead once ${LONG_H} h have passed since $(date -r "$anchor" '+%a %H:%M'); first request at $(date -r $next '+%H:%M')"
while true; do
  while [ "$(date +%s)" -lt "$next" ]; do
    [ -f results/PAUSE ] && { rm -f "$F" "$N"; log "shift over: watcher exits"; exit 0; }
    sleep 30
  done
  e=$(end_epoch)
  if [ -n "$e" ] && [ $(( e - $(date +%s) )) -lt 1800 ]; then log "less than 30 min of window left: no rest needed"; rm -f "$N"; exit 0; fi
  len=$(rest_len)
  printf 'REST_MIN=%s\n' "$len" > "$F"
  log "rest requested (${len} min); starts when the current experiment finishes"
  until_=""
  while [ -f "$F" ]; do                         # removed by the resting process when the rest is over
    u=$(grep REST_UNTIL "$F" 2>/dev/null | cut -d= -f2); [ -n "$u" ] && until_=$u
    [ -f results/PAUSE ] && { rm -f "$F" "$N"; log "shift over: watcher exits"; exit 0; }
    sleep 15
  done
  [ -n "$until_" ] && echo "$(( until_ - len * 60 )) $(date +%s)" >> "$H"
  [ "$len" = "$LONG_MIN" ] && anchor=$(date +%s)
  log "rest over (${len} min)"
  plan
done
