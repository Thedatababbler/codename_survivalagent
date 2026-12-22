#!/bin/bash
# Keeps the four lines of e11 running (docs/CONTEXTBENCH.md section 41). Run from the run directory, detached:
#   setsid nohup bash scripts/cb_e11_supervise.sh >> outputs/cb_evo/e11_supervisor.log 2>&1 &
# Starts each line once; a line whose process is gone while its state has no stop reason (an unexpected exit) is
# started again with --resume. A line whose state has a stop reason (its rules, the cap, a CRITICAL, failures it
# could not retry) is not started again. More than 5 unexpected exits of one line within an hour: that line is left
# stopped and the reason written. Process numbers and log paths: outputs/cb_evo/e11_supervisor.json.
cd "$(dirname "$0")/.." || exit 1
OUT=outputs/cb_evo
PY=.venv/bin/python
declare -A PID STARTS
note() { echo "$(date -u +%FT%TZ) $*"; }
stopped_of() { $PY -c "import json,sys;print(json.load(open(sys.argv[1])).get('stopped','') or '')" "$OUT/e11$1/state.json" 2>/dev/null; }
record() {
  $PY - "$OUT/e11_supervisor.json" "$$" "$1" "$2" "$3" <<'P'
import json, sys, time
f, sup, line, pid, why = sys.argv[1:]
try: d = json.load(open(f))
except Exception: d = {"lines": {}}
d["supervisor_pid"] = int(sup)
x = d["lines"].setdefault(line, {"log": f"outputs/cb_evo/e11{line}.log", "starts": []})
x["pid"] = int(pid) if pid else None
x["starts"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": int(pid) if pid else None, "why": why})
json.dump(d, open(f, "w"), indent=1)
P
}
start() {
  local L=$1 why=$2
  if [ -n "$why" ]; then
    nohup $PY scripts/cb_e11.py --line "$L" --resume "$why" >> "$OUT/e11$L.log" 2>&1 &
  else
    nohup $PY scripts/cb_e11.py --line "$L" >> "$OUT/e11$L.log" 2>&1 &
  fi
  PID[$L]=$!
  STARTS[$L]="${STARTS[$L]} $(date +%s)"
  record "$L" "${PID[$L]}" "${why:-first start}"
  note "line $L started (pid ${PID[$L]}) ${why}"
}
for L in A B C D; do
  [ -f "$OUT/e11$L/ENDED" ] && continue
  s=$(stopped_of $L)
  if [ -f "$OUT/e11$L/state.json" ] && [ -z "$s" ]; then start $L "supervisor started again: taken up where it was"; elif [ -z "$s" ]; then start $L ""; fi
  sleep 30
done
while true; do
  sleep 120
  live=0
  for L in A B C D; do
    [ -f "$OUT/e11$L/ENDED" ] && continue
    if [ -n "${PID[$L]}" ] && kill -0 "${PID[$L]}" 2>/dev/null; then live=1; continue; fi
    s=$(stopped_of $L)
    if [ -n "$s" ]; then
      note "line $L ended: $s"; echo "$s" > "$OUT/e11$L/ENDED"; continue
    fi
    now=$(date +%s); n=0
    for t in ${STARTS[$L]}; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
    if [ "$n" -gt 5 ]; then
      note "line $L: more than 5 unexpected exits within an hour; left stopped"
      echo "more than 5 unexpected exits within an hour (supervisor)" > "$OUT/e11$L/ENDED"; continue
    fi
    start $L "automatic: the process ended without a stop reason (unexpected exit)"
    live=1
  done
  if [ $live = 0 ]; then
    left=0; for L in A B C D; do [ -f "$OUT/e11$L/ENDED" ] || left=1; done
    [ $left = 0 ] && { note "all four lines ended"; exit 0; }
  fi
done
