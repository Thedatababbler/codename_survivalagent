#!/bin/bash
# Keeps the e12 test running (docs/AGENTWORLD.md section 9.6). Detached:
#   setsid nohup bash scripts/aw_e12_test_supervise.sh >> outputs/aw_e12_test_supervisor.log 2>&1 &
# Starts the driver; when its process is gone while its state has neither a stop reason nor "finished" (an
# unexpected exit), starts it again with --resume. More than 5 unexpected exits within an hour: left stopped, the
# reason written. Process numbers and the log path: outputs/aw_e12/supervisor.json.
cd "$(dirname "$0")/.." || exit 1
OUT=outputs/aw_e12_test
PY=.venv/bin/python
mkdir -p $OUT
STARTS=""
note() { echo "$(date -u +%FT%TZ) $*"; }
ended() { $PY -c "import json,sys;d=json.load(open(sys.argv[1]));print('1' if d.get('stopped') or d.get('finished') else '')" "$OUT/state.json" 2>/dev/null; }
record() { $PY -c "
import json,sys,time
f='$OUT/supervisor.json'
try: d=json.load(open(f))
except Exception: d={'starts':[]}
d['supervisor_pid']=$$; d['log']='outputs/aw_e12_test.log'; d['pid']=int(sys.argv[1])
d['starts'].append({'at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'pid':int(sys.argv[1]),'why':sys.argv[2]})
json.dump(d,open(f,'w'),indent=1)" "$1" "$2"; }
start() {
  nohup $PY scripts/aw_e12_test.py --resume --parallel "${AW_E12_PARALLEL:-8}" >> outputs/aw_e12_test.log 2>&1 &
  PID=$!; STARTS="$STARTS $(date +%s)"; record "$PID" "$1"; note "driver started (pid $PID): $1"
}
[ -n "$(ended)" ] && { note "the state is already stopped or finished"; exit 0; }
start "first start"
while true; do
  sleep 120
  kill -0 "$PID" 2>/dev/null && continue
  if [ -n "$(ended)" ]; then note "driver ended: $($PY -c "import json;d=json.load(open('$OUT/state.json'));print(d.get('stopped'), d.get('finished'))")"; exit 0; fi
  now=$(date +%s); n=0
  for t in $STARTS; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  if [ "$n" -gt 5 ]; then note "more than 5 unexpected exits within an hour; left stopped"; exit 1; fi
  start "automatic: the process ended without a stop reason (unexpected exit)"
done
