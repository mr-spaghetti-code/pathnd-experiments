#!/usr/bin/env bash
# Stop the sealed queue if measured spend exceeds the cap. Exits when the queue finishes.
cd "$(dirname "$0")"; CAP=${CAP:-330}
while ! grep -q "ALL DONE" logs/sealed.log 2>/dev/null; do
  tot=$(python3 -c "
import json,glob
print(sum((json.load(open(f)).get('cost') or 0) for f in glob.glob('runs/*/*.meta.json') if 'mAT_37755c' not in f and 'mI6_6a9c81' not in f))")
  if python3 -c "import sys; sys.exit(0 if $tot > $CAP else 1)"; then
    pid=$(pgrep -x xargs -u $USER | head -1); [ -n "$pid" ] && kill $pid
    echo "SPEND GUARD: stopped at \$$tot (xargs pid $pid)"; exit 1
  fi
  sleep 60
done
echo "queue finished; spend guard exiting"
