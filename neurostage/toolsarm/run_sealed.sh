#!/usr/bin/env bash
# Run every sealed tag in both arms, N at a time, skipping runs that already have a meta file.
cd "$(dirname "$0")"
N=${N:-5}
PY=../../bench/.venv/bin/python
ARMS="${ARMS:-plain tools}" python3 - > logs/queue_${ARMS// /_}.txt <<'PY'
import pandas as pd, random
p = pd.read_csv('../sealed/run_plan.csv'); tags = p[p.group == 'sealed'].tag.tolist()
import os; jobs = [(a, t) for t in tags for a in os.environ.get('ARMS', 'plain tools').split()]
random.Random(7).shuffle(jobs)
for a, t in jobs: print(a, t)
PY
run() { arm=$1; tag=$2
  [ -f runs/$arm/$tag.meta.json ] && return
  MALLOC_MMAP_THRESHOLD_=2000000000 MALLOC_TRIM_THRESHOLD_=4000000000 CUDA_VISIBLE_DEVICES= \
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=300M nice -n 19 \
  $PY harness.py --arm $arm --tag $tag --budget 10 >> logs/sealed.log 2>&1
}
export -f run; export PY
xargs -P $N -L 1 bash -c 'run "$0" "$1"' < logs/queue_${ARMS// /_}.txt
echo ALL DONE >> logs/sealed.log
