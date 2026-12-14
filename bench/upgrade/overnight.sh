#!/usr/bin/env bash
# Overnight queue (2026-12-06 -> 07). Runs after job 1 (SSL training) releases the GPU lock.
# Each step logs to logs/overnight.log and a failure does not stop the next step.
cd /path/to/pathnd/bench || exit 1
PY=.venv/bin/python
LOG=logs/overnight.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
gpu() { flock /tmp/bench_gpu.lock "$@"; }
n_emb() { ls "emb/$1" 2>/dev/null | grep -c '\.npz$'; }

log "queue start; waiting for SSL training to finish"
while pgrep -f "upgrade/ssl/train_dino.py --hours" >/dev/null; do sleep 60; done
if [ -f models/dinov2_s_brain/config.json ]; then
  log "job1: embedding dinov2_s_brain"
  gpu $PY embed.py --encoder dinov2_s_brain --batch 256 >> logs/overnight_embed.log 2>&1 || log "job1 embed FAILED"
else
  log "job1: no trained model found (training failed?) - skipping its embedding"
fi

for e in neurofm phikon_v2 midnight dinov2_l dinov2_s; do
  b=256; [ "$e" = midnight ] && b=128
  log "job3: wide-FOV embedding $e"
  gpu $PY embed.py --encoder $e --tile_px 448 --suffix _wide --batch $b >> logs/overnight_embed.log 2>&1 || log "job3 $e FAILED"
done

for e in kaiko_l lunit_s8; do
  log "job2: embedding $e"
  gpu $PY embed.py --encoder $e --batch 256 >> logs/overnight_embed.log 2>&1 || log "job2 $e FAILED"
done

# evaluation: only encoders with all 672 slides embedded
EXTRA=""; PAIRS=""
add() { if [ "$(n_emb $1)" -eq 672 ]; then EXTRA="$EXTRA,$1"; PAIRS="$PAIRS,$1:$2"; else log "eval: skipping $1 ($(n_emb $1)/672 slides)"; fi; }
add dinov2_s_brain dinov2_s
for e in neurofm phikon_v2 midnight dinov2_l dinov2_s; do add ${e}_wide $e; done
add kaiko_l midnight
add lunit_s8 dinov2_s
EXTRA=${EXTRA#,}; PAIRS=${PAIRS#,}
[ "$(n_emb kaiko_l)" -eq 672 ] && PAIRS="$PAIRS,kaiko_l:neurofm"
[ "$(n_emb lunit_s8)" -eq 672 ] && PAIRS="$PAIRS,lunit_s8:midnight"
log "eval: extra=$EXTRA pairs=$PAIRS"
export BENCH_TAG=overnight BENCH_EXTRA=$EXTRA OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY upgrade/donor_probes.py >> logs/overnight_eval.log 2>&1 || log "donor_probes FAILED"
$PY upgrade/slide_halo.py >> logs/overnight_eval.log 2>&1 || log "slide_halo FAILED"
$PY upgrade/eval_new.py --pairs "$PAIRS" >> logs/overnight_eval.log 2>&1 || log "eval_new FAILED"
log "queue done; results in results/upgrade/overnight/"
