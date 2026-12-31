#!/usr/bin/env bash
# Final decision experiment (FINAL_PHYSAUG_preregistration.md): P, R x seeds 42,1..7; A2 seeds 6,7. Stills-only training.
cd "$(dirname "$0")/.."
P=ablation_runs_final; D=data/optaug/stills.yaml; mkdir -p $P/logs
run() {  # name seed [env]; identical restart on crash (resume from last.pt if present), at most 2 restarts
  local name=$1 seed=$2; shift 2
  [ -f $P/logs/$name.done ] && return 0
  for attempt in 1 2 3; do
    local R=""; [ -f $P/$name/weights/last.pt ] && R="--resume $P/$name/weights/last.pt"
    [ -z "$R" ] && rm -rf $P/$name
    echo "[start] $name attempt $attempt $(date)"
    if env OPTAUG_SEED=$seed "$@" python train.py --cfg models/yolov5s.yaml --weights '' --data $D --hyp data/hyps/hyp.scratch-low.yaml \
      --epochs 100 --batch-size 8 --imgsz 640 --workers 4 --device 0 --seed $seed --project $P --name $name --exist-ok --noplots $R \
      > $P/logs/$name.log 2>&1; then
      touch $P/logs/$name.done; echo "[done] $name $(date)"; return 0
    fi
    mv $P/logs/$name.log $P/logs/$name.crash$attempt.log; echo "[crash] $name attempt $attempt $(date)"
  done
  echo "[FAIL] $name"; exit 1
}
for s in 42 1 2 3 4 5 6 7; do
  run F_P_s$s $s OPTAUG=physaug
  run F_R_s$s $s OPTAUG=ring
  case $s in 6|7) run F_A2_s$s $s OPTAUG=bubble ;; esac
done
echo "[final experiment complete] $(date)"
