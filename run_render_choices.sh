#!/usr/bin/env bash
# Choices of the rendering (RENDER_CHOICES_protocol.md): K with one choice changed, five arms, seeds 42,1..7. Training command identical to run_fill_control.sh (arm K) apart from OPTAUG.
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
  run F_KBL_s$s $s OPTAUG=fill_black
  run F_KRE_s$s $s OPTAUG=fill_rect
  run F_KNT_s$s $s OPTAUG=fill_notrace
  run F_KWI_s$s $s OPTAUG=fill_wide
  run F_KAL_s$s $s OPTAUG=fill_all
done
echo "[render choices complete] $(date)"
