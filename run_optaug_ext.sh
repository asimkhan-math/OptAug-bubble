#!/usr/bin/env bash
# Cross-setup pilot (PILOT_OPTAUG_preregistration.md): stills-only training, WEAK extension, arms A1/A2 x seeds 3,4,5.
cd "$(dirname "$0")/.."
P=ablation_runs_optaug; D=data/optaug/stills.yaml; mkdir -p $P/logs
run() {  # name seed [env]
  local name=$1 seed=$2; shift 2
  [ -f $P/logs/$name.done ] && return 0
  local R=""; [ -f $P/$name/weights/last.pt ] && R="--resume $P/$name/weights/last.pt"
  echo "[start] $name $(date)"
  env OPTAUG_SEED=$seed "$@" python train.py --cfg models/yolov5s.yaml --weights '' --data $D --hyp data/hyps/hyp.scratch-low.yaml \
    --epochs 100 --batch-size 8 --imgsz 640 --workers 4 --device 0 --seed $seed --project $P --name $name --exist-ok --noplots $R \
    > $P/logs/$name.log 2>&1 && touch $P/logs/$name.done || { echo "[FAIL] $name"; exit 1; }
  echo "[done] $name $(date)"
}
for s in 3 4 5; do
  run O_A1_s$s $s OPTAUG=generic
  run O_A2_s$s $s OPTAUG=bubble
done
echo "[optaug extension complete] $(date)"
