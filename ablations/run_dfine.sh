#!/usr/bin/env bash
# MODERN_DETECTOR_protocol.md: D-FINE-S, seeds 42,1..7, arms A0, A1, K. EPOCHS is set by the schedule check of section 9.
cd "$(dirname "$0")/.."
EPOCHS=36
[[ $EPOCHS =~ ^(36|48|60|72)$ ]] || { echo "EPOCHS is not set"; exit 1; }
P=ablation_runs_dfine; mkdir -p $P/logs
run() {  # name seed mode; restart from scratch on crash, at most 2 restarts
  local name=$1 seed=$2 mode=$3
  [ -f $P/logs/$name.done ] && return 0
  for attempt in 1 2 3; do
    rm -rf $P/$name; echo "[start] $name attempt $attempt $(date)"
    if env OPTAUG_SEED=$seed OPTAUG=$mode python -W ignore ablations/dfine_train.py --name $name --seed $seed --epochs $EPOCHS > $P/logs/$name.log 2>&1; then
      touch $P/logs/$name.done; echo "[done] $name $(date)"; return 0
    fi
    mv $P/logs/$name.log $P/logs/$name.crash$attempt.log; echo "[crash] $name attempt $attempt $(date)"
  done
  echo "[FAIL] $name"; exit 1
}
for s in 42 1 2 3 4 5 6 7; do
  run M_A0_s$s $s ""
  run M_A1_s$s $s generic
  run M_K_s$s $s fill
done
echo "[modern detector complete] $(date)"
