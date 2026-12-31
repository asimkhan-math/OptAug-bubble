#!/usr/bin/env bash
# Schedule check of MODERN_DETECTOR_protocol.md, section 9: A0 and K with seed 100, 72 epochs, scored on the source val stills only.
cd "$(dirname "$0")/.."
P=ablation_runs_dfine; mkdir -p $P/logs
for spec in "A0:" "K:fill"; do
  n=T_${spec%%:*}_s100; [ -f $P/logs/$n.done ] && continue
  echo "[start] $n $(date)"
  if env OPTAUG_SEED=100 OPTAUG=${spec#*:} python -W ignore ablations/dfine_train.py --name $n --seed 100 --epochs 72 --val-every 12 "$@" > $P/logs/$n.log 2>&1; then
    touch $P/logs/$n.done; echo "[done] $n $(date)"
  else echo "[crash] $n $(date)"; exit 1; fi
done
echo "[trial complete] $(date)"
