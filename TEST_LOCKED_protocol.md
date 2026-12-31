# Locked test-set evaluation (OPTAUG line)

Frozen 2026-12-22, after the final decision experiment (FINAL_PHYSAUG_preregistration.md, outcome A) and before any
test image was scored. Purpose: report held-out numbers for the paper. This evaluation does not reopen the decision;
it is run once and reported as obtained, whatever it shows.

## 1. Status of the test splits

No model in this project has been evaluated on the test splits of either dataset (see the project log). The test
splits played no part in designing OPTAUG, PhysAug's port, the ring control, the SESOI, or checkpoint selection.

## 2. Test data

| Set | Content | Images | Sequence blocks |
|---|---|---|---|
| Vt | our test-split video frames 725-800 (no augmented copies) | 76 | 4 (20 frames) |
| Ht | HZDR test split | 40 | 4 (converter's 10-id blocks) |
| St | our test-split stills (source domain) | 136 | independent images |

Disclosure: Vt comes from the same recording as the training-split and val-split video frames (contiguous blocks with
20-frame gaps); Ht comes from the same HZDR campaign as its train and val splits. Neither set is a new setup. With 4
blocks per target the block bootstrap is coarse; it is reported, not used to overrule the t interval.

## 3. Models

Exactly the checkpoints of the final experiment, no retraining and no reselection: `weights/best.pt` (selected by
fitness on our stills val during training).

| Arm | Description | Seeds |
|---|---|---|
| A2 | OPTAUG (optics re-rendering p = 0.5 + generic imaging aug) | 42, 1-7 |
| P | PhysAug port (official Cityscapes defaults) | 42, 1-7 |
| R | matched non-physical ring control | 42, 1-7 |
| A1 | generic imaging aug only | 42, 1-5 |
| A0 | YOLOv5 default aug (baseline) | 42, 1, 2 |

## 4. Metric and endpoints

COCO AP50-95 (101-point), inference at 640, confidence 0.001, NMS IoU 0.6, max 1000 detections; the same code as the
final experiment (`final_physaug_eval.records`, `ap_w`).
Primary: E_test = (AP_Vt + AP_Ht) / 2. Vt, Ht and St are always reported separately.

## 5. Contrasts and reporting labels

Seed-paired differences d(s) = E_test(A2, s) - E_test(X, s), AP points, over the seeds both arms share:
X = P (n = 8), R (n = 8), A1 (n = 6), A0 (n = 3, descriptive only: no label).

For X in {P, R, A1}, the result is labelled "replicated on test" if all of:
- mean d >= +1.0 (the final experiment's SESOI);
- 95% paired t interval lower bound > 0;
- 95% hierarchical bootstrap (seeds x sequence blocks, B = 1000, RNG seed 0) lower bound > 0.
Otherwise "not replicated on test". Also reported, not part of the label: per-target means (Vt, Ht) and the
source-domain difference on St.

## 6. Commitments

- One run of `ablations/test_locked_eval.py`; its JSON is the result. No rerun with different settings, checkpoints,
  arms, inference size or thresholds.
- Before the run the script is checked only on val data (reproduces the final experiment's Vv/Hv numbers); it does not
  touch test images in that check.
- A result that contradicts the val-based conclusion is reported in the paper next to it, not explained away.
- No further training or tuning in the OPTAUG line is motivated by these numbers.

## 7. Log

### 2026-12-22 23:48 - frozen
Val-only check passed (A2_s42 and P_s42 Vv/Hv reproduced exactly). sha256 (first 16 hex) before this entry:
protocol fdb8602b19c65c96; test_locked_eval.py 5b524ae1b198f813; final_physaug_eval.py bc2f187d25d416a5. No test image scored before this entry.

### 2026-12-23 - locked test result (single run; json ablation_runs_final/eval/test_locked_eval.json)
Mean +/- SD, AP50-95 x100: Vt (76 frames), Ht (40 imgs), E_test, St (136 stills)
- A2 (n=8): 25.95 +/- 0.70, 61.75 +/- 0.31, 43.85 +/- 0.26, 75.27 +/- 0.07
- P  (n=8): 20.95 +/- 1.29, 58.60 +/- 0.65, 39.78 +/- 0.79, 75.52 +/- 0.09
- R  (n=8): 24.95 +/- 1.42, 60.33 +/- 0.57, 42.64 +/- 0.71, 75.03 +/- 0.12
- A1 (n=6): 24.84 +/- 1.96, 58.95 +/- 0.73, 41.89 +/- 1.00, 75.58 +/- 0.20
- A0 (n=3): 21.69 +/- 1.59, 56.82 +/- 0.11, 39.25 +/- 0.83, 75.79 +/- 0.06
Contrasts (E_test, seed-paired):
- A2-P  +4.07, t CI [+3.42, +4.73], boot [+3.06, +5.04]; Vt +4.99, Ht +3.16; St -0.25. Replicated.
- A2-R  +1.21, t CI [+0.58, +1.84], boot [+0.64, +1.82]; Vt +1.00, Ht +1.42; St +0.24. Replicated (2 of 8 seeds < 1.0).
- A2-A1 +2.03, t CI [+1.00, +3.05], boot [+0.85, +3.13]; Vt +1.33, Ht +2.73; St -0.30. Replicated.
- A2-A0 +4.58 (n=3, descriptive), t CI [+2.47, +6.69]; St -0.55.
Note: unlike on T1/T2, R is above A1 on test (+0.75). The optics-specific margin (A2-R) is smaller on test than on
T1/T2 (+1.2 vs +2.8) and close to the SESOI; per-instance re-rendering itself accounts for part of the gain.

### 2026-12-23 - correction to the log above
The A2-R line says "2 of 8 seeds < 1.0". The correct count is 4 of 8 (0.96, 0.39, 0.99, 0.21), as stored in
test_locked_eval.json since the single run. All statistics and the "replicated" label are unaffected. No new evaluation.
