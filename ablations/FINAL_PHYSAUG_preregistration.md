# Final decision experiment: bubble-optics re-rendering (OPTAUG) vs PhysAug vs a non-physical control

Pre-registered 2026-12-22, before any run of this experiment. Authorized by the PI on 2026-12-22 as the last experiment in
the OPTAUG line: a negative outcome closes the direction, and no parameter, probability, or training setting will be
changed in response to target results.

## 1. Background

The pilot (PILOT_OPTAUG_preregistration.md) ended in STOP: over six seeds, A2 (bubble re-rendering + generic imaging
augmentation) beat A1 (generic only) by +1.89 AP on E (mean of our val video and HZDR val), 95% CI [+1.01, +2.77],
6/6 seeds positive, below the pilot's +2.0 threshold. That comparator was our own generic augmentation. This
experiment asks two narrower questions on data that did not inform the method:

- H1: does OPTAUG beat a published physics-guided S-DGOD augmentation (PhysAug, AAAI 2025) by a practically relevant
  margin?
- H2: is the gain due to the optics-derived bubble profile, rather than to any ring-like re-rendering of the labeled
  bubbles?

## 2. Arms (training identical in every arm)

Training: our stills train set only (976 images), YOLOv5s from scratch, hyp.scratch-low, 640 px, batch 8, 100 epochs,
workers 4, best.pt selected by fitness on our stills val (267 images). The arm changes only `OPTAUG` in the dataloader
hook, which acts after the standard YOLO augmentation and before label normalization.

| Arm | `OPTAUG` | Content |
|---|---|---|
| A2 (OPTAUG) | bubble | Frozen pilot method: with p = 0.5 re-render the labeled bubbles with the optics profile, then the generic imaging augmentation. Code path verified identical to the pilot (max pixel difference 0 on 40 draws). |
| P (PhysAug) | physaug | Port of `PhysAug_L` from the official code (startracker0/PhysAug, `mmdet/datasets/transforms/physaug_l.py`), with its Cityscapes config values: random 3x3 filter, sigma ~ U(0, 4), plus identity, absolute value, per-channel min-max; one planar wave per channel, frequency k/1024 (k = 1..1024), direction on 448 steps, unit l2 norm x 32 on a 1024 grid, strength ~ Exp(mean 0.2), resized to the image and added; atmospheric term Lambda. Applied to every image (p = 1), as in the official pipeline. |
| R (control) | ring | Identical to A2 (same boxes, probability, background estimate, mask, defocus width, alpha blend, multiplicative composition, and the generic augmentation) except the radial profile: three ring radii ~ U(0.05, 0.95) and four levels ~ U(0.03, 1.0) per image, with the same per-box jitter. No refraction, no total-reflection edge, no ordering of dark rim and bright core. |

Port deviations, all stated in the paper: PhysAug runs inside the YOLOv5 pipeline instead of MMDetection with Faster
R-CNN; it follows the YOLO augmentation instead of RandomResize and RandomFlip; the planar wave is computed with an exact
separable identity (max pixel difference 0 to the direct form); Lambda adds at most 0.1 grey level, which rounds away in
our 8-bit pipeline (in the official float pipeline it is equally negligible). The paper's random matrices M_i (Eq. 11)
are not in the official code and are not used.

Historical context only (no decision): A1 (generic only) seeds 42, 1 to 5 and A0 (standard) seeds 42, 1, 2 from the
pilot are evaluated on the new targets as well.

## 3. Seeds and runs

Seeds 42, 1, 2, 3, 4, 5, 6, 7 (n = 8, section 7). A2 for seeds 42 and 1 to 5 reuses the pilot checkpoints (same code,
same settings); A2 seeds 6 and 7, and all P and R runs, are new: 18 runs. Order: for each seed in the list, P, then R,
then A2 if new. A run that crashes is restarted with identical settings (from last.pt if one exists, else from
scratch) and the crash is logged in section 9.

## 4. Evaluation data

Independent targets, never used to design, tune, select or stop anything in the OPTAUG line:

- T1: our train-split video frames, originals only (no `_aug` copies): 482 frames, frame indices 1 to 532.
  Sequence blocks for resampling: 20 consecutive frame indices (27 blocks).
- T2: HZDR train split: 290 images in 29 blocks of 10 consecutive image ids (the converter's grouping).

Why they are independent of the method: the stills-only detectors in every arm never see video frames or HZDR images,
and in the pilot the target-side decisions (appearance checks, parameter ranges, the WEAK and STOP verdicts) used only
our val video (frames 553 to 704) and HZDR val (blocks disjoint from T2).

Disclosures. (i) T1 comes from the same imaging setup as the pilot's val video, and T2 from the same HZDR setup as HZDR
val. They are unseen acquisition sequences, not new experimental setups; no third setup is available, so the
conclusion is limited to unseen sequences of two already-seen target setups. (ii) HZDR train images were used earlier
to train separate in-domain HZDR detectors and in the LMA analyses; neither informed the OPTAUG design. (iii) During the
label-mismatch scan, three augmented copies of train video frames (00406_aug2, 00497_aug0, 00515_aug4) were viewed;
the originals in T1 were not. (iv) Test splits of both datasets remain untouched.

Secondary (reported, no decision weight beyond criterion e): S = our stills val (source domain); Vv = our val video
and Hv = HZDR val (the pilot's targets, no longer independent).

No result on T1 or T2 will be computed for any new run until all 18 runs have finished. Before then only training logs
(convergence, crashes) are checked.

## 5. Endpoints

COCO AP50-95 (101-point), inference at 640, confidence 0.001, NMS IoU 0.6, max 1000 detections.
Primary: E_ind = (AP_T1 + AP_T2) / 2. T1 and T2 are always reported separately as well.

## 6. Smallest effect of interest

SESOI = 1.0 AP on E_ind. Rationale: in this setup a single training run of the generic arm has a seed SD of about
0.9 AP on E (pilot A1, six seeds); a gain below about one single-run SD cannot be realized reliably by a user who trains
once. The value is anchored on run-to-run noise, not on the size of the pilot effect. It is lower than the pilot's 2.0,
and it is set after the pilot; the pilot's STOP stands regardless of this experiment.

## 7. Sample size

Power of the rule in section 8 (criteria a and b), simulated with normal seed-paired differences:

| n | SD of paired difference | P(GO) at true +1.0 | +1.25 | +1.5 | +2.0 | at 0 |
|---|---|---|---|---|---|---|
| 6 | 0.84 | 0.45 | 0.72 | 0.90 | 0.99 | 0.002 |
| 6 | 1.2 | 0.33 | 0.50 | 0.66 | 0.90 | 0.010 |
| 8 | 0.84 | 0.49 | 0.80 | 0.95 | 1.00 | 0.000 |
| 8 | 1.2 | 0.42 | 0.65 | 0.82 | 0.98 | 0.006 |
| 10 | 0.84 | 0.50 | 0.82 | 0.97 | 1.00 | 0.000 |
| 10 | 1.2 | 0.48 | 0.72 | 0.89 | 0.99 | 0.003 |

SD 0.84 is the pilot's A2 - A1 paired SD; 1.2 allows a 40% noisier comparator. n = 8 gives power of at least 0.82 for a
true +1.5 AP advantage under either SD; going to 10 adds little. The sequence-block bootstrap (criterion c) did not widen
the interval on pilot data (A2 vs A1 on Vv and Hv: bootstrap 95% CI [+1.02, +2.64] vs t CI [+1.00, +2.77]; width
ratio 0.92), so it is not expected to cost power.

## 8. Decision rule (applied once, to all 8 seeds of A2, P and R)

Per seed s: d_P(s) = E_ind(A2, s) - E_ind(P, s) and d_R(s) = E_ind(A2, s) - E_ind(R, s), in AP points.

A contrast (H1: d_P, H2: d_R) is supported if all hold:
- a. mean d >= +1.0 (SESOI);
- b. the 95% paired t interval (df 7) has a lower bound > 0;
- c. the 95% percentile interval of a hierarchical bootstrap (resample seeds with replacement, and sequence blocks with
  replacement within T1 and T2, same draw for both arms; B = 1000, RNG seed 0) has a lower bound > 0;
- d. on neither T1 nor T2 is the seed-mean A2 minus comparator below -1.0;
- e. on the source domain (S) the seed-mean A2 minus comparator is not below -1.0.

Outcome:
- A: H1 and H2 supported. Continue toward a methods paper.
- B: H1 supported, H2 not. The augmentation is useful, but the optics-specific contribution is not shown.
- C: H1 not supported (whatever H2 shows). Close the OPTAUG direction.

No interim decision, no extension, no change of any setting after this document is frozen. Implementation:
`ablations/final_physaug_eval.py`; queue: `ablations/run_final_physaug.sh`.

## 9. Log

- 2026-12-22, before any run: PhysAug read from the paper and the official code; port written to `utils/optaug.py`
  (`physaug`), ring control added as `bubble(..., profile='ring')`. Checks on source train images only: optics path
  identical to the pilot code (max diff 0, 40 draws); ring with alpha = 1 returns the input (max diff 0); separable wave
  equals the direct form (max diff 0, 30 draws); PhysAug mean absolute change 47.6 grey levels (median of 20 draws,
  range 2.5 to 126); 76 ms per 640 image. Visual grids: `ablation_runs_final/checks/`. The evaluation code reproduces
  the pilot's per-seed A2 - A1 values exactly on the pilot targets.
- 2026-12-22, frozen before the first run. sha256 (first 16 hex):
  - ablations/FINAL_PHYSAUG_preregistration.md: c2dcd49c46b310ba
  - utils/optaug.py: 925b6852d5104cfe
  - utils/dataloaders.py: 25168644b5b6a31b
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - ablations/run_final_physaug.sh: 5e14a3054d2fc423
  (the preregistration hash is of the file before this entry was appended)

### 2026-12-22 21:50 - queue complete
All 18 runs finished on attempt 1 (no crashes, no resumes). Freeze hashes re-checked before evaluation: optaug.py,
dataloaders.py, final_physaug_eval.py and run_final_physaug.sh all match section 9 values.

### 2026-12-22 - final evaluation (run once)
Per-arm mean +/- SD, AP50-95 x100 (A2, P, R: n = 8; A1: n = 6; A0: n = 3, historical, context only):

| Arm | T1 | T2 | E_ind | S | Vv | Hv |
|---|---|---|---|---|---|---|
| A2 OPTAUG | 30.63 +/- 0.55 | 64.04 +/- 0.31 | 47.33 +/- 0.27 | 72.66 +/- 0.16 | 29.72 | 63.47 |
| P PhysAug | 27.92 +/- 0.73 | 60.75 +/- 0.30 | 44.33 +/- 0.35 | 73.11 +/- 0.16 | 25.16 | 61.08 |
| R ring control | 27.23 +/- 1.42 | 61.79 +/- 0.45 | 44.51 +/- 0.81 | 72.88 +/- 0.13 | 26.94 | 61.06 |
| A1 generic (hist.) | 29.37 +/- 1.07 | 61.33 +/- 0.25 | 45.35 +/- 0.45 | 73.28 +/- 0.11 | 27.87 | 61.57 |
| A0 default (hist.) | 27.13 +/- 0.83 | 60.02 +/- 0.37 | 43.58 +/- 0.38 | 73.20 +/- 0.12 | 25.29 | 60.98 |

H1 (A2 - P), seeds 42,1..7: +3.12 +2.69 +2.97 +2.24 +2.99 +3.17 +2.95 +3.84; mean +3.00, SE 0.16, t CI [+2.62, +3.38],
hierarchical bootstrap CI [+2.62, +3.41]; T1 +2.71, T2 +3.29; S -0.46. Criteria a-e all met: supported.
H2 (A2 - R): +2.05 +2.17 +1.62 +3.63 +3.63 +3.02 +2.38 +4.04; mean +2.82, SE 0.31, t CI [+2.08, +3.56],
bootstrap CI [+2.16, +3.47]; T1 +3.39, T2 +2.24; S -0.23. Criteria a-e all met: supported.

OUTCOME A (H1 and H2 supported), as defined in section 8. No setting was changed after freezing.

Interpretation notes recorded with the result (not part of the rule):
- Both comparators fall below the historical generic arm A1 on E_ind (P -1.0, R -0.8). The ring control is therefore not a
  neutral placebo: a random radial profile hurts. The optics-specific claim rests on the contrast with R (same pipeline,
  only the radial profile differs) and on A2 - A1 (+2.0, pilot); both must be reported.
- P is PhysAug ported with the official Cityscapes defaults and without our generic augmentation, as its paper applies
  it; it was not tuned for this data.
- A2 has the lowest source score (S): -0.6 vs A1, -0.46 vs P; within the tolerance of criterion e.
- T1 and T2 are unseen sequences and images from the two target setups; the same setups' val splits (Vv, Hv) informed
  the pilot. This is generalization to new sequences of seen target setups, not to unseen setups.
- The optics model is a physically motivated geometric-optics rendering, not a validated shadowgraph imaging model.

### 2026-12-23 00:34 - supplementary baseline seeds (after the outcome; reporting only)
Added so that all five arms have n = 8 in the paper's val-side tables: A0 seeds 3..7 and A1 seeds 6, 7, trained with
the identical command (queue ablations/run_baseline_seeds.sh, sha256 6bfb1e49e44fa5b2;
utils/optaug.py unchanged, 925b6852d5104cfe). They do not enter the decision rule, which was applied
once above. They are evaluated on T1, T2, S, Vv, Hv only; the test splits are closed (TEST_LOCKED_protocol.md), so the
paper's test table keeps A0 n = 3 and A1 n = 6. Decided before any of these runs started; results reported as obtained.

### 2026-12-23 05:45 - supplementary baseline seeds: result (reporting only; the decision above is unchanged)
All 7 runs completed 100 epochs. F_A0_s3 crashed after epoch 9 (native abort inside PyTorch, cause not identified) and
was resumed from last.pt under the crash rule of this protocol; the other six finished on attempt 1.
All arms n = 8 (ablation_runs_final/eval/baseline_seeds_eval.json, script sha256 2c0f0ce1001ea200):
A0 E_ind 44.04 +/- 0.53 (T1 27.84, T2 60.23, S 73.22); A1 E_ind 45.19 +/- 0.51 (T1 29.05, T2 61.33, S 73.29).
A2 - A1: mean +2.14, t CI [+1.58, +2.70], bootstrap CI [+1.61, +2.67], 8/8 seeds positive (T1 alone: one seed -0.16).
A2 - A0: mean +3.29, t CI [+3.00, +3.58], bootstrap CI [+2.86, +3.69], 8/8 positive; +3.34 without the resumed seed.
Script changes made after training and before any A0/A1 n = 8 number was seen: (1) the test guard matched the word "test"
in file names and stopped on two val stills that carry their old split as a name prefix; it now checks the folder and
disjointness from the locked test lists (no overlap by path or content); (2) the bootstrap runs in parallel with the
same random draws and reproduces the frozen P and R intervals. No test image was evaluated.
