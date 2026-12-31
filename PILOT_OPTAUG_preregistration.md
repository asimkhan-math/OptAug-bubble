# Pilot: bubble-optics augmentation for detectors trained on one imaging setup (pre-registered)

Frozen 2026-12-21, before any training run of this pilot. Nothing below may change after the first run starts,
except bug fixes found in the visual check of section 5 (logged in section 8 with the reason).

## 1. Question

A YOLOv5s trained on one shadowgraph setup loses 8 to 29 AP on another setup, and simple fixes (test scale, flat-field
and contrast normalization) recover only part of it (`probe_crossdomain.py`, 2026-12-21). The remaining gap is the
bubble's own appearance: thick dark rim (our stills), thin ring (our video), dark filled disc (HZDR).

Does an augmentation that re-renders each labelled bubble with a geometrical-optics transmittance profile
(bubble-optics augmentation) improve detection on unseen setups beyond a generic imaging augmentation of the same
strength? Only that difference can support a bubble-specific contribution; prior work already covers generic physics
augmentation for single-domain generalized detection (PhysAug, AAAI 2025; forward-imaging defocus and noise,
arXiv 2612.13333).

## 2. Design

- Source (the only training data): our stills, train split (976 images, family `independent`).
- Model selection: best.pt by the standard YOLOv5 fitness on our stills val split (267 images). No target data is
  used for training, selection, early stopping or tuning.
- Unseen targets: our val video frames (141 frames, one recording, 1280x1024) and HZDR val (84 images, 1024x512).
- Test splits of both datasets stay untouched.
- Arms, all YOLOv5s from scratch with the B0 hyperparameters (hyp of `ablation_runs_702010/B0`), 640 px, batch 8:
  - A0: standard YOLOv5 augmentation only.
  - A1: A0 + generic imaging augmentation (section 4.1).
  - A2: A1 + bubble-optics re-rendering (section 4.2).
- Seeds 42, 1, 2 per arm; comparisons are paired by seed. Run order: seed 42 (A0, A1, A2), then seed 1, then seed 2.
- Epochs: fixed after the speed check in section 5, identical for all arms, and recorded in section 8 before the
  first run.

## 3. Endpoints

- Evaluation: COCO-style AP50-95 (101-point, `diag_loss_budget.compute_ap_coco`), inference at 640, conf 0.001,
  NMS IoU 0.6 (`probe_crossdomain.V5S`).
- Primary endpoint E = mean of AP50-95 on the two unseen targets (our val video, HZDR val), per run.
- Secondary: AP50-95 on each target, AP50, AP75; in-domain AP50-95 on our stills val.

## 4. Augmentations (parameters fixed now)

Both are applied in `LoadImagesAndLabels.__getitem__` after mosaic and random_perspective, to the 640 training image
with its pixel boxes, before the HSV and flip steps. Selected with env `OPTAUG=generic` (A1) or `OPTAUG=bubble` (A2).

### 4.1 Generic imaging augmentation (A1 and A2), each component independently with p = 0.5

- Illumination: multiply by exp(g), g a Gaussian random field low-passed at sigma = U(0.08, 0.3) x image size,
  amplitude std U(0, 0.25).
- Tone: gamma U(0.6, 1.6) on the normalized image, then contrast about the image median by U(0.6, 1.4).
- Defocus: Gaussian blur sigma U(0.3, 2.0) px, blended spatially with the sharp image by a smooth random mask
  (space-variant defocus).
- Sensor noise: Poisson-Gaussian, photon scale U(20, 200) per unit intensity, read noise std U(0, 6) grey levels.

### 4.2 Bubble-optics re-rendering (A2 only), p = 0.5 per image, applied before 4.1

Model. A spherical gas bubble (relative index n = 1.333 liquid/gas) under a backlight. A ray at normalized impact
parameter b is deviated by D(b) = 2(asin(n b) - asin(b)) and is totally reflected for b > 1/n = 0.75. A ray reaches the
sensor if its deviation is within the optics acceptance half-angle theta. The bright core is therefore b <= rho_c with
D(rho_c) = theta; the annulus rho_c < rho <= 1 is dark up to a residual level from diffuse light.

Rendering, per image one sampled setup:
- theta log-uniform in [1, 82] degrees -> rho_c from D^-1 (0.03 to 0.75); with p = 0.3 an extended-source regime with
  rho_c U(0.75, 0.9) instead.
- Rim transmittance L_rim U(0.03, 0.5); core transmittance L_core U(0.7, 1.0).
- Per bubble: defocus width U(0, 0.15) x radius (min 0.5 px) on both edges; core radius jitter x U(0.9, 1.1).
- Each box gives an inscribed ellipse; T_i(x) is the radial profile above. Background B(x) = grey closing of the image
  (kernel 1.2 x the largest box side, computed at 1/4 scale) smoothed by a Gaussian.
- Overlaps follow shadowgraph physics: transmittances multiply, I = B x prod_i T_i. A fraction alpha U(0, 0.3) of the
  original pixels is kept inside bubbles.
- Boxes smaller than 6 px or touching the image border (cut by mosaic) are not re-rendered; pixels outside all
  re-rendered ellipses (dilated 2 px, feathered) are unchanged. Labels are unchanged: each rendered bubble is the
  ellipse inscribed in its own box.

## 5. Checks before the first run

- Unit check: with alpha = 1, A2 must return the input image unchanged; boxes unchanged in all modes.
- Visual check on source training images only (a grid of A1 and A2 samples). Only rendering bugs may be fixed;
  parameter ranges stay as written.
- Speed check: one epoch per arm; epochs then fixed in section 8.

Disclosure: one example image of each target domain was viewed on 2026-12-21 while diagnosing the gap. Parameter
ranges above come from the optics model and are deliberately wide; they were not tuned on target images.

## 6. Decision rule

Let d21 = E(A2) - E(A1) and d20 = E(A2) - E(A0), per seed.

GO (start the full study) if all hold:
1. mean d21 >= +2.0 AP and d21 > 0 in all 3 seeds;
2. mean d20 >= +2.0 AP and d20 > 0 in all 3 seeds;
3. on neither target is A2 worse than A1 by more than 1.0 AP (seed mean);
4. in-domain stills val: mean AP(A2) >= mean AP(A0) - 1.0.

WEAK: criterion 1 holds with mean d21 in [+1.0, +2.0), or with one seed <= 0, and criteria 2 to 4 hold. Then three
more seeds per arm (A1, A2 only) are run unchanged, and criteria 1 to 4 are re-applied to all seeds. No redesign.

STOP otherwise. In particular, if A1 explains the gain (mean d21 < +1.0), the bubble-specific contribution is not
supported, whatever d20 is.

The 2.0 AP threshold: the seed SD of our video AP is about 1 AP, so a paired 3-seed mean difference has SE of about
0.6 to 1.0 AP; 2.0 AP is about two SE and is also the smallest gain worth a paper.

## 7. Full study if GO (not part of this pilot)

All three source setups in turn (leave-one-setup-out), the published generic baselines re-implemented (PhysAug,
forward-imaging defocus/noise), at least one further public bubble dataset, test splits used once at the end.

## 8. Log

- 2026-12-21, section 5 checks, before any pilot run:
  - Unit check passed: with alpha = 1 the bubble re-rendering returns the input unchanged (max difference 0) on two
    source images; labels are never modified.
  - Visual check (source train images only) found one rendering bug: the original dark edge of non-elliptical bubbles
    leaked outside the rendered ellipse, because only the ellipse (+2 px) was replaced. Fix: the whole box (+2 px,
    1 px feather) is replaced by background x profile, and boxes that are not re-rendered keep their original pixels.
    No parameter range was changed.
  - Speed: 2 epochs of A1 with 4 dataloader workers took about 25 s of training plus 10 s of validation per epoch.
    Fixed for all arms: 100 epochs, batch 8, workers 4 (B0 used 200 epochs on 5x more images; 100 epochs here is
    12.2k iterations, more than the 7.3k that sufficed for the HZDR models). The augmentation RNG is seeded per worker
    process, so runs are not bit-reproducible; seed pairing still fixes initialization and the data order seed.
- 2026-12-21 19:15, 3-seed result (COCO AP50-95 at 640, E = mean of video and HZDR):
  - E: A0 0.4386 / 0.4314 / 0.4239; A1 0.4458 / 0.4404 / 0.4572; A2 0.4660 / 0.4621 / 0.4651 (seeds 42 / 1 / 2).
  - d21 = +2.02 / +2.17 / +0.79 (mean +1.66); d20 = +2.74 / +3.07 / +4.12 (mean +3.31).
  - A2 - A1 per target: video +1.69, HZDR +1.62. Stills A2 - A0: -0.46.
  - Criteria: c1 false (mean d21 in [1, 2)), c2 to c4 true. Verdict: WEAK. Section 6 extension triggered.
- 2026-12-21, extension details fixed before any extension run (section 6 does not name them):
  - Seeds 3, 4, 5; arms A1 and A2 only; everything else unchanged; run order seed 3 (A1, A2), then 4, then 5.
  - Final rule on all seeds, binary (no second extension): criterion 1 on all 6 seeds (mean d21 >= +2.0 and
    d21 > 0 in all 6); criterion 3 on all 6 seeds; criteria 2 and 4 on the 3 seeds that have A0 (already met).
    GO if all hold, STOP otherwise.
- 2026-12-21 21:34, O_A2_s4 crashed in epoch 0 (batch 105/122) with a native abort in torch (c10 AbortHandler, no
  Python traceback) before any checkpoint was written. Restarted from scratch with identical settings; crash log kept
  as logs/O_A2_s4.crash1.log. No other change.
- 2026-12-22 00:20, final result after the extension (seeds 42, 1, 2, 3, 4, 5):
  - E: A1 0.4458 / 0.4404 / 0.4572 / 0.4552 / 0.4338 / 0.4507 (mean 0.4472, SD 0.0090);
    A2 0.4660 / 0.4621 / 0.4651 / 0.4663 / 0.4653 / 0.4714 (mean 0.4660, SD 0.0030).
  - d21 = +2.02 / +2.17 / +0.79 / +1.12 / +3.15 / +2.07; mean +1.89, SE 0.34, 95% CI [+1.01, +2.77]; positive in 6/6.
    Paired t vs 0: t = 5.5, p = 0.003. The CI includes the +2.0 threshold.
  - A2 - A1 per target (6 seeds): video +2.04, HZDR +1.73. Criteria 2 and 4 met on seeds 42, 1, 2.
  - Final rule: c1 false (mean d21 +1.89 < +2.0). Verdict: STOP. The full study (section 7) is not started on the
    basis of this pilot. The effect is reported as measured; the threshold is not revised after the fact.
