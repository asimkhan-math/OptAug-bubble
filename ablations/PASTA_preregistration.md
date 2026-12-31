# OPTAUG against PASTA, an augmentation designed for synthetic training images

Pre-registered 2026-12-24, before any PASTA run. Approved by the PI on 2026-12-24. The question arose after all earlier
results were known: the source stills turned out to be synthetic (public Roboflow dataset BubANN_GAN), and the third novelty
check named PASTA (Chattopadhyay et al., ICCV 2023) as the natural comparator for training on synthetic images. OPTAUG is
frozen, and the result is reported in the paper whatever it is.

## 1. Question
H6: is a detector trained with OPTAUG more accurate on real bubble images than one trained with PASTA?

## 2. New arm PASTA (`OPTAUG=pasta`)
Port of the official detection code (github.com/prithv1/mmdetection, class `PASTA`) with its Sim10K values alpha = 3, k = 2,
beta = 0.25. The amplitude spectrum of each channel is multiplied by independent N(1, sigma^2) noise per frequency, where sigma
grows with spatial frequency; the phase is kept. Applied to every image, as in the official pipeline.
As for PhysAug, it sits in the loader hook after mosaic and the affine transform and replaces the generic stage of A1.
The values are not tuned for bubbles.
Eight runs, seeds 42 and 1 to 7, `ablations/run_pasta.sh`, training command identical to all other arms. Crash rule as in
FINAL_PHYSAUG_preregistration.md.

## 3. Endpoint and data
COCO AP50-95 with the settings of the earlier studies. Primary: A2 - PASTA on E_ind, the mean AP of T1 and T2, paired by seed
(n = 8), with a 95% paired t interval and a 95% seed x block bootstrap interval (B = 1000, RNG seed 0). T1 and T2 have been
scored for all other arms before, so the A2 values are known; they are no longer untouched data. No PASTA result exists.
Secondary, no decision weight: K - PASTA, A1 - PASTA, PASTA - A0 and PASTA - P on E_ind; T1, T2, S, Vv and Hv separately.
**The locked test splits and setup G stay closed. PASTA is never scored on them.**
No target is scored for any PASTA run until all eight have finished. Before that, only training logs are checked.

## 4. Rule (first label that applies)
- supported: mean A2 - PASTA >= 1.0 AP and all lower bounds > 0;
- reversed: mean <= -1.0 AP and all upper bounds < 0;
- equivalent: both intervals lie inside (-1.0, +1.0) AP;
- inconclusive: anything else.

## 5. Consequences, fixed now
- supported: the paper may say that OPTAUG exceeds PASTA with its published settings on T1 and T2. If the seed mean is below
  zero on one of the two targets, this is stated with the claim.
- equivalent: the paper says that OPTAUG matches PASTA on these targets. Claims that it improves on existing augmentation
  methods are removed from title, abstract, introduction and conclusion; PhysAug is no longer the headline comparison.
- reversed: as for equivalent, and the abstract says that PASTA is more accurate on these targets.
- inconclusive: the estimate and intervals are reported, and no superiority over PASTA is claimed.
- No added seeds, no changed settings, no second evaluation, whatever the label.

## 6. Limits known in advance
- PASTA is tested alone. OPTAUG contains the generic stage, PASTA does not, and the PASTA paper reports its best detection
  results together with RandAugment. A2 - PASTA is a comparison of complete methods, not of the rendering step alone.
  PASTA plus the generic stage is not tested; the paper states this.
- Two targets only, both seen before by the other arms, and T1 is one recording in which bubbles stay in view for about 290
  frames, so its 20-frame blocks are not independent and the bootstrap interval is probably too narrow. The t interval over seeds
  does not depend on the blocks.
- The official code perturbs the three channels independently, so grey images also receive a color cast that no target shows. This is
  kept because it is the published method (PhysAug also acts per channel); a grey variant is not tested.
- The settings were chosen by the authors for street scenes. Tuning on the source val set could help PASTA.

## 7. Expectation
PASTA between the baseline (44.0) and slightly above the generic augmentation (45.2) on E_ind, so A2 - PASTA between +1.5 and
+3.3 AP. It changes texture and noise but not the darkness or the profile of the bubbles.

## 8. Log
- Checks before freezing, on source training images only: port against a copy of the official code with the same noise, 24 images
  including odd sizes: maximum difference 1 grey level (rounding), in 0.004% of the pixel values. Mean absolute change 25 grey levels
  (median; range 8 to 62). 44 ms per 640 image (PhysAug: 99 ms). The modes generic, bubble, ring, fill, mix and physaug are
  pixel-identical to the previous `utils/optaug.py` (kept as `ablations/frozen/optaug_b903b21077989e02.py`).
- `pasta_eval.py --check` reproduces the frozen K - M result exactly.
- 2026-12-24 12:56, frozen before the first PASTA run. sha256 (first 16 hex; this file hashed before this entry and the line above):
  - PASTA_preregistration.md: abaf36a7bd8c6555
  - optaug.py: 0b70f42b9a0d8c96
  - dataloaders.py: 25168644b5b6a31b
  - pasta_eval.py: 786aee6a7956837f
  - polarity_eval.py: 0f6bb1a5ce578df1
  - third_setup_eval.py: a757ca384975edac
  - final_physaug_eval.py: bc2f187d25d416a5
  - run_pasta.sh: bb92dc44043bdf22
- 2026-12-24 12:56: first PASTA run started (F_PASTA_s42), after the freeze above.

### 2026-12-24 20:20 - queue complete
All eight runs finished on attempt 1 (no crash, no resume; 55 to 58 minutes each). All hashes in section 8 re-checked before evaluation: match.

### 2026-12-24 20:44 - evaluation (run once, `ablation_runs_final/eval/pasta_eval.json`)
AP50-95 x100, mean +/- SD, n = 8:

| Arm | T1 | T2 | E_ind | S | Vv | Hv |
|---|---|---|---|---|---|---|
| PASTA | 29.59 +/- 0.80 | 60.60 +/- 0.33 | 45.09 +/- 0.47 | 73.28 +/- 0.06 | 28.60 | 60.70 |
| A2 OPTAUG, core | 30.63 +/- 0.55 | 64.04 +/- 0.30 | 47.33 +/- 0.27 | 72.66 +/- 0.16 | 29.72 | 63.47 |
| K OPTAUG, flat | 30.68 +/- 0.56 | 63.63 +/- 0.42 | 47.15 +/- 0.38 | 72.87 +/- 0.11 | 29.76 | 62.82 |
| A1 generic | 29.05 +/- 1.11 | 61.33 +/- 0.24 | 45.19 +/- 0.52 | 73.29 +/- 0.11 | 27.43 | 61.53 |

Primary, A2 - PASTA on E_ind: +2.36 +2.28 +1.90 +2.85 +1.92 +2.17 +2.36 +2.06; mean +2.24, t CI [+1.98, +2.49], bootstrap CI
[+1.85, +2.59]; T1 +1.04, T2 +3.44; S -0.63. **SUPPORTED** (section 4). Both target means are positive.
Secondary: K - PASTA +2.06 [+1.62, +2.49]; A1 - PASTA +0.10 [-0.60, +0.79]; PASTA - A0 +1.05 [+0.58, +1.53];
PASTA - P +0.76 [+0.18, +1.33].
Reading: PASTA helps over the baseline about as much as the generic augmentation. Consequence of section 5 applies: the paper may say
that OPTAUG exceeds PASTA with its published settings on T1 and T2. PASTA has no result on G or the test splits. Question closed.
