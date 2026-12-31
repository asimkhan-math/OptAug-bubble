# OPTAUG against OA-Mix, a box-aware augmentation

Written 2026-12-26, before any OA-Mix run. The preparation was approved by the PI on 2026-12-26; the runs start only after a separate go-ahead. The question comes
from the internal reviews: no comparator so far uses the bounding boxes. OA-DG (Lee et al., AAAI 2024) is the closest published box-aware method with public code. All
earlier results are known. OPTAUG is not changed, and the result is reported in the paper whatever it is. The protocol is frozen on this computer and not deposited in a
public registry.

## 1. Question
H9: is a detector trained with OPTAUG (flat profile K, the recommended version) more accurate on real bubble images than one trained with OA-Mix?

## 2. New arm OAMIX (`OPTAUG=oamix`)
Port of the official code (github.com/WoojuLee24/OA-DG, commit ba6d86e, GPL-3.0) in `utils/oamix.py`, with the values of the authors' configuration for a one-stage
detector without their loss (`yolov3_d53_mstrain-1024_20e_oamix.py`): operation set `augmix` (autocontrast, equalize, posterize, solarize; rotation, shear and translation of the
labeled boxes or of the background), severity 10, three chains of one to three steps, one or two random regions with their own operation, and mixing weights that are
smaller for labeled boxes with low saliency. It is applied to every image, as in that configuration. It sits in the loader hook after mosaic and the affine transform and replaces the
generic stage of A1, as PhysAug and PASTA do. Nothing is tuned for bubbles.

**OA-Loss, the second part of OA-DG, is not included.** It needs two views of each image and a contrastive head, so it changes the loss, the detector head and the
training cost. The arm is called OA-Mix, never OA-DG, and the paper states that the complete OA-DG was not tested.

Eight runs, seeds 42 and 1 to 7, `ablations/run_oamix.sh`, training command identical to all other YOLOv5s arms, one run at a time. A run that crashes is resumed from its last
checkpoint, or restarted from scratch if there is none, with the same settings (at most two restarts); every crash is logged.

## 3. Endpoint and data
COCO AP50-95 with the settings of the earlier studies. Primary: K - OAMIX on E_ind, the mean AP of T1 and T2, paired by seed (n = 8), with a 95% paired t interval and a
95% seed x block bootstrap interval (B = 1000, RNG seed 0).
Secondary, no decision weight, on E_ind: K0 - OAMIX (one added augmentation each, without the generic stage), OAMIX - A0, OAMIX - A1 and OAMIX - PASTA; A2 - OAMIX and OAMIX - P with the t interval only.
For all these contrasts, T1, T2, S, Vv and Hv separately with t intervals.
**The held-out splits and setup G stay closed. OA-Mix is never scored on them.** No target is scored for any OA-Mix run until all eight have finished; before that, only training logs are checked.

## 4. Rule (first label that applies)
- supported: mean K - OAMIX >= 1.0 AP and all lower bounds > 0;
- reversed: mean <= -1.0 AP and all upper bounds < 0;
- equivalent: both intervals lie inside (-1.0, +1.0) AP;
- inconclusive: anything else.

## 5. Consequences, fixed now
- supported: the paper may say that the flat profile exceeds OA-Mix with its published settings on T1 and T2.
- equivalent: the paper says, in the abstract too, that OPTAUG matches a box-aware augmentation from the literature on these targets, and claims no advantage over box-aware augmentation.
- reversed: the abstract says that OA-Mix is more accurate on these targets, and the recommendation of K is limited accordingly.
- inconclusive: the estimate and intervals are reported, and no superiority over OA-Mix is claimed.
- In every case T1 and T2 are reported separately next to the pooled result. If the seed mean of K - OAMIX or K0 - OAMIX is below zero on one target, this is stated wherever the pooled claim is made.
- K contains the generic stage and OA-Mix does not. If K - OAMIX is supported but K0 - OAMIX is not, the paper says that the advantage is shown for the complete method and not for the rendering alone.
- No added seeds, no changed settings, no second evaluation, no OA-Mix plus generic stage, whatever the label.

## 6. Limits known in advance
- T1 and T2 have been scored for nine YOLOv5s arms before, so they are no longer untouched data, and the K values are known. The comparison is exploratory in this sense: its rule is fixed in
  advance, but it is not a new confirmation of transfer.
- T1 is one recording and shares bubbles with the pilot's Vv, so its blocks are not independent. The t interval does not depend on the blocks.
- The settings were chosen by the authors for street scenes at about 1024 pixels. OA-Mix was designed together with OA-Loss; alone it may be weaker than OA-DG.
- OA-Mix shifts, shears and rotates the content of a box without changing the box (translation by up to a third of the box). It also leaves faint displaced copies of bubbles that have no label. Both belong to
  the published method and may cost localization accuracy on dense images. This is a property of the comparator and not an error of the port.
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.
- With this comparison the study has 15 prespecified comparisons apart from the pilot. The Holm correction in the paper is recomputed with 15.

## 7. Expectation
OA-Mix between the baseline (44.0) and somewhat above the generic augmentation (45.2) on E_ind, so K - OAMIX between +1 and +3 AP. It changes contrast and geometry but keeps the bright interior of the bubbles.

## 8. Log
- Checks before freezing, on source training images only:
  - Port against the official functions (extracted from the repository) with the same random stream: 48 images and four-image mosaics with 0 to 145 boxes. All random draws equal. At most 0.3% of the pixel values of
    an image differ, almost always by 1 gray level (rounding); 12 of 59 million values differ by more (at most 7). Both sides used the port's saliency function in this check.
  - Saliency: identical to a transcription of the C++ source of OpenCV contrib on 1,004 boxes. 13% of these boxes are below the saliency threshold of 10. The compiled OpenCV function itself was not run, because the package
    would replace the OpenCV version of the study.
  - Median of the mean absolute change per image 17 gray levels (range 1 to 89). About 90 to 180 ms per 640 image in one process, depending on the load.
  - The modes generic, bubble, ring, fill, mix, physaug, pasta and fillonly are pixel-identical to the previous `utils/optaug.py` (kept as `ablations/frozen/optaug_e95fc32afe369ce2.py`; 25 images).
  - One epoch through the training loader without error (976 images, 13,508 boxes, 33 s).
- `oamix_eval.py --check` reproduces the stored K0 - A0 result exactly. A dry run of the whole script with the stored records of arm M in place of OA-Mix reproduces the stored K - M and M - A1 results exactly.
- 2026-12-26 08:21, frozen before the first OA-Mix run. sha256 (first 16 hex; this file hashed before this section was added):
  - OAMIX_protocol.md: 6c31c85e61629295
  - utils/optaug.py: 1c3bbc6c29561d95
  - utils/oamix.py: 570e25a636d6dfe3
  - utils/dataloaders.py: 25168644b5b6a31b
  - train.py: 8ad946d6b7be5756
  - data/optaug/stills.yaml: c02f3038a247427a
  - data/optaug/stills_train.txt: 666fcd1096dd90f2
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - ablations/oamix_eval.py: 27e3cfd39c00cdfb
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - ablations/run_oamix.sh: 0d1c0184a8dc1ea6
- 2026-12-26 09:05: runs approved by the PI; all hashes above rechecked and unchanged; queue started.
- 2026-12-26 20:31: all eight runs finished on the first attempt (09:05 to 20:31), no crash or restart. The 12 file hashes were rechecked and are unchanged; the single evaluation was started afterwards.
- 2026-12-26: single evaluation done (`ablation_runs_final/eval/oamix_eval.json`; hashes rechecked before it). Held-out splits and setup G not opened.
  - Primary, K - OAMIX on E_ind: +3.33 AP, t [2.81, 3.84], bootstrap [2.77, 3.89], 8 of 8 seeds positive. **Label: supported.** T1 +4.67 [3.75, 5.59], T2 +1.98 [1.56, 2.40], 8 of 8 seeds on each.
  - Secondary on E_ind: K0 - OAMIX +2.62, t [2.21, 3.03], bootstrap [2.12, 3.15] (T1 +3.09, T2 +2.16); OAMIX - A0 -0.22, t [-0.74, 0.30] (T1 -1.84 [-3.04, -0.64], T2 +1.41 [1.13, 1.68]);
    OAMIX - A1 -1.37 [-1.88, -0.85]; OAMIX - PASTA -1.27 [-1.77, -0.77]; A2 - OAMIX +3.51 [3.15, 3.86]; OAMIX - P -0.51 [-0.73, -0.30].
  - Neither K - OAMIX nor K0 - OAMIX has a seed mean below zero on a target, and K0 - OAMIX also meets the rule, so the two qualifying statements of section 5 do not apply.
  - The expectation (section 7) was not met: OA-Mix is slightly below the baseline on E_ind and not between the baseline and the generic augmentation. It gains on T2 and loses on T1. The question is closed (section 5).
