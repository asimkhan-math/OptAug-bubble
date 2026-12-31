# The rendering step without the generic imaging stage (arm K0)

Written 2026-12-26, before any K0 run. Approved by the PI on 2026-12-26. The question comes from the third internal review: every rendering arm so far
contains the generic stage, so the effect of the rendering step alone is unknown. All earlier results are known. The method is not changed, and the result is
reported in the paper whatever it is. The protocol is frozen on this computer and not deposited in a public registry.

## 1. Question
H8: does the flat rendering step alone, without the generic stage, improve transfer over the baseline?

## 2. New arm K0 (`OPTAUG=fillonly`)
K without the transforms of the generic stage: with probability 0.5 the labeled bubbles become uniform dark ellipses, and nothing else is done. Same rendering code,
sampling ranges and probability as K. With A0 (neither stage), A1 (generic only) and K (both) this completes a 2 x 2 design.
Eight runs, seeds 42 and 1 to 7, `ablations/run_render_only.sh`, training command identical to all other YOLOv5s arms, one run at a time. A run that crashes is resumed from its last
checkpoint, or restarted from scratch if there is none, with the same settings (at most two restarts); every crash is logged.

## 3. Endpoint and data
COCO AP50-95 with the settings of the earlier studies. Primary: K0 - A0 on E_ind, the mean AP of T1 and T2, paired by seed (n = 8), with a 95% paired t interval and a 95%
seed x block bootstrap interval (B = 1000, RNG seed 0).
Secondary, no decision weight: K - K0 (what the generic stage adds to the rendering), K0 - A1, K0 - P and K0 - PASTA (one kind of augmentation each), the interaction
(K - A1) - (K0 - A0), and T1, T2, S, Vv and Hv separately.
**The held-out splits and setup G stay closed. K0 is never scored on them.** No target is scored for any K0 run until all eight have finished; before that, only training
logs are checked.

## 4. Rule (first label that applies)
- supported: mean K0 - A0 >= 1.0 AP and all lower bounds > 0;
- reversed: mean <= -1.0 AP and all upper bounds < 0;
- equivalent: both intervals lie inside (-1.0, +1.0) AP;
- inconclusive: anything else.

## 5. Consequences, fixed now
- supported: the paper may say that the rendering step improves transfer on T1 and T2 by itself. If the seed mean is below zero on one of the two targets, this is stated with the claim.
- equivalent or reversed: the paper says that the rendering step has no benefit (or does harm) without the generic stage, and describes the method as the combination of both stages, in the abstract too.
- inconclusive: the estimate and intervals are reported, and no claim is made for the rendering step alone.
- In every case the size of K - K0 is reported, also if K0 is as good as K or better. If K0 exceeds K, the recommendation of K is reconsidered openly in the text, as an exploratory finding.
- No added seeds, no changed settings, no second evaluation, whatever the label.

## 6. Limits known in advance
- T1 and T2 have been scored for eight YOLOv5s arms before, so they are no longer untouched data, and this comparison was chosen after those results were known. It explains the method; it is not a new
  confirmation of transfer.
- T1 is one recording and shares bubbles with the pilot's Vv, so its blocks are not independent. The t interval does not depend on the blocks.
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.
- With this comparison the study has 14 prespecified comparisons apart from the pilot. The Holm correction in the paper is recomputed with 14.

## 7. Expectation
K0 - A0 between +1 and +3 AP: K - A1 was +1.96 and A1 - A0 +1.15 on E_ind.

## 8. Log
- Checks before freezing, on source training images only: the modes generic, bubble, ring, fill, mix, physaug and pasta are pixel-identical to the previous `utils/optaug.py` (kept as
  `ablations/frozen/optaug_0b70f42b9a0d8c96.py`; 40 images); `fillonly` equals the fill rendering without the generic stage (40 images); one epoch through the training loader without error (976 images).
- `render_only_eval.py --check` reproduces the stored A2 - PASTA result exactly.
- 2026-12-26 00:58, frozen before the first K0 run. sha256 (first 16 hex; this file hashed before this section was added):
  - RENDER_ONLY_protocol.md: 2ec1ed1062d1dcab
  - utils/optaug.py: e95fc32afe369ce2
  - utils/dataloaders.py: 25168644b5b6a31b
  - train.py: 8ad946d6b7be5756
  - data/optaug/stills.yaml: c02f3038a247427a
  - data/optaug/stills_train.txt: 666fcd1096dd90f2
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - ablations/render_only_eval.py: d9167c40d0fa0844
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - ablations/run_render_only.sh: d33da9e7bbf108a4
- 2026-12-26 06:18, all eight runs finished on the first attempt (started 00:59, about 40 min each, no crash, no resume). Before scoring: every hash above unchanged, 100 epochs per run,
  opt.yaml identical to the K run of the same seed apart from seed and name. The logs contain the known message that Albumentations is inactive, as in all other arms.
- 2026-12-26 06:40, evaluated once (`ablation_runs_final/eval/render_only_eval.json`). E_ind K0 46.45 +- 0.37.
  **K0 - A0 = +2.41 AP, t [+1.87, +2.94], bootstrap [+1.89, +2.98], 8/8 seeds positive: supported.** The seed mean is positive on both targets (T1 +1.25, T2 +3.57), so no restriction from section 5 applies.
  Secondary: K - K0 +0.70 [+0.25, +1.16]; K0 - A1 +1.26 [+0.68, +1.83]; K0 - P +2.11 [+1.61, +2.61]; K0 - PASTA +1.35 [+1.08, +1.62]; interaction -0.45 [-1.32, +0.43].
- After the evaluation, not prespecified: paired t intervals per target from the stored AP values. K - K0 is +1.58 on T1 and -0.17 on T2; K0 - A1 is +0.04 on T1 and +2.48 on T2; K0 - PASTA is
  -0.50 on T1 and +3.20 on T2. The paper reports this split together with the pooled result.
- Holm correction recomputed with 14 comparisons (`revision_holm_core.py`): 13 hold, largest adjusted p 0.0083. The version with 13 is kept as `revision_holm_core_13.json`.
- K does not fall below K0 on E_ind, so the recommendation of K is unchanged. Study closed.
