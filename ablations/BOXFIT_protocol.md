# Does a better fit of the source boxes explain the gain? (arm B)

Written 2026-12-27, before any B run. Approved by the PI on 2026-12-27. The question comes from the review of that day and from `revision3_labels.py`: the source labels
scatter around the bubbles (median IoU 0.86 with the dark region), whereas a rendered ellipse fills its box exactly (0.97). The gain of K could therefore come partly from boxes that
fit better and not from the dark fill. All earlier results are known. The method is not changed, and the result is reported in the paper whatever it is. The protocol is frozen
on this computer and not deposited in a public registry.

## 1. Question
How much of the gain of K over A1 is obtained by correcting the source boxes alone, with the bubbles left as they are?

## 2. New arm B
A1 (generic stage, `OPTAUG=generic`) trained on the same 976 images with corrected labels (`boxfit_labels.py`, `data/optaug/boxfit.yaml`). A label is replaced by the tight box around the
dark region of its bubble, bounded at half the contrast of the rim, if the bubble is isolated, away from the border and clearly visible. This applies to 5,203 of 9,744 boxes (53%). The other labels
stay: 3,013 have a neighbor, 929 touch the border, 522 have a dark region that touches the search limit or a neighbor, 41 disagree by IoU < 0.5 and 36 are small. Median IoU of old and corrected box 0.87,
below 0.9 for 64%; median size ratio 1.02. 48 corrected boxes, including the 16 with the lowest IoU of the sample, were viewed before freezing and fit the bubbles.
Images are byte copies. B corrects 53% of the boxes in every image; K aligns about 40% at any time (half of the images, boxes at the border left out). Exposure is thus not lower in B.
Eight runs, seeds 42 and 1 to 7, `ablations/run_boxfit.sh`, training command identical to A1 apart from the label files, one run at a time. A run that crashes is resumed from its last checkpoint, or
restarted from scratch if there is none, with the same settings (at most two restarts); every crash is logged. The checkpoint is selected on the source set S with its original labels, as in all arms.

## 3. Endpoint and data
**Development targets only: E_dev, the mean AP50-95 of Vv and Hv.** Both served in the pilot. T1, T2, the held-out splits, G and C are not scored for B, now or later.
Two primary contrasts, paired by seed (n = 8): B - A1 (box fit alone) and K - B (what the rendering adds to it). 95% paired t interval and 95% seed x block bootstrap interval (B = 1000, RNG seed 0).
Known reference: K - A1 = +1.81 on E_dev (t [+1.00, +2.62], bootstrap [+0.91, +2.69]); AP75 +2.24 [+1.50, +2.97]; AP50 +1.58 [+0.51, +2.65].
Secondary, no decision weight: the same contrasts at IoU 0.50 and 0.75, for Vv, Hv and S separately, and B - A0.
No target is scored for any B run until all eight have finished; before that, only training logs are checked.

## 4. Rule (E_dev AP50-95; "above zero" = both lower bounds > 0)
- a, box fit does not explain the gain: K - B above zero, and the upper t bound of B - A1 is below half of the mean K - A1 (0.90);
- c, both contribute: B - A1 and K - B both above zero, and not a;
- b, box fit can explain the gain: B - A1 above zero, K - B not above zero;
- a-, the rendering adds to a better box fit, size of the box-fit effect open: only K - B above zero, and not a;
- d, not resolved: anything else.

## 5. Consequences, fixed now
- a: the paper states that better boxes do not account for the gain on the development targets, and keeps the dark fill as the main candidate.
- a- : the paper states that the rendering adds to corrected boxes, with the estimate of B - A1 and its interval.
- c: the paper states both effects with their sizes, in the abstract too, and recommends checking the source boxes before the augmentation is used.
- b: the abstract, the conclusion and the title claim are revised: on the known setups the gain can be explained by better boxes. The dark fill is then supported only by the gains at IoU 0.5 on G and C,
  which box fit has not been tested on.
- d: the estimates and intervals are reported, and both explanations stay open.
- No added seeds, no changed settings, no second evaluation, whatever the label.

## 6. Limits known in advance
- Development data: the result explains the method and is no confirmation of transfer. It is kept outside the 17 prespecified comparisons on evaluation sets and outside the Holm correction, and the paper says so.
- 47% of the boxes stay uncorrected, among them all overlapping bubbles, which K does align. A small effect of B is therefore a lower limit for box fit as a whole.
- The correction and the measure of fit use the same definition of the edge (half contrast). Target labels may follow another convention.
- S keeps its scattered labels, so a detector with better boxes may look slightly worse there, also in checkpoint selection.
- Precision: the paired SE of K - A1 is 0.34 AP. A box-fit effect of about half the gain may end as c, a- or d. Only a large or a very small share can be shown clearly.
- Vv is one recording of 141 frames; its runs vary most (SD 1.7 AP for A1).
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.

## 7. Expectation
B - A1 between 0 and +1 AP, larger at IoU 0.75 than at 0.50. K - B above zero but smaller than K - A1. The mixed-polarity arm, which uses the same ellipses, gained +1.50 AP75 of the +3.20 of K on T1 and T2.

## 8. Log
- Checks before freezing: the label files load without error (976 images, 9,744 boxes); 20 of 20 augmented training samples are pixel-identical to those of the original list, with the same number of boxes;
  one full epoch with seed 99 ran without error. A first attempt at this epoch was stopped at 84% by a time limit set for the check itself. `boxfit_eval.py --reference` gives the K - A1 values of section 3.
- 2026-12-27 02:06, frozen before the first B run. sha256 (first 16 hex; this file hashed before this section was added):
  - BOXFIT_protocol.md: b99f704d3978b36f
  - utils/optaug.py: 1c3bbc6c29561d95
  - utils/dataloaders.py: 25168644b5b6a31b
  - train.py: 8ad946d6b7be5756
  - data/optaug/boxfit.yaml: b439854dc61c51d9
  - data/optaug/boxfit_train.txt: 9191f613e2c26a53
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - ablations/boxfit_labels.py: d0ead1d6e284362d
  - ablations/boxfit_eval.py: 1822d91a83f16a0d
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - ablations/run_boxfit.sh: f6a48ef18efe50d0
  - corrected label files, concatenated in name order: 5c80622f5df10c77
- 2026-12-27 08:19, all eight runs finished on the first attempt (started 02:06, about 46 min each, no crash, no resume). Before scoring: every hash above unchanged, 100 epochs per run, opt.yaml identical to
  the A1 run of the same seed apart from the label files, name and folder.
- 2026-12-27 08:24, evaluated once (`ablation_runs_final/eval/boxfit_eval.json`). E_dev: B 46.18 +- 0.41, K 46.29 +- 0.36, A1 44.48 +- 0.91, A0 43.57 +- 0.66.
  **B - A1 = +1.70 AP, t [+0.89, +2.51], bootstrap [+0.98, +2.37], 7/8 seeds positive. K - B = +0.11 AP, t [-0.26, +0.48], bootstrap [-0.40, +0.62]. Label b: box fit can explain the gain.**
  The expectation of section 7 (B - A1 at most +1, K - B above zero) was wrong.
  Secondary: at IoU 0.75 B - A1 +1.59 [+0.76, +2.42] and K - B +0.65 [+0.16, +1.13]; at IoU 0.50 B - A1 +0.98 [-0.38, +2.34] and K - B +0.61 [-0.19, +1.40].
  K - B is +0.83 [-0.12, +1.79] on Vv and -0.61 [-0.90, -0.33] on Hv. B - A0 +2.61 [+1.87, +3.36]. On S, with its scattered labels, B - A1 is -2.10 [-2.21, -1.98] and K - A1 -0.42.
- Consequence as fixed in section 5, b: abstract, highlights and conclusion are revised. Study closed: no second evaluation, no added seeds.
- 2026-12-27, revision done. The title was left unchanged: it names the method and states no cause. Whether it should change is left to the authors.
