# Which choices of the rendering matter? (arms KNT, KBL, KRE, KWI, KAL)

Written 2026-12-28, before any run of this study. Requested by the PI on 2026-12-28. The method differs from the black filling of Kim and Park (2021) in choices that were never tested: a sampled instead of a black fill, an ellipse
from the box, a kept fraction of the original image, and a rendering probability of 0.5 (concerns M3 and M5 of the internal review). This study changes one choice of K at a time. It explains the method; it is not a search for a better version
and not a test of transfer. The result is reported in the paper whatever it is. The protocol is frozen on this computer and not deposited in a public registry.

## 1. Question
Does the accuracy of K on the development targets depend on (a) the kept trace of the original bubble, (b) the sampled darkness instead of black, (c) the ellipse instead of the full box, (d) the darkness range, (e) the rendering probability?

## 2. Arms
| Arm | `OPTAUG` | Difference from K |
|---|---|---|
| KNT, no trace | `fill_notrace` | nothing of the original bubble is kept (alpha = 0 instead of U(0, 0.3)) |
| KBL, black | `fill_black` | fill level 0 instead of U(0.03, 0.5), and alpha = 0, since a kept trace would not be black |
| KRE, rectangle | `fill_rect` | the fill covers the whole box, with the same soft edge |
| KWI, wide range | `fill_wide` | fill level U(0.03, 0.9), so faint bubbles occur as well |
| KAL, all images | `fill_all` | every training image is rendered (probability 1 instead of 0.5) |

Everything else is K: the original source boxes, the generic stage, the backlight estimate, all other random draws, 976 synthetic images, 100 epochs. The existing arms K, A1 (rendering probability 0) and A0 are used as they are and not trained again.
Eight seeds each (42 and 1 to 7), 40 runs, `ablations/run_render_choices.sh`, one at a time, ordered by seed so that an interrupted study leaves complete pairs. A run that crashes is resumed from its last checkpoint, or restarted from scratch
if there is none, with the same settings (at most two restarts); every crash is logged. The checkpoint is selected on S, as in all arms.

Not included, with reasons:
- *No backlight estimate.* On 244 source images the estimate inside the boxes differs from the median background by 3.3% of the background (median over images; mean 5.3%), far less than the sampled darkness. The source has an almost uniform background, so an arm with a constant
  level could not show what the estimate is worth on images with uneven light.
- *Multiplication in overlaps.* It has no effect for a black fill, and it darkens overlaps for the other fills. It was left out to limit the number of arms and stays listed as untested.
- *More values of the range and the probability.* Each costs about 7 hours. The levels chosen are the ends of the range (black; faint bubbles) and of the probability (0 with A1; 1).

## 3. Endpoint and data
**Development targets only: E_dev, the mean AP50-95 of Vv (141 frames of our video) and Hv (84 HZDR images).** T1, T2, the held-out splits, G and C are not scored for these arms, now or later.
Five primary contrasts, paired by seed (n = 8): each arm minus K. 95% paired t interval, 95% seed x block bootstrap interval (B = 1000, RNG seed 0), and p values of the five paired t tests adjusted with Holm's method.
Secondary, no decision weight: each arm minus A1 and minus A0, KBL - KNT (black against sampled darkness, both without a trace), and all contrasts at IoU 0.50 and 0.75 and for Vv, Hv and S separately.
No target is scored for any run until all 40 have finished; before that, only training logs and the source validation values in them are seen.

## 4. Rule for each primary contrast (first label that applies)
- **better** or **worse**: Holm-adjusted p < 0.05, and both intervals exclude 0; with the addition "at least 1.0 AP" or "below 1.0 AP" by the size of the mean;
- **equivalent within 1.0 AP**: both intervals inside (-1.0, +1.0) AP;
- **not resolved**: anything else.

Vv and Hv are always reported next to E_dev. If one of them differs by more than 1.0 AP in the mean, or if the two differ in sign, the text says so, whatever the label.

## 5. Consequences, fixed now
- **K stays the recommended version whatever the result.** It is the only flat version tested on G and C, and these sets are closed. An arm that is better than K is reported as a candidate that needs a new image set, not as the new method.
- **KNT.** Equivalent: the kept trace does not matter, and the paper says that K can be read as a flat fill. Better: the paper says that keeping a trace costs accuracy on these images. Worse: the paper says that part of the gain of K needs the trace
  of the original bubble; the fill is then no longer described as sufficient, and the comparison of A2 with K is called weakened, because both contain a trace of the core.
- **KBL.** Better or equivalent: the paper says, in the abstract or the contributions too, that sampling the darkness has no shown advantage over a black fill on these images; the difference from earlier work is then the use of boxes instead of masks and the evaluation. Worse: the paper
  may say that K transfers better than a black fill on these images, and uses KBL - KNT to say whether the fill level alone explains it. In no case is KBL called a reproduction of Kim and Park, who used masks and other data.
- **KRE.** Better or equivalent: the ellipse is not needed, and the paper says that filling the box is enough on these images. Worse: the shape matters, and since a filled box fits its label exactly too, agreement of label and image alone does not explain the gain of K.
- **KWI and KAL.** Equivalent: the paper says that the result does not depend on this setting within the tested values. Better or worse: the paper gives the size and calls the setting a sensitive one. KAL together with A1 and K gives the dependence on the probability at 0, 0.5 and 1.
- **Not resolved:** the estimate and the intervals are given, and no claim is made in either direction.
- If the lower bound of an arm minus A1 is not above 0 in both intervals, the paper says that the gain over the generic augmentation is not shown for this version.
- All five results go into one table of the paper, with both targets, S, AP50 and AP75. The limitation that these choices were not measured is replaced by the results; the backlight estimate and the overlaps stay listed as not measured.
- No added seeds, no changed settings, no further values or combinations of these choices on Vv and Hv, no second evaluation.

## 6. Limits known in advance
- Vv and Hv served in the pilot and in the studies of B and KB. The results explain the method on known setups; they stay outside the 17 prespecified comparisons and outside their Holm correction.
- On these two sets corrected source boxes alone gain as much as K (`BOXFIT_protocol.md`). All five arms draw exact shapes into the boxes, so an equivalence of the arms is also what the box-fit account predicts. Equivalence is therefore no evidence for the dark fill, and nothing follows for G and C,
  whose bubbles are darker and where the choices may matter more.
- The soft edge of large bubbles is cut off 2 to 3 px outside the box. For the ellipse this affects four points, for the rectangle the whole border. KRE also covers more of the background and of neighboring bubbles.
- The backlight estimate is slightly too bright, so a faint pale box can surround a rendered ellipse. In KRE it is mostly covered by the fill.
- KBL differs from K in two choices. The secondary contrast KBL - KNT separates them.
- In KAL the detector sees the original source bubbles only where boxes are not rendered (narrower than 6 px or at the border), so its checkpoint selection on S may be affected.
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.
- Precision: in earlier contrasts between rendering arms on E_dev, the half-width of the t interval was 0.33 to 0.44 AP; against A1 it was 0.81. Differences below about 0.5 AP will probably not be resolved after Holm's correction.

## 7. Expectation
KNT and KWI equivalent to K; KBL between -1 and 0 AP; KRE worse by 0.5 to 2 AP; KAL between -0.5 and +0.5 AP with a larger loss on S. Several earlier expectations in this project were wrong (OA-Mix, setup C, B, the second source), so these carry little weight.

## 8. Log
- Checks before freezing: `utils/optaug.py` was extended by the five modes; the version before (`1c3bbc6c29561d95`, kept in `ablations/frozen/`) and the new one gave identical pixels for the eight earlier modes `generic`, `bubble`, `ring`, `fill`, `mix`, `fillonly`, `physaug` and
  `pasta` in 888 cases, on up to 140 training images after mosaic (`oamix` is dispatched as before and was not rerun). On these images and 844 isolated bubbles, the median level at the bubble center relative to the background was 0.43 for K, 0.29 for KNT, 0.00 for KBL, 0.44 for KRE, 0.60 for KWI and 0.43 for KAL; near the box corners only
  KRE is dark. Rendered share of the images: 0.55 for K and the first four arms, 0.97 for KAL (images without a box that can be rendered stay unchanged). Three images were viewed for K and the first four arms (KAL uses the same rendering as K).
- `render_choices_eval.py --check` reproduces the stored KB - B and KB - K results exactly; the labels were run on eight constructed cases and Holm's method on one worked example. One epoch of each arm with seed 99 ran without error (deleted). No target was scored in these checks.
- 2026-12-28 14:25, frozen. No run of the study had been started. sha256 (first 16 hex; this file hashed before this section was added):
  - RENDER_CHOICES_protocol.md: 914e141fde786e1f
  - utils/optaug.py: 7fad669b80442085
  - utils/dataloaders.py: 25168644b5b6a31b
  - train.py: 8ad946d6b7be5756
  - models/yolov5s.yaml: d17de90c1a69a54d
  - data/optaug/stills.yaml: c02f3038a247427a
  - data/optaug/stills_train.txt: 666fcd1096dd90f2
  - data/optaug/stills_val.txt: 84dfb1051c2bf107
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - ablations/run_render_choices.sh: 980068abf75b91b7
  - ablations/render_choices_eval.py: b274a11c45e44ae8
  - ablations/boxfit_render_eval.py: 00da3b31b3ee420f
  - ablations/boxfit_eval.py: 1822d91a83f16a0d
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - source images (train and val, 1243 files in list order): 3a6fc121a24b7ad9
  - source labels (same order): 504f2625776f464c
- 2026-12-28 14:26 to 2026-12-30 00:43: all 40 runs finished on the first attempt, 100 epochs each. Settings and hyperparameters are identical to those of K with the same seed apart from the run name; the saved weights are finite; all 18 hashes above are unchanged. F_KWI_s6 and F_KAL_s6 logged an undefined
  validation loss at epoch 1 only, as single runs of earlier arms did (F_B_s42, F_P_s6, F_R_s6, F_HA0_s1); they were kept.
- 2026-12-30 00:44 to 00:57, the single evaluation (`ablation_runs_final/eval/render_choices_eval.json`). E_dev in AP, t interval, bootstrap interval, Holm-adjusted p, label; then the difference on Vv / Hv:
  - KNT - K: -0.85 [-1.28, -0.42], [-1.22, -0.47], p 0.0067, **worse, below 1.0 AP**; -0.75 / -0.95
  - KBL - K: -1.20 [-1.84, -0.56], [-1.78, -0.61], p 0.0067, **worse, at least 1.0 AP**; -1.37 / -1.03
  - KRE - K: -0.68 [-1.38, 0.02], [-1.33, 0.00], p 0.056, **not resolved**; -1.34 / -0.01
  - KWI - K: -0.78 [-1.09, -0.48], [-1.14, -0.49], p 0.0020, **worse, below 1.0 AP**; -1.55 / -0.01
  - KAL - K: -3.07 [-3.57, -2.58], [-3.63, -2.48], p 0.0000084, **worse, at least 1.0 AP**; -0.40 / -5.75
  - Flag "a target differs by more than 1.0 AP": KBL, KRE, KWI, KAL. No contrast has targets of opposite sign.
  - Over A1: KRE +1.13 [0.24, 2.03] and KWI +1.03 [0.09, 1.97] are above 0 in both intervals; KNT +0.96 [-0.13, 2.06] and KBL +0.61 [-0.35, 1.57] are not shown; KAL is below A1, -1.26 [-2.13, -0.39].
  - KBL - KNT: -0.35 [-1.07, 0.37], not resolved, so the fill level alone is not shown to explain the loss of KBL.
- The expectations for KNT, KWI, KBL and KAL were wrong (all four worse than expected); KRE is inside the expected range but not resolved.
- Recomputation with separate code (`ablations/render_choices_recheck.py`: own AP, t intervals, Holm, bootstrap with other random draws, 400 draws): AP values within 0.005, t intervals and adjusted p values equal, bootstrap limits within 0.12 AP for the five primary contrasts.
- All five contrasts share the same eight K runs and are not independent of each other. K is not an unusually good set of runs on these targets: A2, which also keeps the trace, has 46.60 AP on E_dev, K 46.29 (stored values).
- The study is closed: no added seeds, values, combinations or second evaluation.
