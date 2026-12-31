# Does the rendering add anything once the source boxes are corrected? (arm KB)

Written 2026-12-27, before any KB run. Approved by the PI on 2026-12-27. The box-fit control (`BOXFIT_protocol.md`) showed that corrected source boxes alone match K on the development
targets (K - B +0.11 AP). The obvious next question is whether the rendering still helps a user who has corrected the boxes. All earlier results are known, including those on these same
development targets. The method is not changed, and the result is reported in the paper whatever it is. The protocol is frozen on this computer and not deposited in a public registry.

## 1. Question
Does the dark flat rendering improve accuracy on the development targets when the source boxes are corrected?

## 2. New arm KB
K (`OPTAUG=fill`) trained on the same 976 images with the corrected labels of arm B (`data/optaug/boxfit.yaml`, 53% of the boxes corrected). The ellipses are drawn into the corrected boxes. With A1 (original boxes, no
rendering), K (original boxes, rendering) and B (corrected boxes, no rendering) this completes a 2 x 2 design; all four contain the generic stage.
Eight runs, seeds 42 and 1 to 7, `ablations/run_boxfit_render.sh`, training command identical to B apart from `OPTAUG`, one run at a time. A run that crashes is resumed from its last checkpoint, or restarted from
scratch if there is none, with the same settings (at most two restarts); every crash is logged. The checkpoint is selected on S with its original labels, as in all arms.

## 3. Endpoint and data
**Development targets only: E_dev, the mean AP50-95 of Vv and Hv.** T1, T2, the held-out splits, G and C are not scored for KB, now or later.
One primary contrast, paired by seed (n = 8): KB - B. 95% paired t interval and 95% seed x block bootstrap interval (B = 1000, RNG seed 0).
Secondary, no decision weight: KB - K, KB - A1, KB - A0, the interaction (KB - B) - (K - A1), and all contrasts at IoU 0.50 and 0.75 and for Vv, Hv and S separately.
No target is scored for any KB run until all eight have finished; before that, only training logs are checked.

## 4. Rule for KB - B (first label that applies)
- supported: both lower bounds > 0 and mean >= 1.0 AP;
- positive, below 1.0: both lower bounds > 0;
- negative: both upper bounds < 0;
- equivalent: both intervals inside (-1.0, +1.0) AP;
- inconclusive: anything else.

## 5. Consequences, fixed now
- supported: the paper may say that the rendering adds to corrected boxes on the development targets, and recommends both together.
- positive, below 1.0: the paper gives the size, calls it small, and recommends to correct the boxes first.
- equivalent or negative: the paper says, in the abstract too, that on the known setups the rendering has no benefit (or does harm) once the boxes are corrected. Its use there is limited to sources whose boxes cannot be
  corrected. The contribution is then reframed around the agreement of labels and images, after a search for earlier work.
- inconclusive: the estimate and intervals are reported, and no claim is made in either direction.
- If KB is above K with both lower bounds > 0, the paper recommends corrected boxes for the method itself.
- No added seeds, no changed settings, no second evaluation, whatever the label.

## 6. Limits known in advance
- Development data, used for the pilot and for arm B: the result explains the method and is no confirmation of transfer. It stays outside the 17 prespecified comparisons on evaluation sets and outside the Holm correction.
- The 47% of boxes that are not corrected are still loose in KB, and the rendering aligns most of those too when it is applied. A positive result can therefore come from better alignment of these bubbles and
  not from the dark fill. It would show a practical benefit, not its cause. A null result speaks against both.
- Nothing follows for G and C, where the target bubbles differ more from the source.
- Precision: the paired SE of K - B is 0.16 AP, so an effect of about 0.5 AP should be visible.
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.

## 7. Expectation
KB - B between 0 and +1 AP. The previous expectation (for B) was wrong, so this one carries little weight.

## 8. Log
- Checks before freezing: `boxfit_render_eval.py --check` reproduces the stored B - A1 and K - B results exactly; on 150 source images the rendering in corrected boxes was measured (median IoU of box and dark region
  1.00, against 0.98 with the original boxes) and three images were viewed; one full epoch with seed 99 ran without error.
- 2026-12-27 09:14, frozen before the first KB run. sha256 (first 16 hex; this file hashed before this section was added):
  - BOXFIT_RENDER_protocol.md: ca2c960021f92765
  - utils/optaug.py: 1c3bbc6c29561d95
  - utils/dataloaders.py: 25168644b5b6a31b
  - train.py: 8ad946d6b7be5756
  - data/optaug/boxfit.yaml: b439854dc61c51d9
  - data/optaug/boxfit_train.txt: 9191f613e2c26a53
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - ablations/boxfit_render_eval.py: 00da3b31b3ee420f
  - ablations/boxfit_eval.py: 1822d91a83f16a0d
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - ablations/run_boxfit_render.sh: 5e44210df4aa9c98
  - corrected label files, concatenated in name order: 5c80622f5df10c77

### Result (scored once, 2026-12-27 16:15)
- Runs: all eight finished on the first attempt (09:14 to 16:09), 100 epochs each, no crash. Before scoring, all frozen hashes and the label hash were unchanged, and each `opt.yaml` was identical to that of K with the
  same seed apart from data file, name and folder.
- **Primary, KB - B on E_dev AP50-95: +0.91, t [0.47, 1.35], bootstrap [0.39, 1.44], 8 of 8 seeds positive. Label: "positive, below 1.0".**
- KB - K: +0.80, t [0.47, 1.12], bootstrap [0.47, 1.12]. Both lower bounds > 0, so section 5 applies: corrected boxes are recommended for the method itself.
- KB - A1: +2.61, t [1.82, 3.40], bootstrap [1.73, 3.53]. KB - A0: +3.52, t [2.70, 4.33], bootstrap [2.55, 4.52].
- Interaction (KB - B) - (K - A1): -0.90, t [-1.83, 0.02]: the two gains overlap in the estimate, not resolved.
- KB - B at IoU 0.50: +0.80 [0.28, 1.32]; at 0.75: +1.45 [0.88, 2.01]; Vv +1.17 [0.19, 2.14]; Hv +0.65 [0.14, 1.15]; S -0.16 [-0.36, 0.04] (original labels).
- Means (SD) on E_dev: KB 47.09 (0.44), K 46.29 (0.36), B 46.18 (0.41), A1 44.48 (0.91), A0 43.57 (0.66).
- Expectation in section 7 (0 to +1 AP): met.
- Consequence: the paper gives the size, calls it small, and recommends correcting the boxes first, then adding the rendering. Section 6 applies: the 47% uncorrected boxes are also aligned by the rendering, so the cause
  of the remaining gain is not identified. The question is closed: no further arm, seed or evaluation.
- sha256 of boxfit_render_eval.json (first 16 hex): 6d9dfa30511d0062
