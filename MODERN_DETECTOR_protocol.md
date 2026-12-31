# Does the gain of K hold for a modern pretrained detector? D-FINE-S

**Status: frozen on 2026-12-30, before any run of the study.** Sections 1 to 8 were written before any result with this detector. The three settings left open (number of epochs, batch size, mixed precision) were set by the rules of section 9 on source images only.
The protocol is kept on this computer and not deposited in a public registry.
Requested by the PI on 2026-12-30 (concern M6 of the internal review). The result is reported in the paper whatever it is.

## 1. Question
H8: does the flat dark fill (K) improve accuracy on real images for a recent transformer detector that starts from COCO weights, over both the standard training (A0) and the generic imaging augmentation (A1)?

The study with Faster R-CNN is closed, with the note "no third detector". That note kept us from replacing an unfavorable result; the result was favorable (H7 supported) and stays as it is. H8 is a new question, on other endpoints, and cannot change the result or the wording of H7.
After this study no further detector is tested on these image sets, whatever the result.

## 2. Detector
**D-FINE-S** (Peng et al., arXiv 2410.13842), official code (github.com/Peterande/D-FINE, Apache 2.0) and official COCO weights `dfine_s_coco.pth` (41,841,422 bytes). About 10 million parameters; published COCO AP 48.5.

Why this one:
- The paper lists transformer detectors as untested. D-FINE has no anchors and no non-maximum suppression, and differs from both earlier detectors in backbone, assignment and loss.
- It was designed for precise boxes. The gain of K on T1 and T2 is mainly one of localization, so a detector that already localizes well is a hard test.
- It is small enough that training on the 6 GB GPU is plausible (verified in section 9).
- COCO weights, not the stronger Objects365 weights: the pretraining data are then the same as for Faster R-CNN, and the authors themselves warn that Objects365 weights may overfit on simple categories.

It returns at most 300 boxes per image. The largest number of labeled bubbles is 87 in S, 62 in Vv and 105 in Hv, and 110 in one pass over the 976 training images after mosaic, so this limit does not bind.
Not chosen: RT-DETRv2-S (published AP 48.1 with twice the parameters; the same family) and YOLO11-S (closest to YOLOv5s, so the least informative). No detector other than the two reported in the paper was tried on this question.
For completeness: earlier in the project, YOLOv8s and YOLO11s were trained as plain baselines (`ablations/run_modern.sh`): from scratch, one seed, on the 70/20/10 training split that includes video frames, without `generic`, `fill` or any other mode of `OPTAUG`. They say nothing about K.

### Settings
| | Value | Source |
|---|---|---|
| Input | 640 x 640, letterbox, RGB scaled to 0 to 1 | size and scaling official; letterbox as in our training images |
| Classes | 1; the class layers are new, all other weights from COCO | |
| Optimizer | AdamW, betas 0.9 and 0.999, weight decay 1e-4 (0 for the normalization layers and the biases of encoder and decoder; the official pattern does not exempt the normalization layers of the backbone, and this is kept) | official |
| Learning rate | batch 8: 5e-5, backbone 2.5e-5 | official 2e-4 and 1e-4 at batch 32, scaled linearly |
| Schedule | linear warmup over 500 iterations, then constant | official |
| Gradient clipping | norm 0.1 | official |
| Weight averaging | EMA, decay 0.9999, warmup 1000 | official for batch 32; kept, because our runs have few iterations and the scaled values (0.999975 and 4000) would keep the average in its warmup for about half of the run or more |
| Losses, matching, 300 queries, 100 denoising queries | unchanged | official |
| Precision | mixed | official |
| Epochs | 36 | section 9, step 4 |
| Final model | EMA weights after the last epoch; no selection on any image set | |

Differences from the official recipe, the same in all arms: the images come from the YOLOv5 training loader (mosaic, affine, hook, color jitter, flip), which replaces the authors' color distortion, zoom-out, crop and multi-scale input, and there are no final epochs without strong augmentation.
This keeps the place and the dose of K as in the two earlier studies. No setting is tuned.

## 3. Arms and runs
A0 (`OPTAUG` empty), A1 (`generic`), K (`fill`); seeds 42 and 1 to 7; **24 runs**, one at a time, ordered by seed. The same 976 source images as before. The seed sets the new class layers, the data order and the standard augmentation, which are the same for
the three arms at a given seed, as with Faster R-CNN. The random stream of the added augmentation also depends on the process identifier, as in all earlier studies, so its draws are not repeated exactly in a rerun.
A run that crashes or ends with weights that are not finite is restarted from scratch with the same settings, at most twice, and logged. If a run fails three times, the study stops and this is reported.
No other arm is trained with this detector (not A2, B or KB).

## 4. Endpoint and data
**Development targets only: E_dev, the mean AP50-95 of Vv (141 frames of our video, 9 blocks) and Hv (84 HZDR images, 9 blocks).** T1, T2, the held-out splits, G and C are not scored with this detector, now or later.
All 300 boxes per image are scored, without a confidence threshold or non-maximum suppression, with the same AP code as before.

Two primary contrasts, **K - A0** and **K - A1**, on E_dev, paired by seed (n = 8): 95% paired t interval and 95% seed x block bootstrap interval (B = 1000, RNG seed 0).
Secondary, no decision weight: A1 - A0; Vv, Hv and S separately; IoU 0.50 and 0.75.
No target is scored for any run until all 24 have finished. Before that, only training logs are seen.

## 5. Rule
Label of each contrast (first that applies): **supported** (mean >= 1.0 AP and all lower bounds > 0); **reversed** (mean <= -1.0 AP and all upper bounds < 0); **equivalent** (both intervals inside (-1.0, +1.0)); **inconclusive** (anything else).
**H8 is supported if and only if both contrasts are supported.** Because both are required, no correction for two tests is needed.

## 6. Consequences, fixed now
- **H8 supported:** the paper may say that the gain of K was also found with a pretrained transformer detector, on the two development targets. "Transformer detectors are untested" is removed from the limitations; one-stage detectors with pretraining stay listed as untested.
- **K - A0 supported, K - A1 not:** the paper says that the complete augmentation helps D-FINE-S, but that the gain of the rendering step itself was not shown for it. If K - A1 is reversed, it says that the rendering step did harm there.
- **K - A0 not supported:** the paper says that the gain was shown for YOLOv5s and Faster R-CNN and was not shown for D-FINE-S, with the estimate. If the label is equivalent or reversed, it says that K brought no gain of 1 AP, or that it did harm, and K is not recommended for such detectors.
- In the last two cases the finding stands in the abstract and in the limitations, not only in the section on detectors.
- If a contrast has a negative mean on Vv or on Hv, this is stated with the claim, whatever the label.
- If A0 of D-FINE-S has a higher E_dev than K with YOLOv5s (46.29), the paper says that changing the detector gains more on these images than the augmentation does.
- The three detectors are shown side by side on E_dev. Differences between detectors in the size of the gain are described and not tested.
- One table and one paragraph in the paper. The study stays outside the 17 prespecified comparisons and outside their Holm correction, like the other studies on Vv and Hv.
- No added seeds, no changed settings, no other weights or model size, no further detector, no second evaluation.

## 7. Limits known in advance
- **This is not a test on new images.** Vv and Hv served in the pilot and in later studies, and K was known to help YOLOv5s there. The study asks about the detector, not about transfer to a new setup. A detector test on untouched images needs a new image set.
- The results of Faster R-CNN on these two sets are known (stored values, computed for this protocol): K - A0 = +1.66 AP, t interval half-width 0.15 (Vv +0.30, Hv +3.02); K - A1 = +1.30, half-width 0.41 (**Vv -0.63**, Hv +3.24). A gain carried by Hv alone is therefore likely here as well, and E_dev can hide it;
  hence the rule on negative means in section 6.
- Corrected source boxes alone gain as much as K on these sets with YOLOv5s (`BOXFIT_protocol.md`). Without arm B, a gain here cannot be assigned to the dark fill as opposed to better fitting boxes.
- Architecture, loss, training length and optimizer change together, so a difference from the earlier detectors has no single cause.
- 976 images are few for a transformer detector, and the learning rate is scaled and not tuned. A poor A0 would weaken the study; section 9 guards against a faulty setup, not against a setup that could be better.
- One size of one model. Nothing follows for transformer detectors in general.

## 8. Expectation
K - A0 between +0.5 and +2.5 AP, K - A1 between 0 and +2 AP, with most of both from Hv. Whether K - A1 reaches 1.0 AP is about an even chance. The half-widths should be near those of Faster R-CNN. Several earlier expectations in this project were wrong, so these carry little weight.

## 9. Steps before the freeze (source images only)
1. **Code.** `dfine_train.py`, `dfine_eval.py` and `run_dfine.sh`, modeled on the Faster R-CNN scripts. Model, loss and matching are taken from the official repository at a recorded commit and not rewritten. The hash of the weights is recorded.
2. **Checks of the code.** Every COCO tensor except the class layers is loaded; training images are identical to those of the Faster R-CNN loader (for K with the added random stream fixed for the test); boxes are mapped back to the original pixels correctly on S; the evaluation script reproduces the stored
   per-seed values of Faster R-CNN on Vv and Hv and refuses to run if a run is missing or a result exists; it opens no closed image set; the labels are run on constructed cases.
3. **Memory.** Batch 8 is used if a full epoch of K fits into the GPU memory. Otherwise batch 4 with halved learning rates, for all arms.
4. **Schedule check.** One A0 and one K run with seed 100, which is not in the study, over 72 epochs, scored on S after every 12 epochs. **The study uses the smallest of 36, 48, 60 or 72 epochs at which the AP on S has changed by less than 0.5 AP over the preceding 12 epochs in both runs;
   if there is none, 72.** Because the learning rate is constant, a shorter run follows the same course as the beginning of the longer one.
5. **Fault criterion.** If A0 stays below 60 AP on S (YOLOv5s 73.2, Faster R-CNN 73.3) or a loss or weight is not finite, the setup counts as faulty. It is repaired on source images only, and every repair is logged here. If mixed precision is the cause, it is switched off for all arms.
6. **Time.** The measured time per run and the total are reported to the PI before the 24 runs start.
7. **Freeze.** Hashes of this file, the scripts, the official code, the weights, `utils/optaug.py`, `utils/dataloaders.py` and the image lists.

The difference between K and A0 on S in step 4 is not used for any decision.

## 10. Log
- 2026-12-30: draft written. Looked up: settings in the official configuration files, model table and paper; size of the weight file from the server header, without download. Computed: box counts of section 2, and the E_dev contrasts of Faster R-CNN of section 7 from stored values.
- 2026-12-30: approval of the PI for the download and the two trial runs. Official code at commit c09540b2475cc6eff45b1e1322bbb28eea19bb26; weights sha256 48a6c8cc43eb5718..., size as announced. Both outside this repository, in `../third_party_dfine`.
- Checks before the trial, no result with this detector known: 10,220,441 parameters; all COCO tensors loaded except nine of the class layers; first six batches of A0 identical to those of the Faster R-CNN loader, and 60 K images identical with the added stream fixed; labels equal in A0, A1 and K at a given seed; box mapping on S exact;
  `dfine_eval.py --check` reproduces the stored per-run values of Faster R-CNN and the stored YOLOv5s contrast K - A1, labels constructed cases correctly, and refuses to run without the 24 runs.
- Corrected in the draft at this point, before the trial: weight decay of the backbone normalization layers, the statement on the random stream, K - A1 of Faster R-CNN on E_dev (1.30, computed from the unrounded records, instead of 1.31).
- Memory: two epochs of K at batch 8 with mixed precision used 3.75 GB of 6 GB, 67 s per epoch after the first. **Batch 8 is kept.**
- 2026-12-30 05:07: trial runs started (`run_dfine_trial.sh`).
- 2026-12-30 05:07 to 07:59: both trial runs finished on the first attempt. AP on S after 12/24/36/48/60/72 epochs: A0 72.22/74.73/74.67/74.73/74.81/74.79, K 71.80/74.25/74.35/74.54/74.64/74.62.
  Change from epoch 24 to 36: -0.06 (A0) and +0.10 (K), both below 0.5. **36 epochs, by the rule of step 4.** A0 is above 60, all losses and weights finite: no repair, mixed precision kept. No development target or closed set was scored.
- Memory over the full trial: at most 5.15 GB reserved. Time: 68 s (A0) and 72 s (K) per epoch, so 41 and 44 min for 36 epochs without start-up; about 18 h for the 24 runs. One epoch of A1 with seed 99 ran without error (deleted).
- 2026-12-30 08:02, frozen. sha256 (first 16 hex; checked with `ablations/dfine_freeze.py`). No run of the study had been started.
  - MODERN_DETECTOR_protocol.md, sections 1 to 9: 945d7cc35ea87c4a
  - ablations/dfine_train.py: 4a35ee18a6f1c4eb
  - ablations/dfine_eval.py: b291c264583ee125
  - ablations/run_dfine.sh: a7db7dac7fae83f2
  - ablations/frcnn_train.py: 69ea0e00b8209d9a
  - ablations/boxfit_eval.py: 1822d91a83f16a0d
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - utils/optaug.py: 7fad669b80442085
  - utils/dataloaders.py: 25168644b5b6a31b
  - utils/augmentations.py: ebccc54e4b966b28
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - data/optaug/stills_train.txt: 666fcd1096dd90f2
  - data/optaug/stills_val.txt: 84dfb1051c2bf107
  - official code, git tree: a8f09383432f5093
  - dfine_s_coco.pth: 48a6c8cc43eb5718
  - source images (1243 files, list order): 3a6fc121a24b7ad9
  - source labels (same order): 504f2625776f464c
- 2026-12-30 08:41: queue of the 24 study runs started, after all 19 hashes agreed.
- 2026-12-30 17:27: 12 of 24 runs finished (seeds 42, 1, 2, 3), none restarted, all losses and weights finite. **Observation from the training logs, written before any study run was scored on any image set:**
  seed 3 converged worse than the other seeds in all three arms. Mean loss of the last epoch, A0/A1/K: seed 42 13.12/13.28/11.23, seed 1 13.14/13.27/11.35, seed 2 13.03/13.14/11.38, seed 3 18.27/17.04/17.68.
  The arms of a seed share the start values of the nine new layers and the order of the images, so a poor start is a likely cause; this was not tested.
  **Decision:** a restart is allowed only after a crash or weights that are not finite, and neither happened. Seed 3 is kept, is not repeated or replaced, and counts in all primary and secondary results. The label rests on all eight seeds. The values of every seed are reported. Any figure without seed 3 would be descriptive only and cannot change the label.
- 2026-12-31 02:36: all 24 runs finished on the first attempt, 36 epochs each, all losses and weights finite, 24 distinct weight files; all 19 hashes agree. **Second observation from the training logs, again written before any score:**
  seed 6 also ended with a higher training loss, A0/A1/K 17.83/16.21/12.16; the other six seeds lie between 13.00 and 13.46 (A0, A1) and between 11.05 and 11.38 (K). The decision for seed 3 applies to seed 6 as well: kept, not repeated, counted in all results.
- 2026-12-31 02:36 to 02:46: the single evaluation was run (`ablation_runs_final/eval/dfine_eval.json`, sha256 b77f123205d77abd). Only Vv, Hv and S were read.
  **Result: H8 is not supported. Case "K - A0 not supported"; both primary contrasts are inconclusive.**
  - E_dev, mean and SD over eight seeds: A0 48.73 (5.16), A1 50.46 (1.41), K 50.42 (4.30).
  - **K - A0: +1.69 AP, 95% t interval -0.88 to +4.26, bootstrap +0.20 to +3.99.** Seeds 42, 1 to 7: +0.53, +0.43, +0.13, +1.41, +0.97, +0.86, +9.21, 0.00. Vv +1.33 (-0.40 to +3.06), Hv +2.05 (-1.41 to +5.51).
  - **K - A1: -0.05 AP, t -2.96 to +2.86, bootstrap -2.38 to +1.79.** Seeds: +0.02, +1.72, +1.19, -8.28, +0.34, +0.59, +3.29, +0.76. **Vv -0.61 (-2.13 to +0.92), a negative mean, to be stated**; Hv +0.52 (-3.85 to +4.89).
  - A1 - A0 (secondary): +1.74, t -1.56 to +5.04, bootstrap -0.54 to +4.38.
  - S: A0 73.85, A1 74.16, K 73.87.
  - A0 of D-FINE-S (48.73) is above K with YOLOv5s (46.29), so the paper says that changing the detector gains more on these images than the augmentation.
- Seeds 3 and 6, whose poor convergence was logged before scoring, are far below the others: E_dev of A0/A1/K 38.40/48.09/39.81 (seed 3) and 42.77/48.69/51.98 (seed 6), against 50.45 to 52.49 for the other 18 runs. They make the intervals about ten times as wide as with Faster R-CNN.
  Descriptive only, does not change the label: the mean of K - A0 rests largely on seed 6; over the six other seeds it is +0.49 (range 0.00 to +0.97), and K - A1 is +0.77 (range +0.02 to +1.72).
- Per-run AP and the t intervals were recomputed from the stored records with separate code: largest difference 0.005 AP (rounding).
- 2026-12-31, after the evaluation: `ablations/dfine_table.py` was written. It builds the table of the three detectors from stored records and holds the separate recalculation; no detector was run. The paper was revised as section 6 requires for this case: abstract, section on detectors, limitations and conclusion say that the gain is not shown for D-FINE-S.
  The study is closed: no added seeds, settings, weights, sizes, detectors or evaluations.
