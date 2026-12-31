# Does the gain hold with a second training source? (arms HA0, HA1, HK)

Written 2026-12-27, before any run of this study. Requested by the PI on 2026-12-27. All results so far use one synthetic source, whose bubbles have centers as bright as the background and whose labels fit loosely.
The rendering removes the first property and hides the second, so its gain may be a repair of this source and not a general effect (concern M1 of the internal review). This study repeats the three main arms with
real images as the source. The method and its settings are not changed. The result is reported in the paper whatever it is. The protocol is frozen on this computer and not deposited in a public registry.

## 1. Question
Does K, the recommended flat profile, improve transfer when the detector is trained on HZDR instead of the synthetic images?

## 2. Source and arms
Source: the 290 training images of HZDR (16,173 boxes, 512 x 1024). Checkpoints are selected on the 84 HZDR validation images (Hv), as S was used before. The HZDR test split is not used.
| Arm | Setting | Same as |
|---|---|---|
| HA0 | no added augmentation | A0 |
| HA1 | `OPTAUG=generic` | A1 |
| HK | `OPTAUG=fill` | K |

Eight seeds each (42 and 1 to 7), 24 runs, `ablations/run_second_source.sh`, one run at a time, ordered by seed so that an interrupted study leaves complete pairs. The training command is that of the main study with two changes:
330 epochs instead of 100, which gives the same number of iterations (37 x 330 = 12,210 against 122 x 100 = 12,200), and no early stopping, which could not act in the main study either.
The number of epochs is fixed by this rule and not tuned. A run that crashes is resumed from its last checkpoint, or restarted from scratch if there is none, with the same settings (at most two restarts); every crash is logged.

What differs between the sources (isolated bubbles, medians, measured on training images before this protocol was frozen):
| | Synthetic stills | HZDR |
|---|---|---|
| Intensity at the bubble center, relative to the background | 1.03 | 0.62 |
| IoU of the label and the dark region | 0.86 | 0.94 |
| Share of labels with IoU below 0.9 | 69% | 20% |
| Box size at 640 input (px) | 50 (S) | 29 |
| Boxes per image | 10.0 | 55.8 |

The first three rows are the reasons to expect a smaller gain: the bubbles are already darker, and little misalignment is left for the rendering to hide.

## 3. Targets and endpoint
**Targets: Vv (141 frames of our video) and S (267 synthetic stills), neither used for training or selection here.** Primary endpoint E = mean AP50-95 of Vv and S, COCO style, 640 input, same evaluation code as before.
Two primary contrasts, paired by seed (n = 8): **HK - HA1** (the rendering) and **HK - HA0** (the whole method). 95% paired t interval and 95% seed x block bootstrap interval (B = 1000, RNG seed 0; blocks: 9 frame groups of
Vv, single images of S).
Secondary, no decision weight: HA1 - HA0, all contrasts at IoU 0.50 and 0.75, for Vv, S and Hv separately. Vv and S are always reported separately next to E.
**T1, T2, the held-out splits (Vt, Ht, St), G and C are not scored, now or later.** T2 is the training set here. T1 is closed and comes from the same recording as Vv, so it would add little independent evidence.
No target is scored for any run until all 24 have finished; before that, only training logs and the source validation values in them are seen.

## 4. Rule
Label of each primary contrast (first that applies):
- supported: both lower bounds > 0 and mean >= 1.0 AP;
- positive, below 1.0: both lower bounds > 0;
- negative: both upper bounds < 0;
- equivalent: both intervals inside (-1.0, +1.0) AP;
- inconclusive: anything else.

Verdict (first that applies):
- **V4** one target is worse by more than 1.0 AP (mean) in either primary contrast;
- **V1** both contrasts supported;
- **V2** HK - HA1 supported or positive below 1.0;
- **V3** HK - HA1 equivalent or negative;
- **V5** anything else.

## 5. Consequences, fixed now
- **V1:** the paper may say that the gain holds with a second, real source on known setups, in the abstract too. The limitation "one source" becomes "two sources".
- **V2:** the paper gives the size for this source, says that the full criterion was not met, and says that the benefit depends on the source.
- **V3:** the abstract and the conclusion say that the rendering gave no benefit (or did harm) with a source whose bubbles are darker and whose labels fit better. The recommendation is limited to sources like the synthetic one:
  bright bubble centers or loosely fitting labels. The paper describes the method as a remedy for such sources. If HK - HA0 is positive, that gain is attributed to the generic stage.
- **V4:** as V3, and the paper names the target that gets worse and advises against the method for such a pair of source and target.
- **V5:** the estimates and intervals are reported. The claim stays limited to the synthetic source.
- Whatever the verdict: a table with both sources side by side, both targets separately, and AP50 and AP75. If the gain is at high IoU only, the text says so.
- No added seeds, no changed settings (epochs included), no second evaluation, no further arm on these targets for this question.

## 6. Limits known in advance
- This is development-stage evidence. HZDR and Vv served as targets in the pilot of the method, and S selected the checkpoints of the main study. The settings of the method were fixed before and were never tuned for HZDR as a source, but
  the setups are known. The study stays outside the 17 prespecified comparisons and outside the Holm correction.
- The baseline is partly known: three detectors trained on HZDR for 200 epochs (cross-setup probe, 2026-12) reached AP 62.9, 63.4 and 62.7 on S and 13.0, 11.8 and 13.7 on Vv. No result of HA1 or HK is known.
- Vv is one recording, and the baseline is very low there. Bubbles are smaller than in the source (median 18 against 29 px), and the method does not address scale. Differences on Vv may be small in points or unstable.
- S is synthetic, so transfer to it has no direct practical use; it tests whether the method depends on the direction. Its labels fit loosely, which limits AP at high IoU for every arm.
- The sources differ in many ways (real or synthetic, darkness, label fit, density, number of images). A difference between the sources can therefore not be assigned to one of them. A clear gain here would speak against box
  alignment as the full explanation, because the HZDR labels already fit well. A null result would not tell which property matters.
- 22% of the HZDR boxes touch the border or are smaller than 6 px and are never rendered.
- The warmup is set in epochs (3), so it has fewer iterations than in the main study (111 against 366). It is the same for all three arms.
- The YOLOv5 loader uses one fixed data order for all seeds, as in the other arms.
- Precision: over the three probe seeds, the SD of E is 0.3 AP. With paired SDs of 0.5 to 1.0 AP the half-width of the t interval is 0.4 to 0.8 AP.
- Two sources do not support a claim about sources in general.

## 7. Expectation
HK - HA1 between 0 and +1.5 AP, smaller than with the synthetic source (+1.81 on Vv and Hv), and HK - HA0 between +1 and +3 AP. V2 seems most likely. Earlier expectations were wrong twice (arm B and the size on C), so these carry little weight.

## 8. Log
- Checks before freezing: `second_source_eval.py --check` reproduces the stored KB - B result exactly; the evaluation code gives the known AP values of one probe detector (seed 42) on S, Vv and Hv to four decimals; the verdict rule was run
  on seven constructed cases; the rendering was measured on all 290 source images (IoU of label and dark region 0.94 before, 1.00 after) and viewed on three; three epochs of HK with seed 99 ran without error (deleted).
- 2026-12-27 16:43, frozen. No run of the study had been started. sha256 (first 16 hex; this file hashed before this section was added):
  - SECOND_SOURCE_protocol.md: faf379dcd408c8cc
  - data/optaug/hzdr_source.yaml: 989b4f518f68480a
  - data/hyps/hyp.scratch-low.yaml: baa1d0ea7c5dac21
  - models/yolov5s.yaml: d17de90c1a69a54d
  - train.py: 8ad946d6b7be5756
  - utils/optaug.py: 1c3bbc6c29561d95
  - utils/dataloaders.py: 25168644b5b6a31b
  - ablations/run_second_source.sh: 68709e63b1b666c1
  - ablations/second_source_eval.py: 749ef40fcf77e1c6
  - ablations/boxfit_render_eval.py: 00da3b31b3ee420f
  - ablations/boxfit_eval.py: 1822d91a83f16a0d
  - ablations/polarity_eval.py: 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py: a757ca384975edac
  - ablations/final_physaug_eval.py: bc2f187d25d416a5
  - HZDR images/train, 290 files concatenated in name order: f88bb77e9263d929
  - HZDR labels/train, 290 files concatenated in name order: d1ad7f03b3089c4b
  - HZDR images/val, 84 files concatenated in name order: 1a5089b4362b97d3
  - HZDR labels/val, 84 files concatenated in name order: 03f3c24fc2560f62
- 2026-12-27 16:44 to 2026-12-28 13:44: all 24 runs finished in the first attempt, 330 epochs each, no crash. The settings of the runs differ only in the seed and the arm. One run (HA0, seed 1) logged an undefined validation loss in
  epoch 5 only; its training losses, later values and saved weights are finite, and it was kept. Before the evaluation all frozen hashes were checked and unchanged.
- 2026-12-28 13:51, **single evaluation done. Verdict V1: both primary contrasts supported.** The question is closed.
  - HK - HA1 on E: +4.01 AP (t 3.37 to 4.64, bootstrap 3.32 to 4.66), 8/8 seeds. Vv +7.32 (6.18 to 8.46), S +0.69 (0.20 to 1.18).
  - HK - HA0 on E: +8.97 AP (t 8.35 to 9.60, bootstrap 8.17 to 9.81), 8/8 seeds. Vv +16.91 (15.62 to 18.21), S +1.03 (0.63 to 1.44).
  - HA1 - HA0 on E (secondary): +4.97 (4.16 to 5.78).
  - AP50, HK - HA1: Vv +9.67 (7.64 to 11.70), S -0.13 (-0.31 to 0.05). AP75: Vv +8.15 (7.06 to 9.25), S +0.94 (-0.02 to 1.89).
  - Source val Hv: HK - HA1 -0.62 (-0.76 to -0.47), HK - HA0 -1.08 (-1.30 to -0.86).
  - Means: HA0 Vv 13.37, S 64.60; HA1 Vv 22.96, S 64.94; HK Vv 30.28, S 65.63.
- Reading: the expectation (0 to +1.5 and +1 to +3 AP) was too low, wrong for the third time. Nearly all of the gain comes from Vv, one recording with a very low baseline. On S the rendering gains less than 1 AP, at high IoU only.
- Checks after the evaluation, descriptive, from the stored detections, no detector run: `second_source_recheck.py` (own AP, own intervals) agrees with all stored AP values to 0.005 and gives the same contrasts.
  `second_source_curve.py`, prompted by HK returning 945 boxes per frame on Vv against 512 (HA1) and 234 (HA0): with all arms cut to the same number of boxes, HK - HA1 on Vv is +7.40 (6.25 to 8.55); precision at a recall of 0.6
  (IoU 0.5) is 92.9% against 74.4%. The gain is not limited to the low-confidence boxes.
