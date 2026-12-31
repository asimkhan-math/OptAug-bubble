# Does the gain hold for a second detector? Faster R-CNN

Pre-registered 2026-12-24, before any run of the study arms. Approved by the PI on 2026-12-24. All YOLOv5s results are known;
the paper so far rests on one detector trained from scratch. The method is frozen, and the result is reported whatever it is.

## 1. Question
H7: does the flat dark fill (K, the version recommended in the paper) improve accuracy on real images for a detector of a
different type, over both the standard training (A0) and the generic imaging augmentation (A1)?

## 2. Detector
Faster R-CNN with ResNet-50 and FPN (torchvision 0.20.1), fine-tuned from the public COCO weights
(`fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`, sha256 prefix verified). It differs from YOLOv5s in type (two stages), backbone, loss,
anchors and initialization. The last point also tests whether COCO pretraining makes the augmentation unnecessary.
Chosen for this contrast and because it fits the 6 GB GPU. No other detector was tried on this question before the freeze.
Settings: torchvision defaults (three trainable backbone stages, frozen batch normalization, default anchors), new two-class head,
640 x 640 input, batch 4, SGD, learning rate 0.005 (0.02 per 16 images scaled to 4), momentum 0.9, weight decay 1e-4, 500 warmup
iterations, 24 epochs with a factor 0.1 at 2/3 and 11/12 of training, mixed precision, last checkpoint. No tuning.

## 3. Arms and runs
A0 (`OPTAUG` empty), A1 (`generic`), K (`fill`); seeds 42 and 1 to 7; 24 runs, `ablations/run_frcnn.sh`.
The images come from the YOLOv5 training loader, with the same mosaic, affine, hook, color jitter and flip as in the earlier study
and the same 976 source images. Unlike there, the seed also sets the data order and the stream of the standard augmentation,
which are the same for the three arms at a given seed. A crashed run is restarted from scratch with identical settings and logged.
A2, P, R, M and PASTA are not trained with this detector.

## 4. Endpoint and data
COCO AP50-95, inference at 640 on the long side, confidence 0.001, NMS IoU 0.6, at most 1000 detections, as before.
Two primary contrasts, K - A0 and K - A1, on E_ind, the mean AP of T1 and T2, paired by seed (n = 8), each with a 95% paired t
interval and a 95% seed x block bootstrap interval (B = 1000, RNG seed 0). Secondary, no decision weight: A1 - A0; T1, T2, S, Vv and Hv
separately. T1 and T2 have been scored for all YOLOv5s arms and are not untouched data; no Faster R-CNN result exists on them.
**The locked test splits and setup G stay closed and are never scored with this detector.**
No target image is scored until all 24 runs have finished. Before that, only training logs are checked.

## 5. Rule
Label of each contrast (first that applies): supported (mean >= 1.0 AP and all lower bounds > 0); reversed (mean <= -1.0 and all
upper bounds < 0); equivalent (both intervals inside (-1.0, +1.0)); inconclusive (anything else).
H7 is supported if and only if both contrasts are supported. Because both are required, no correction for two tests is needed.

## 6. Consequences, fixed now
- H7 supported: the paper may say that the gain holds for a second detector of a different type, on T1 and T2.
- K - A0 supported, K - A1 not: the paper says that the complete augmentation helps Faster R-CNN, but that the gain of the rendering step
  itself was not shown for it. This appears in the abstract and the limitations.
- Anything else: the paper says in the abstract that the gain was shown for YOLOv5s and did not carry over to a pretrained Faster R-CNN
  under this protocol. Claims that the method is independent of the detector are removed.
- If the mean of a supported contrast is below zero on one of the two targets, this is stated with the claim.
- No added seeds, no changed settings, no third detector after an unfavorable result, no second evaluation.

## 7. Limits known in advance
- Two setups only, both used during development; nothing is learned about G with this detector.
- Type and initialization change together, so a difference from the YOLOv5s result cannot be assigned to one of them.
- Default anchors start at 32 px, which is large for the smallest bubbles; absolute AP may be low on T1. This affects all arms.

## 8. Expectation
K - A0 between +1 and +4 AP, K - A1 between 0 and +2.5 AP. Pretraining on real photographs may reduce the gain, so failure on K - A1 is a
realistic outcome.

## 9. Schedule check before the freeze (source data only)
One A0 and one K run with seed 100, which is not in the study, scored every four epochs on the stills validation set only. Criterion, written
before the results: 24 epochs are kept if the source AP changes by less than 0.5 AP from epoch 20 to 24 in both runs; otherwise
36 epochs. If A0 stays below 60 AP on the source (YOLOv5s: 73), the setup is treated as faulty and is repaired on source data only.

## 10. Log
- 2026-12-24 23:51: schedule check complete, source validation AP after epochs 4/8/12/16/20/24: A0 72.61/70.20/72.40/72.73/73.30/73.30, K 72.03/71.70/72.70/72.88/73.22/73.26. Change from epoch 20 to 24: 0.00 and 0.04 AP, below 0.5 in both; A0 above 60. **24 epochs kept.** No real target image was scored. Measured time about 37 min per run.
- Scoring script check passed: frozen YOLOv5s A2 - M reproduced (mean 1.33, t [0.90, 1.76], bootstrap [0.93, 1.71]).
- Frozen before the first study run, sha256 (first 16 hex); the protocol hash is that of sections 1-9 before this log was added (copy in ablations/frozen/SECOND_DETECTOR_preregistration_frozen.md):
  - ablations/SECOND_DETECTOR_preregistration.md 9feb109ba926bf88
  - ablations/frcnn_train.py 69ea0e00b8209d9a
  - ablations/frcnn_eval.py 7399ac9e8f5a17ae
  - ablations/run_frcnn.sh 8bae38772abb83b0
  - utils/optaug.py 0b70f42b9a0d8c96
  - utils/dataloaders.py 25168644b5b6a31b
  - ablations/polarity_eval.py 0f6bb1a5ce578df1
  - ablations/third_setup_eval.py a757ca384975edac
  - ablations/final_physaug_eval.py bc2f187d25d416a5
  - data/optaug/stills_train.txt 666fcd1096dd90f2
  - data/optaug/stills_val.txt 84dfb1051c2bf107

## 11. Result (scored once, 2026-12-25 14:37 to 15:09; CLOSED)
All 24 runs finished on the first attempt; all hashes of section 10 matched before scoring. Result file `ablation_runs_final/eval/frcnn_eval.json`
(sha256 68c1fbae2817741c), log `ablation_runs_frcnn_eval.log`.

| | T1 | T2 | E_ind | S | Vv | Hv |
|---|---|---|---|---|---|---|
| A0 | 30.06 (0.25) | 66.45 (0.23) | 48.26 (0.17) | 73.28 | 29.30 | 66.14 |
| A1 | 32.04 (0.63) | 66.26 (0.27) | 49.15 (0.38) | 73.25 | 30.22 | 65.93 |
| K | 31.76 (0.27) | 69.40 (0.15) | 50.58 (0.12) | 73.31 | 29.60 | 69.16 |

- K - A0: +2.32, t [2.15, 2.49], bootstrap [1.95, 2.70], 8/8 seeds: **supported** (T1 +1.70, T2 +2.95).
- K - A1: +1.43, t [1.12, 1.74], bootstrap [1.09, 1.76], 8/8 seeds: **supported** (T1 -0.28, T2 +3.14).
- A1 - A0 (secondary): +0.89, t [0.61, 1.18], bootstrap [0.55, 1.28].
- **H7 supported.** By section 6 the claim must state that K - A1 has a negative mean on T1: the gain of the rendering step comes from T2 alone.
- Not planned, for context: the Faster R-CNN baseline (48.26) is above the best YOLOv5s arm (47.33) on E_ind.
No second evaluation, no added seeds, no third detector.
