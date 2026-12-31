# Setup C (BubbleBench): log and result

Protocol: `BUBBLEBENCH_protocol.md` (frozen, unchanged). Entries here were written after the freeze.

- 2026-12-26: inference with the 40 existing weights (K, A0, A1, A2, P; seeds 42 and 1 to 7), no failures. The hash check of all
  frozen files passed before inference and again before scoring.
- 2026-12-26: evaluation run once. `ablation_runs_final/eval/bubblebench_eval.json`, sha256 9044d39ec5c0d0f3.

## Result (rule of section 5 applied as written)
AP on setup C (mean, SD, n = 8): K 58.04 (0.73), A2 56.39 (1.04), A1 40.76 (1.83), P 35.73 (2.66), A0 28.33 (2.36).

| Contrast | Mean | 95% t | 95% bootstrap | Across 8 recordings, 95% t | Label |
|---|---|---|---|---|---|
| K - A0 (primary) | +29.71 | 27.42 to 32.00 | 27.53 to 31.74 | 27.34 to 30.72 | supported |
| K - A1 (primary) | +17.28 | 15.55 to 19.02 | 15.57 to 18.89 | 15.32 to 18.45 | supported |
| K - P (secondary) | +22.32 | 20.11 to 24.53 | 20.42 to 24.17 | 20.10 to 23.48 | supported |
| A2 - A1 (secondary) | +15.63 | 14.50 to 16.75 | 14.54 to 16.66 | 14.50 to 16.38 | supported |
| K - A2 (secondary) | +1.66 | 0.58 to 2.73 | 0.70 to 2.56 | 0.70 to 2.19 | supported |

- **H5 holds.** Both primary contrasts are positive for every seed and in every recording.
- Secondary 2 (detections on unlabeled dark regions ignored): K - A0 +29.97, K - A1 +17.37. The missing labels do not explain
  the gain.
- K - A1 by size: small +15.54, medium +17.69, large +14.97.
- K - A2: +1.66 overall, but -1.42 for large bubbles (all 8 seeds). On E_ind the same difference was close to zero (-0.18), so K
  is not shown to be better than A2 in general.
- Bubble count error, confidence chosen on the source stills: K -5.8%, A2 -16.5%, A1 -38.4%, A0 -58.2%. Tuned on setup C:
  K -7.5%, A2 -12.3%, A1 -18.9%, A0 -30.1%.
- The expectation (section 7) was partly wrong: K also gains on small bubbles here, and the gains are far larger than on T1, T2
  and G. On two images viewed after scoring, A0 misses many dark bubbles and boxes some clusters as one object.

## Checks after scoring
- An independent scorer, written from the COCO definition and reading the published JSON labels, gives the same AP and AP50 for
  all 40 models (largest difference 0.0002 on the 0 to 1 scale).
- The limit of 1000 detections per image is reached in some images for every arm; it is the same for all arms.

Limits that go with the result: one facility, eight recordings, incomplete labels, bubbles almost entirely dark as in the rendering
of K. Setup C is closed: no second evaluation and no further arm.

## Descriptive additions after the evaluation (2026-12-26, no detector was run)
- `bubblebench_precision.py`: precision, recall and F1 at the confidence chosen on the source stills, from the stored detections. K 88.8 / 83.5 / 86.0,
  A2 91.8 / 76.6 / 83.4, A1 91.6 / 56.3 / 69.6, A0 90.8 / 37.9 / 53.4. Added because a good total count can hide false detections.
- `revision_appearance.py C`: appearance of the images from images and labels. Median intensity at the bubble center 0.13 of the background; the source
  stills have 1.02. Setup C has no bright core.
