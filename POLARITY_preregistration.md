# Does the fill have to be dark? Mixed-polarity control

Pre-registered 2026-12-23, before any M run. Approved by the PI on 2026-12-23. The question arose after all earlier results
were known, from the second novelty check: region-wise random intensity is established in biomedical imaging, and no arm of
this study fills bubbles with levels above the background. This is a test of the paper's wording, not an attempt to improve
the method. OPTAUG is frozen, and the result is reported in the paper whatever it is.

## 1. Question
H5: does restricting the fill to levels darker than the backlight contribute to the gain, or does a fill of either polarity
work as well?

## 2. New arm M (`OPTAUG=mix`)
Identical to the flat dark fill K (transmittance T, rim level U(0.03, 0.5), all other steps), with one change: in half of the
rendered images the contrast is mirrored, T -> 2 - T, so every rendered bubble is brighter than the estimated backlight by the
same relative amount by which K makes it darker. The whole image is then multiplied by the largest gain <= 1 that avoids
clipping. Eight runs, seeds 42 and 1 to 7, `ablations/run_polarity.sh`, training command identical to all other arms. Crash
rule as in FINAL_PHYSAUG_preregistration.md.

A fill with uniformly random grey levels was rejected before any run: the median background of the training stills is 171 of
255, so brighter fills would saturate and differ from dark ones in contrast strength as well as in polarity.

## 3. Endpoint and data
COCO AP50-95 with the settings of the earlier studies. Primary: K - M on E_ind, the mean AP of T1 and T2, paired by seed
(n = 8), with a 95% paired t interval and a 95% seed x block bootstrap interval (B = 1000, RNG seed 0). T1 and T2 have been
scored for all other arms before, so the K values are known; they are no longer untouched data.
Secondary, no decision weight: M - A1 and A2 - M on E_ind; T1, T2, S, Vv and Hv separately.
**The locked test splits and setup G stay closed. M is never scored on them.**

## 4. Rule (first label that applies)
- supported: mean K - M >= 1.0 AP and all lower bounds > 0;
- reversed: mean <= -1.0 AP and all upper bounds < 0;
- equivalent: both intervals lie inside (-1.0, +1.0) AP;
- inconclusive: anything else.

## 5. Consequences, fixed now
- supported: the paper may say that keeping the fill dark contributes to the gain, against a fill of random polarity with the
  same contrast.
- equivalent: the paper says that the fill need not be restricted to dark levels. The claim is reduced to a uniform fill with
  a visible boundary, and title, abstract, introduction and method are changed accordingly.
- reversed: as for equivalent, and M is reported as more accurate on these two targets, without replacing the method.
- inconclusive: the paper reports the estimate and keeps the limitation that the role of darkness is unresolved.
- No added seeds, no changed settings, no second evaluation, no further arm on this question.

## 6. Limits known in advance
- Half of the rendered images in M are still dark fills. "Equivalent" therefore means that mixing polarities does no harm; it
  does not show that bright fills alone would work.
- Mirrored images are also dimmed as a whole (gain about 0.6 to 0.8 in 8 test images), and bubbles that are not rendered (at
  the border or under 6 px) stay dark. A deficit of M could come partly from these side effects.
- All target bubbles are darker than their background, which favors K.

## 7. Expectation
A deficit of M between 0 and 2 AP: half of its rendered images show a polarity that no target contains. If the detector
relies mainly on the outline, the deficit should be near zero.

## 8. Log
- Checks before freezing: the modes generic, bubble, ring, fill and physaug are pixel-identical to the previous
  `utils/optaug.py` (kept as `ablations/frozen/optaug_2a109ab5e81b1d88.py`; 25 images, same draws). Without blending, the median
  contrast of dark and mirrored fills is 131 grey levels in both directions. `polarity_eval.py --check` reproduces the frozen
  A2 - K result exactly.
- 2026-12-23 19:25, frozen before the first M run. sha256 (first 16 hex; this file hashed before this entry):
  - POLARITY_preregistration.md: da4371c480be22fd
  - optaug.py: b4f1c205fabb9f5d
  - dataloaders.py: 25168644b5b6a31b
  - polarity_eval.py: 0f6bb1a5ce578df1
  - third_setup_eval.py: a757ca384975edac
  - final_physaug_eval.py: bc2f187d25d416a5
  - run_polarity.sh: 92be9282aeaa258f
- 2026-12-23 19:25: first M run started (F_M_s42), after the freeze above.
- 2026-12-23 19:41: F_M_s42 attempt 1 stopped in epoch 24 through a bug in the new code, not through the hardware. When every
  rendered bubble lies inside boxes that keep their original pixels, nothing is rendered, and the gain was taken over an
  empty set. The automatic restart was stopped by hand. Only stills val had been scored (by the training loop); no target.
- Correction: the gain is now 255 / max(255, peak over rendered pixels), which is 1 when nothing is rendered. Output is
  pixel-identical to the frozen version wherever that version ran (about 3,200 random cases; it failed on 137 of them), and
  `fill` is unchanged. Arm, rule and endpoints are unchanged. The partial run is kept in `ablation_runs_final/checks/F_M_s42_aborted` and is not
  used; seed 42 restarts from scratch. The first frozen version is `ablations/frozen/optaug_b4f1c205fabb9f5d.py`.
- 2026-12-23 19:44, refrozen before the restart: optaug.py b903b21077989e02; polarity_eval.py 0f6bb1a5ce578df1 and run_polarity.sh 92be9282aeaa258f unchanged.

## 9. Result (scored once, 2026-12-24 03:19; ablation_runs_final/eval/polarity_eval.json, sha256 b516a96780adeead)
All eight M runs completed 100 epochs on attempt 1. All hashes matched the log before scoring.

| Arm (n = 8) | T1 | T2 | E_ind | S | Vv | Hv |
|---|---|---|---|---|---|---|
| K dark fill | 30.68 +/- 0.56 | 63.63 +/- 0.42 | 47.15 +/- 0.38 | 72.87 +/- 0.11 | 29.76 +/- 0.61 | 62.82 +/- 0.37 |
| M mixed fill | 28.95 +/- 0.82 | 63.05 +/- 0.46 | 46.00 +/- 0.51 | 72.95 +/- 0.16 | 27.22 +/- 1.07 | 62.70 +/- 0.36 |

- **Primary, K - M on E_ind: +1.15 AP, t CI [+0.51, +1.80], bootstrap CI [+0.65, +1.70], 8/8 seeds positive. Label: supported.**
- Per target: T1 +1.73, T2 +0.58 (no intervals computed; not part of the rule).
- Secondary, no decision weight: A2 - M +1.33, t [+0.90, +1.76], bootstrap [+0.93, +1.71], 8/8 positive;
  M - A1 +0.81, t [+0.34, +1.28], bootstrap [+0.40, +1.22], 7/8 positive.

Reading: the mean passes the 1.0 AP threshold, but the intervals include smaller effects. M keeps about 40% of the gain of K
over A1 (0.81 of 1.96), so a mixed fill still helps. The deficit may come from the halved share of dark renderings, from a cost
of the bright ones, or from the side effects in section 6; this design cannot separate them. Bright fills alone were not
tested. No further arm on this question (section 5).
