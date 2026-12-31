# Third setup and dark-fill control

Pre-registered 2026-12-23, before any K run and before any detector was applied to setup G. Approved by the PI on
2026-12-23. This is a test of the paper's claim, not a change to the method: OPTAUG (A2) is frozen, and whatever this
study shows is reported in the paper.

## 1. Questions
- H3: does OPTAUG beat every comparator on an imaging setup that played no part in its development?
- H4: is the gain on the earlier targets more than what filling the bubbles with a dark level gives? Kim and Park (2021)
  trained on images whose bubbles were filled black, and HZDR bubbles are dark filled discs.

## 2. Setup G
Abrar and Liu 2026, Zenodo 10.5281/zenodo.24124953, CC BY 4.0, Dataset.zip (md5 6949635899576fc2e3e512e0bfbc0b03, matches
the record). Only the Experimental part is used: 1,200 images, 16,373 bubbles, vertical 5 x 2 mm channel, backlit, Photron
SA4, another laboratory. The semi-organic and synthetic parts are not used. Conversion: `ablations/convert_abrar.py`.
- Boxes are the published ones. 126 mask-only annotations (iscrowd = 1, 11 images) are single bubbles by area ratio and by
  eye, and are kept as ordinary objects.
- Bootstrap blocks: 15 recording groups found from the static marks on the channel window (sizes 305, 255, 140, 112, 80,
  63, 63, 60, 37, 23, 20, 20, 20, 1, 1). File order does not follow recordings, so index blocks are not used.
- No overlap with our training stills (highest thumbnail correlation 0.54).
- Seen before freezing: about 30 images with their labels, for the label check. No detector has been run on G.
- Known weakness: small dark specks are labeled inconsistently; 1,346 labels (8.2%) are under 8 px at 640 scale. See the
  secondary endpoint.

## 3. Arms
A2, A0, A1, P, R: the existing checkpoints, seeds 42 and 1 to 7. New arm K (`OPTAUG=fill`): identical to A2, including every
random draw, but without the bright core, so each rendered bubble is a uniform disc at the sampled rim level U(0.03, 0.5).
This is a matched version of black filling, not a copy of Kim and Park's setup (pure black, Mask R-CNN). Eight runs,
`ablations/run_fill_control.sh`, training command identical to all other arms. Crash rule as in
FINAL_PHYSAUG_preregistration.md.

## 4. Endpoints
COCO AP50-95 (101-point), inference at 640, confidence 0.001, NMS IoU 0.6, max 1000 detections.
- H3 primary: AP on G. H4 primary: E_ind = mean AP of T1 and T2 (K is new on these sets; the other arms were scored on
  them before, so the A2 values are already known).
- Secondary, no decision weight: AP on G ignoring bubbles under 8 px at 640 scale; AP50 on G; T1, T2 and S separately;
  A2 - K on G.
- The locked test splits stay closed.

## 5. Rule
Each contrast A2 - X is paired by seed (n = 8), with a 95% paired t interval and a 95% percentile interval from the seed x
block bootstrap (B = 1000, RNG seed 0). Labels:
- supported: mean >= 1.0 AP and both lower bounds > 0;
- positive, below 1.0: both lower bounds > 0, mean < 1.0;
- reversed: both upper bounds < 0;
- inconclusive: anything else.

H3 holds only if A2 - A0, A2 - A1, A2 - P and A2 - R are all supported on G (all must pass, so no multiplicity
correction is needed). H4 holds if A2 - K is supported on E_ind.

## 6. Consequences, fixed now
- H3 holds: the paper may claim generalization to an unseen setup.
- H3 fails: the claim stays limited to the two development setups; each contrast on G is reported with its label.
- H4 holds: the bright core predicted by the optics matters beyond dark filling.
- H4 fails: the paper says that dark filling explains a comparable part of the gain, and the optics claim is reduced to
  what A2 - R supports.
- No added seeds, no changed settings, no second evaluation on G.

## 7. Expectation
G bubbles have thick dark rims and small bright cores, which corresponds to small acceptance angles in our model, while the
training stills have thin rims and wide cores. A gain is therefore plausible. It could still be small, because isolated
high-contrast bubbles may already be easy for the baseline.

## 8. Log
- 2026-12-23: checks before freezing. Generic, bubble, ring and physaug modes are pixel-identical to the previous
  `utils/optaug.py` (max difference 0, 25 images, same draws); K differs from A2 only inside the boxes. The evaluation script
  reproduces A2 seed 42 on Vv and Hv and the frozen A2 - P intervals, and refuses to score G until all K runs exist.
- 2026-12-23 10:58, frozen before the first K run. sha256 (first 16 hex; this file hashed before this entry):
  - THIRD_SETUP_preregistration.md: 9b77880e783e0595
  - optaug.py: 2a109ab5e81b1d88
  - dataloaders.py: 25168644b5b6a31b
  - third_setup_eval.py: a757ca384975edac
  - final_physaug_eval.py: bc2f187d25d416a5
  - run_fill_control.sh: d269607669900270
  - convert_abrar.py: 885e26798079b5f5
  - manifest.csv: 7e19ea57f7e93d30
  - G labels, concatenated in name order: 6728f437535cc9a4
- 2026-12-23 11:52: F_K_s1 attempt 1 stopped during startup with a CUDA out-of-memory error, before the first training step (no checkpoint written). Low free Windows commit memory is the likely cause. Restarted from scratch with identical settings under the crash rule.
- 2026-12-23 18:08: all eight K runs finished (100 epochs each). Before evaluation, the hashes of the scripts, manifest and G labels were rechecked and match the freeze.
- 2026-12-23, evaluation run once. Output `ablation_runs_final/eval/third_setup_eval.json` (sha256 0dc6ae7342fd6b62...).

## 9. Result (rules of section 5 applied as written)
AP on G (mean, SD, n = 8): A2 74.49 (0.33), K 74.39 (0.40), A1 70.73 (0.25), P 69.53 (0.47), A0 69.36 (0.34), R 68.55 (1.54).

| Contrast | Mean | 95% t | 95% bootstrap | Label |
|---|---|---|---|---|
| G: A2 - A0 | +5.13 | 4.73 to 5.52 | 4.06 to 6.42 | supported |
| G: A2 - A1 | +3.76 | 3.47 to 4.05 | 2.76 to 4.88 | supported |
| G: A2 - P | +4.95 | 4.53 to 5.38 | 4.02 to 6.06 | supported |
| G: A2 - R | +5.94 | 4.77 to 7.11 | 4.66 to 7.30 | supported |
| E_ind: A2 - K | +0.18 | -0.21 to 0.58 | -0.19 to 0.53 | inconclusive |
| G: A2 - K (secondary) | +0.10 | -0.31 to 0.50 | -0.46 to 0.49 | inconclusive |

- **H3 holds.** The paper may claim generalization to an unseen setup.
- **H4 fails.** Dark filling explains a comparable part of the gain; the optics claim is reduced to what A2 - R supports. All
  four A2 - K intervals lie within +/-1.0 AP, the effect of interest, so a relevant benefit of the bright core is excluded
  on these sets. Reading the intervals this way was not pre-registered.
