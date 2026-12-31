# Setup C (BubbleBench): the recommended flat version on a new real setup

Prespecified 2026-12-26, before any detector was applied to setup C. This is a test of the paper's claim, not a change to
the method. All weights already exist; nothing is trained. The result is reported in the paper whatever it shows.

## 1. Question
H5: does the recommended flat version (K, `OPTAUG=fill`) beat the baseline (A0) and the generic augmentation (A1) on an
imaging setup that played no part in its development? On setup G, K was scored only as a control, and its gains over A0 and
A1 there were secondary results. Here K is the prespecified primary arm.

## 2. Setup C
Cai et al. 2025, Flow Meas. Instrum., doi 10.1016/j.flowmeasinst.2025.102907; github.com/tangao1112/BubbleBench, commit
c6bd595a2e93c9058d8de5b6534463b66831c2ff, MIT license. File hashes: `SOURCE.txt` in the data folder.
- Used: the experimental part, all 100 images (the authors' 80 train and 20 validation images; we train on none of them),
  1008 x 1008, 13,066 boxes. Microbubbles from a Venturi generator, collimated green LED behind the flow, high-speed camera.
- Not used: the simulated part (it is made with BubGAN, to which our training stills may be related).
- Boxes are the published ones. Median box side 16.8 px at 640 scale; 8.5% of the boxes have a short side under 8 px.
- Blocks: the 8 recordings given by the file-name prefix (16, 11, 25, 13, 10, 10, 5, 10 images). Images of one recording are
  not independent, and some are only a few frames apart, so the recording is the resampling unit.
- No overlap with our stills and video (5,691 images, highest thumbnail correlation 0.79; that pair was viewed and shows
  different scenes).
- Seen before freezing: about 12 images with labels, for the label check. No detector has been run on setup C.

Known weaknesses, found before any detector was run:
- The labels are not complete. An automatic check finds 447 dark regions without a label (3.4% of the number of labels),
  mostly merged clusters. A detector that finds these bubbles is charged with false positives. See secondary endpoint 2.
- The bubbles are almost entirely dark, which is close to what K renders. A gain supports transfer to dark-bubble images, not
  to all shadowgraph images.
- Eight recordings from one facility. A percentile bootstrap over 8 blocks tends to be too narrow, so the interval across
  recordings is reported next to it.

## 3. Arms
Existing weights, seeds 42 and 1 to 7. Primary: K, A0, A1. Secondary: A2, P. R, K0, M, PASTA, OA-Mix and Faster R-CNN are not
scored on setup C, because those questions were closed by their own protocols.

## 4. Endpoints
COCO AP50-95 (101-point), inference at 640, confidence 0.001, NMS IoU 0.6, max 1000 detections.
- Primary: AP on setup C with all published labels.
- Secondary, no decision weight:
  1. AP ignoring bubbles whose short side is under 8 px at 640 scale; AP50; AP for small, medium and large bubbles
     (square root of box area under 16, 16 to 32, and 32 px or more at 640 scale).
  2. AP ignoring unmatched detections with at least half of their box on an unlabeled dark region.
  3. K - A2, K - P and A2 - A1.
  4. The mean difference per recording, with a 95% t interval across the 8 recordings.
  5. Relative count and size errors for K, A0, A1 and A2 at the confidence chosen on the source validation stills, and, stated
     separately, at the confidence tuned on setup C.
- The locked test splits and setup G stay closed.

## 5. Rule
Each contrast is paired by seed (n = 8), with a 95% paired t interval and a 95% percentile interval from the seed x recording
bootstrap (B = 1000, RNG seed 0). Labels:
- supported: mean >= 1.0 AP and both lower bounds > 0;
- positive, below 1.0: both lower bounds > 0, mean < 1.0;
- reversed: both upper bounds < 0;
- inconclusive: anything else.

H5 holds only if K - A0 and K - A1 are both supported. Both must pass, so no multiplicity correction is needed within H5.

## 6. Consequences, fixed now
- H5 holds: the paper may state that the recommended version improves on the baseline and on generic augmentation on a second
  setup not used in development, with the dark-bubble limit of section 2.
- H5 fails: the paper reports each contrast with its label, and the claim for K stays at its present level.
- If the interval across recordings (secondary 4) includes zero while H5 holds, the paper says so in the same sentence.
- If secondary 2 changes the sign of a primary contrast, both values are reported together.
- No second evaluation, no changed settings, no added seeds, no further arm on setup C.

## 7. Expectation
A gain over A0 is expected, since the bubbles are dark and well separated from the background. The size of K - A1 is
uncertain: many bubbles are small, which was the weak point of K on our video, and high-contrast dark bubbles may already be
easy for the baseline. Unlabeled clusters may cost K more than A0.

## 8. Log
- 2026-12-26: checks before freezing. The script reproduces A2 seed 42 on Hv, its AP without bubbles under 8 px, and the frozen
  A2 - P interval. The complete scoring path was run on simulated detections (jittered labels), not on detector output.
- 2026-12-26: frozen. Hashes in `ablations/BUBBLEBENCH_freeze.json` (this file is hashed as it stood with this entry); the
  evaluation refuses to run if any of them has changed. For later log entries, see `BUBBLEBENCH_log.md`.
