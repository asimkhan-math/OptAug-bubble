# Additional analyses for the second internal review (2026-12-26)
Written 2026-12-26 before any of these numbers were computed. Post hoc and **descriptive**: no decision rule, no training, no change to the method or to
earlier numbers. **G and the held-out splits stay closed.** The boxes on T1 and T2 are the stored predictions of `revision_strata.py`; no detector is run on a
target image. Whatever comes out is reported, including results against the method.

Q1. Bubble counts and sizes on T1 and T2 (YOLOv5s A0, A1, K, A2; 8 seeds each).
- Operating point. Primary: one confidence threshold per model that maximizes F1 at IoU 0.5 on the source stills val S (needs no target labels; inference on S only).
  Secondary: the threshold that maximizes F1 on the target set itself, as in the strata table (uses target labels, so it is optimistic).
- Size: box-equivalent diameter d = sqrt(width x height). All quantities are relative, so the pixel scale cancels. Labels are the reference.
- Quantities, in percent, pooled over the images of a set: (a) error of the total count; (b) mean over images of the absolute count error relative to the labeled count;
  (c) error of the mean diameter; (d) error of the Sauter mean diameter sum(d^3)/sum(d^2); (e) error of sum(d^2), a proxy of interfacial area for spheres;
  (f) Wasserstein-1 distance between the predicted and labeled diameter distributions divided by the labeled mean diameter.
- Signed errors (a, c, d, e) are reported as mean over seeds. Comparisons K - A0 and K - A1 (and A2 - A1) use the absolute value of each error per seed, paired by seed,
  mean with 95% t interval; negative = K is closer to the labels.
- Limits stated in advance: boxes are not contours; errors of several signs can cancel in pooled quantities, hence (b) and (f); T1 is one recording.
Q2. Holm correction over all pre-specified comparisons of the paper (two-sided paired t test of a zero difference on the endpoint of each comparison; 13 comparisons).
Q3. Core size of A2 under its own sampling law: share of the bubble area covered by the core, and share of draws in which the core is narrower than its blur.
