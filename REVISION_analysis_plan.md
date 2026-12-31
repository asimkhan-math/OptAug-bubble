# Additional analyses for the revision (review comments of 2026-12-25)
Written 2026-12-25 before any of these numbers were computed. All analyses are post hoc and **descriptive**: no decision rule, no change to
method, claims of "supported", or earlier numbers. No training. **G and the test splits stay closed**: no detector is run on them again.
Whatever comes out is reported.

R1. Strata on T1 and T2 (YOLOv5s A0, A1, K, A2; 8 seeds each; same weights, inference and matching as before; overall AP must reproduce the stored value).
- Size: sqrt(box area) at 640 inference scale: small < 16 px, medium 16-32 px, large >= 32 px.
- Overlap: largest share of a box covered by another labeled box: isolated 0, light (0, 0.3), heavy >= 0.3.
- Border: box within 2 px of the image border, or not.
- Metrics: AP50-95 per size class (labels outside the class and detections matched to them are ignored, as are unmatched detections outside the class);
  recall at IoU 0.5 for every class at the confidence that maximizes F1 of that model on that set (IoU 0.5); mean IoU of the matched boxes per size class.
- Differences K - A0, K - A1 (and A2 - A1), seed-paired mean with 95% t interval.
R2. Bootstrap on T1/T2 with 10,000 instead of 1,000 draws, all contrasts of the paper on E; again with 100-frame video blocks instead of 20. The pre-registered
  intervals (1,000 draws, 20 frames) stay the primary ones.
R3. Rendering geometry: share of rendered bubbles whose soft support extends beyond the replaced region, and the size of the clipped attenuation, on training images.
R4. Backlight estimate: closing scale 0.8, 1.2, 1.6 x largest box side. Training images after mosaic have no ground truth, so a known background is used:
  (a) original stills: canvas gray level is known outside the boxes; error of the estimate inside the boxes; (b) our video: per-pixel temporal maximum/median
  is not bubble-free everywhere, so not used. No retraining.
R5. Appearance statistics of source, T1, T2 and G (images and labels only, no detector): resolution, boxes per image, box size at 640, aspect ratio,
  background level, contrast at the periphery and in the center relative to the local background, dark rim width, background noise.
