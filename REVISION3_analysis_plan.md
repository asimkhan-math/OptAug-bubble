# Additional analyses for the review of 2026-12-27
Written 2026-12-27 before any of these numbers were computed. Post hoc and **descriptive**: no decision rule, no training, no detector run, no change to the
method or to earlier numbers. All accuracy values come from the stored evaluation records. The sets stay closed; nothing is selected with these numbers.
Whatever comes out is reported, including results against the method.

Q1. AP at IoU 0.50 and 0.75 for every YOLOv5s pipeline and set with stored records (T1, T2, Vt, Ht, G, C) and for Faster R-CNN (T1, T2), with paired 95% t
    intervals for K - A0, K - A1, K0 - A0 and, on the held-out splits, A2 - A0 and A2 - A1. Question: is the gain detection or localization?
Q2. Residual contrast of the flat rendering. Eq. (3) keeps a fraction alpha ~ U(0, 0.3) of the original image, so the fill is not strictly uniform. Center and
    periphery intensity of isolated bubbles, measured as in revision_appearance.py on source stills: original, K rendering as used, K rendering with alpha = 0.
Q3. Fit of the source labels. IoU between the label box and the tight box of the dark region (half level between background and the darkest part of the rim) of
    isolated bubbles: original stills, the same stills after the K rendering, and the real sets. Question: does the rendering also make edges agree better with the
    boxes? This can support or weaken the alternative explanation "label alignment"; it cannot prove it.
