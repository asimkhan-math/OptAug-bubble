# OPTAUG: instance-level attenuation augmentation for bubble detection

Code, protocols, split lists and results for the paper *Instance-Level Attenuation Augmentation for Cross-Setup Bubble
Detection in Shadowgraph Images* (manuscript in preparation).

OPTAUG rerenders each labeled bubble of a training image as a region that attenuates the estimated backlight by a randomly
sampled amount. It needs bounding boxes only, no masks and no target images, and leaves the labels and the detector unchanged.

- **Flat profile (`OPTAUG=fill`, arm K): recommended.** Each rendered bubble is a dark ellipse with one sampled level, over a faint trace of the original bubble (up to 30%). Half of the training images are rendered.
- **Core profile (`OPTAUG=bubble`, arm A2): the original variant**, with a bright core sized by a simplified optical argument.
  It was used in the prespecified comparisons with PhysAug and PASTA. The core did not improve accuracy measurably on T1, T2 and G and was 1.7 AP worse on C.

## Main results

AP50-95 (x100), mean of eight seeds, trained on 976 synthetic images and tested on real ones. E is the mean of T1 (our
high-speed video) and T2 (HZDR), two setups that were known during development. G (Abrar and Liu) and C (BubbleBench, Cai et al.) were not used during development and were scored once each.

| Arm | `OPTAUG` | YOLOv5s, E | YOLOv5s, G | YOLOv5s, C | Faster R-CNN, E |
|---|---|---|---|---|---|
| A0 baseline | (empty) | 44.04 | 69.36 | 28.33 | 48.26 |
| A1 generic imaging augmentation | `generic` | 45.19 | 70.73 | 40.76 | 49.15 |
| P PhysAug (port) | `physaug` | 44.33 | 69.53 | 35.73 | |
| PASTA (port) | `pasta` | 45.09 | | | |
| OA-Mix (port, without OA-Loss) | `oamix` | 43.82 | | | |
| R random ring control | `ring` | 44.51 | 68.55 | | |
| M mixed-polarity control | `mix` | 46.00 | | | |
| K0 flat rendering without the generic stage | `fillonly` | 46.45 | | | |
| **K OPTAUG, flat** | `fill` | 47.15 | 74.39 | 58.04 | 50.58 |
| A2 OPTAUG, core | `bubble` | 47.33 | 74.49 | 56.39 | |

**Box-fit control (arm B).** The source labels fit the bubbles loosely. A1 trained with corrected source boxes and unchanged bubbles (`boxfit_labels.py`) reaches 46.18 on the development
images (mean of Vv and Hv), against 46.29 for K, 44.48 for A1 and 43.57 for A0. On the two setups known during development, a better fit of the boxes can therefore explain the gain of K over A1, and
no benefit of the dark fill itself is shown there.

**Rendering on corrected boxes (arm KB).** K trained with the corrected boxes reaches 47.09 on the same images: 0.91 above B (95% interval 0.47 to 1.35) and 0.80 above K (0.47 to 1.12). The gain over B is small, and
its cause is open, because the rendering also aligns boxes that were not corrected. Check the fit of your source labels first; where bubble edges can be measured, correct the boxes and then add the rendering. Neither arm was run on G or C.

**A second training source (arms HA0, HA1, HK).** A0, A1 and K trained on the 290 training images of HZDR instead of the synthetic ones reach 38.98, 43.95 and 47.96 in the mean of Vv (our video) and S (synthetic stills, val).
K gains 4.01 AP over A1 (95% interval 3.37 to 4.64) and 8.97 over A0 (8.35 to 9.60). Nearly all of this comes from the video (7.32 over A1, against 0.69 on S). Both image sets were known during development, and these detectors were not scored on T1, G or C.

**Settings of the rendering.** Five versions of K, each with one changed setting, were scored on the development images (mean of Vv and Hv, eight seeds; K: 46.29, A1: 44.48). Differences to K with 95% t intervals:

| Arm | `OPTAUG` | Change | AP50-95 | Minus K |
|---|---|---|---|---|
| KNT | `fill_notrace` | no trace of the original bubble | 45.44 | -0.85 (-1.28 to -0.42) |
| KBL | `fill_black` | black fill, no trace | 45.09 | -1.20 (-1.84 to -0.56) |
| KRE | `fill_rect` | whole box instead of the ellipse | 45.62 | -0.68 (-1.38 to 0.02) |
| KWI | `fill_wide` | fill level up to 0.9 instead of 0.5 | 45.51 | -0.78 (-1.09 to -0.48) |
| KAL | `fill_all` | every image rendered instead of half | 43.22 | -3.07 (-3.57 to -2.58) |

So keep the settings of `fill`, and do not render every image: KAL is below the generic augmentation A1. For KNT and KBL, a gain over A1 is not shown. None of these versions was run on G or C.

**A pretrained transformer detector (D-FINE-S): gain not shown.** A0, A1 and K trained with D-FINE-S from COCO weights reach 48.73, 50.46 and 50.42 on the development images (mean of Vv and Hv, eight seeds). K minus A0 is 1.69 AP (95% t interval -0.88 to 4.26),
K minus A1 is -0.05 (-2.96 to 2.86); both are inconclusive. Two of the eight seeds converged poorly and are included. In the six others, K minus A0 lies between 0.00 and 0.97 AP. The baseline of this detector is above YOLOv5s with OPTAUG (46.29) on these images, so a stronger detector can help more than the
augmentation. These detectors were not run on T1, T2, G or C.

**Limits.** The gain is not uniform. It is by far the largest on C, whose bubbles are almost entirely dark and thus resemble the rendering; C has 100 images from eight recordings of one facility, and its
labels are incomplete. The gains on E and G are a better guide for other images. On T1 the flat profile has a lower average precision on small bubbles than the baseline. With a
confidence threshold tuned on the target it also finds fewer small, heavily overlapped and border bubbles there; with a threshold from the source data it finds
more of them, at lower precision. Without the generic stage, or with Faster R-CNN, it does not exceed the generic augmentation on T1. The evidence covers four real target setups and
two sources, and all values in the table come from the synthetic one. An empty cell was not evaluated.

OA-Mix is the augmentation half of OA-DG (Lee et al., AAAI 2024). The complete OA-DG, which adds a training loss, was not tested. OA-Mix gains 1.41 AP over the baseline on T2 and
loses 1.84 AP on T1. The ported methods were run with their published settings and were not tuned for bubble images.

## Use it in your own training

The augmentation is one file, [`utils/optaug.py`](utils/optaug.py), and depends on NumPy and OpenCV only (`pasta` also needs SciPy; `oamix` needs
[`utils/oamix.py`](utils/oamix.py) and Pillow).

```python
from utils import optaug
img = optaug.apply(img, boxes, mode='fill')  # img: HxWx3 uint8, gray stored in three channels; boxes: Nx4 pixels, xyxy
```

It assumes backlit images in which bubbles are darker than the background, and it returns a gray image. Apply it after geometric
augmentation. In this repository the hook is in `utils/dataloaders.py` and is selected with an environment variable:

```bash
OPTAUG=fill OPTAUG_SEED=42 python train.py --cfg models/yolov5s.yaml --weights '' --data your_data.yaml \
  --hyp data/hyps/hyp.scratch-low.yaml --epochs 100 --batch-size 8 --imgsz 640 --seed 42
```

## Installation

The study used Windows 11, Python 3.9.13, PyTorch 2.5.1 (CUDA 12.1) and an RTX 3060 laptop GPU with 6 GB. The shell scripts need bash
(Git Bash on Windows). Install PyTorch first, then:

```bash
pip install -r requirements.txt        # or requirements-study.txt for the exact versions
python -m pytest -q tests              # no data needed
python ablations/verify_release.py     # no data or GPU needed
```

**Do not install Albumentations if you want to repeat the study.** YOLOv5 v7.0 applies additional transforms when that package works. In
all runs of the study this step was inactive, because the installed version (2.0.4) is incompatible with v7.0.

## Data

No images are included. Scripts expect the data under `datasets/` and must be started from the repository root.

| Folder | Content | How to obtain it |
|---|---|---|
| `datasets/hzdr` | T2, Hv, Ht | [doi:10.14278/rodare.1487](https://doi.org/10.14278/rodare.1487) (CC BY 4.0), then `python ablations/convert_hzdr.py <extracted> datasets/hzdr` |
| `datasets/abrar` | G | [doi:10.5281/zenodo.24124953](https://doi.org/10.5281/zenodo.24124953) (CC BY 4.0), then `python ablations/convert_abrar.py <extracted> datasets/abrar` |
| `datasets/bubblebench` | C | [BubbleBench](https://github.com/tangao1112/BubbleBench) (MIT), commit `c6bd595`: copy the contents of `Experimental Dataset/coco` to `datasets/bubblebench/raw`, then `python ablations/convert_bubblebench.py datasets/bubblebench`. File hashes: `data/splits/bubblebench_source.txt` |
| `datasets/ours` | source stills (train, val, St) | [BubANN_GAN](https://universe.roboflow.com/university-project-yi5xg/bubann_gan) on Roboflow Universe |
| `datasets/ours` | T1, Vv, Vt | video from the authors' laboratory; not part of this repository |

`datasets/ours` has the layout `images/{train,val,test}`, `labels/{train,val,test}` (YOLO format) and `split_manifest.csv`, a copy of
`data/splits/ours_split_manifest.csv`. The file names of the stills are local names, not those of the Roboflow download. `data/optaug/stills_sha256.csv`
lists the SHA-256 of every training and validation still and of its label file, so that a copy can be matched by content.

`data/splits/` holds the split of every image and the blocks used for the bootstrap (for the video: 20 consecutive frame numbers, `(base - 1) // 20`).

## Weights and records

The trained weights and the evaluation records (matched detections per image) are too large for Git and are not part of this repository.
They are available from the corresponding author on reasonable request, as four archives to be extracted in the repository root.

| Archive | Content |
|---|---|
| `evaluation_records.zip` | matched detections of all runs; enough to recompute the AP values and intervals without images |
| `weights_yolov5s.zip` | 96 YOLOv5s checkpoints of the main study, 24 of the study with HZDR as the source, 40 of the study of the settings, and 6 of the cross-setup probe |
| `weights_faster_rcnn.zip` | 24 Faster R-CNN checkpoints |
| `weights_dfine_s.zip` | 24 D-FINE-S checkpoints (averaged weights) |

The SHA-256 of every file in the archives is in `checksums/`. The records and the YOLOv5 checkpoints are Python pickles. Load them only if you trust the source and the checksum matches.

## Repeat the study

Because the random stream of the augmentation depends on process identifiers, a new training agrees with the paper in distribution, not digit by digit.
The original weights and records (see above) give the exact numbers.

| Study | Protocol (in `ablations/`) | Training | Evaluation |
|---|---|---|---|
| Pilot | `PILOT_OPTAUG_preregistration.md` | `run_optaug_pilot.sh`, `run_optaug_ext.sh` | `pilot_optaug_eval.py` |
| A2 against PhysAug and ring control | `FINAL_PHYSAUG_preregistration.md` | `run_final_physaug.sh`, `run_baseline_seeds.sh` | `final_physaug_eval.py`, `baseline_seeds_eval.py` |
| Held-out splits | `TEST_LOCKED_protocol.md` | | `test_locked_eval.py` |
| Setup G and flat profile | `THIRD_SETUP_preregistration.md` | `run_fill_control.sh` | `third_setup_eval.py` |
| Mixed polarity | `POLARITY_preregistration.md` | `run_polarity.sh` | `polarity_eval.py` |
| PASTA | `PASTA_preregistration.md` | `run_pasta.sh` | `pasta_eval.py` |
| Faster R-CNN | `SECOND_DETECTOR_preregistration.md` | `run_frcnn.sh` | `frcnn_eval.py` |
| Rendering without the generic stage | `RENDER_ONLY_protocol.md` | `run_render_only.sh` | `render_only_eval.py` |
| OA-Mix | `OAMIX_protocol.md` | `run_oamix.sh` | `oamix_eval.py` |
| Setup C with the flat profile as primary method | `BUBBLEBENCH_protocol.md`, `BUBBLEBENCH_log.md`, `BUBBLEBENCH_freeze.json` | | `bubblebench_eval.py`, `bubblebench_precision.py` |
| Box-fit control (corrected source boxes) | `BOXFIT_protocol.md` | `boxfit_labels.py --write`, `run_boxfit.sh` | `boxfit_eval.py` |
| Rendering on corrected source boxes | `BOXFIT_RENDER_protocol.md` | `boxfit_labels.py --write`, `run_boxfit_render.sh` | `boxfit_render_eval.py` |
| Second training source (HZDR) | `SECOND_SOURCE_protocol.md` | `run_second_source.sh` | `second_source_eval.py`, `second_source_table.py`, `second_source_recheck.py`, `second_source_curve.py` |
| Settings of the rendering | `RENDER_CHOICES_protocol.md` | `run_render_choices.sh` | `render_choices_eval.py`, `render_choices_table.py`, `render_choices_recheck.py` |
| D-FINE-S | `MODERN_DETECTOR_protocol.md` | `run_dfine_trial.sh`, `run_dfine.sh` | `dfine_eval.py`, `dfine_table.py` |
| Descriptive analyses | `REVISION_analysis_plan.md`, `REVISION2_analysis_plan.md`, `REVISION3_analysis_plan.md` | | `revision_*.py`, `revision3_*.py` |
| Cross-setup probe | | | `probe_crossdomain.py` |
| Figures | | | `paper_figs.py`, `paper_figs_rev.py` |

D-FINE-S needs the official code and weights, which are not included. Next to the repository folder, create `third_party_dfine/` with a clone of [D-FINE](https://github.com/Peterande/D-FINE) at commit `c09540b2475cc6eff45b1e1322bbb28eea19bb26` in `D-FINE/`
and the authors' file `dfine_s_coco.pth` in `weights/` (SHA-256 starts with `48a6c8cc43eb5718`).

The protocols were frozen locally with file hashes before the runs they describe. They were not deposited in a public registry. They are released unedited,
with their logs, and mention development experiments that are not part of this repository. Scripts that evaluate once refuse to run while their result file
exists; most have a `--check` option that reproduces an earlier stored result. See [PROVENANCE.md](PROVENANCE.md) for what was changed for the release.

## License and citation

GPL-3.0 ([LICENSE](LICENSE)), because the code is derived from YOLOv5 v7.0. Third-party parts are listed in [NOTICE](NOTICE). The datasets have
their own licenses. To cite this work, see [CITATION.cff](CITATION.cff).
