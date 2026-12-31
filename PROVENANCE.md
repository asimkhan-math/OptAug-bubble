# Provenance

## Released files and the hashes in the protocols

The protocols list the first 16 hexadecimal digits of SHA-256 for the files that were frozen. These files are released byte-identical:

| File | SHA-256 (first 16) |
|---|---|
| `utils/optaug.py` | `7fad669b80442085` |
| `utils/oamix.py` | `570e25a636d6dfe3` |
| `utils/dataloaders.py` | `25168644b5b6a31b` |
| `ablations/test_locked_eval.py` | `5b524ae1b198f813` |
| `ablations/polarity_eval.py` | `0f6bb1a5ce578df1` |
| `ablations/pasta_eval.py` | `786aee6a7956837f` |
| `ablations/frcnn_eval.py` | `7399ac9e8f5a17ae` |
| `ablations/frcnn_train.py` | `69ea0e00b8209d9a` |
| `ablations/baseline_seeds_eval.py` | `2c0f0ce1001ea200` |
| `ablations/convert_abrar.py` | `885e26798079b5f5` |
| `ablations/run_final_physaug.sh` | `5e14a3054d2fc423` |
| `ablations/run_baseline_seeds.sh` | `6bfb1e49e44fa5b2` |
| `ablations/run_fill_control.sh` | `d269607669900270` |
| `ablations/run_polarity.sh` | `92be9282aeaa258f` |
| `ablations/run_pasta.sh` | `bb92dc44043bdf22` |
| `ablations/run_frcnn.sh` | `8bae38772abb83b0` |
| `ablations/render_only_eval.py` | `d9167c40d0fa0844` |
| `ablations/run_render_only.sh` | `d33da9e7bbf108a4` |
| `ablations/oamix_eval.py` | `27e3cfd39c00cdfb` |
| `ablations/run_oamix.sh` | `0d1c0184a8dc1ea6` |
| `ablations/boxfit_eval.py` | `1822d91a83f16a0d` |
| `ablations/run_boxfit.sh` | `f6a48ef18efe50d0` |
| `ablations/boxfit_labels.py` | `d0ead1d6e284362d` |
| `data/optaug/boxfit.yaml` | `b439854dc61c51d9` |
| `ablations/boxfit_render_eval.py` | `00da3b31b3ee420f` |
| `ablations/run_boxfit_render.sh` | `5e44210df4aa9c98` |
| `ablations/second_source_eval.py` | `749ef40fcf77e1c6` |
| `ablations/run_second_source.sh` | `68709e63b1b666c1` |
| `ablations/render_choices_eval.py` | `b274a11c45e44ae8` |
| `ablations/run_render_choices.sh` | `980068abf75b91b7` |
| `ablations/dfine_train.py` | `4a35ee18a6f1c4eb` |
| `ablations/dfine_eval.py` | `b291c264583ee125` |
| `ablations/run_dfine.sh` | `a7db7dac7fae83f2` |
| `ablations/BUBBLEBENCH_protocol.md` | `91dd12657f4d0e32` |
| `ablations/convert_bubblebench.py` | `338aa8e711e827b5` |

These files had to be edited, because they contained paths of the computer used in the study or imported development scripts with unrelated experiments. The
calculations are unchanged.

| File | Hash in the study | Released hash | Change |
|---|---|---|---|
| `ablations/final_physaug_eval.py` | `bc2f187d25d416a5` | `1699db964015de63` | imports from `evalcore`; dataset paths |
| `ablations/third_setup_eval.py` | `a757ca384975edac` | `9fcb83e9ae2a7c2b` | dataset path |
| `ablations/bubblebench_eval.py` | `9148db18db0191f7` | `f8039069797bfceb` | dataset path; comparison with the frozen hashes removed, because several of those files were edited for the release |
| `ablations/BUBBLEBENCH_freeze.json` | `67453dc63f544e3b` | `2ba71cc8e717d69b` | dataset paths; the hashes are those of the study |
| `ablations/pilot_optaug_eval.py` | `276cd4c980bff93d` | `ee736e90262906c4` | imports from `evalcore`; dataset paths |
| `ablations/paper_figs.py` | `7001b3557086c561` | `d1f5d937fd9a52b7` | dataset and output paths; line endings |
| `ablations/probe_crossdomain.py` | `0f128dfe7b93e949` | `84cd4d41c4973cac` | imports from `evalcore`, class `V5S` moved there; dataset paths |
| `ablations/regroup_split.py` | `4426c6b9539bf86f` | `86be98c74ceb9790` | example paths in the docstring |
| `data/optaug/stills_train.txt` | `666fcd1096dd90f2` | `a2d7ab43c56e7519` | absolute paths made relative; same images, same order |
| `data/optaug/stills_val.txt` | `84dfb1051c2bf107` | `e871f72347d81563` | absolute paths made relative; same images, same order |
| `data/optaug/hzdr_source.yaml` | `989b4f518f68480a` | `ce0d0673b79fcaad` | dataset path |

- `data/optaug/boxfit_train.txt` and the corrected labels are not included, because the labels belong to the source set. `boxfit_labels.py --write` creates them from the source images and labels.
- `ablations/dfine_freeze.py`, named in `MODERN_DETECTOR_protocol.md`, is not included. It compared the frozen hashes with the files of the study computer, some of which were edited for the release.
- `ablations/evalcore.py` is new. It collects the functions that the evaluation used from four development scripts (`eval_all.py`, `diag_loss_budget.py`,
  `probe_crossdomain.py`, `deir_eval.py`). `ablations/verify_release.py` and `tests/` are also new.
- `ablations/frozen/` holds the earlier versions of `utils/optaug.py`, named by their hash. The current file adds the five modes `fill_notrace`,
  `fill_black`, `fill_rect`, `fill_wide` and `fill_all`, and only the arms KNT, KBL, KRE, KWI and KAL were trained with it. The version before it, `optaug_1c3bbc6c29561d95.py`, had added the mode `oamix`. Both steps were checked to give identical pixels for the eight modes `generic`, `bubble`, `ring`, `fill`, `mix`, `fillonly`, `physaug` and `pasta` (K0 was trained with `optaug_e95fc32afe369ce2.py`). `optaug_pilot.py` is the version of the pilot. The version with
  hash `925b6852d5104cfe` (final comparison) was not kept as a separate file; the protocols record that its outputs for the released modes equal those of the later versions.
- The hash that a protocol lists for itself belongs to the text before the log entry that contains it, so it differs from the hash of the released file.
- `train.py`, `models/yolo.py` and `utils/loss.py` were extended in the development copy by experiments that were switched off in all runs of this study. The release contains the original v7.0 files.
- `ablations/paper_figs.py` and `ablations/paper_figs_rev.py` were updated on 2026-12-31, after all analyses: larger text and a new layout of the figures. The plotted data are unchanged.
- Training logs are not included, because they contain local paths. `opt.yaml`, `hyp.yaml` and `results.csv` of all 160 YOLOv5s runs are included.

## Checks of the release

Done on 2026-12-25 with the files of this release:

- All YOLOv5 files except the three listed in `NOTICE` have the Git blob hash of the v7.0 tag.
- One epoch of baseline training (seed 42) with the release and with the development copy gave identical metrics and identical weights.
- The release scores the checkpoints A2 and P (seed 42) on the validation sets Vv and Hv exactly as in the study (`test_locked_eval.py --check`).
- `polarity_eval.py --check` reproduces the stored contrast A2 - K on T1 and T2 with its bootstrap interval exactly (about 6 minutes with 6 processes).
- `verify_release.py` (repeated on 2026-12-31 with the arms B and KB, the second source, the settings of the rendering and D-FINE-S): 403 stored contrasts agree with their seed differences, and 2,184 AP values recomputed from the evaluation records agree with the
  result files. No detector was run again on setup G or on the held-out splits.
- In the archive `weights_yolov5s.zip`, a local path was removed from the metadata of the three `H_B0` checkpoints; their weights are unchanged.
