"""Cross-dataset gap: our-data YOLOv5s (B0 seeds) vs HZDR YOLOv5s (H_B0 seeds), each evaluated on both val sets.

COCO AP (evalcore.compute_ap_coco). Inference image size from env IMGSZ list (default 640); the
in-domain models were trained and selected at 640. Writes ablation_runs_702010/crossdomain/probe_crossdomain.json.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
import evalcore as E  # noqa: E402

dl = E
DATA = {'ours': E.OURS / 'images/val', 'hzdr': E.HZDR / 'images/val'}
MODELS = {f'ours_{s}': ROOT / f'ablation_runs_702010/{s}/weights/best.pt' for s in ('B0', 'B0_s1', 'B0_s2')}
MODELS.update({f'hzdr_{s}': ROOT / f'ablation_runs_hzdr/{s}/weights/best.pt' for s in ('H_B0', 'H_B0_s1', 'H_B0_s2')})
SIZES = [int(s) for s in os.environ.get('IMGSZ', '640').split(',')]
ONLY = os.environ.get('MODELS')
OUT = ROOT / 'ablation_runs_702010/crossdomain/probe_crossdomain.json'


V5S = E.V5S


def main():
    dev = torch.device('cuda:0')
    fam = E.family_map()
    sets = {}
    for d, y in DATA.items():
        sets[d] = []
        for f in E.list_images(y):
            im = cv2.imread(str(f)); h, w = im.shape[:2]
            sets[d].append((f.name, im, E.load_gt(f, w, h)))
    res = json.load(open(OUT)) if OUT.exists() else {}
    for m, w in MODELS.items():
        if ONLY and m not in ONLY.split(','):
            continue
        for sz in SIZES:
            det = V5S(str(w), dev, sz)
            for d, items in sets.items():
                recs = {'all': [], 'video': [], 'independent': []}
                for name, im, G in items:
                    B, S = det(im)
                    iou = box_iou(torch.tensor(B), torch.tensor(G)).numpy() if len(B) and len(G) else np.zeros((len(B), len(G)))
                    r = (S, iou, np.zeros(len(G), int)); recs['all'].append(r)
                    if d == 'ours' and fam.get(name) in recs:
                        recs[fam[name]].append(r)
                row = {}
                for sub, rr in recs.items():
                    if rr:
                        a = dl.ap(rr); row[sub] = {'AP': round(float(a.mean()), 4), 'AP50': round(float(a[0]), 4), 'AP75': round(float(a[5]), 4)}
                res[f'{m}|{d}|{sz}'] = row
                print(f'{m:14s} on {d:4s} @{sz:4d}: AP {row["all"]["AP"]:.4f} AP50 {row["all"]["AP50"]:.4f}'
                      + (f'  (stills {row["independent"]["AP"]:.4f}, video {row["video"]["AP"]:.4f})' if 'video' in row else ''), flush=True)
            del det; torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
