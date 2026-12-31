"""Shared evaluation code: dataset locations, label reading, YOLOv5 inference, matching and COCO AP.

The functions were moved here unchanged from development scripts that also contained unrelated experiments (the protocols
refer to them as eval_all.py, diag_loss_budget.py, probe_crossdomain.py and deir_eval.py). See PROVENANCE.md.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OURS = ROOT / 'datasets/ours'    # source stills and high-speed video, YOLO layout, split_manifest.csv
HZDR = ROOT / 'datasets/hzdr'    # output of convert_hzdr.py
ABRAR = ROOT / 'datasets/abrar'  # output of convert_abrar.py (setup G)
BUBBLEBENCH = ROOT / 'datasets/bubblebench'  # raw/ as downloaded, yolo/ from convert_bubblebench.py (setup C)

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
IOUS = np.linspace(0.5, 0.95, 10)


def list_images(p):
    return sorted(f for f in Path(p).rglob('*') if f.suffix.lower() in IMG_EXT)


def family_map():
    f = OURS / 'split_manifest.csv'
    return {x['new_name']: x['family'] for x in csv.DictReader(open(f))} if f.exists() else {}


def label_path(img):
    s = str(img).replace('\\', '/')
    i = s.rfind('/images/')
    return Path(s[:i] + '/labels/' + s[i + 8:]).with_suffix('.txt')


def load_gt(img, w, h):
    f = label_path(img)
    a = np.loadtxt(f, ndmin=2) if f.exists() and f.stat().st_size else np.zeros((0, 5))
    xywh = a[:, 1:5] * [w, h, w, h]
    return np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1)


class V5S:
    """YOLOv5 checkpoint: BGR image -> boxes (xyxy, original pixels), scores. Confidence 0.001, NMS IoU 0.6, 1000 detections."""

    def __init__(self, w, dev, sz):
        from models.experimental import attempt_load
        self.m = attempt_load(w, device=dev, fuse=True).float().eval()
        self.dev, self.stride, self.sz = dev, int(self.m.stride.max()), sz

    @torch.no_grad()
    def __call__(self, im0):
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes
        im = letterbox(im0, self.sz, stride=self.stride, auto=True)[0][:, :, ::-1].transpose(2, 0, 1)
        im = torch.from_numpy(np.ascontiguousarray(im)).to(self.dev).float()[None] / 255
        out = self.m(im); out = out[0] if isinstance(out, (list, tuple)) else out
        p = non_max_suppression(out[..., :6], 0.001, 0.6, max_det=1000)[0]
        p[:, :4] = scale_boxes(im.shape[2:], p[:, :4], im0.shape)
        return p[:, :4].cpu().numpy(), p[:, 4].cpu().numpy()


def match(iou, thr):
    """Greedy by score (rows sorted by score desc): each pred takes its best unmatched GT with IoU>=thr."""
    gt_used = np.zeros(iou.shape[1], bool)
    m = np.full(iou.shape[0], -1)
    for i in range(iou.shape[0]):
        cand = np.where((iou[i] >= thr) & ~gt_used)[0]
        if len(cand):
            j = cand[iou[i, cand].argmax()]
            m[i], gt_used[j] = j, True
    return m


def compute_ap_coco(recall, precision):
    """pycocotools-style 101-point AP: envelope precision, 0 beyond the max recall reached (no linear tail)."""
    mpre = np.flip(np.maximum.accumulate(np.flip(np.asarray(precision, float))))
    x = np.linspace(0, 1, 101)
    i = np.searchsorted(recall, x, side='left')
    return float(np.where(i < len(mpre), mpre[np.minimum(i, len(mpre) - 1)], 0.0).mean()), None, None


def ap(recs):
    """recs: list of (conf, iou (n,g), _) per image. AP per IoU threshold."""
    row = []
    for thr in IOUS:
        cs, ts, npos = [], [], 0
        for conf, iou, g in recs:
            npos += len(g)
            m = match(iou, thr) if iou.size else np.full(len(conf), -1)
            cs.append(conf), ts.append(m >= 0)
        c, t = np.concatenate(cs), np.concatenate(ts)
        t = t[np.argsort(-c)]
        r, p = np.cumsum(t) / max(npos, 1), np.cumsum(t) / np.arange(1, len(t) + 1)
        row.append(compute_ap_coco(r, p)[0] if len(t) else 0.0)
    return np.array(row)
