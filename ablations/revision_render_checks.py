"""R3 (support clipped by the replaced region) and R4 (closing scale) of ablations/REVISION_analysis_plan.md."""
import json, sys
import cv2, numpy as np, yaml
import final_physaug_eval as F
from utils import optaug as O
ROOT = F.ROOT; FAC = (0.8, 1.2, 1.6)


def backlight(g, side, f):  # as in optaug.bubble, with a free factor
    h, w = g.shape; k = int(min(f * side.max(), max(h, w))) // 4 * 2 + 1
    small = cv2.resize(g, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(k // 4 * 2 + 1, 3),) * 2))
    return cv2.GaussianBlur(cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)


def inside(b, shape, pad=0):
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2 in b: m[max(int(y1) - pad, 0):int(np.ceil(y2)) + 1 + pad, max(int(x1) - pad, 0):int(np.ceil(x2)) + 1 + pad] = True
    return m


res = {}; paths = [p.strip() for p in open(ROOT / 'data/optaug/stills_train.txt') if p.strip()]; P = [paths[i] for i in np.linspace(0, 975, 300).astype(int)]
from pathlib import Path
err = {f: [] for f in FAC}; cover = []; spread = []
for p in P:
    g = cv2.imread(p, 0).astype(np.float32); h, w = g.shape; b = F.E.load_gt(Path(p), w, h)
    if not len(b): continue
    m, far = inside(b, g.shape), ~inside(b, g.shape, 6)
    if far.mean() < .05: continue
    lev = np.median(g[far]); spread.append(np.percentile(np.abs(g[far] - lev), 90) / lev); side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]); cover.append(side.max() / w)
    for f in FAC: e = (backlight(g, side, f)[m] - lev) / lev; err[f].append((np.mean(e), np.mean(np.abs(e)), np.mean(np.abs(e) > .1)))
q = lambda v: [round(100 * float(x), 2) for x in (np.mean(v), *np.percentile(v, [50, 90]))]
res['R4a stills'] = {'images': len(cover), 'canvas p90 dev %': q(spread), 'largest box / width %': q(cover), **{str(f): {k: q(np.array(err[f])[:, i]) for i, k in enumerate(('signed %', 'abs %', 'share of pixels off by >10%'))} for f in FAC}}
# training images after mosaic and affine, captured at the hook
import os, random; os.environ['OPTAUG'] = 'generic'; cap = []; O.apply = lambda img, boxes, mode=None: (cap.append((img.copy(), np.array(boxes, float))), img)[1]
from utils.dataloaders import LoadImagesAndLabels
ds = LoadImagesAndLabels(str(ROOT / 'data/optaug/stills_train.txt'), 640, 8, augment=True, hyp=yaml.safe_load(open(ROOT / 'data/hyps/hyp.scratch-low.yaml', encoding='utf-8')), stride=32)
random.seed(0); np.random.seed(0)
for i in np.linspace(0, len(ds) - 1, 200).astype(int): ds[i]
rng = np.random.default_rng(0); clip, rad, D, drop, tot, sm, bd = [], [], {f: [] for f in FAC}, 0, 0, 0, 0; big = []
for im, b in cap:
    if not len(b): continue
    g = im[..., 0].astype(np.float32); h, w = g.shape; bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]; small = np.minimum(bw, bh) < 6
    ok = ~small & (b[:, 0] > 1) & (b[:, 1] > 1) & (b[:, 2] < w - 2) & (b[:, 3] < h - 2); tot += len(b); sm += small.sum(); bd += (~ok & ~small).sum()
    if not ok.any(): continue
    side = np.maximum(bw, bh); big.append(side.max() / w); B = {f: backlight(g, side, f) for f in FAC}; m = inside(b[ok], g.shape)
    for f in FAC: D[f].append(np.mean(np.abs(B[f][m] - B[1.2][m])) / 255)
    L = rng.uniform(.03, .5)
    for x1, y1, x2, y2 in b[ok]:
        ax, ay = (x2 - x1) / 2, (y2 - y1) / 2; r = (ax + ay) / 2; wp = max(rng.uniform(0, .15) * r, .5) / r
        lost = 0
        for a in (ax, ay):  # along an axis the replaced region ends 2-3 px outside the box
            d = np.arange(0, wp * a + 1, .25); o = 1 - O._smoothstep(1 - wp, 1 + wp, 1 + d / a); lost = max(lost, ((1 - (1 - O._smoothstep(2., 3., d))) * o * (1 - L)).max())
        clip.append(lost); rad.append(r)
clip, rad = np.array(clip), np.array(rad)
res['R3 clipping'] = {'bubbles': len(clip), 'share with support beyond region (>0.1% of backlight)': float((clip > .001).mean()), 'share >1%': float((clip > .01).mean()), 'share >5%': float((clip > .05).mean()), 'median, p95, max lost attenuation %': [round(100 * float(x), 2) for x in (np.median(clip), np.percentile(clip, 95), clip.max())]}
res['R4b mosaic'] = {'images': len(big), 'largest box / width %': q(big), **{f'{f} vs 1.2, mean abs diff in boxes, % of 255': q(D[f]) for f in FAC}}
res['not rendered (training images after mosaic)'] = {'boxes': tot, 'narrower than 6 px %': round(100 * sm / tot, 2), 'touching the border %': round(100 * bd / tot, 2)}
json.dump(res, open(F.OUT / 'revision_render_checks.json', 'w'), indent=1); print(json.dumps(res, indent=1))
