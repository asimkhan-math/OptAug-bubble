"""Q2 and Q3 of REVISION3_analysis_plan.md: residual contrast of the flat rendering and fit of the label boxes (images and labels only)."""
import json, os
from pathlib import Path
import cv2, numpy as np
import final_physaug_eval as F, third_setup_eval as Z, bubblebench_eval as C
from utils import optaug as O
ROOT = F.ROOT; EDGE = np.linspace(0, 1.3, 27); MID = (EDGE[1:] + EDGE[:-1]) / 2; NIMG = 150


def measure(im, g):
    """Per isolated inner bubble: center, periphery (relative to local background), IoU of the label with the tight box of the dark region."""
    h, w = im.shape; out = []; bw, bh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]; occ = np.zeros((h, w), np.int16)
    for x1, y1, x2, y2 in g: occ[max(int(y1) - 2, 0):int(y2) + 3, max(int(x1) - 2, 0):int(x2) + 3] += 1
    for (x1, y1, x2, y2), a, b in zip(g, bw / 2, bh / 2):
        if x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2 or min(a, b) < 5: continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; X0, X1, Y0, Y1 = int(max(cx - 1.7 * a, 0)), int(min(cx + 1.7 * a + 1, w)), int(max(cy - 1.7 * b, 0)), int(min(cy + 1.7 * b + 1, h))
        yy, xx = np.mgrid[Y0:Y1, X0:X1] + .5; rho = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2); o = occ[Y0:Y1, X0:X1]
        if (o[rho < 1.1] > 1).any(): continue
        r = (rho > 1.3) & (rho < 1.7) & (o == 0)
        if r.sum() < 20: continue
        t = im[Y0:Y1, X0:X1] / max(np.median(im[Y0:Y1, X0:X1][r]), 1)
        pr = np.array([t[(rho >= lo) & (rho < hi)].mean() if ((rho >= lo) & (rho < hi)).any() else np.nan for lo, hi in zip(EDGE[:-1], EDGE[1:])])
        cen = np.nanmean(pr[MID < .3]); z = pr.copy(); z[(MID < .5) | (MID > 1.1)] = np.nan; per = np.nanmin(z)
        m = ((t < (1 + per) / 2) & (rho < 1.45)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m); iou = ratio = np.nan
        if n > 1 and per < .9:
            k = 1 + st[1:, 4].argmax(); bx = [X0 + st[k, 0], Y0 + st[k, 1], X0 + st[k, 0] + st[k, 2], Y0 + st[k, 1] + st[k, 3]]
            iw, ih = min(x2, bx[2]) - max(x1, bx[0]), min(y2, bx[3]) - max(y1, bx[1]); I = max(iw, 0) * max(ih, 0); iou = I / (4 * a * b + st[k, 2] * st[k, 3] - I); ratio = np.sqrt(st[k, 2] * st[k, 3] / (4 * a * b))
        out.append((cen, per, iou, ratio))
    return out


def main():
    ss = F.target_lists(); src = [(p.strip(), 0) for p in open(ROOT / 'data/optaug/stills_train.txt') if p.strip()]
    sets = {'source': src, 'source, K as used': src, 'source, K with alpha 0': src, 'T1': ss['T1'], 'T2': ss['T2'], 'G': Z.g_list(), 'C': C.c_list()}; res = {}
    q = lambda v: [round(float(x), 3) for x in np.nanpercentile(v, [50, 10, 90])]
    for name, items in sets.items():
        n = 400 if name.startswith('source') else NIMG; M = []
        for j in np.linspace(0, len(items) - 1, min(n, len(items))).astype(int):
            p = str(items[j][0]); im = cv2.imread(p); h, w = im.shape[:2]; g = F.E.load_gt(Path(p), w, h)
            if not len(g): continue
            if ', K' in name: im = O.bubble(im, g, np.random.default_rng(int(j)), alpha=0.0 if 'alpha' in name else None, profile='fill')
            M += [(*x, j) for x in measure(im[..., 0].astype(np.float32) if name.startswith('source') else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), g)]
        M = np.array(M); d = M[:, 0] - M[:, 1]
        res[name] = {'bubbles': len(M), 'center': q(M[:, 0]), 'periphery': q(M[:, 1]), 'center minus periphery': q(d), 'share center minus periphery > 0.1': round(float((d > .1).mean()), 3),
                     'IoU label vs dark region': q(M[:, 2]), 'size of dark region / label': q(M[:, 3]), 'share IoU < 0.75': round(float(np.mean(M[:, 2][~np.isnan(M[:, 2])] < .75)), 3), 'share IoU < 0.9': round(float(np.mean(M[:, 2][~np.isnan(M[:, 2])] < .9)), 3), 'n IoU': int((~np.isnan(M[:, 2])).sum())}
        print(name, res[name], flush=True)
    json.dump(res, open(F.OUT / 'revision3_labels.json', 'w'), indent=1)


main()
