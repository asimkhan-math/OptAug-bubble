"""Corrected source boxes for the box-fit control (BOXFIT_protocol.md). Images and labels of the training stills only.
For an isolated bubble away from the border, the label is replaced by the tight box around its dark region, bounded at half the contrast of the rim
(the measure of revision3_labels.py). All other labels stay as they are. Images are copied unchanged.
Usage: python ablations/boxfit_labels.py [--write]"""
import json, shutil, sys
from pathlib import Path
import cv2, numpy as np
import final_physaug_eval as F
ROOT = F.ROOT; OUT = ROOT / 'data/optaug/boxfit'; EDGE = np.linspace(0, 1.3, 27); MID = (EDGE[1:] + EDGE[:-1]) / 2; LIM = 1.45


def fit(im, g):
    """New boxes and a reason per box: 'fit' or why the label was kept."""
    h, w = im.shape; new = g.copy(); why = []; bw, bh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]; occ = np.zeros((h, w), np.int16)
    for x1, y1, x2, y2 in g: occ[max(int(y1) - 2, 0):int(y2) + 3, max(int(x1) - 2, 0):int(x2) + 3] += 1
    for i, ((x1, y1, x2, y2), a, b) in enumerate(zip(g, bw / 2, bh / 2)):
        if x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2: why.append('border'); continue
        if min(a, b) < 5: why.append('small'); continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; X0, X1, Y0, Y1 = int(max(cx - 1.7 * a, 0)), int(min(cx + 1.7 * a + 1, w)), int(max(cy - 1.7 * b, 0)), int(min(cy + 1.7 * b + 1, h))
        yy, xx = np.mgrid[Y0:Y1, X0:X1] + .5; rho = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2); o = occ[Y0:Y1, X0:X1]
        if (o[rho < 1.1] > 1).any(): why.append('neighbor'); continue
        r = (rho > 1.3) & (rho < 1.7) & (o == 0)
        if r.sum() < 20: why.append('neighbor'); continue
        t = im[Y0:Y1, X0:X1] / max(np.median(im[Y0:Y1, X0:X1][r]), 1)
        pr = np.array([t[(rho >= lo) & (rho < hi)].mean() if ((rho >= lo) & (rho < hi)).any() else np.nan for lo, hi in zip(EDGE[:-1], EDGE[1:])])
        z = pr.copy(); z[(MID < .5) | (MID > 1.1)] = np.nan; per = np.nanmin(z)
        if per >= .9: why.append('faint'); continue
        dark = (t < (1 + per) / 2) & (rho < LIM); n, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        if n < 2: why.append('faint'); continue
        k = 1 + st[1:, 4].argmax(); m = lab == k
        if (m & ((rho > LIM - .08) | (o > 1) | ((o == 1) & (np.maximum(np.abs(xx - cx) / a, np.abs(yy - cy) / b) > 1 + 3 / min(a, b))))).any(): why.append('touches limit or neighbor'); continue
        bx = np.array([X0 + st[k, 0], Y0 + st[k, 1], X0 + st[k, 0] + st[k, 2], Y0 + st[k, 1] + st[k, 3]], float)
        iw, ih = min(x2, bx[2]) - max(x1, bx[0]), min(y2, bx[3]) - max(y1, bx[1]); I = max(iw, 0) * max(ih, 0); iou = I / (4 * a * b + st[k, 2] * st[k, 3] - I)
        if iou < .5: why.append('disagrees (IoU < 0.5)'); continue
        new[i] = bx; why.append('fit')
    return new, why


def iou(p, q):
    I = np.clip(np.minimum(p[:, 2], q[:, 2]) - np.maximum(p[:, 0], q[:, 0]), 0, None) * np.clip(np.minimum(p[:, 3], q[:, 3]) - np.maximum(p[:, 1], q[:, 1]), 0, None)
    A = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); return I / (A(p) + A(q) - I)


if __name__ == '__main__':
    src = [p.strip() for p in open(ROOT / 'data/optaug/stills_train.txt') if p.strip()]; cnt, V, lines = {}, [], []; wr = '--write' in sys.argv
    if wr: (OUT / 'images/train').mkdir(parents=True), (OUT / 'labels/train').mkdir(parents=True)
    for p in src:
        im = cv2.imread(p, 0).astype(np.float32); h, w = im.shape; g = F.E.load_gt(Path(p), w, h); new, why = fit(im, g) if len(g) else (g, [])
        for y in why: cnt[y] = cnt.get(y, 0) + 1
        if len(g): v = np.array(why) == 'fit'; V.append(np.c_[iou(g, new)[v], np.sqrt((new[v, 2] - new[v, 0]) * (new[v, 3] - new[v, 1]) / ((g[v, 2] - g[v, 0]) * (g[v, 3] - g[v, 1])))])
        if wr:
            q = OUT / 'images/train' / Path(p).name; shutil.copyfile(p, q); lines.append(q.as_posix())
            old = Path(p.replace('/images/', '/labels/')).with_suffix('.txt').read_text().splitlines(); old = [l for l in old if l.strip()]; assert len(old) == len(g)
            (OUT / 'labels/train' / (Path(p).stem + '.txt')).write_text('\n'.join(l if y != 'fit' else '0 %.6f %.6f %.6f %.6f' % ((b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for l, b, y in zip(old, new, why)) + ('\n' if old else ''))
    V = np.concatenate(V); n = sum(cnt.values()); q = lambda x: [round(float(z), 3) for z in np.percentile(x, [50, 10, 90])]
    res = {'images': len(src), 'boxes': n, 'reasons': cnt, 'share corrected': round(cnt['fit'] / n, 3), 'IoU old vs corrected': q(V[:, 0]), 'share IoU < 0.9': round(float((V[:, 0] < .9).mean()), 3), 'size corrected / old': q(V[:, 1])}
    print(json.dumps(res, indent=1))
    if wr:
        (ROOT / 'data/optaug/boxfit_train.txt').write_text('\n'.join(lines) + '\n'); json.dump(res, open(OUT / 'summary.json', 'w'), indent=1)
