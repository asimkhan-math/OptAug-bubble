"""R5: appearance statistics and measured radial profiles (images and labels only, no detector).
Usage: python ablations/revision_appearance.py [SET ..]   (named sets only are measured again; the others are kept)"""
import json, sys
import cv2, numpy as np
import final_physaug_eval as F, third_setup_eval as Z, bubblebench_eval as C
ROOT = F.ROOT; EDGE = np.linspace(0, 1.3, 27); MID = (EDGE[1:] + EDGE[:-1]) / 2; NIMG = 150


def main():
    ss = F.target_lists(); src = [(p.strip(), 0) for p in open(ROOT / 'data/optaug/stills_train.txt') if p.strip()]
    sets = {'Source': src, 'T1': ss['T1'], 'T2': ss['T2'], 'G': Z.g_list(), 'C': C.c_list()}; res = {}
    if sys.argv[1:]:
        res = {k: v for k, v in json.load(open(F.OUT / 'revision_appearance.json')).items() if k != 'rho'}; sets = {k: sets[k] for k in sys.argv[1:]}
    from pathlib import Path
    for name, items in sets.items():
        nb, size, asp, bgl, noise, prof, cen, per, wid, shp = [], [], [], [], [], [], [], [], [], {}
        for j, (p, _) in enumerate(items):
            pick = j in set(np.linspace(0, len(items) - 1, min(NIMG, len(items))).astype(int)) if j == 0 else j in P
            if j == 0: P = set(np.linspace(0, len(items) - 1, min(NIMG, len(items))).astype(int).tolist())
            if j not in P: continue
            im = cv2.imread(str(p), 0).astype(np.float32); h, w = im.shape; shp[f'{w}x{h}'] = shp.get(f'{w}x{h}', 0) + 1; k = 640 / max(w, h)
            g = F.E.load_gt(Path(p), w, h); nb.append(len(g))
            if not len(g): continue
            bw, bh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]; size += list(np.sqrt(bw * bh) * k); inn = (g[:, 0] > 2) & (g[:, 1] > 2) & (g[:, 2] < w - 2) & (g[:, 3] < h - 2); asp += list((bw / bh)[inn])
            occ = np.zeros((h, w), np.int16)
            for x1, y1, x2, y2 in g: occ[max(int(y1) - 2, 0):int(y2) + 3, max(int(x1) - 2, 0):int(x2) + 3] += 1
            free = occ == 0; bgl.append(np.median(im[free])) if free.any() else None
            L = cv2.filter2D(im, -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)); noise.append(1.4826 * np.median(np.abs(L[free])) / 6)
            for (x1, y1, x2, y2), a, b, ok in zip(g, bw / 2, bh / 2, inn):
                if not ok or min(a, b) < 5: continue
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; X0, X1, Y0, Y1 = int(max(cx - 1.7 * a, 0)), int(min(cx + 1.7 * a + 1, w)), int(max(cy - 1.7 * b, 0)), int(min(cy + 1.7 * b + 1, h))
                yy, xx = np.mgrid[Y0:Y1, X0:X1] + .5; rho = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2); I = im[Y0:Y1, X0:X1]; o = occ[Y0:Y1, X0:X1]
                if (o[rho < 1.1] > 1).any(): continue  # isolated bubbles only
                r = (rho > 1.3) & (rho < 1.7) & (o == 0)
                if r.sum() < 20: continue
                t = I / max(np.median(I[r]), 1); q = np.digitize(rho.ravel(), EDGE) - 1; ok2 = q < 26; c = np.bincount(q[ok2], minlength=26); pr = np.bincount(q[ok2], t.ravel()[ok2], minlength=26) / np.maximum(c, 1); pr[c == 0] = np.nan
                prof.append(pr); cen.append(np.nanmean(pr[MID < .3])); z = pr.copy(); z[(MID < .5) | (MID > 1.1)] = np.nan; m = np.nanargmin(z); per.append(z[m])
                lo = hi = m; half = (1 + pr[m]) / 2
                while lo > 0 and not pr[lo - 1] > half: lo -= 1
                while hi < 25 and not pr[hi + 1] > half: hi += 1
                wid.append(EDGE[hi + 1] - EDGE[lo])
        q = lambda v: [round(float(x), 3) for x in np.nanpercentile(v, [50, 10, 90])]
        res[name] = {'sizes': shp, 'images': len(nb), 'boxes per image': q(nb), 'box size @640': q(size), 'w/h': q(asp), 'background': q(bgl), 'noise sd': q(noise), 'n profiles': len(prof),
                     'center T': q(cen), 'periphery T': q(per), 'dark width': q(wid), 'share dark width>=0.9': float(np.mean(np.array(wid) >= .9)), 'profile': [np.nanpercentile(prof, p, 0).round(3).tolist() for p in (25, 50, 75)]}
        print(name, {k: v for k, v in res[name].items() if k != 'profile'}); print('  med', np.array(res[name]['profile'][1])[::2])
    json.dump({'rho': MID.tolist(), **res}, open(F.OUT / 'revision_appearance.json', 'w'), indent=1)


main()
