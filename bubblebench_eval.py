"""Setup C (BubbleBench, real images): the recommended flat version K on a new setup. Protocol: ablations/BUBBLEBENCH_protocol.md.

Usage:  python ablations/bubblebench_eval.py --check          # already-scored data only; no detector sees setup C
        python ablations/bubblebench_eval.py --infer K A0 ..  # cache detections (existing weights, no training)
        python ablations/bubblebench_eval.py                  # the single evaluation, from cached detections
"""
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import stats
from torchvision.ops import box_iou

import polarity_eval as P
import third_setup_eval as Z
from revision_sizes import KEYS, f1_conf, quantities

F, SEEDS, SESOI = Z.F, Z.SEEDS, Z.SESOI
C_DIR = F.E.BUBBLEBENCH / 'yolo'
ARMS = ('K', 'A0', 'A1', 'A2', 'P')
RESULT, FREEZE = F.OUT / 'bubblebench_eval.json', F.ROOT / 'ablations/BUBBLEBENCH_freeze.json'
SIZES = ('small', 'medium', 'large')  # sqrt(box area) at 640 scale: <16, 16-32, >=32 px
COVER = 0.5  # an unmatched detection is ignored (secondary) if this share of its box is unlabeled dark region


def c_list():
    return [(C_DIR / 'images/all' / r['file'], int(r['block'])) for r in csv.DictReader(open(C_DIR / 'manifest.csv'))]


def detect(arm, s, items, sub):
    f = F.OUT / sub / f'{arm}_s{s}_boxes.pkl'
    if f.exists():
        return pickle.load(open(f, 'rb'))
    det = F.V5S(str(F.ckpt(arm, s) / 'weights' / 'best.pt'), torch.device('cuda:0'), 640)
    R = [det(cv2.imread(str(p))) for p, _ in items]
    del det; torch.cuda.empty_cache(); f.parent.mkdir(parents=True, exist_ok=True); pickle.dump(R, open(f, 'wb'))
    return R


def truth(items, masks=True):
    out = []
    for p, _ in items:
        h, w = cv2.imread(str(p), 0).shape
        u = cv2.imread(str(C_DIR / 'unlabeled/all' / f'{p.stem}.png'), 0) if masks else np.zeros((h, w), np.uint8)
        assert u is not None and u.shape == (h, w); out.append((F.E.load_gt(p, w, h), 640 / max(w, h), cv2.integral((u > 0).astype(np.uint8))))
    return out


def cover(b, I):
    """Share of each box that lies on unlabeled dark region (integral image I)."""
    q = np.round(b).astype(int); x = np.clip(q[:, [0, 2]], 0, I.shape[1] - 1); y = np.clip(q[:, [1, 3]], 0, I.shape[0] - 1)
    return (I[y[:, 1], x[:, 1]] - I[y[:, 0], x[:, 1]] - I[y[:, 1], x[:, 0]] + I[y[:, 0], x[:, 0]]) / np.maximum((x[:, 1] - x[:, 0]) * (y[:, 1] - y[:, 0]), 1)


def score(R, GT):
    """F.records-style record for all labels, plus ignore flags: small (< 8 px short side), unlabeled dark, size strata."""
    conf, img, tp, ig, un, cl, npos, nbig, ns = [], [], [], [], [], [], [], [], np.zeros(3, int)
    side = lambda b, k: np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * k < Z.FLOOR
    size = lambda b, k: np.digitize(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) * k, [16, 32])
    for i, ((b, c), (g, k, I)) in enumerate(zip(R, GT)):
        b = np.asarray(b).reshape(-1, 4); iou = box_iou(torch.tensor(b).double(), torch.tensor(g).double()).numpy() if len(b) and len(g) else np.zeros((len(b), len(g)))
        m = np.stack([np.asarray(F.dl.match(iou, t)) if iou.size else np.full(len(c), -1) for t in F.IOUS]).reshape(10, -1)
        j = np.maximum(m, 0); gs, gz = side(g, k), size(g, k); hit = m >= 0
        pick = lambda lab, own: np.where(hit, lab[j] if len(g) else own[None], own[None])
        conf.append(c); img.append(np.full(len(c), i)); tp.append(hit); npos.append(len(g)); nbig.append(int((~gs).sum()))
        ig.append(pick(gs, side(b, k))); un.append(~hit & (cover(b, I) >= COVER)[None]); cl.append(pick(gz, size(b, k))); ns += np.bincount(gz, minlength=3)
    o = np.argsort(-np.concatenate(conf), kind='stable'); cat = lambda x: np.concatenate(x, 1)[:, o]
    return {'img': np.concatenate(img)[o], 'tp': cat(tp), 'npos': np.array(npos), 'ig': cat(ig).astype(bool), 'nbig': np.array(nbig),
            'un': cat(un), 'cl': cat(cl), 'nsize': ns}


def ap_sel(rec, keep, npos):
    out = []
    for k in range(10):
        t = rec['tp'][k][keep[k]]; tp = np.cumsum(t); out.append(F.dl.compute_ap_coco(tp / max(npos, 1), tp / np.arange(1, len(t) + 1))[0] if len(t) else 0.0)
    return float(np.mean(out))


def metrics(rec, blocks):
    n = rec['npos'].sum(); r = {'AP': F.ap_w(rec), 'AP50': Z.ap50(rec), 'AP_ge8px': Z.ap_floor(rec), 'AP_unlabeled_ignored': ap_sel(rec, ~rec['un'], n)}
    r.update({f'AP_{z}': ap_sel(rec, rec['cl'] == j, rec['nsize'][j]) for j, z in enumerate(SIZES)})
    r.update({f'AP_rec{b}': F.ap_w(rec, (blocks == b).astype(float)) for b in np.unique(blocks)})
    return r


def label(c):
    lo, hi = min(c['ci95_t'][0], c['ci95_boot_seed_x_block'][0]), max(c['ci95_t'][1], c['ci95_boot_seed_x_block'][1]); m = c['mean']
    return 'supported' if m >= SESOI and lo > 0 else 'positive, below 1.0' if lo > 0 else 'reversed' if hi < 0 else 'inconclusive'


def contrast(ap, bE, picks, a, b):
    c = P.contrast(ap, bE, picks, a, b); c['label'] = label(c); return c


def t_ci(d):
    d = np.asarray(d, float); q = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return [round(float(x), 2) for x in (d.mean(), d.mean() - q, d.mean() + q)] + [int((d > 0).sum())]


def check():
    sets = F.target_lists(); ref = json.load(open(F.OUT / 'final_physaug_eval.json'))['AP']['A2_s42']; it = sets['Hv']
    GT = truth(it, masks=False); R = detect('A2', 42, it, 'records_bubblecheck_Hv'); rec = score(R, GT); bl = np.array([b for _, b in it]); m = metrics(rec, bl)
    old = Z.records_sized('A2', 42, 'Hv', it, 'records_thirdcheck_Hv')['Hv']; print({k: round(v, 4) for k, v in m.items() if 'rec' not in k})
    assert round(m['AP'], 4) == ref['Hv'] and abs(m['AP_ge8px'] - Z.ap_floor(old)) < 1e-9 and m['AP_unlabeled_ignored'] == m['AP']
    # the secondary mask only removes unmatched detections: a full mask must leave true positives untouched and AP must not drop
    full = [(g, k, cv2.integral(np.ones((I.shape[0] - 1, I.shape[1] - 1), np.uint8))) for g, k, I in GT]; rf = score(R, full)
    assert not (rf['un'] & rf['tp']).any() and rf['un'].sum() > 0 and ap_sel(rf, ~rf['un'], rf['npos'].sum()) >= m['AP']
    I = cv2.integral(np.pad(np.ones((10, 10), np.uint8), ((0, 10), (0, 10)))); assert np.allclose(cover(np.array([[0, 0, 10, 10], [5, 5, 15, 15], [10, 10, 20, 20.]]), I), [1, .25, 0])
    # the frozen A2 - P interval is reproduced through this file's contrast
    bE, picks = P.boot(('A2', 'P'), sets); c = contrast(P.e_ind(P.load(('A2', 'P'))), bE, picks, 'A2', 'P')
    r = json.load(open(F.OUT / 'final_physaug_eval.json')); k = next(k for k in r if k.endswith('A2-P')); print(c)
    assert c['mean'] == r[k]['mean'] and c['ci95_t'] == r[k]['ci95_t'] and np.allclose(c['ci95_boot_seed_x_block'], r[k]['ci95_boot_seed_x_block'], atol=.011)
    mk = lambda m, t, b: {'mean': m, 'ci95_t': t, 'ci95_boot_seed_x_block': b}
    assert [label(mk(*x)) for x in ((2, [1, 3], [.1, 4]), (.5, [.1, .9], [.1, .9]), (2, [1, 3], [-.1, 4]), (-2, [-3, -1], [-4, -.1]))] == ['supported', 'positive, below 1.0', 'inconclusive', 'reversed']
    g = c_list(); G = truth(g); assert len(g) == 100 and sum(len(x[0]) for x in G) == 13066 and len({b for _, b in g}) == 8
    assert all((x[0] >= -.5).all() and (x[0] <= 1008.5).all() for x in G) and all(F.done(a, s) for a in ARMS for s in SEEDS); print('check passed')


def gate():
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    # In the study, the hashes of all files in FREEZE were compared here. Some of these files were edited for the release (PROVENANCE.md).
    lab = b''.join(p.read_bytes() for p in sorted((C_DIR / 'labels/all').glob('*.txt'))); assert hashlib.sha256(lab).hexdigest() == json.load(open(FREEZE))['labels'], 'labels changed'


def main():
    gate(); items = c_list(); bl = np.array([b for _, b in items]); GT = truth(items); gt = [g for g, _, _ in GT]; tab, sizes = {}, {}
    src = json.load(open(F.OUT / 'revision_sizes.json'))['conf_S']
    for a in ARMS:
        for i, s in enumerate(SEEDS):
            f = F.OUT / f'records_C/{a}_s{s}_boxes.pkl'; assert f.exists(), f'{f} missing: run --infer first'
            R = pickle.load(open(f, 'rb')); rec = score(R, GT); tab[a, s] = metrics(rec, bl); pickle.dump({'C': rec}, open(F.OUT / f'records_C/{a}_s{s}.pkl', 'wb'))
            if a in src:
                ct, f1 = f1_conf(R, gt); sizes[a, s] = {'source': quantities(R, gt, src[a][i]), 'target': quantities(R, gt, ct), 'F1_target': 100 * f1}
    keys = list(tab['K', 42]); ap = {k: v['AP'] for k, v in tab.items()}; bE, picks = Z.boot_all(ARMS, 'records_C', ('C',), {'C': bl})
    prim = {b: contrast(ap, bE, picks, 'K', b) for b in ('A0', 'A1')}
    D = lambda a, b, k: np.array([100 * (tab[a, s][k] - tab[b, s][k]) for s in SEEDS]); recs = [k for k in keys if k.startswith('AP_rec')]
    pairs = (('K', 'A0'), ('K', 'A1'), ('K', 'P'), ('K', 'A2'), ('A2', 'A1'))
    res = {'H5 K on a new setup': all(c['label'] == 'supported' for c in prim.values()), 'primary: K minus': prim,
           'secondary contrasts': {f'{a}-{b}': contrast(ap, bE, picks, a, b) for a, b in pairs[2:]},
           'secondary metrics [mean, t lo, t hi, seeds > 0]': {f'{a}-{b}': {k: t_ci(D(a, b, k)) for k in keys if k not in recs and k != 'AP'} for a, b in pairs},
           'across recordings [mean, t lo, t hi, recordings > 0]': {f'{a}-{b}': t_ci([D(a, b, k).mean() for k in recs]) for a, b in pairs},
           'per recording mean difference': {f'{a}-{b}': {k[6:]: round(float(D(a, b, k).mean()), 2) for k in recs} for a, b in pairs},
           'mean_sd_x100': {a: {k: [round(100 * float(f([tab[a, s][k] for s in SEEDS])), 2) for f in (np.mean, lambda x: np.std(x, ddof=1))] for k in keys} for a in ARMS},
           'counts and sizes, % error, mean over seeds': {op: {a: {k: round(float(np.mean([sizes[a, s][op][i] for s in SEEDS])), 2) for i, k in enumerate(KEYS)} for a in ARMS if a in src} for op in ('source', 'target')},
           'AP': {f'{a}_s{s}': {k: round(x, 4) for k, x in v.items()} for (a, s), v in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1, default=float))


if __name__ == '__main__':
    if '--check' in sys.argv:
        check()
    elif '--infer' in sys.argv:
        gate()
        for a in sys.argv[2:]:
            assert a in ARMS
            for s in SEEDS:
                detect(a, s, c_list(), 'records_C'); print('cached', a, s, flush=True)
    else:
        main()
