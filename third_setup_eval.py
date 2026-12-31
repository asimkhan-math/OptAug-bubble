"""Third (unseen) setup G and the dark-fill control K. Protocol: ablations/THIRD_SETUP_preregistration.md (run once).

Usage:  python ablations/third_setup_eval.py --check          # already-scored data only; no detector sees G
        python ablations/third_setup_eval.py --infer A2 P ..  # cache detections of the listed arms (after all K runs)
        python ablations/third_setup_eval.py                  # the single evaluation, from cached detections
"""
import csv
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import stats
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ablations'))
import final_physaug_eval as F  # noqa: E402

G_DIR = F.E.ABRAR
SEEDS = (42, 1, 2, 3, 4, 5, 6, 7)
ARMS = ('A2', 'A0', 'A1', 'P', 'R', 'K')
SESOI, B, FLOOR = 1.0, 1000, 8.0  # AP points; bootstrap replicates; px at 640 scale (secondary endpoint)
IND = ('T1', 'T2')
RESULT = F.OUT / 'third_setup_eval.json'


def g_list():
    return [(G_DIR / 'images/all' / r['file'], int(r['block'])) for r in csv.DictReader(open(G_DIR / 'manifest.csv'))]


def records_sized(arm, s, name, items, sub):
    """F.records for one set, plus a per-threshold ignore flag for bubbles below FLOOR: a detection is ignored if it
    matches a small label, or matches nothing and is small itself; small labels do not count as positives."""
    f = F.OUT / sub / f'{arm}_s{s}.pkl'
    if f.exists():
        return pickle.load(open(f, 'rb'))
    det = F.V5S(str(F.ckpt(arm, s) / 'weights' / 'best.pt'), torch.device('cuda:0'), 640)
    confs, imgs, tps, igs, npos, nbig = [], [], [[] for _ in F.IOUS], [[] for _ in F.IOUS], [], []
    for i, (p, _) in enumerate(items):
        im = cv2.imread(str(p)); h, w = im.shape[:2]; k640 = 640 / max(h, w)
        gt = F.E.load_gt(p, w, h); bx, c = det(im)
        side = lambda b: (np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * k640 < FLOOR) if len(b) else np.zeros(0, bool)
        gs, ds = side(gt), side(bx)
        iou = box_iou(torch.tensor(bx).double(), torch.tensor(gt).double()).numpy() if len(bx) and len(gt) else np.zeros((len(bx), len(gt)))
        confs.append(c); imgs.append(np.full(len(c), i)); npos.append(len(gt)); nbig.append(int((~gs).sum()))
        for k, thr in enumerate(F.IOUS):
            m = np.asarray(F.dl.match(iou, thr)) if iou.size else np.full(len(c), -1)
            tps[k].append(m >= 0)
            igs[k].append(np.where(m >= 0, gs[np.maximum(m, 0)] if len(gs) else False, ds))
    c, g = np.concatenate(confs), np.concatenate(imgs); o = np.argsort(-c, kind='stable')
    R = {name: {'img': g[o], 'tp': np.stack([np.concatenate(x)[o] for x in tps]), 'npos': np.array(npos),
                'ig': np.stack([np.concatenate(x)[o].astype(bool) for x in igs]), 'nbig': np.array(nbig)}}
    del det; torch.cuda.empty_cache()
    f.parent.mkdir(parents=True, exist_ok=True); pickle.dump(R, open(f, 'wb'))
    return R


def ap_floor(rec):
    out = []
    for k in range(len(F.IOUS)):
        t = rec['tp'][k][~rec['ig'][k]]; tp = np.cumsum(t)
        out.append(F.dl.compute_ap_coco(tp / max(rec['nbig'].sum(), 1), tp / np.arange(1, len(t) + 1))[0] if len(t) else 0.0)
    return float(np.mean(out))


def ap50(rec):
    return float(F.dl.compute_ap_coco(np.cumsum(rec['tp'][0]) / rec['npos'].sum(), np.cumsum(rec['tp'][0]) / np.arange(1, rec['tp'].shape[1] + 1))[0])


def draws(blocks, targets):
    rng = np.random.default_rng(0)  # same stream as F.hier_boot
    return [(rng.choice(list(SEEDS), len(SEEDS), replace=True), {t: F.block_weights(blocks[t], rng) for t in targets}) for _ in range(B)]


def boot_one(job):
    arm, s, sub, targets, blocks = job
    rec = pickle.load(open(F.OUT / sub / f'{arm}_s{s}.pkl', 'rb'))
    return np.array([np.mean([F.ap_w(rec[t], W[t]) for t in targets]) if s in ss else np.nan for ss, W in draws(blocks, targets)])


def boot_all(arms, sub, targets, blocks):
    jobs = [(a, s, sub, targets, blocks) for a in arms for s in SEEDS]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 6))) as ex:
        return {(j[0], j[1]): e for j, e in zip(jobs, ex.map(boot_one, jobs))}, [ss for ss, _ in draws(blocks, targets)]


def contrast(ap, bE, picks, b):
    d = np.array([100 * (ap['A2', s] - ap[b, s]) for s in SEEDS]); m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1); t = [m - q * se, m + q * se]
    bt = np.percentile([100 * np.mean([bE['A2', s][i] - bE[b, s][i] for s in ss]) for i, ss in enumerate(picks)], [2.5, 97.5])
    lab = 'supported' if m >= SESOI and t[0] > 0 and bt[0] > 0 else 'positive, below 1.0' if t[0] > 0 and bt[0] > 0 else \
        'reversed' if t[1] < 0 and bt[1] < 0 else 'inconclusive'
    return {'d': [round(float(x), 2) for x in d], 'mean': round(float(m), 2), 'ci95_t': [round(float(x), 2) for x in t],
            'ci95_boot_seed_x_block': [round(float(x), 2) for x in bt], 'label': lab}


def check():
    sets = F.target_lists(); ref = json.load(open(F.OUT / 'final_physaug_eval.json'))
    for t in ('Vv', 'Hv'):
        r = records_sized('A2', 42, t, sets[t], f'records_thirdcheck_{t}')[t]
        got = round(F.ap_w(r), 4); print(t, got, ref['AP']['A2_s42'][t], 'AP>=8px', round(ap_floor(r), 4), 'small labels', int(r['npos'].sum() - r['nbig'].sum()))
        assert got == ref['AP']['A2_s42'][t]
        r0 = dict(r, ig=np.zeros_like(r['ig']), nbig=r['npos']); assert abs(ap_floor(r0) - F.ap_w(r)) < 1e-9
    blocks = {t: np.array([b for _, b in sets[t]]) for t in IND}
    bE, picks = boot_all(('A2', 'P'), 'records', IND, blocks)
    ap = {(a, s): np.mean([F.ap_w(pickle.load(open(F.OUT / f'records/{a}_s{s}.pkl', 'rb'))[t]) for t in IND]) for a in ('A2', 'P') for s in SEEDS}
    c = contrast(ap, bE, picks, 'P'); print(c); k = next(k for k in ref if k.endswith('A2-P'))
    assert c['mean'] == ref[k]['mean'] and c['ci95_t'] == ref[k]['ci95_t'] and np.allclose(c['ci95_boot_seed_x_block'], ref[k]['ci95_boot_seed_x_block'], atol=0.011)
    g = g_list(); n = 0
    for p, _ in g[::40]:
        h, w = cv2.imread(str(p)).shape[:2]; b = F.E.load_gt(p, w, h); n += len(b); assert len(b) and (b >= -0.5).all() and (b[:, 2] <= w + .5).all() and (b[:, 3] <= h + .5).all()
    print('G images', len(g), 'blocks', len({b for _, b in g}), 'sampled boxes ok', n, '\ncheck passed')


def gate():
    assert all(F.done(a, s) for a in ARMS for s in SEEDS), 'all 48 runs must be finished before G is evaluated'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'


def infer(arms):
    gate(); sets, cache = F.target_lists(), {}
    for a in arms:
        for s in SEEDS:
            records_sized(a, s, 'G', g_list(), 'records_G')
            if a == 'K':
                F.records('K', s, sets, cache)
            print('cached', a, s, flush=True)


def main():
    gate(); g = g_list(); sets = F.target_lists()
    rG = {(a, s): pickle.load(open(F.OUT / f'records_G/{a}_s{s}.pkl', 'rb'))['G'] for a in ARMS for s in SEEDS}
    rI = {(a, s): pickle.load(open(F.OUT / f'records/{a}_s{s}.pkl', 'rb')) for a in ARMS for s in SEEDS}
    tab = {k: {'G': F.ap_w(rG[k]), 'G_ge8px': ap_floor(rG[k]), 'G_AP50': ap50(rG[k]), **{t: F.ap_w(rI[k][t]) for t in ('T1', 'T2', 'S')}} for k in rG}
    for v in tab.values():
        v['E_ind'] = (v['T1'] + v['T2']) / 2
    keys = list(next(iter(tab.values())))
    res = {'mean_sd_x100': {a: {k: [round(100 * float(f([tab[a, s][k] for s in SEEDS])), 2) for f in (np.mean, lambda x: np.std(x, ddof=1))] for k in keys} for a in ARMS},
           'AP': {f'{a}_s{s}': {k: round(x, 4) for k, x in v.items()} for (a, s), v in tab.items()}}
    bE, picks = boot_all(ARMS, 'records_G', ('G',), {'G': np.array([b for _, b in g])})
    H3 = {b: contrast({k: v['G'] for k, v in tab.items()}, bE, picks, b) for b in ('A0', 'A1', 'P', 'R', 'K')}
    bE, picks = boot_all(('A2', 'K'), 'records', IND, {t: np.array([b for _, b in sets[t]]) for t in IND})
    H4 = contrast({k: v['E_ind'] for k, v in tab.items()}, bE, picks, 'K')
    res['G: A2 minus'] = H3; res['E_ind: A2-K'] = H4
    res['per_set_mean_diff'] = {b: {k: round(100 * float(np.mean([tab['A2', s][k] - tab[b, s][k] for s in SEEDS])), 2) for k in keys} for b in ARMS[1:]}
    res['H3 unseen setup'] = all(H3[b]['label'] == 'supported' for b in ('A0', 'A1', 'P', 'R'))
    res['H4 beyond dark fill'] = H4['label'] == 'supported'
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else infer(sys.argv[2:]) if '--infer' in sys.argv else main()
