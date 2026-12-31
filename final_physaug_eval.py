"""Final decision experiment: OPTAUG (A2) vs PhysAug (P) vs matched non-physical rings (R).
Protocol: ablations/FINAL_PHYSAUG_preregistration.md. COCO AP50-95, 101-point, inference at 640.

Independent targets (never used to design or select anything in the OPTAUG line):
  T1  our train-split video originals (no _aug copies), 482 frames, frames 1-532; sequence block = 20 frames
  T2  HZDR train split, 290 images; sequence block = the converter's 10-id block
Secondary: S = our stills val (source domain), Vv = our val video, Hv = HZDR val (both used in the pilot).

Usage:  python ablations/final_physaug_eval.py            # evaluate finished runs, write json, apply the rule
        python ablations/final_physaug_eval.py --pilot-variance   # bootstrap inflation from pilot A2/A1 on Vv/Hv
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import stats
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
import evalcore as E  # noqa: E402
from evalcore import V5S  # noqa: E402
dl = E

OURS, HZ = E.OURS, E.HZDR
OUT = ROOT / 'ablation_runs_final' / 'eval'
SEEDS = (42, 1, 2, 3, 4, 5, 6, 7)
SESOI, TOL = 1.0, 1.0  # AP points (section 6)
IOUS = dl.IOUS


def ckpt(arm, s):
    if arm in ('A2', 'A1') and s in (42, 1, 2, 3, 4, 5):
        return ROOT / f'ablation_runs_optaug/O_{arm}_s{s}'
    if arm == 'A0' and s in (42, 1, 2):
        return ROOT / f'ablation_runs_optaug/O_A0_s{s}'
    return ROOT / f'ablation_runs_final/F_{arm}_s{s}'


def done(arm, s):
    d = ckpt(arm, s)
    log = d.parent / 'logs' / f'{d.name}.done'
    return log.exists() and (d / 'weights' / 'best.pt').exists()


def target_lists():
    man = list(csv.DictReader(open(OURS / 'split_manifest.csv', encoding='utf8')))
    t1 = [(OURS / 'images/train' / r['new_name'], (int(r['base']) - 1) // 20) for r in man
          if r['split'] == 'train' and r['family'] == 'video' and '_aug' not in r['old_name']]
    hz = {r['orig_id']: int(r['block']) for r in csv.DictReader(open(HZ / 'split_manifest.csv', encoding='utf8'))}
    t2 = [(f, hz[f.stem.split('_')[1]]) for f in sorted((HZ / 'images/train').glob('*.png'))]
    vv = [(OURS / 'images/val' / r['new_name'], (int(r['base']) - 1) // 20) for r in man
          if r['split'] == 'val' and r['family'] == 'video']
    s = [(OURS / 'images/val' / r['new_name'], i) for i, r in enumerate(
        [r for r in man if r['split'] == 'val' and r['family'] == 'independent'])]
    hv = [(f, hz[f.stem.split('_')[1]]) for f in sorted((HZ / 'images/val').glob('*.png'))]
    return {'T1': t1, 'T2': t2, 'S': s, 'Vv': vv, 'Hv': hv}


def records(arm, s, sets, cache, sub='records'):
    """Per target: for each IoU threshold, detections sorted by confidence with their image index and TP flag."""
    f = OUT / sub / f'{arm}_s{s}.pkl'
    if f.exists():
        return pickle.load(open(f, 'rb'))
    det = V5S(str(ckpt(arm, s) / 'weights' / 'best.pt'), torch.device('cuda:0'), 640)
    R = {}
    for t, items in sets.items():
        confs, imgs, tps, npos = [], [], [[] for _ in IOUS], []
        for i, (p, _) in enumerate(items):
            if p not in cache:
                im = cv2.imread(str(p)); h, w = im.shape[:2]
                cache[p] = (im, E.load_gt(p, w, h))
            im, G = cache[p]
            B, S = det(im)
            iou = box_iou(torch.tensor(B), torch.tensor(G)).numpy() if len(B) and len(G) else np.zeros((len(B), len(G)))
            confs.append(S); imgs.append(np.full(len(S), i)); npos.append(len(G))
            for k, thr in enumerate(IOUS):
                tps[k].append(dl.match(iou, thr) >= 0 if iou.size else np.zeros(len(S), bool))
        c, g = np.concatenate(confs), np.concatenate(imgs)
        o = np.argsort(-c, kind='stable')
        R[t] = {'img': g[o], 'tp': np.stack([np.concatenate(x)[o] for x in tps]), 'npos': np.array(npos)}
    del det; torch.cuda.empty_cache()
    f.parent.mkdir(parents=True, exist_ok=True); pickle.dump(R, open(f, 'wb'))
    return R


def ap_w(rec, w=None):
    """COCO AP50-95 with per-image multiplicities w (bootstrap); w=None is the plain AP."""
    w = np.ones(len(rec['npos'])) if w is None else w
    wd = w[rec['img']]
    npos = float((w * rec['npos']).sum())
    cnt = np.cumsum(wd)
    out = []
    for k in range(len(IOUS)):
        tp = np.cumsum(wd * rec['tp'][k])
        keep = wd > 0
        r, p = tp[keep] / max(npos, 1), tp[keep] / cnt[keep]
        out.append(dl.compute_ap_coco(r, p)[0] if keep.any() else 0.0)
    return float(np.mean(out))


def block_weights(blocks, rng):
    ub = np.unique(blocks)
    pick = rng.choice(ub, len(ub), replace=True)
    cnt = {b: 0 for b in ub}
    for b in pick:
        cnt[b] += 1
    return np.array([cnt[b] for b in blocks], float)


def hier_boot(recA, recB, seeds, blocks, targets, B=1000, rng_seed=0):
    """Mean paired difference of E = mean over targets, resampling seeds and sequence blocks (95% percentile CI)."""
    rng = np.random.default_rng(rng_seed)
    out = []
    for _ in range(B):
        ss = rng.choice(seeds, len(seeds), replace=True)
        W = {t: block_weights(blocks[t], rng) for t in targets}
        d = [np.mean([ap_w(recA[s][t], W[t]) - ap_w(recB[s][t], W[t]) for t in targets]) for s in ss]
        out.append(100 * np.mean(d))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def contrast(name, A, Bm, have, recs, blocks, targets=('T1', 'T2')):
    E_ = lambda arm, s: np.mean([A_[arm][s][t] for t in targets])
    A_ = {a: {s: {t: ap_w(recs[a][s][t]) for t in recs[a][s]} for s in have} for a in (A, Bm)}
    d = np.array([100 * (E_(A, s) - E_(Bm, s)) for s in have])
    n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    ci_t = [m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se] if n > 1 else [None, None]
    per_t = {t: round(100 * np.mean([A_[A][s][t] - A_[Bm][s][t] for s in have]), 2) for t in targets}
    src = round(100 * np.mean([A_[A][s]['S'] - A_[Bm][s]['S'] for s in have]), 2)
    boot = hier_boot({s: recs[A][s] for s in have}, {s: recs[Bm][s] for s in have}, have, blocks, targets) \
        if n >= 2 else [None, None]
    c = {'a_mean_ge_sesoi': m >= SESOI, 'b_t_ci_low_gt0': bool(ci_t[0] is not None and ci_t[0] > 0),
         'c_boot_ci_low_gt0': bool(boot[0] is not None and boot[0] > 0),
         'd_no_target_worse_than_tol': all(v >= -TOL for v in per_t.values()),
         'e_source_not_worse_than_tol': src >= -TOL}
    return {'contrast': name, 'seeds': list(have), 'd': [round(x, 2) for x in d], 'mean': round(m, 2),
            'se': round(se, 3), 'ci95_t': [round(x, 2) for x in ci_t] if n > 1 else None,
            'ci95_boot_seed_x_block': [round(x, 2) for x in boot] if boot[0] is not None else None,
            'per_target': per_t, 'source_stills': src, 'criteria': c, 'supported': all(c.values())}


def main():
    sets = target_lists()
    blocks = {t: np.array([b for _, b in v]) for t, v in sets.items()}
    cache, recs, table = {}, {}, {}
    for arm in ('A2', 'P', 'R', 'A1', 'A0'):
        for s in SEEDS:
            if not done(arm, s):
                continue
            recs.setdefault(arm, {})[s] = records(arm, s, sets, cache)
            r = {t: round(ap_w(recs[arm][s][t]), 4) for t in sets}
            r['E_ind'] = round((r['T1'] + r['T2']) / 2, 4); r['E_pilot'] = round((r['Vv'] + r['Hv']) / 2, 4)
            table[f'{arm}_s{s}'] = r
            print(f'{arm}_s{s}:', r, flush=True)
    res = {'AP': table}
    for name, a, b in (('H1 A2-P', 'A2', 'P'), ('H2 A2-R', 'A2', 'R')):
        have = [s for s in SEEDS if s in recs.get(a, {}) and s in recs.get(b, {})]
        if have:
            res[name] = contrast(name, a, b, have, recs, blocks)
    full = all(len([s for s in SEEDS if s in recs.get(a, {})]) == len(SEEDS) for a in ('A2', 'P', 'R'))
    h1, h2 = res.get('H1 A2-P', {}).get('supported'), res.get('H2 A2-R', {}).get('supported')
    res['outcome'] = ('A (H1 and H2 supported)' if h1 and h2 else 'B (H1 only)' if h1 else 'C (H1 not supported)') \
        if full else 'INTERIM (rule applies only to all 8 seeds of A2, P and R)'
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / 'final_physaug_eval.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


def pilot_variance():
    """Design-stage only: how much the block bootstrap widens the CI, using pilot A2 vs A1 on the pilot's val targets."""
    sets = {k: v for k, v in target_lists().items() if k in ('Vv', 'Hv', 'S')}
    blocks = {t: np.array([b for _, b in v]) for t, v in sets.items()}
    cache, recs = {}, {}
    seeds = (42, 1, 2, 3, 4, 5)
    for arm in ('A2', 'A1'):
        for s in seeds:
            recs.setdefault(arm, {})[s] = records(arm, s, sets, cache, sub='records_pilotval')
    d = np.array([100 * np.mean([ap_w(recs['A2'][s][t]) - ap_w(recs['A1'][s][t]) for t in ('Vv', 'Hv')]) for s in seeds])
    se_t = d.std(ddof=1) / np.sqrt(len(d))
    boot = hier_boot(recs['A2'], recs['A1'], list(seeds), blocks, ('Vv', 'Hv'), B=1000)
    out = {'d': d.round(2).tolist(), 'mean': round(float(d.mean()), 2), 'sd': round(float(d.std(ddof=1)), 3),
           'ci95_t': [round(float(d.mean() - stats.t.ppf(.975, 5) * se_t), 2), round(float(d.mean() + stats.t.ppf(.975, 5) * se_t), 2)],
           'ci95_boot': [round(x, 2) for x in boot], 'boot_halfwidth_over_t_halfwidth':
           round((boot[1] - boot[0]) / (2 * stats.t.ppf(.975, 5) * se_t), 2)}
    json.dump(out, open(OUT / 'pilot_variance.json', 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    pilot_variance() if '--pilot-variance' in sys.argv else main()
