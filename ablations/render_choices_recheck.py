"""Independent recomputation of the study of rendering choices from the stored detections: own 101-point AP, paired t intervals, Holm correction and seed x block bootstrap (no detector is run)."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'ablation_runs_final' / 'eval'
SEEDS, NEW, OLD, DEV = (42, 1, 2, 3, 4, 5, 6, 7), ('KNT', 'KBL', 'KRE', 'KWI', 'KAL'), ('K', 'A1', 'A0'), ('Vv', 'Hv')
GRID = np.linspace(0, 1, 101)


def ap(x, w=None):
    """AP (0 to 100) at the ten IoU thresholds; w: number of times each image is drawn."""
    w = np.ones(len(x['npos'])) if w is None else w
    v, n, out = w[x['img']], float((w * x['npos']).sum()), []
    al = np.cumsum(v)
    for tp in x['tp']:
        t = np.cumsum(tp * v); p = np.maximum.accumulate((t / np.maximum(al, 1e-9))[::-1])[::-1]
        i = np.searchsorted(t / n, GRID, side='left'); out.append(np.append(p, 0.0)[i].mean())
    return 100 * np.array(out)


def run(job):
    a, s, weights = job
    rec = pickle.load(open(EV / 'records' / f'{a}_s{s}.pkl', 'rb')); full = {}
    for t in DEV + ('S',):
        v = ap(rec[t]); full[t] = (v.mean(), v[0], v[5])
    return a, s, full, np.array([np.mean([ap(rec[t], w[t]).mean() for t in DEV]) for w in weights])


def main(draws=400):
    sys.path.insert(0, str(ROOT / 'ablations')); import final_physaug_eval as F
    rng, lists = np.random.default_rng(12345), F.target_lists(); weights = []
    for _ in range(draws):
        w = {}
        for t in DEV:
            b = np.array([str(k) for _, k in lists[t]]); u, inv = np.unique(b, return_inverse=True)
            w[t] = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        weights.append(w)
    pick = rng.integers(0, 8, (draws, 8)); R, B = {}, {}
    with ProcessPoolExecutor(6) as ex:
        for a, s, full, b in ex.map(run, [(a, s, weights) for a in NEW + OLD for s in SEEDS]):
            R[a, s], B[a, s] = full, b
    ref = json.load(open(EV / 'render_choices_eval.json'))
    print('largest AP difference from the stored values: %.4f' % max(np.abs(np.array(R[a, s][t]) - ref['AP'][f'{a}_s{s}'][t]).max() for a, s in R for t in DEV + ('S',)))
    e = lambda a: np.array([np.mean([R[a, s][t][0] for t in DEV]) for s in SEEDS]); pv = []
    for b0 in ('K', 'A1', 'A0'):
        for a in NEW:
            d = e(a) - e(b0); h = stats.t.ppf(.975, 7) * d.std(ddof=1) / 8 ** .5
            g = np.array([B[a, s] - B[b0, s] for s in SEEDS]); q = np.percentile(g[pick, np.arange(draws)[:, None]].mean(1), [2.5, 97.5])
            print(f'{a}-{b0}: {d.mean():+.3f}  t [{d.mean() - h:.3f}, {d.mean() + h:.3f}]  bootstrap [{q[0]:.3f}, {q[1]:.3f}]  seeds above 0: {(d > 0).sum()}')
            if b0 == 'K': pv.append(2 * stats.t.sf(abs(d.mean()) / (d.std(ddof=1) / 8 ** .5), 7))
    o = np.argsort(pv); adj = np.maximum.accumulate([min(1, (5 - i) * pv[k]) for i, k in enumerate(o)])
    print('Holm:', {NEW[k]: float('%.3g' % adj[i]) for i, k in enumerate(o)})


if __name__ == '__main__':
    main()
