"""Rendering without the generic stage (K0). Protocol: ablations/RENDER_ONLY_protocol.md (run once).

Usage:  python ablations/render_only_eval.py --check   # reproduces the stored A2 - PASTA result; needs no K0 run
        python ablations/render_only_eval.py           # the single evaluation, after all eight K0 runs
Only T1, T2 and the validation sets are read. The held-out splits and setup G are never opened here.
"""
import json
import sys

import numpy as np
from scipy import stats

import polarity_eval as Q

F, SEEDS = Q.F, Q.SEEDS
RESULT = F.OUT / 'render_only_eval.json'


def check():
    ref = json.load(open(F.OUT / 'pasta_eval.json'))['primary E_ind: A2-PASTA']
    bE, picks = Q.boot(('PASTA', 'A2'), F.target_lists())
    c = Q.contrast(Q.e_ind(Q.load(('PASTA', 'A2'))), bE, picks, 'A2', 'PASTA'); print(c)
    assert c == ref; print('check passed')


def main():
    assert all(F.done('K0', s) for s in SEEDS), 'all eight K0 runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = F.target_lists(), {}
    for s in SEEDS:
        F.records('K0', s, sets, cache)
    arms = ('K0', 'K', 'A1', 'A0', 'P', 'PASTA'); rec = Q.load(arms); ap = Q.e_ind(rec)
    tab = {k: {**{t: F.ap_w(v[t]) for t in ('T1', 'T2', 'S', 'Vv', 'Hv')}, 'E_ind': ap[k]} for k, v in rec.items()}
    bE, picks = Q.boot(arms, sets); c = lambda a, b: Q.contrast(ap, bE, picks, a, b)
    x = np.array([100 * (ap['K', s] - ap['A1', s] - ap['K0', s] + ap['A0', s]) for s in SEEDS]); q = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    res = {'mean_sd_x100': {a: {t: [round(100 * float(f([tab[a, s][t] for s in SEEDS])), 2) for f in (np.mean, lambda v: np.std(v, ddof=1))]
                                for t in tab[a, 42]} for a in arms},
           'primary E_ind: K0-A0': c('K0', 'A0'),
           **{f'secondary E_ind: {a}-{b}': c(a, b) for a, b in (('K', 'K0'), ('K0', 'A1'), ('K0', 'P'), ('K0', 'PASTA'))},
           'interaction (K-A1)-(K0-A0)': {'d': [round(float(v), 2) for v in x], 'mean': round(float(x.mean()), 2), 't_ci95': [round(float(x.mean() - q), 2), round(float(x.mean() + q), 2)]},
           'per_set_mean K0-A0': {t: round(100 * float(np.mean([tab['K0', s][t] - tab['A0', s][t] for s in SEEDS])), 2) for t in tab['K0', 42]},
           'AP': {f'{a}_s{s}': {t: round(float(v), 4) for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
