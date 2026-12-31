"""OA-Mix against OPTAUG (K). Protocol: ablations/OAMIX_protocol.md (run once).

Usage:  python ablations/oamix_eval.py --check   # reproduces the stored K0 - A0 result; needs no OA-Mix run
        python ablations/oamix_eval.py           # the single evaluation, after all eight OA-Mix runs
Only T1, T2 and the validation sets are read. The held-out splits and setup G are never opened here.
"""
import json
import sys

import numpy as np
from scipy import stats

import polarity_eval as Q

F, SEEDS = Q.F, Q.SEEDS
RESULT = F.OUT / 'oamix_eval.json'
SETS = ('T1', 'T2', 'S', 'Vv', 'Hv')


def check():
    ref = json.load(open(F.OUT / 'render_only_eval.json'))['primary E_ind: K0-A0']
    bE, picks = Q.boot(('K0', 'A0'), F.target_lists())
    c = Q.contrast(Q.e_ind(Q.load(('K0', 'A0'))), bE, picks, 'K0', 'A0'); print(c)
    assert c == ref; print('check passed')


def paired(tab, a, b, t):
    d = np.array([100 * (tab[a, s][t] - tab[b, s][t]) for s in SEEDS]); q = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return {'mean': round(float(d.mean()), 2), 't_ci95': [round(float(d.mean() - q), 2), round(float(d.mean() + q), 2)], 'positive': int((d > 0).sum())}


def main():
    assert all(F.done('OAMIX', s) for s in SEEDS), 'all eight OA-Mix runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = F.target_lists(), {}
    for s in SEEDS:
        F.records('OAMIX', s, sets, cache)
    arms = ('OAMIX', 'K', 'K0', 'A1', 'A0', 'PASTA'); rec = Q.load(arms); ap = Q.e_ind(rec)
    tab = {k: {**{t: F.ap_w(v[t]) for t in SETS}, 'E_ind': ap[k]} for k, v in rec.items()}
    for k, v in Q.load(('A2', 'P')).items():  # table and t intervals only, no bootstrap
        tab[k] = {t: F.ap_w(v[t]) for t in SETS}; tab[k]['E_ind'] = np.mean([tab[k]['T1'], tab[k]['T2']])
    bE, picks = Q.boot(arms, sets); c = lambda a, b: Q.contrast(ap, bE, picks, a, b)
    res = {'mean_sd_x100': {a: {t: [round(100 * float(f([tab[a, s][t] for s in SEEDS])), 2) for f in (np.mean, lambda v: np.std(v, ddof=1))]
                                for t in tab[a, 42]} for a in (*arms, 'A2', 'P')},
           'primary E_ind: K-OAMIX': c('K', 'OAMIX'),
           **{f'secondary E_ind: {a}-{b}': c(a, b) for a, b in (('K0', 'OAMIX'), ('OAMIX', 'A0'), ('OAMIX', 'A1'), ('OAMIX', 'PASTA'))},
           'per set': {f'{a}-{b}': {t: paired(tab, a, b, t) for t in (*SETS, 'E_ind')}
                       for a, b in (('K', 'OAMIX'), ('K0', 'OAMIX'), ('A2', 'OAMIX'), ('OAMIX', 'A0'), ('OAMIX', 'A1'), ('OAMIX', 'PASTA'), ('OAMIX', 'P'))},
           'AP': {f'{a}_s{s}': {t: round(float(v), 4) for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
