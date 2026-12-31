"""PASTA against OPTAUG (A2). Protocol: ablations/PASTA_preregistration.md (run once).

Usage:  python ablations/pasta_eval.py --check   # reproduces the frozen K - M result; needs no PASTA run
        python ablations/pasta_eval.py           # the single evaluation, after all eight PASTA runs
Only T1, T2 and the validation sets are read. The locked test splits and setup G are never opened here.
"""
import json
import sys

import numpy as np

import polarity_eval as Q

F, SEEDS = Q.F, Q.SEEDS
RESULT = F.OUT / 'pasta_eval.json'


def check():
    ref = json.load(open(F.OUT / 'polarity_eval.json'))['primary E_ind: K-M']
    bE, picks = Q.boot(('M', 'K'), F.target_lists())
    c = Q.contrast(Q.e_ind(Q.load(('M', 'K'))), bE, picks, 'K', 'M'); print(c)
    assert c == ref; print('check passed')


def main():
    assert all(F.done('PASTA', s) for s in SEEDS), 'all eight PASTA runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = F.target_lists(), {}
    for s in SEEDS:
        F.records('PASTA', s, sets, cache)
    arms = ('PASTA', 'A2', 'K', 'A1', 'A0', 'P'); rec = Q.load(arms); ap = Q.e_ind(rec)
    tab = {k: {**{t: F.ap_w(v[t]) for t in ('T1', 'T2', 'S', 'Vv', 'Hv')}, 'E_ind': ap[k]} for k, v in rec.items()}
    bE, picks = Q.boot(arms, sets); c = lambda a, b: Q.contrast(ap, bE, picks, a, b)
    res = {'mean_sd_x100': {a: {t: [round(100 * float(f([tab[a, s][t] for s in SEEDS])), 2) for f in (np.mean, lambda x: np.std(x, ddof=1))]
                                for t in tab[a, 42]} for a in arms},
           'primary E_ind: A2-PASTA': c('A2', 'PASTA'),
           **{f'secondary E_ind: {a}-{b}': c(a, b) for a, b in (('K', 'PASTA'), ('A1', 'PASTA'), ('PASTA', 'A0'), ('PASTA', 'P'))},
           'per_set_mean A2-PASTA': {t: round(100 * float(np.mean([tab['A2', s][t] - tab['PASTA', s][t] for s in SEEDS])), 2) for t in tab['A2', 42]},
           'AP': {f'{a}_s{s}': {t: round(float(x), 4) for t, x in v.items()} for (a, s), v in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
