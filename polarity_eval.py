"""Mixed-polarity fill M against the flat dark fill K. Protocol: ablations/POLARITY_preregistration.md (run once).

Usage:  python ablations/polarity_eval.py --check   # reproduces the frozen A2 - K result; needs no M run
        python ablations/polarity_eval.py           # the single evaluation, after all eight M runs
Only T1, T2 and the validation sets are read. The locked test splits and setup G are never opened here.
"""
import json
import pickle
import sys

import numpy as np
from scipy import stats

import third_setup_eval as Z

F, SEEDS, IND, SESOI = Z.F, Z.SEEDS, Z.IND, Z.SESOI
RESULT = F.OUT / 'polarity_eval.json'


def load(arms):
    return {(a, s): pickle.load(open(F.OUT / f'records/{a}_s{s}.pkl', 'rb')) for a in arms for s in SEEDS}


def boot(arms, sets):
    return Z.boot_all(arms, 'records', IND, {t: np.array([b for _, b in sets[t]]) for t in IND})


def contrast(ap, bE, picks, a, b):
    d = np.array([100 * (ap[a, s] - ap[b, s]) for s in SEEDS]); m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1); t = [m - q * se, m + q * se]
    bt = np.percentile([100 * np.mean([bE[a, s][i] - bE[b, s][i] for s in ss]) for i, ss in enumerate(picks)], [2.5, 97.5])
    lo, hi = min(t[0], bt[0]), max(t[1], bt[1])
    lab = 'supported' if m >= SESOI and lo > 0 else 'reversed' if m <= -SESOI and hi < 0 else \
        'equivalent' if lo > -SESOI and hi < SESOI else 'inconclusive'
    return {'d': [round(float(x), 2) for x in d], 'mean': round(float(m), 2), 'ci95_t': [round(float(x), 2) for x in t],
            'ci95_boot_seed_x_block': [round(float(x), 2) for x in bt], 'label': lab}


def e_ind(rec):
    return {k: np.mean([F.ap_w(v[t]) for t in IND]) for k, v in rec.items()}


def check():
    ref = json.load(open(F.OUT / 'third_setup_eval.json'))['E_ind: A2-K']
    bE, picks = boot(('A2', 'K'), F.target_lists()); c = contrast(e_ind(load(('A2', 'K'))), bE, picks, 'A2', 'K'); print(c)
    assert all(c[k] == ref[k] for k in ('d', 'mean', 'ci95_t', 'ci95_boot_seed_x_block')); print('check passed')


def main():
    assert all(F.done('M', s) for s in SEEDS), 'all eight M runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = F.target_lists(), {}
    for s in SEEDS:
        F.records('M', s, sets, cache)
    arms = ('M', 'K', 'A2', 'A1'); rec = load(arms); ap = e_ind(rec)
    tab = {k: {**{t: F.ap_w(v[t]) for t in ('T1', 'T2', 'S', 'Vv', 'Hv')}, 'E_ind': ap[k]} for k, v in rec.items()}
    bE, picks = boot(arms, sets)
    res = {'mean_sd_x100': {a: {t: [round(100 * float(f([tab[a, s][t] for s in SEEDS])), 2) for f in (np.mean, lambda x: np.std(x, ddof=1))]
                                for t in tab[a, 42]} for a in arms},
           'primary E_ind: K-M': contrast(ap, bE, picks, 'K', 'M'),
           'secondary E_ind: M-A1': contrast(ap, bE, picks, 'M', 'A1'), 'secondary E_ind: A2-M': contrast(ap, bE, picks, 'A2', 'M'),
           'per_set_mean K-M': {t: round(100 * float(np.mean([tab['K', s][t] - tab['M', s][t] for s in SEEDS])), 2) for t in tab['K', 42]},
           'AP': {f'{a}_s{s}': {t: round(float(x), 4) for t, x in v.items()} for (a, s), v in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
