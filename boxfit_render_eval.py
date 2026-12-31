"""Arm KB (K with corrected source boxes). Protocol: ablations/BOXFIT_RENDER_protocol.md (run once).

Usage:  python ablations/boxfit_render_eval.py --check   # reproduces the stored B - A1 and K - B results; needs no KB run
        python ablations/boxfit_render_eval.py           # the single evaluation, after all eight KB runs
Only the development targets Vv and Hv and the source val set S are read. T1, T2, the held-out splits, G and C are never opened here.
"""
import json
import sys

import numpy as np

import boxfit_eval as X

F, SEEDS, DEV = X.F, X.SEEDS, X.DEV
RESULT, KEY = F.OUT / 'boxfit_render_eval.json', 'E_dev AP50-95'


def label(c):
    """Section 4 of the protocol; c is the primary contrast KB - B."""
    lo, hi = min(c['ci95_t'][0], c['ci95_boot_seed_x_block'][0]), max(c['ci95_t'][1], c['ci95_boot_seed_x_block'][1])
    if lo > 0: return 'supported' if c['mean'] >= 1 else 'positive, below 1.0'
    if hi < 0: return 'negative'
    return 'equivalent' if lo > -1 and hi < 1 else 'inconclusive'


def main():
    if '--check' in sys.argv:
        ref = json.load(open(X.RESULT)); _, r = X.compare(('B', 'A1', 'K'), (('B', 'A1'), ('K', 'B')))
        for k in r:
            assert r[k] == ref[k], k
            print(k, r[k][KEY], '->', label(r[k][KEY]))
        print('check passed'); return
    assert all(F.done('KB', s) for s in SEEDS), 'all eight KB runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = {t: v for t, v in F.target_lists().items() if t in DEV + ('S',)}, {}
    for s in SEEDS:
        F.records('KB', s, sets, cache)
    arms = ('KB', 'B', 'K', 'A1', 'A0'); tab, res = X.compare(arms, (('KB', 'B'), ('KB', 'K'), ('KB', 'A1'), ('KB', 'A0')))
    e = lambda a, s: tab[a, s]['E_dev'][0]
    out = {'label': label(res['KB-B'][KEY]), 'interaction (KB-B)-(K-A1)': X.tci([e('KB', s) - e('B', s) - e('K', s) + e('A1', s) for s in SEEDS]),
           'mean_sd': {a: {t: [[round(float(np.mean(x)), 2), round(float(np.std(x, ddof=1)), 2)] for x in np.array([tab[a, s][t] for s in SEEDS]).T] for t in tab[a, 42]} for a in arms},
           **res, 'AP': {f'{a}_s{s}': {t: [round(x, 2) for x in v] for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(out, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    main()
