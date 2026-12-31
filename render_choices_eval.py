"""Choices of the rendering: K with one choice changed (arms KNT, KBL, KRE, KWI, KAL). Protocol: ablations/RENDER_CHOICES_protocol.md (run once).

Usage:  python ablations/render_choices_eval.py --check   # reproduces the stored KB - B and KB - K results; needs no run of this study
        python ablations/render_choices_eval.py           # the single evaluation, after all 40 runs
Only the development targets Vv and Hv and the source val set S are read. T1, T2, the held-out splits, G and C are never opened here.
"""
import json
import sys

import numpy as np
from scipy import stats

import boxfit_eval as X
import boxfit_render_eval as Y

F, SEEDS, DEV, KEY, TOL = X.F, X.SEEDS, X.DEV, Y.KEY, 1.0
RESULT = F.OUT / 'render_choices_eval.json'
ARMS = ('KNT', 'KBL', 'KRE', 'KWI', 'KAL')  # no trace, black, rectangle, wide range, all images
PRIMARY = tuple((a, 'K') for a in ARMS)
SECONDARY = tuple((a, b) for b in ('A1', 'A0') for a in ARMS) + (('KBL', 'KNT'),)


def holm(p):
    """Holm-adjusted p values, in the order given."""
    o, out, top = np.argsort(p), [0.0] * len(p), 0.0
    for i, k in enumerate(o):
        top = max(top, min(1.0, (len(p) - i) * p[k])); out[k] = float(top)
    return out


def label(c, p):
    """Section 4 of the protocol; c: primary contrast on E_dev, p: its Holm-adjusted p value."""
    lo, hi = min(c['ci95_t'][0], c['ci95_boot_seed_x_block'][0]), max(c['ci95_t'][1], c['ci95_boot_seed_x_block'][1])
    if p < 0.05 and (lo > 0 or hi < 0):
        return ('better' if lo > 0 else 'worse') + (', at least 1.0 AP' if abs(c['mean']) >= TOL else ', below 1.0 AP')
    return 'equivalent within 1.0 AP' if lo > -TOL and hi < TOL else 'not resolved'


def main():
    if '--check' in sys.argv:
        ref = json.load(open(Y.RESULT)); _, r = X.compare(('KB', 'B', 'K'), (('KB', 'B'), ('KB', 'K')))
        for k in r:
            assert r[k] == ref[k], k
            print(k, r[k][KEY])
        print('check passed'); return
    assert all(F.done(a, s) for a in ARMS for s in SEEDS), 'all 40 runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = {t: v for t, v in F.target_lists().items() if t in DEV + ('S',)}, {}
    for s in SEEDS:
        for a in ARMS:
            F.records(a, s, sets, cache)
    arms = ARMS + ('K', 'A1', 'A0'); tab, res = X.compare(arms, PRIMARY + SECONDARY)
    e = lambda a: np.array([tab[a, s]['E_dev'][0] for s in SEEDS])
    p = [float(stats.ttest_rel(e(a), e(b)).pvalue) for a, b in PRIMARY]; q = holm(p); summary = {}
    for (a, b), p0, p1 in zip(PRIMARY, p, q):
        c = res[f'{a}-{b}']; t = {k: c[f'{k} AP50-95']['mean'] for k in DEV}
        summary[f'{a}-{b}'] = {'label': label(c[KEY], p1), 'p': p0, 'p_holm': p1, 'targets': t,
                               'a target differs by more than 1.0 AP': bool(max(abs(v) for v in t.values()) > TOL), 'targets disagree in sign': bool(np.prod(list(t.values())) < 0)}
    out = {'summary': summary,
           'mean_sd': {a: {t: [[round(float(np.mean(x)), 2), round(float(np.std(x, ddof=1)), 2)] for x in np.array([tab[a, s][t] for s in SEEDS]).T] for t in tab[a, 42]} for a in arms},
           **res, 'AP': {f'{a}_s{s}': {t: [round(float(x), 2) for x in v] for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(out, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    main()
