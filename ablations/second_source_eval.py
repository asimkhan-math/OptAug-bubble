"""Second training source: A0, A1 and K trained on HZDR (arms HA0, HA1, HK). Protocol: ablations/SECOND_SOURCE_protocol.md (run once).

Usage:  python ablations/second_source_eval.py --check   # reproduces the stored KB - B result; needs no run of this study
        python ablations/second_source_eval.py           # the single evaluation, after all 24 runs
Read here: the targets Vv (our video val) and S (synthetic stills val), and Hv (HZDR val, the source val set of this study).
T1, T2, the held-out splits, G and C are never opened here.
"""
import json
import sys

import numpy as np

import boxfit_eval as X
import boxfit_render_eval as Y

F, Q, Z, SEEDS, TARGETS, SOURCE, TOL = X.F, X.Q, X.Z, X.SEEDS, ('Vv', 'S'), 'Hv', 1.0
RESULT, METRICS = F.OUT / 'second_source_eval.json', ('AP50-95', 'AP50', 'AP75')
ARMS, PAIRS = ('HA0', 'HA1', 'HK'), (('HK', 'HA1'), ('HK', 'HA0'), ('HA1', 'HA0'))


def table(rec, targets, extra):
    out = {}
    for k, v in X.table(rec).items():
        out[k] = {t: v[t] for t in targets + extra}; out[k]['E'] = tuple(np.mean([v[t] for t in targets], 0))
    return out


def compare(arms, pairs, targets, extra):
    """Paired differences of all sets and metrics; seed x block bootstrap for the mean of the targets, AP50-95."""
    sets = F.target_lists(); tab = table(Q.load(arms), targets, extra)
    bE, picks = Z.boot_all(arms, 'records', targets, {t: np.array([b for _, b in sets[t]]) for t in targets}); res = {}
    for a, b in pairs:
        r = res[f'{a}-{b}'] = {f'{t} {m}': X.tci([tab[a, s][t][j] - tab[b, s][t][j] for s in SEEDS]) for t in ('E',) + targets + extra for j, m in enumerate(METRICS)}
        r['E AP50-95']['ci95_boot_seed_x_block'] = [round(float(x), 2) for x in np.percentile([100 * np.mean([bE[a, s][i] - bE[b, s][i] for s in ss]) for i, ss in enumerate(picks)], [2.5, 97.5])]
        r['E AP50-95']['label'] = Y.label(r['E AP50-95']); r['worst target'] = min(r[f'{t} AP50-95']['mean'] for t in targets)
    return tab, res


def verdict(res):
    """Section 4 of the protocol."""
    k1, k0 = res['HK-HA1'], res['HK-HA0']; l1, l0 = k1['E AP50-95']['label'], k0['E AP50-95']['label']
    if min(k1['worst target'], k0['worst target']) < -TOL: return 'V4: no general benefit, one target is worse by more than 1.0 AP'
    if l1 == l0 == 'supported': return 'V1: the gain holds with the second source'
    if l1 in ('supported', 'positive, below 1.0'): return 'V2: the rendering helps, but the full criterion is not met'
    if l1 in ('equivalent', 'negative'): return 'V3: no benefit of the rendering with this source'
    return 'V5: not resolved'


def main():
    if '--check' in sys.argv:
        ref = json.load(open(Y.RESULT))['KB-B']; _, r = compare(('KB', 'B'), (('KB', 'B'),), X.DEV, ('S',)); r = r['KB-B']
        for k, v in ref.items():
            g = r[k.replace('E_dev', 'E')]; assert all(g[j] == v[j] for j in v), k
        print('check passed', r['E AP50-95']); return
    assert all(F.done(a, s) for a in ARMS for s in SEEDS), 'all 24 runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = {t: v for t, v in F.target_lists().items() if t in TARGETS + (SOURCE,)}, {}
    for s in SEEDS:
        for a in ARMS:
            F.records(a, s, sets, cache)
    tab, res = compare(ARMS, PAIRS, TARGETS, (SOURCE,))
    out = {'verdict': verdict(res), 'mean_sd': {a: {t: [[round(float(np.mean(x)), 2), round(float(np.std(x, ddof=1)), 2)] for x in np.array([tab[a, s][t] for s in SEEDS]).T] for t in tab[a, 42]} for a in ARMS},
           **res, 'AP': {f'{a}_s{s}': {t: [round(float(x), 2) for x in v] for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(out, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    main()
