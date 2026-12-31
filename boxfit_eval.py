"""Box-fit control B (A1 with corrected source boxes). Protocol: ablations/BOXFIT_protocol.md (run once).

Usage:  python ablations/boxfit_eval.py --reference   # K - A1 on the development targets from stored records; needs no B run
        python ablations/boxfit_eval.py               # the single evaluation, after all eight B runs
Only the development targets Vv and Hv and the source val set S are read. T1, T2, the held-out splits, G and C are never opened here.
"""
import json
import sys

import numpy as np
from scipy import stats

import polarity_eval as Q

F, Z, SEEDS, DEV = Q.F, Q.Z, Q.SEEDS, ('Vv', 'Hv')
RESULT = F.OUT / 'boxfit_eval.json'


def tci(d):
    d = np.asarray(d, float); q = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return {'d': [round(float(x), 2) for x in d], 'mean': round(float(d.mean()), 2), 'ci95_t': [round(float(d.mean() - q), 2), round(float(d.mean() + q), 2)]}


def table(rec):
    """AP (0 to 100) per run and set at IoU 0.50, 0.75 and averaged over 0.50 to 0.95."""
    out = {}
    for k, r in rec.items():
        v = out[k] = {}
        for t in DEV + ('S',):
            x = r[t]; cnt = np.arange(1, len(x['img']) + 1); n = float(np.sum(x['npos']))
            a = [100 * F.dl.compute_ap_coco(np.cumsum(x['tp'][i]) / n, np.cumsum(x['tp'][i]) / cnt)[0] for i in range(10)]
            v[t] = (float(np.mean(a)), a[0], a[5])
        v['E_dev'] = tuple(np.mean([v[t] for t in DEV], 0))
    return out


def compare(arms, pairs):
    sets = F.target_lists(); rec = Q.load(arms); tab = table(rec)
    bE, picks = Z.boot_all(arms, 'records', DEV, {t: np.array([b for _, b in sets[t]]) for t in DEV}); res = {}
    for a, b in pairs:
        r = res[f'{a}-{b}'] = {f'{t} {m}': tci([tab[a, s][t][j] - tab[b, s][t][j] for s in SEEDS]) for t in ('E_dev',) + DEV + ('S',) for j, m in enumerate(('AP50-95', 'AP50', 'AP75'))}
        r['E_dev AP50-95']['ci95_boot_seed_x_block'] = [round(float(x), 2) for x in np.percentile([100 * np.mean([bE[a, s][i] - bE[b, s][i] for s in ss]) for i, ss in enumerate(picks)], [2.5, 97.5])]
    return tab, res


def label(ba, kb, ka):
    """Section 4 of the protocol."""
    lo = lambda c: min(c['ci95_t'][0], c['ci95_boot_seed_x_block'][0])
    p, q = lo(ba) > 0, lo(kb) > 0
    if q and ba['ci95_t'][1] < ka['mean'] / 2: return 'a: box fit does not explain the gain'
    if p and q: return 'c: both contribute'
    if p: return 'b: box fit can explain the gain'
    return 'a-: the rendering adds to a better box fit; the size of the box-fit effect is open' if q else 'd: not resolved'


def main():
    if '--reference' in sys.argv:
        _, r = compare(('A1', 'K'), (('K', 'A1'),)); print(json.dumps(r, indent=1)); return
    assert all(F.done('B', s) for s in SEEDS), 'all eight B runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    sets, cache = {t: v for t, v in F.target_lists().items() if t in DEV + ('S',)}, {}
    for s in SEEDS:
        F.records('B', s, sets, cache)
    arms = ('B', 'A1', 'K', 'A0'); tab, res = compare(arms, (('B', 'A1'), ('K', 'B'), ('K', 'A1'), ('B', 'A0')))
    k = 'E_dev AP50-95'; out = {'label': label(res['B-A1'][k], res['K-B'][k], res['K-A1'][k]),
           'mean_sd': {a: {t: [[round(float(np.mean(x)), 2), round(float(np.std(x, ddof=1)), 2)] for x in np.array([tab[a, s][t] for s in SEEDS]).T] for t in tab[a, 42]} for a in arms},
           **res, 'AP': {f'{a}_s{s}': {t: [round(x, 2) for x in v] for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(out, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    main()
