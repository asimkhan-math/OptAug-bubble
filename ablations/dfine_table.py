"""Table of the three detectors on Vv and Hv, and a recheck of dfine_eval.json with separate code.

Reads stored evaluation records only (records, records_frcnn, records_dfine); no detector is run. Written after the single evaluation.
Usage:  python ablations/dfine_table.py
"""
import json
import pickle

import numpy as np

import dfine_eval as D

SEEDS, SETS = D.SEEDS, ('Vv', 'Hv', 'S')
T975 = 2.364624  # t quantile, 7 degrees of freedom


def ap(r):
    """AP50-95 with 101 recall points, written independently of evalcore.py."""
    n, c = r['npos'].sum(), np.asarray(r['tp'], float).cumsum(1); out = []
    for i in range(10):
        rec, p = c[i] / n, np.maximum.accumulate((c[i] / np.arange(1, c.shape[1] + 1))[::-1])[::-1]
        j = np.searchsorted(rec, np.linspace(0, 1, 101)); out.append(np.where(j < len(p), p[np.minimum(j, len(p) - 1)], 0).mean())
    return 100 * float(np.mean(out))


def main():
    ref = json.load(open(D.RESULT)); err = 0
    for a in D.ARMS:
        for s in SEEDS:
            r = pickle.load(open(D.F.OUT / D.SUB / f'{a}_s{s}.pkl', 'rb')); err = max([err] + [abs(ap(r[t]) - ref['AP'][f'{a}_s{s}'][t][0]) for t in SETS])
    print(f'D-FINE-S, separate code: largest difference from the stored AP {err:.4f}'); assert err < 0.0051
    for k in ('K-A0', 'K-A1', 'A1-A0'):
        a, b = k.split('-'); d = np.array([ref['AP'][f'{a}_s{s}']['E_dev'][0] - ref['AP'][f'{b}_s{s}']['E_dev'][0] for s in SEEDS]); h = T975 * d.std(ddof=1) / 8 ** .5
        c = ref[k]['E_dev AP50-95']; assert max(abs(d.mean() - c['mean']), abs(d.mean() - h - c['ci95_t'][0]), abs(d.mean() + h - c['ci95_t'][1])) < 0.02
    for name, sub in (('YOLOv5s', 'records'), ('Faster R-CNN', 'records_frcnn'), ('D-FINE-S', 'records_dfine')):
        tab, res = D.analyze(D.ARMS, sub, D.PAIRS)
        for t in ('E_dev', 'Vv', 'Hv', 'S'):
            v = {a: np.array([tab[a, s][t][0] for s in SEEDS]) for a in D.ARMS}
            print(f'{name:13s}{t:6s}', *(f'{a} {x.mean():.2f} ({x.std(ddof=1):.2f})' for a, x in v.items()),
                  *(f"| {k} {c['mean']:+.2f} t {c['ci95_t']} {c.get('ci95_boot_seed_x_block', '')}" for k in res for c in [res[k][f'{t} AP50-95']]))


if __name__ == '__main__':
    main()
