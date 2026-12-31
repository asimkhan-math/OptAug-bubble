"""Check that the released files give the reported numbers. No detector, image or GPU is needed.

1. Every paired contrast stored in the result files: mean and 95% t interval recomputed from the stored seed differences.
2. If the evaluation records are present (see README, "Weights and records"): AP50-95 of every run recomputed from them.

Usage:  python ablations/verify_release.py
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ablations'))
EV = ROOT / 'ablation_runs_final' / 'eval'
# result file -> folder with its records
SRC = {'final_physaug_eval': 'records', 'baseline_seeds_eval': 'records', 'polarity_eval': 'records', 'pasta_eval': 'records', 'render_only_eval': 'records', 'oamix_eval': 'records', 'boxfit_eval': 'records', 'boxfit_render_eval': 'records', 'second_source_eval': 'records', 'render_choices_eval': 'records',
       'third_setup_eval': 'records_G', 'test_locked_eval': 'records_test', 'frcnn_eval': 'records_frcnn', 'dfine_eval': 'records_dfine',
       'bubblebench_eval': 'records_C'}


def contrasts(o, path=''):
    if isinstance(o, dict):
        if isinstance(o.get('d'), list) and 'mean' in o and 'ci95_t' in o:
            yield path, o
        for k, v in o.items():
            yield from contrasts(v, f'{path} / {k}')


def check_run(job):
    import final_physaug_eval as F
    f, want = job
    rec = pickle.load(open(f, 'rb'))
    return [(f.parent.name, f.stem, t, round(F.ap_w(rec[t]), 4), want[t]) for t in rec if t in want]


def main():
    bad = n = 0
    jobs, missing = [], set()
    for name, sub in SRC.items():
        res = json.load(open(EV / f'{name}.json'))
        for path, c in contrasts(res, name):
            d = np.array(c['d']); m = d.mean(); q = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
            ok = np.allclose([m, m - q, m + q], [c['mean'], *c['ci95_t']], atol=0.016)  # the stored differences are rounded to 0.01
            n += 1; bad += not ok
            if not ok:
                print('DIFFERS', path, m, m - q, m + q, c['mean'], c['ci95_t'])
        for run, want in res['AP'].items():
            want = {'C': want['AP']} if sub == 'records_C' else {t: v[0] / 100 for t, v in want.items()} if name.startswith(('boxfit', 'second_source', 'render_choices', 'dfine')) else want
            f = EV / sub / f'{run}.pkl'
            jobs.append((f, want)) if f.exists() else missing.add(sub)
    print(f'contrasts recomputed from seed differences: {n}, differing: {bad}')
    if missing:
        print('records not found, skipped:', ', '.join(sorted(missing)))
    k = off = 0
    if jobs:
        with ProcessPoolExecutor(6) as ex:
            for rows in ex.map(check_run, jobs):
                for r in rows:
                    k += 1
                    if abs(r[3] - r[4]) > 1.01e-4:
                        off += 1; print('DIFFERS', *r)
        print(f'AP values recomputed from records: {k}, differing: {off}')
    sys.exit(bool(bad or off))


if __name__ == '__main__':
    main()
