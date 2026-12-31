"""Supplementary val-side evaluation with all arms at n = 8 (reporting only; FINAL_PHYSAUG_preregistration.md section 9).

Reads the cached records of the final experiment and adds A0 seeds 3..7 and A1 seeds 6, 7. Never touches test images.
Writes ablation_runs_final/eval/baseline_seeds_eval.json; final_physaug_eval.json (the decision) is not modified.
"""
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ablations'))
import final_physaug_eval as F  # noqa: E402
import test_locked_eval as T  # noqa: E402  (path lists only; no test image is read)

SEEDS = (42, 1, 2, 3, 4, 5, 6, 7)
ARMS = ('A2', 'P', 'R', 'A1', 'A0')
B = 1000


def draws(blocks):
    """Same random stream as F.hier_boot(rng_seed=0): seeds, then T1 and T2 block weights, for each replicate."""
    rng = np.random.default_rng(0)
    return [(rng.choice(list(SEEDS), len(SEEDS), replace=True), {t: F.block_weights(blocks[t], rng) for t in ('T1', 'T2')})
            for _ in range(B)]


def boot_E(job):
    """E = mean(T1, T2) of one trained model in every replicate that draws its seed (NaN elsewhere); one core."""
    arm, s, blocks = job
    rec = pickle.load(open(F.OUT / 'records' / f'{arm}_s{s}.pkl', 'rb'))
    rec = {t: rec[t] for t in ('T1', 'T2')}
    return arm, s, np.array([np.mean([F.ap_w(rec[t], W[t]) for t in ('T1', 'T2')]) if s in ss else np.nan
                             for ss, W in draws(blocks)])


def main():
    sets = F.target_lists()
    # guard by folder and by the locked test lists (file names keep their OLD split as a prefix, so names are no evidence)
    locked = {Path(p).resolve() for v in T.test_lists().values() for p, _ in v}
    assert all(Path(p).parent.name in ('train', 'val') and Path(p).resolve() not in locked for v in sets.values() for p, _ in v)
    blocks = {t: np.array([b for _, b in v]) for t, v in sets.items()}
    cache, recs, table = {}, {}, {}
    for arm in ARMS:
        for s in SEEDS:
            assert F.done(arm, s), (arm, s)
            recs.setdefault(arm, {})[s] = F.records(arm, s, sets, cache)
            r = {t: round(F.ap_w(recs[arm][s][t]), 4) for t in sets}
            r['E_ind'] = round((r['T1'] + r['T2']) / 2, 4); r['E_pilot'] = round((r['Vv'] + r['Hv']) / 2, 4)
            table[f'{arm}_s{s}'] = r
    summary = {a: {k: [round(100 * float(np.mean([table[f'{a}_s{s}'][k] for s in SEEDS])), 2),
                       round(100 * float(np.std([table[f'{a}_s{s}'][k] for s in SEEDS], ddof=1)), 2)]
                   for k in ('T1', 'T2', 'E_ind', 'S', 'Vv', 'Hv')} for a in ARMS}
    res = {'AP': table, 'mean_sd_x100': summary}
    cache.clear()
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 6))) as ex:
        bE = {(a, s): e for a, s, e in ex.map(boot_E, [(a, s, {t: blocks[t] for t in ('T1', 'T2')}) for a in ARMS for s in SEEDS])}
    picks = [ss for ss, _ in draws(blocks)]
    frozen = json.load(open(F.OUT / 'final_physaug_eval.json'))
    for b in ('P', 'R', 'A1', 'A0'):
        d = np.array([100 * (table[f'A2_s{s}']['E_ind'] - table[f'{b}_s{s}']['E_ind']) for s in SEEDS])
        # exact differences from records (table is rounded)
        E = lambda a, s: np.mean([F.ap_w(recs[a][s][t]) for t in ('T1', 'T2')])
        d = np.array([100 * (E('A2', s) - E(b, s)) for s in SEEDS])
        m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        q = stats.t.ppf(0.975, len(d) - 1)
        boot = np.percentile([100 * np.mean([bE['A2', s][i] - bE[b, s][i] for s in ss]) for i, ss in enumerate(picks)], [2.5, 97.5])
        for k in frozen:  # the frozen serial code must be reproduced for P and R
            if k.endswith(f'A2-{b}'):
                assert np.allclose(np.round(boot, 2), frozen[k]['ci95_boot_seed_x_block'], atol=0.011), (b, boot)
                res['reproduces_frozen_' + b] = True
        res[f'A2-{b}'] = {
            'd': [round(x, 2) for x in d], 'mean': round(m, 2), 'ci95_t': [round(m - q * se, 2), round(m + q * se, 2)],
            'ci95_boot_seed_x_block': [round(x, 2) for x in boot],
            'per_target': {t: round(100 * np.mean([F.ap_w(recs['A2'][s][t]) - F.ap_w(recs[b][s][t]) for s in SEEDS]), 2)
                           for t in ('T1', 'T2', 'Vv', 'Hv')},
            'source_S': round(100 * np.mean([F.ap_w(recs['A2'][s]['S']) - F.ap_w(recs[b][s]['S']) for s in SEEDS]), 2)}
    out = F.OUT / 'baseline_seeds_eval.json'
    json.dump(res, open(out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


if __name__ == '__main__':
    main()
