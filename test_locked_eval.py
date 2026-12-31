"""Locked test-set evaluation for the OPTAUG line. Protocol: ablations/TEST_LOCKED_protocol.md (run once).

Usage:  python ablations/test_locked_eval.py --check   # val-only check: reproduces final-experiment Vv/Hv, no test images
        python ablations/test_locked_eval.py           # the single locked test run
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ablations'))
import final_physaug_eval as F  # noqa: E402

OUT = ROOT / 'ablation_runs_final' / 'eval'
ARMS = {'A2': (42, 1, 2, 3, 4, 5, 6, 7), 'P': (42, 1, 2, 3, 4, 5, 6, 7), 'R': (42, 1, 2, 3, 4, 5, 6, 7),
        'A1': (42, 1, 2, 3, 4, 5), 'A0': (42, 1, 2)}
TARGETS = ('Vt', 'Ht')
SESOI = 1.0


def test_lists():
    man = list(csv.DictReader(open(F.OURS / 'split_manifest.csv', encoding='utf8')))
    vt = [(F.OURS / 'images/test' / r['new_name'], (int(r['base']) - 1) // 20) for r in man
          if r['split'] == 'test' and r['family'] == 'video' and '_aug' not in r['old_name']]
    st = [(F.OURS / 'images/test' / r['new_name'], i) for i, r in enumerate(
        [r for r in man if r['split'] == 'test' and r['family'] == 'independent'])]
    hz = {r['orig_id']: int(r['block']) for r in csv.DictReader(open(F.HZ / 'split_manifest.csv', encoding='utf8'))}
    ht = [(f, hz[f.stem.split('_')[1]]) for f in sorted((F.HZ / 'images/test').glob('*.png'))]
    return {'Vt': vt, 'Ht': ht, 'St': st}


def contrast(a, b, seeds, recs, blocks, label):
    ap = {x: {s: {t: F.ap_w(recs[x][s][t]) for t in recs[x][s]} for s in seeds} for x in (a, b)}
    E = lambda x, s: np.mean([ap[x][s][t] for t in TARGETS])
    d = np.array([100 * (E(a, s) - E(b, s)) for s in seeds])
    n, m = len(d), float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    q = stats.t.ppf(0.975, n - 1)
    ci = [m - q * se, m + q * se]
    boot = F.hier_boot({s: recs[a][s] for s in seeds}, {s: recs[b][s] for s in seeds}, list(seeds), blocks, TARGETS)
    out = {'seeds': list(seeds), 'd': [round(x, 2) for x in d], 'mean': round(m, 2), 'se': round(se, 3),
           'ci95_t': [round(x, 2) for x in ci], 'ci95_boot_seed_x_block': [round(x, 2) for x in boot],
           'per_target': {t: round(100 * np.mean([ap[a][s][t] - ap[b][s][t] for s in seeds]), 2) for t in TARGETS},
           'source_St': round(100 * np.mean([ap[a][s]['St'] - ap[b][s]['St'] for s in seeds]), 2)}
    if label:
        out['replicated_on_test'] = bool(m >= SESOI and ci[0] > 0 and boot[0] > 0)
    return out


def check():
    """Val only: the pipeline in this script must reproduce the final experiment's Vv/Hv APs for A2_s42 and P_s42."""
    sets = {k: v for k, v in F.target_lists().items() if k in ('Vv', 'Hv')}
    ref = json.load(open(OUT / 'final_physaug_eval.json'))['AP']
    cache = {}
    for arm in ('A2', 'P'):
        rec = F.records(arm, 42, sets, cache, sub='records_testcheck')
        got = {t: round(F.ap_w(rec[t]), 4) for t in sets}
        print(arm, 'got', got, 'ref', {t: ref[f'{arm}_s42'][t] for t in sets})
        assert all(abs(got[t] - ref[f'{arm}_s42'][t]) < 1e-4 for t in sets)
    print('check passed')


def main():
    f = OUT / 'test_locked_eval.json'
    if f.exists():
        sys.exit(f'{f} exists: the locked test evaluation has already been run.')
    sets = test_lists()
    blocks = {t: np.array([b for _, b in v]) for t, v in sets.items()}
    print({t: (len(v), len(np.unique(blocks[t]))) for t, v in sets.items()}, flush=True)
    cache, recs, table = {}, {}, {}
    for arm, seeds in ARMS.items():
        for s in seeds:
            assert F.done(arm, s), (arm, s)
            recs.setdefault(arm, {})[s] = F.records(arm, s, sets, cache, sub='records_test')
            r = {t: round(F.ap_w(recs[arm][s][t]), 4) for t in sets}
            r['E_test'] = round((r['Vt'] + r['Ht']) / 2, 4)
            table[f'{arm}_s{s}'] = r
            print(f'{arm}_s{s}:', r, flush=True)
    summary = {arm: {k: [round(100 * float(np.mean([table[f'{arm}_s{s}'][k] for s in seeds])), 2),
                         round(100 * float(np.std([table[f'{arm}_s{s}'][k] for s in seeds], ddof=1)), 2)]
                     for k in ('Vt', 'Ht', 'E_test', 'St')} for arm, seeds in ARMS.items()}
    res = {'AP': table, 'mean_sd_x100': summary}
    for b, lab in (('P', True), ('R', True), ('A1', True), ('A0', False)):
        res[f'A2-{b}'] = contrast('A2', b, ARMS[b], recs, blocks, lab)
    json.dump(res, open(f, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
