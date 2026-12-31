"""D-FINE-S: flat dark fill (K) against baseline (A0) and generic augmentation (A1). Protocol: ablations/MODERN_DETECTOR_protocol.md (run once).

Usage:  python ablations/dfine_eval.py --check   # reproduces stored results of Faster R-CNN and YOLOv5s; needs no run of this study
        python ablations/dfine_eval.py           # the single evaluation, after all 24 runs
Only the development targets Vv and Hv and the source val set S are read. T1, T2, the held-out splits, G and C are never opened here.
"""
import json
import pickle
import sys

import numpy as np

import boxfit_eval as X
import polarity_eval as Q
from dfine_train import PROJECT, Detector

F, Z, SEEDS, DEV = Q.F, Q.Z, Q.SEEDS, X.DEV
ARMS, SUB, RESULT = ('A0', 'A1', 'K'), 'records_dfine', F.OUT / 'dfine_eval.json'
PAIRS = (('K', 'A0'), ('K', 'A1'), ('A1', 'A0'))  # the first two are primary
YOLO_K = 46.29  # E_dev of K with YOLOv5s, stored result


def done(a, s):
    return (PROJECT / f'logs/M_{a}_s{s}.done').exists() and (PROJECT / f'M_{a}_s{s}/weights/last.pt').exists()


def dev_sets():
    return {t: v for t, v in F.target_lists().items() if t in DEV + ('S',)}


def analyze(arms, sub, pairs):
    """Per-run AP (E_dev, Vv, Hv, S at IoU 0.50-0.95, 0.50, 0.75) and the paired contrasts; label on E_dev AP50-95."""
    rec = {(a, s): pickle.load(open(F.OUT / sub / f'{a}_s{s}.pkl', 'rb')) for a in arms for s in SEEDS}
    tab = X.table(rec); e = {k: v['E_dev'][0] / 100 for k, v in tab.items()}
    bE, picks = Z.boot_all(arms, sub, DEV, {t: np.array([b for _, b in v]) for t, v in dev_sets().items() if t in DEV})
    return tab, {f'{a}-{b}': {'E_dev AP50-95': Q.contrast(e, bE, picks, a, b),
                              **{f'{t} {m}': X.tci([tab[a, s][t][j] - tab[b, s][t][j] for s in SEEDS]) for t in ('E_dev',) + DEV + ('S',)
                                 for j, m in enumerate(('AP50-95', 'AP50', 'AP75')) if (t, j) != ('E_dev', 0)}} for a, b in pairs}


def summary(res, a0):
    """Sections 5 and 6 of the protocol."""
    c = {k: res[k]['E_dev AP50-95'] for k in ('K-A0', 'K-A1')}; l0, l1 = c['K-A0']['label'], c['K-A1']['label']
    case = 'H8 supported' if l0 == l1 == 'supported' else 'K - A0 supported, K - A1 not' if l0 == 'supported' else 'K - A0 not supported'
    return {'case': case, 'labels': {k: v['label'] for k, v in c.items()},
            'negative mean, to be stated': [f'{k} on {t}' for k in c for t in DEV if res[k][f'{t} AP50-95']['mean'] < 0],
            'A0 above K with YOLOv5s (46.29)': bool(a0 > YOLO_K)}


def check():
    ref = json.load(open(F.OUT / 'frcnn_eval.json'))['AP']; tab, res = analyze(ARMS, 'records_frcnn', PAIRS)
    for (a, s), v in tab.items():
        assert all(abs(v[t][0] / 100 - ref[f'{a}_s{s}'][t]) < 6e-5 for t in DEV + ('S',)), (a, s)
    print('Faster R-CNN, stored per-run values reproduced;', {k: res[k]['E_dev AP50-95'] for k in res})
    ref = json.load(open(F.OUT / 'boxfit_eval.json'))['K-A1']['E_dev AP50-95']; c = analyze(('K', 'A1'), 'records', (('K', 'A1'),))[1]['K-A1']['E_dev AP50-95']
    assert all(c[k] == ref[k] for k in ref), (c, ref); print('YOLOv5s K - A1 reproduced', c)
    n = len(SEEDS); rng = np.random.default_rng(0)
    for shift, want in ((2, 'supported'), (-2, 'reversed'), (.1, 'equivalent'), (.8, 'inconclusive')):  # constructed cases
        d = rng.normal(0, .1 if abs(shift) != .8 else .6, n); ap = {**{('a', s): (50 + shift + x) / 100 for s, x in zip(SEEDS, d)}, **{('b', s): .5 for s in SEEDS}}
        got = Q.contrast(ap, {k: [v] * 200 for k, v in ap.items()}, [tuple(rng.choice(SEEDS, n)) for _ in range(200)], 'a', 'b')['label']
        assert got == want, (shift, got)
    f = lambda l0, l1: summary({k: {'E_dev AP50-95': {'label': l}, 'Vv AP50-95': {'mean': v}, 'Hv AP50-95': {'mean': 1}} for k, l, v in (('K-A0', l0, 1), ('K-A1', l1, -1))}, 40)
    assert [f(*x)['case'] for x in (('supported',) * 2, ('supported', 'reversed'), ('inconclusive', 'supported'))] == \
        ['H8 supported', 'K - A0 supported, K - A1 not', 'K - A0 not supported'] and f('supported', 'supported')['negative mean, to be stated'] == ['K-A1 on Vv']
    try:
        main()
    except AssertionError as e:
        print('refused as intended:', e)
    else:
        raise SystemExit('the evaluation ran although runs are missing')
    print('check passed')


def main():
    assert all(done(a, s) for a in ARMS for s in SEEDS), 'all 24 runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    F.V5S = Detector; F.ckpt = lambda a, s: PROJECT / f'M_{a}_s{s}'
    sets, cache = dev_sets(), {}
    for s in SEEDS:
        for a in ARMS:
            F.records(a, s, sets, cache, sub=SUB)
    tab, res = analyze(ARMS, SUB, PAIRS)
    ms = {a: {t: [[round(float(np.mean(x)), 2), round(float(np.std(x, ddof=1)), 2)] for x in np.array([tab[a, s][t] for s in SEEDS]).T] for t in tab[a, 42]} for a in ARMS}
    out = {'summary': summary(res, ms['A0']['E_dev'][0][0]), 'mean_sd (AP50-95, AP50, AP75)': ms, **res,
           'AP': {f'{a}_s{s}': {t: [round(float(x), 2) for x in v] for t, v in d.items()} for (a, s), d in tab.items()}}
    json.dump(out, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
