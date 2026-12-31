"""Faster R-CNN: flat dark fill (K) against baseline (A0) and generic augmentation (A1).
Protocol: ablations/SECOND_DETECTOR_preregistration.md (run once).

Usage:  python ablations/frcnn_eval.py --check   # reproduces the frozen YOLOv5s contrast A2 - M; needs no new run
        python ablations/frcnn_eval.py           # the single evaluation, after all 24 runs
Only T1, T2 and the validation sets are read. The locked test splits and setup G are never opened here.
"""
import json
import sys

import numpy as np

import polarity_eval as Q
from frcnn_train import PROJECT, Detector

F, SEEDS, IND = Q.F, Q.SEEDS, Q.IND
ARMS, SUB = ('A0', 'A1', 'K'), 'records_frcnn'
RESULT = F.OUT / 'frcnn_eval.json'


def done(a, s):
    return (PROJECT / f'logs/D_{a}_s{s}.done').exists() and (PROJECT / f'D_{a}_s{s}/weights/last.pt').exists()


def check():
    ref = json.load(open(F.OUT / 'polarity_eval.json'))['secondary E_ind: A2-M']
    sets = F.target_lists(); bE, picks = Q.boot(('A2', 'M'), sets)
    c = Q.contrast(Q.e_ind(Q.load(('A2', 'M'))), bE, picks, 'A2', 'M'); print(c)
    assert c == ref; print('check passed')


def main():
    assert all(done(a, s) for a in ARMS for s in SEEDS), 'all 24 runs must be finished first'
    assert not RESULT.exists(), f'{RESULT} exists: the evaluation has already been run'
    F.V5S = Detector; F.ckpt = lambda a, s: PROJECT / f'D_{a}_s{s}'
    sets, cache = F.target_lists(), {}
    rec = {(a, s): F.records(a, s, sets, cache, sub=SUB) for a in ARMS for s in SEEDS}
    ap = Q.e_ind(rec); tab = {k: {**{t: F.ap_w(v[t]) for t in ('T1', 'T2', 'S', 'Vv', 'Hv')}, 'E_ind': ap[k]} for k, v in rec.items()}
    bE, picks = Q.Z.boot_all(ARMS, SUB, IND, {t: np.array([b for _, b in sets[t]]) for t in IND})
    c = {f'{a}-{b}': Q.contrast(ap, bE, picks, a, b) for a, b in (('K', 'A0'), ('K', 'A1'), ('A1', 'A0'))}
    res = {'mean_sd_x100': {a: {t: [round(100 * float(f([tab[a, s][t] for s in SEEDS])), 2) for f in (np.mean, lambda x: np.std(x, ddof=1))]
                                for t in tab[a, 42]} for a in ARMS},
           'primary E_ind: K-A0': c['K-A0'], 'primary E_ind: K-A1': c['K-A1'], 'secondary E_ind: A1-A0': c['A1-A0'],
           'H7 supported': c['K-A0']['label'] == c['K-A1']['label'] == 'supported',
           'per_set_mean': {f'K-{b}': {t: round(100 * float(np.mean([tab['K', s][t] - tab[b, s][t] for s in SEEDS])), 2) for t in tab['K', 42]}
                            for b in ('A0', 'A1')},
           'AP': {f'{a}_s{s}': {t: round(float(x), 4) for t, x in v.items()} for (a, s), v in tab.items()}}
    json.dump(res, open(RESULT, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'AP'}, indent=1))


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
