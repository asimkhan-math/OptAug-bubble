"""Q1 of REVISION3_analysis_plan.md: AP at IoU 0.50 and 0.75 from the stored evaluation records. No detector is run. Usage: python ablations/revision3_ap.py"""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
EV = Path(__file__).resolve().parents[1] / 'ablation_runs_final' / 'eval'
SETS = {'records': ('T1', 'T2'), 'records_G': None, 'records_C': None, 'records_test': None, 'records_frcnn': ('T1', 'T2')}


def curve(rec):
    import final_physaug_eval as F
    cnt = np.arange(1, len(rec['img']) + 1); n = float(np.sum(rec['npos'])); v = []
    for k in range(10):
        tp = np.cumsum(rec['tp'][k]); v.append(100 * F.dl.compute_ap_coco(tp / n, tp / cnt)[0])
    return v[0], v[5], float(np.mean(v))


def job(f):
    r = pickle.load(open(f, 'rb')); want = SETS[f.parent.name]
    r = {f.parent.name[-1]: r} if 'tp' in r else r
    return f.parent.name, f.stem, {t: curve(x) for t, x in r.items() if want is None or t in want}


def ci(d):
    d = np.array(d); q = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return [round(float(x), 2) for x in (d.mean(), d.mean() - q, d.mean() + q)]


if __name__ == '__main__':
    fs = [f for s in SETS for f in sorted((EV / s).glob('*.pkl')) if 'boxes' not in f.stem]; V = {}
    with ProcessPoolExecutor(6) as ex:
        for s, run, r in ex.map(job, fs):
            a, seed = run.rsplit('_s', 1)
            for t, v in r.items(): V.setdefault(('F' if 'frcnn' in s else 'Y') + ' ' + t, {}).setdefault(a, {})[int(seed)] = v
    for d in ('Y', 'F'):  # E = mean of T1 and T2
        V[d + ' E'] = {a: {s: tuple((np.array(V[d + ' T1'][a][s]) + V[d + ' T2'][a][s]) / 2) for s in x} for a, x in V[d + ' T1'].items()}
    V['Y Etest'] = {a: {s: tuple((np.array(V['Y Vt'][a][s]) + V['Y Ht'][a][s]) / 2) for s in x} for a, x in V['Y Vt'].items()}
    out = {}
    for t, A in V.items():
        o = out[t] = {'mean AP50, AP75, AP50-95': {a: [round(float(x), 2) for x in np.mean(list(v.values()), 0)] for a, v in A.items()}}
        for a, b in (('K', 'A0'), ('K', 'A1'), ('K0', 'A0'), ('K0', 'A1'), ('A2', 'A0'), ('A2', 'A1'), ('A2', 'P'), ('A2', 'R'), ('K', 'R'), ('K', 'M'), ('A2', 'K'), ('K', 'P'), ('K', 'PASTA'), ('K', 'OAMIX'), ('M', 'A1'), ('R', 'A1'), ('A1', 'A0')):
            if a in A and b in A:
                S = sorted(set(A[a]) & set(A[b])); o[f'{a}-{b}'] = {'n': len(S), **{k: ci([A[a][s][j] - A[b][s][j] for s in S]) for j, k in enumerate(('AP50', 'AP75', 'AP50-95'))}}
    json.dump(out, open(EV / 'revision3_ap.json', 'w'), indent=1)
    for t, o in out.items():
        print('==', t)
        for k, v in o.items(): print('  ', k, v)
