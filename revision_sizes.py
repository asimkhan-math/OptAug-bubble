"""Q1 of ablations/REVISION2_analysis_plan.md. Usage: python ablations/revision_sizes.py --infer (source val only) | --report"""
import json, pickle, sys
import cv2, numpy as np, torch
from scipy import stats
from torchvision.ops import box_iou
import final_physaug_eval as F
from revision_strata import OUTD, ARMS, T
SRC = F.OUT / 'revision_sizes'
KEYS = ('count', 'count_abs_img', 'mean_d', 'sauter', 'area', 'w1')


def infer():
    items = F.target_lists()['S']; ims = [cv2.imread(str(p)) for p, _ in items]
    for a in ARMS:
        for s in F.SEEDS:
            f = SRC / f'{a}_s{s}.pkl'
            if f.exists(): continue
            det = F.V5S(str(F.ckpt(a, s) / 'weights' / 'best.pt'), torch.device('cuda:0'), 640)
            R = [tuple(x.astype(np.float32) for x in det(im)) for im in ims]
            f.parent.mkdir(exist_ok=True); pickle.dump(R, open(f, 'wb')); del det; torch.cuda.empty_cache(); print(a, s, flush=True)


def f1_conf(R, G):
    """Confidence that maximizes F1 at IoU 0.5, and that F1."""
    c, tp = [], []
    for (b, s), g in zip(R, G):
        iou = box_iou(torch.tensor(b), torch.tensor(g, dtype=torch.float32)).numpy() if len(b) and len(g) else np.zeros((len(b), len(g)))
        c.append(s); tp.append(np.asarray(F.dl.match(iou, 0.5)) >= 0 if iou.size else np.zeros(len(s), bool))
    c, tp = np.concatenate(c), np.concatenate(tp); o = np.argsort(-c, kind='stable'); t = np.cumsum(tp[o])
    f = 2 * t / (np.arange(1, len(t) + 1) + sum(map(len, G))); i = int(f.argmax()); return float(c[o][i]), float(f[i])


dia = lambda b: np.sqrt(np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)).astype(float)


def quantities(R, G, thr):
    P = [dia(b[s >= thr]) for b, s in R]; L = [dia(g) for g in G]; p, l = np.concatenate(P), np.concatenate(L)
    rel = lambda x, y: 100 * (x / y - 1)
    return [rel(len(p), len(l)), 100 * np.mean([abs(len(x) - len(y)) / len(y) for x, y in zip(P, L) if len(y)]), rel(p.mean(), l.mean()),
            rel((p ** 3).sum() / (p ** 2).sum(), (l ** 3).sum() / (l ** 2).sum()), rel((p ** 2).sum(), (l ** 2).sum()), 100 * stats.wasserstein_distance(p, l) / l.mean()]


def one(a, s, GT):
    S = pickle.load(open(SRC / f'{a}_s{s}.pkl', 'rb')); R = pickle.load(open(OUTD / f'{a}_s{s}.pkl', 'rb')); cs, fs = f1_conf(S, GT['S']); out = {'conf_S': cs, 'F1_S': fs}
    for t in T:
        ct, ft = f1_conf(R[t], GT[t]); out[t] = {'conf_T': ct, 'F1_T': ft, 'source': quantities(R[t], GT[t], cs), 'target': quantities(R[t], GT[t], ct)}
    return out


def report():
    sets = F.target_lists(); GT = {}
    for t in (*T, 'S'):
        GT[t] = []
        for p, _ in sets[t]: h, w = cv2.imread(str(p), 0).shape; GT[t].append(np.asarray(F.E.load_gt(p, w, h)).reshape(-1, 4))
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(a, s) for a in ARMS for s in F.SEEDS]
    with ProcessPoolExecutor(6) as ex: V = dict(zip(jobs, ex.map(one, *zip(*jobs), [GT] * len(jobs))))
    ref = json.load(open(F.OUT / 'revision_strata.json')); res = {'conf_S': {a: [round(V[a, s]['conf_S'], 3) for s in F.SEEDS] for a in ARMS}}
    for t in T:
        for a in ARMS:  # the target F1 must reproduce the strata analysis
            m = 100 * np.mean([V[a, s][t]['F1_T'] for s in F.SEEDS]); assert abs(m - ref[t]['F1'][a][0]) < .02, (t, a, m, ref[t]['F1'][a])
        for op in ('source', 'target'):
            r = res[f'{t} {op}'] = {}
            for i, k in enumerate(KEYS):
                x = {a: np.array([V[a, s][t][op][i] for s in F.SEEDS]) for a in ARMS}; r[k] = {a: [round(v.mean(), 2), round(v.std(ddof=1), 2)] for a, v in x.items()}
                for a, b in (('K', 'A0'), ('K', 'A1'), ('A2', 'A1')):
                    d = np.abs(x[a]) - np.abs(x[b]); q = stats.t.ppf(.975, 7) * d.std(ddof=1) / 8 ** .5
                    r[k][f'|{a}|-|{b}|'] = [round(d.mean(), 2), round(d.mean() - q, 2), round(d.mean() + q, 2), int((d < 0).sum())]
                print(f'{t} {op:6s} {k:13s}', *[f'{a} {r[k][a][0]:7.2f}' for a in ARMS], '|', *[f'{c} {r[k][c]}' for c in r[k] if '|' in c], flush=True)
    print(res['conf_S']); json.dump(res, open(F.OUT / 'revision_sizes.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    torch.set_num_threads(1); infer() if '--infer' in sys.argv else report()
