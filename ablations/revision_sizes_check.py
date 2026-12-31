"""Follow-up to Q1, added after its numbers were seen: precision, recall and F1 at the source threshold, and per-seed Sauter errors on T1. CPU."""
import json, pickle
import cv2, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from scipy import stats
from torchvision.ops import box_iou
import final_physaug_eval as F
from revision_strata import OUTD, ARMS, T
from revision_sizes import SRC, f1_conf, quantities, dia


def one(a, s, GT):
    cs, _ = f1_conf(pickle.load(open(SRC / f'{a}_s{s}.pkl', 'rb')), GT['S']); R = pickle.load(open(OUTD / f'{a}_s{s}.pkl', 'rb')); o = {}
    for t in T:
        tp = n = 0
        for (b, c), g in zip(R[t], GT[t]):
            b = b[c >= cs]; n += len(b)
            if len(b) and len(g): tp += int((np.asarray(F.dl.match(box_iou(torch.tensor(b), torch.tensor(g, dtype=torch.float32)).numpy(), .5)) >= 0).sum())
        N = sum(map(len, GT[t])); ct = f1_conf(R[t], GT[t])[0]
        o[t] = [100 * tp / n, 100 * tp / N, 200 * tp / (n + N), quantities(R[t], GT[t], ct)[3], max(dia(b[c >= ct]).max() for b, c in R[t] if (c >= ct).any()) / np.concatenate([dia(g) for g in GT[t]]).max(), ct]
    return o


if __name__ == '__main__':
    torch.set_num_threads(1); sets = F.target_lists(); GT = {}
    for t in (*T, 'S'):
        GT[t] = []
        for p, _ in sets[t]: h, w = cv2.imread(str(p), 0).shape; GT[t].append(np.asarray(F.E.load_gt(p, w, h)).reshape(-1, 4))
    J = [(a, s) for a in ARMS for s in F.SEEDS]
    with ProcessPoolExecutor(6) as ex: V = dict(zip(J, ex.map(one, *zip(*J), [GT] * len(J))))
    res = {}
    for t in T:
        for i, k in enumerate(('precision', 'recall', 'F1')):
            x = {a: np.array([V[a, s][t][i] for s in F.SEEDS]) for a in ARMS}; r = res[f'{t} {k}'] = {a: round(float(v.mean()), 2) for a, v in x.items()}
            for a, b in (('K', 'A0'), ('K', 'A1'), ('A2', 'A1')): d = x[a] - x[b]; q = stats.t.ppf(.975, 7) * d.std(ddof=1) / 8 ** .5; r[f'{a}-{b}'] = [round(float(v), 2) for v in (d.mean(), d.mean() - q, d.mean() + q)] + [int((d > 0).sum())]
            print(t, k, r)
    for a in ARMS: print(a, 'T1 Sauter error, target threshold, per seed', [round(V[a, s]['T1'][3], 1) for s in F.SEEDS], '| largest predicted / largest labeled d', [round(V[a, s]['T1'][4], 1) for s in F.SEEDS], '| target conf', [round(V[a, s]['T1'][5], 2) for s in F.SEEDS])
    for a in ARMS: print(a, 'T2 target conf', [round(V[a, s]['T2'][5], 2) for s in F.SEEDS])
    json.dump(res, open(F.OUT / 'revision_sizes_check.json', 'w'), indent=1)
