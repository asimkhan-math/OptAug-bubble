"""Follow-up to Q1, added after its numbers were seen: recall by size, overlap and border (as revision_strata.py) at the source threshold. CPU."""
import json, pickle
import cv2, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from scipy import stats
from torchvision.ops import box_iou
import final_physaug_eval as F
from revision_strata import OUTD, ARMS, T, SZ, OV, attrs
from revision_sizes import SRC, f1_conf
NM = (*SZ, *OV, 'interior', 'border')


def one(a, s, GT, AT):
    R = pickle.load(open(OUTD / f'{a}_s{s}.pkl', 'rb')); cs = f1_conf(pickle.load(open(SRC / f'{a}_s{s}.pkl', 'rb')), GT['S'])[0]; o = {}
    for t in T:
        for op, thr in (('source', cs), ('target', f1_conf(R[t], GT[t])[0])):
            H = []
            for (b, c), g in zip(R[t], GT[t]):
                b = b[c >= thr]; h = np.zeros(len(g), bool)
                if len(b) and len(g): m = np.asarray(F.dl.match(box_iou(torch.tensor(b), torch.tensor(g, dtype=torch.float32)).numpy(), .5)); h[m[m >= 0]] = True
                H.append(h)
            H = np.concatenate(H); o[t, op] = [100 * H[AT[t][i] == j].mean() for i, n in ((0, 3), (1, 3), (2, 2)) for j in range(n)]
    return o


if __name__ == '__main__':
    torch.set_num_threads(1); sets = F.target_lists(); GT, AT = {}, {}
    for t in (*T, 'S'):
        GT[t], at = [], []
        for p, _ in sets[t]: h, w = cv2.imread(str(p), 0).shape; g = np.asarray(F.E.load_gt(p, w, h)).reshape(-1, 4); GT[t].append(g); at.append(attrs(g, w, h)) if t != 'S' else None
        if t != 'S': AT[t] = [np.concatenate(x) for x in zip(*at)]
    J = [(a, s) for a in ARMS for s in F.SEEDS]
    with ProcessPoolExecutor(6) as ex: V = dict(zip(J, ex.map(one, *zip(*J), [GT] * len(J), [AT] * len(J))))
    ref = json.load(open(F.OUT / 'revision_strata.json')); res = {}; worst = 0
    for t in T:
        for i, k in enumerate(NM):
            worst = max(worst, *[abs(np.mean([V[a, s][t, 'target'][i] for s in F.SEEDS]) - ref[t]['R ' + k][a][0]) for a in ARMS])
            x = {a: np.array([V[a, s][t, 'source'][i] for s in F.SEEDS]) for a in ARMS}; r = res[f'{t} {k}'] = {a: round(float(v.mean()), 1) for a, v in x.items()}
            for a, b in (('K', 'A0'), ('K', 'A1')): d = x[a] - x[b]; q = stats.t.ppf(.975, 7) * d.std(ddof=1) / 8 ** .5; r[f'{a}-{b}'] = [round(float(v), 1) for v in (d.mean(), d.mean() - q, d.mean() + q)] + [int((d > 0).sum())]
            print(t, f'{k:9s}', r)
    print('largest deviation from the stored strata recall at the target threshold:', round(worst, 3)); json.dump(res, open(F.OUT / 'revision_strata_source.json', 'w'), indent=1)
