"""Setup C: precision, recall and F1 (IoU 0.5) at the confidence chosen on the source stills. Descriptive, added after the single
evaluation; uses the stored detections and the thresholds of revision_sizes.json, runs no detector. Usage: python ablations/bubblebench_precision.py"""
import json, pickle
import numpy as np, torch
from torchvision.ops import box_iou
import bubblebench_eval as C
EV = C.F.OUT; src = json.load(open(EV / 'revision_sizes.json'))['conf_S']; G = [g for g, _, _ in C.truth(C.c_list())]; n = sum(map(len, G)); V = {}
for a in ('A0', 'A1', 'K', 'A2'):
    for i, s in enumerate(C.SEEDS):
        tp = m = 0
        for (b, c), g in zip(pickle.load(open(EV / f'records_C/{a}_s{s}_boxes.pkl', 'rb')), G):
            k = c >= src[a][i]; m += k.sum(); tp += (np.asarray(C.F.dl.match(box_iou(torch.tensor(b[k]).double(), torch.tensor(g).double()).numpy(), .5)) >= 0).sum() if k.any() else 0
        V[a, s] = 100 * np.array([tp / m, tp / n, 2 * tp / (m + n), m / n - 1])
ref = json.load(open(EV / 'bubblebench_eval.json'))['counts and sizes, % error, mean over seeds']['source']; res = {}
for a in ('A0', 'A1', 'K', 'A2'):
    v = np.mean([V[a, s] for s in C.SEEDS], 0); assert abs(v[3] - ref[a]['count']) < .006, (a, v[3]); res[a] = dict(zip(('precision', 'recall', 'F1'), v[:3].round(2)))
for a, b in (('K', 'A0'), ('K', 'A1')):
    res[f'{a}-{b}'] = {k: C.t_ci([(V[a, s] - V[b, s])[j] for s in C.SEEDS]) for j, k in enumerate(('precision', 'recall', 'F1'))}
json.dump(res, open(EV / 'bubblebench_precision.json', 'w'), indent=1, default=float); print(json.dumps(res, default=float))
