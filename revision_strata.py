"""R1 of ablations/REVISION_analysis_plan.md. Usage: python ablations/revision_strata.py ARM..   (inference)  |  --report"""
import json, pickle, sys
import cv2, numpy as np, torch
from scipy import stats
from torchvision.ops import box_iou
import final_physaug_eval as F
OUTD = F.OUT / 'revision_strata'; ARMS = ('A0', 'A1', 'K', 'A2'); T = ('T1', 'T2')
SZ = ('small', 'medium', 'large'); OV = ('isolated', 'light', 'heavy')


def attrs(g, w, h):
    k = 640 / max(w, h); s = np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))
    x = np.clip(np.minimum(g[:, None, 2], g[None, :, 2]) - np.maximum(g[:, None, 0], g[None, :, 0]), 0, None)
    y = np.clip(np.minimum(g[:, None, 3], g[None, :, 3]) - np.maximum(g[:, None, 1], g[None, :, 1]), 0, None)
    I = x * y; np.fill_diagonal(I, 0); o = I.max(1) / np.maximum(s ** 2, 1e-9)
    b = (g[:, 0] <= 2) | (g[:, 1] <= 2) | (g[:, 2] >= w - 2) | (g[:, 3] >= h - 2)
    return np.digitize(s * k, [16, 32]), np.where(o <= 0, 0, np.where(o < .3, 1, 2)), b.astype(int)


def infer(arms):
    sets = {t: v for t, v in F.target_lists().items() if t in T}; ims = {}
    for a in arms:
        for s in F.SEEDS:
            f = OUTD / f'{a}_s{s}.pkl'
            if f.exists(): continue
            det = F.V5S(str(F.ckpt(a, s) / 'weights' / 'best.pt'), torch.device('cuda:0'), 640); R = {}
            for t, items in sets.items():
                R[t] = []
                for p, _ in items:
                    if p not in ims: ims[p] = cv2.imread(str(p))
                    b, c = det(ims[p]); R[t].append((b.astype(np.float32), c.astype(np.float32)))
            f.parent.mkdir(exist_ok=True); pickle.dump(R, open(f, 'wb')); del det; torch.cuda.empty_cache(); print(a, s, flush=True)


def one(a, s, sets, GT):
    R = pickle.load(open(OUTD / f'{a}_s{s}.pkl', 'rb')); ref = pickle.load(open(F.OUT / f'records/{a}_s{s}.pkl', 'rb')); out = {}
    for t in T:
        C, M, D, X = [], [], [], []; off = 0; gs, go, gb = [], [], []
        for (b, c), (g, (z, o, e), k) in zip(R[t], GT[t]):
            iou = box_iou(torch.tensor(b), torch.tensor(g)).numpy() if len(b) and len(g) else np.zeros((len(b), len(g)))
            m = np.stack([np.asarray(F.dl.match(iou, thr)) if iou.size else np.full(len(c), -1) for thr in F.IOUS])
            X.append(np.where(m[0] >= 0, iou[np.arange(len(c)), np.maximum(m[0], 0)], np.nan) if iou.size else np.full(len(c), np.nan))
            C.append(c); M.append(np.where(m >= 0, m + off, -1)); off += len(g)
            D.append(np.digitize(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) * k, [16, 32])); gs.append(z); go.append(o); gb.append(e)
        c = np.concatenate(C); q = np.argsort(-c, kind='stable'); c = c[q]; M = np.concatenate(M, 1)[:, q]; D = np.concatenate(D)[q]; X = np.concatenate(X)[q]
        gs, go, gb = map(np.concatenate, (gs, go, gb)); n = len(gs); r = {}
        ap = lambda tp, npos: F.dl.compute_ap_coco(np.cumsum(tp) / npos, np.cumsum(tp) / np.arange(1, len(tp) + 1))[0]
        r['AP'] = np.mean([ap(M[k] >= 0, n) for k in range(10)]); assert abs(r['AP'] - F.ap_w(ref[t])) < 2e-4, (a, s, t, r['AP'], F.ap_w(ref[t]))
        for j, name in enumerate(SZ):
            v = []
            for k in range(10):
                cls = np.where(M[k] >= 0, gs[np.maximum(M[k], 0)], D) == j; v.append(ap(M[k][cls] >= 0, (gs == j).sum()))
            r['AP ' + name] = np.mean(v)
        tp = np.cumsum(M[0] >= 0); f1 = 2 * tp / (np.arange(1, len(tp) + 1) + n); i = int(f1.argmax()); hit = np.zeros(n, bool); mm = M[0][:i + 1]; hit[mm[mm >= 0]] = True
        r['F1'], r['precision'], r['recall'] = f1[i], tp[i] / (i + 1), hit.mean()
        for lab, names in ((gs, SZ), (go, OV), (gb, ('interior', 'border'))):
            for j, name in enumerate(names): r['R ' + name] = hit[lab == j].mean()
        ii = np.full(n, np.nan); u = M[0][:i + 1]; ii[u[u >= 0]] = X[:i + 1][u >= 0]
        for j, name in enumerate(SZ): r['IoU ' + name] = np.nanmean(ii[gs == j])
        out[t] = r
    return out


def report():
    sets = {t: v for t, v in F.target_lists().items() if t in T}; GT = {t: [] for t in T}
    for t in T:
        for p, _ in sets[t]:
            h, w = cv2.imread(str(p), 0).shape; g = F.E.load_gt(p, w, h); GT[t].append((g, attrs(g, w, h), 640 / max(w, h)))
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(a, s) for a in ARMS for s in F.SEEDS]
    with ProcessPoolExecutor(6) as ex: V = dict(zip(jobs, ex.map(one, *zip(*jobs), [sets] * 32, [GT] * 32)))
    res = {t: {} for t in T}; keys = list(V['A0', 42]['T1'])
    for t in T:
        for k in keys:
            x = {a: np.array([100 * V[a, s][t][k] for s in F.SEEDS]) for a in ARMS}; res[t][k] = {a: [round(v.mean(), 2), round(v.std(ddof=1), 2)] for a, v in x.items()}
            for a, b in (('K', 'A0'), ('K', 'A1'), ('A2', 'A1')):
                d = x[a] - x[b]; q = stats.t.ppf(.975, 7) * d.std(ddof=1) / 8 ** .5; res[t][k][f'{a}-{b}'] = [round(d.mean(), 2), round(d.mean() - q, 2), round(d.mean() + q, 2), int((d > 0).sum())]
        res[t]['n'] = {nm: int(sum((g[1][i] == j).sum() for g in GT[t])) for i, ns in enumerate((SZ, OV, ('interior', 'border'))) for j, nm in enumerate(ns)}
    json.dump(res, open(F.OUT / 'revision_strata.json', 'w'), indent=1, default=float)
    for t in T:
        print(t, res[t]['n'])
        for k in keys: print(f'{k:13s}', *[f'{a} {res[t][k][a][0]:6.2f}' for a in ARMS], '|', *[f'{c} {res[t][k][c]}' for c in ('K-A0', 'K-A1', 'A2-A1')])


if __name__ == '__main__':
    torch.set_num_threads(1); report() if '--report' in sys.argv else infer(sys.argv[1:])
