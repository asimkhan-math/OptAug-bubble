"""R2 of ablations/REVISION_analysis_plan.md: 10,000 draws on T1/T2, 20- and 100-frame video blocks. Exact AP, evaluated only at true positives
(precision maxima lie there). First 1,000 draws use the frozen random stream, so they must reproduce the published intervals."""
import json, pickle, sys
import numpy as np, torch
import final_physaug_eval as F
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; T = ('T1', 'T2'); dev = 'cuda:0'
X = np.linspace(0, 1, 101)


def draws(blocks):
    rng = np.random.default_rng(0); seeds, W = [], {t: [] for t in T}
    ub = {t: np.unique(blocks[t]) for t in T}
    for _ in range(N):
        seeds.append(rng.choice(list(F.SEEDS), 8, replace=True))
        for t in T: W[t].append(np.bincount(np.searchsorted(ub[t], rng.choice(ub[t], len(ub[t]), replace=True)), minlength=len(ub[t])))
    return np.array(seeds), {t: torch.tensor(np.array(W[t]).T, dtype=torch.float32, device=dev) for t in T}


def ap_boot(rec, blk, W):  # blk: block index per image; W: blocks x draws
    nb = W.shape[0]; bd = blk[rec['img']]; npos = np.bincount(blk, weights=rec['npos'], minlength=nb) @ W.cpu().numpy().astype(float); out = 0
    q = X[:, None] * npos[None]; need = np.ceil(q); need = np.where((need - 1) / npos >= X[:, None], need - 1, need); need = np.where(need / npos < X[:, None], need + 1, need)
    need = torch.tensor(need.T.copy(), dtype=torch.float32, device=dev)
    onehot = torch.zeros((len(bd), nb), device=dev); onehot[torch.arange(len(bd)), torch.tensor(bd, device=dev)] = 1; CA = onehot.cumsum(0)
    for k in range(10):
        i = torch.tensor(np.flatnonzero(rec['tp'][k]), device=dev); ct = onehot[i].cumsum(0); ca = CA[i]; res = []
        for a in range(0, W.shape[1], 1000):
            w = W[:, a:a + 1000]; tp = (ct @ w).T.contiguous(); cnt = (ca @ w).T
            p = (tp / cnt.clamp(min=1)).flip(1).cummax(1)[0].flip(1); j = torch.searchsorted(tp, need[a:a + 1000].contiguous())
            res.append((p.gather(1, j.clamp(max=p.shape[1] - 1)) * (j < p.shape[1])).mean(1))
        out = out + torch.cat(res)
    return (out / 10).cpu().numpy()


sets = F.target_lists(); res = {}
arms = {**{a: ('records', a) for a in ('A2', 'K', 'A1', 'A0', 'P', 'R', 'M', 'PASTA')}, **{'D_' + a: ('records_frcnn', a) for a in ('A0', 'A1', 'K')}}
pairs = [('A2', b) for b in ('P', 'PASTA', 'R', 'A1', 'A0', 'K', 'M')] + [('K', b) for b in ('A0', 'A1', 'P', 'M', 'PASTA')] + [('D_K', 'D_A0'), ('D_K', 'D_A1')]
for name, div in (('20 frames', 1), ('100 frames', 5)):
    blocks = {t: np.array([b for _, b in sets[t]]) for t in T}; blocks['T1'] = blocks['T1'] // div
    S, W = draws(blocks); idx = {t: np.searchsorted(np.unique(blocks[t]), blocks[t]) for t in T}; E = {}
    for a, (sub, f) in arms.items():
        for s in F.SEEDS:
            r = pickle.load(open(F.OUT / sub / f'{f}_s{s}.pkl', 'rb')); E[a, s] = np.mean([ap_boot(r[t], idx[t], W[t]) for t in T], 0)
    pos = np.array([[F.SEEDS.index(x) for x in row] for row in S]); res[name] = {'video blocks': int(len(np.unique(blocks['T1'])))}
    for a, b in pairs:
        d = np.stack([E[a, s] - E[b, s] for s in F.SEEDS], 1); v = 100 * np.take_along_axis(d, pos, 1).mean(1)
        res[name][f'{a}-{b}'] = {str(n): np.percentile(v[:n], [2.5, 97.5]).round(3).tolist() for n in (1000, N)}; print(name, a, b, res[name][f'{a}-{b}'], flush=True)
json.dump(res, open(F.OUT / 'revision_boot.json', 'w'), indent=1)
