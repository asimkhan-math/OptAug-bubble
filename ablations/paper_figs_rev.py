"""Figures added or changed in the revision. Usage: python ablations/paper_figs_rev.py pipeline|optics|profiles|examples|paired|detections|detections_c"""
import json, sys, csv, pickle
from pathlib import Path
import cv2, numpy as np
import paper_figs as P
from paper_figs import plt, O, FIG, EV, OURS, INK, INK2, GRID, AXIS, S1, S2, S3, W, FS

optics = P.fig_optics


def boxes(p, w, h):
    lab = np.loadtxt(str(p).replace('images', 'labels').rsplit('.', 1)[0] + '.txt', ndmin=2)
    return np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h, (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)


def backlight(g, bx):  # copy of the estimate in optaug.bubble
    h, w = g.shape; side = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]); k = int(min(1.2 * side.max(), max(h, w))) // 4 * 2 + 1
    s = cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA); b = cv2.morphologyEx(s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(k // 4 * 2 + 1, 3),) * 2))
    return cv2.GaussianBlur(cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)


def pipeline():
    """Image rule: among training stills with 8-20 boxes, no box at the border and largest box <= 25% of the width, the one with most overlapping boxes."""
    best = (-1, None)
    for p in open(P.ROOT / 'data/optaug/stills_train.txt').read().split('\n'):
        if not p.strip() or '_aug' in p: continue
        b = boxes(p.strip(), 640, 640)
        if not 8 <= len(b) <= 20 or b.min() < 2 or b.max() > 638 or (b[:, 2:] - b[:, :2]).max() > 160: continue
        i = np.clip(np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2]), 0, None).prod(2); np.fill_diagonal(i, 0)
        n = ((i.max(1) / (b[:, 2:] - b[:, :2]).prod(1)) > .1).sum()
        if n > best[0]: best = (n, p.strip())
    p = best[1]; print('image', p, 'overlapping', best[0]); im = cv2.imread(p); b = boxes(p, im.shape[1], im.shape[0]); g = im[..., 0].astype(np.float32)
    mk = lambda pr: O.bubble(im, b, np.random.default_rng(3), profile=pr)
    flat = mk('fill'); fin = O.generic(flat, np.random.default_rng(12))
    bx = im.copy()
    for q in b.astype(int): cv2.rectangle(bx, tuple(map(int, q[:2])), tuple(map(int, q[2:])), (224, 125, 37), 3)
    ims = [bx, np.repeat(backlight(g, b)[..., None], 3, 2).astype(np.uint8), flat, fin]
    t = ['(a) source image\nwith labels', '(b) estimated\nbacklight B', '(c) labeled bubbles\nredrawn', '(d) after the generic\nimaging stage']
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.05))
    for a, i, s in zip(ax, ims, t):
        a.imshow(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)); a.set_title(s, color=INK); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
    fig.subplots_adjust(.005, .01, .995, .8, wspace=.03); [fig.savefig(FIG / f'fig_pipeline.{e}', dpi=300) for e in ('pdf', 'png')]


def profiles():
    r = json.load(open(EV / 'revision_appearance.json')); rho = np.array(r['rho']); fig, ax = plt.subplots(1, 5, figsize=(W, 2.1), sharey=True)
    for a, (k, t) in zip(ax, (('Source', 'source (synthetic)'), ('T1', 'T1 (our video)'), ('T2', 'T2 (HZDR)'), ('G', 'G (Abrar, Liu)'), ('C', 'C (Cai et al.)'))):
        q = np.array(r[k]['profile']); a.axhspan(.03, .5, color='#efefef', lw=0); a.fill_between(rho, q[0], q[2], color=S1, alpha=.22, lw=0); a.plot(rho, q[1], color=S1)
        a.axvline(1, color=INK2, lw=.8, ls=(0, (4, 3))); a.set_title(f"{t}\nn = {r[k]['n profiles']:,}", loc='left', color=INK); a.set_xlim(0, 1.3); a.set_ylim(0, 1.2); a.grid(axis='y', color=GRID, lw=.6); a.set_axisbelow(True); a.set_xticks([0, .5, 1])
    ax[0].set_ylabel('relative intensity'); fig.supxlabel('normalized radius in the labeled box', fontsize=FS, color=INK2, y=.02); fig.subplots_adjust(.085, .23, .99, .82, wspace=.14)
    [fig.savefig(FIG / f'fig_profiles.{e}', dpi=200) for e in ('pdf', 'png')]


def examples(names=('train__img_00006.jpg', 'test__img_00294.jpg')):
    """First and last training still with 8-20 boxes; ten panels per image. Seeds are fixed; two panels use the first seed that shows a stated property."""
    from utils.oamix import oamix
    R = np.random.default_rng; fig, ax = plt.subplots(4, 5, figsize=(W, 6.8))
    for i, n in zip((0, 2), names):
        im = cv2.imread(str(OURS / 'images/train' / n)); b = boxes(OURS / 'images/train' / n, im.shape[1], im.shape[0])
        g = lambda x, k=100: O.generic(x, R(k + i)); mk = lambda pr, k=200: O.bubble(im, b, R(k + i), profile=pr)
        ring = next(k for k in range(301, 400) if (lambda r: (r.uniform(.05, .95, 3), r.uniform(.03, 1, 4))[1][3] > .7)(R(k + i)))
        mix = next(k for k in range(200, 300) if not np.array_equal(mk('mix', k), mk('fill', k))); print(n, len(b), 'boxes; ring seed', ring + i, 'mix seed', mix + i)
        T = [('original', im), ('K: flat profile\n+ imaging stage', g(mk('fill'))), ('A2: core profile\n+ imaging stage', g(mk('optics'))), ('K0: flat profile\nalone', mk('fill')), ('A1: imaging stage\nalone', g(im)),
             ('R: ring control\n+ imaging stage', g(mk('ring', 300), 400)), ('R: second draw,\nbright outer ring', g(mk('ring', ring), 400)), ('M: bright fill\n+ imaging stage', g(mk('mix', mix))), ('PhysAug', O.physaug(im, R(500 + i))), ('PASTA', O.pasta(im, R(600 + i)))]
        for a, (t, x) in zip(ax[i:i + 2].ravel(), T):
            a.imshow(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)); a.set_title(t, color=INK); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_visible(False)
    fig.tight_layout(pad=.5, w_pad=.3, h_pad=1); [fig.savefig(FIG / f'fig_examples.{e}', dpi=200) for e in ('pdf', 'png')]


def paired():
    """K (main text) and A2 (appendix) minus each comparator; differences are computed from the stored per-seed AP values."""
    from scipy import stats
    J = lambda f: json.load(open(EV / f'{f}.json')); z, c, t = J('third_setup_eval')['AP'], J('bubblebench_eval')['AP'], J('test_locked_eval'); sd = (42, 1, 2, 3, 4, 5, 6, 7)
    o = {**J('oamix_eval')['AP'], **z}; N = {'A0': 'baseline (A0)', 'A1': 'generic (A1)', 'P': 'PhysAug (P)', 'PASTA': 'PASTA', 'OAMIX': 'OA-Mix', 'R': 'ring control (R)'}
    e = lambda m, b: [100 * (o[f'{m}_s{s}']['E_ind'] - o[f'{b}_s{s}']['E_ind']) for s in sd]
    g = lambda m, b: None if f'{b}_s1' not in z else [100 * (z[f'{m}_s{s}']['G'] - z[f'{b}_s{s}']['G']) for s in sd]
    f = lambda m, b: None if f'{b}_s1' not in c else [100 * (c[f'{m}_s{s}']['AP'] - c[f'{b}_s{s}']['AP']) for s in sd]
    T, G, C = ('subsets T1, T2', e, (-1.5, 8)), ('additional setup G', g, (-1.5, 11)), ('additional setup C', f, (-3, 52)); H = ('held-out splits Vt, Ht', lambda m, b: t[f'A2-{b}']['d'], (-1.5, 11))
    for name, m, col, V, B, size in (('fig_paired', 'K', S2, (T, G, C), ('A0', 'A1', 'P', 'PASTA', 'OAMIX', 'R'), (W, 3.2)), ('fig_paired_core', 'A2', S1, (T, H, G, C), ('A0', 'A1', 'P', 'R'), (W, 2.7))):
        fig, ax = plt.subplots(1, len(V), figsize=size, sharey=True)
        for a, (title, get, xl) in zip(ax, V):
            a.axvline(0, color=AXIS, lw=.8); a.axvline(1, color=INK2, lw=.8, ls=(0, (4, 3)))
            for k, b in enumerate(B):
                d = get(m, b)
                if d is None:
                    a.text(xl[0] + .24 * (xl[1] - xl[0]), k, 'not scored', va='center', color=INK2); continue
                d = np.asarray(d, float); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5; mu = d.mean(); print(title, m, b, n, round(mu, 2), round(mu - h, 2), round(mu + h, 2))
                a.plot(d, k + np.linspace(-.1, .1, n) - .1, 'o', ms=4, color=col, mec='white', mew=.5, alpha=.9); a.errorbar(mu, k + .2, xerr=h, fmt='s', ms=3, color=INK, ecolor=INK, elinewidth=1, capsize=1.5)
                a.text(max(d.max(), mu + h) + .04 * (xl[1] - xl[0]), k + .04, f'{mu:+.1f}' + (f' (n = {n})' if n != 8 else ''), va='center', color=INK)
            a.set_title(title, loc='left', color=INK); a.set_xlim(*xl); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
        ax[0].set_yticks(range(len(B))); ax[0].set_yticklabels(['vs ' + N[b] for b in B]); ax[0].set_ylim(len(B) - .5, -.5)
        fig.supxlabel('difference in AP50-95 (percentage points)', fontsize=FS, color=INK2, y=.31 / size[1])
        h = [plt.Line2D([], [], color=col, marker='o', ls='', ms=5, mec='white'), plt.Line2D([], [], color=INK, marker='s', ms=3, lw=1)]
        fig.legend(h, ['one seed, ' + ('OPTAUG (K)' if m == 'K' else 'core profile (A2)'), 'mean and 95% interval'], loc='lower center', ncol=2, frameon=False, fontsize=FS, labelcolor=INK2)
        fig.tight_layout(pad=.4, rect=(0, .42 / size[1], 1, 1)); [fig.savefig(FIG / f'{name}.{x}', dpi=200) for x in ('pdf', 'png')]


def detections():
    """T1 and T2, seed 42, at each model's best-F1 confidence. Image rule: per set, the image at the median F1 difference K - A0. Second and fourth row: the
    window of 3/8 of the image width (3:2) that contains the centers of most labels missed by K; ties go to the first window in scan order."""
    import torch; from torchvision.ops import box_iou; import final_physaug_eval as F
    sets = F.target_lists(); FH, cw_ = 6.75, (W - .1) / 3; fig = plt.figure(figsize=(W, FH)); ax = np.empty((4, 3), object); y_ = FH
    for r, (gap, hh) in enumerate(((.36, .8), (.05, 2 / 3), (.4, .5), (.05, 2 / 3))):  # gap above the row (in), height / width of the panel
        y_ -= gap + hh * cw_
        for c in range(3): ax[r, c] = fig.add_axes([(.01 + c * (cw_ + .04)) / W, y_ / FH, cw_ / W, hh * cw_ / FH])
    D = {a: pickle.load(open(EV / f'revision_strata/{a}_s42.pkl', 'rb')) for a in ('A0', 'A1', 'K')}
    for row, t in enumerate(('T1', 'T2')):
        G = []
        for p, _ in sets[t]:
            h, w = cv2.imread(str(p), 0).shape; G.append(F.E.load_gt(p, w, h))
        M = {}
        for a in D:
            rs = []
            for (b, c), g in zip(D[a][t], G): rs.append((b, c, np.asarray(F.dl.match(box_iou(torch.tensor(b), torch.tensor(g)).numpy(), .5))))
            c = np.concatenate([x[1] for x in rs]); tp = np.concatenate([x[2] >= 0 for x in rs]); o = np.argsort(-c, kind='stable'); cs = np.cumsum(tp[o]); f1 = 2 * cs / (np.arange(1, len(cs) + 1) + sum(map(len, G))); th = c[o][f1.argmax()]
            M[a] = [(b[c >= th], m[c >= th]) for b, c, m in rs]; print(t, a, 'conf', round(float(th), 3), 'F1', round(float(f1.max()), 3))
        f = lambda a: np.array([2 * (m >= 0).sum() / (len(m) + len(g)) for (b, m), g in zip(M[a], G)]); d = f('K') - f('A0'); i = int(np.argsort(d, kind='stable')[len(d) // 2]); print(t, 'image', sets[t][i][0], 'dF1', d[i].round(3), 'median', np.median(d).round(3))
        im = cv2.imread(str(sets[t][i][0]), 0); H, B = im.shape; cw, ch = int(B * .375), int(B * .25); k_m = M['K'][i][1]
        ms = G[i][np.setdiff1d(np.arange(len(G[i])), k_m[k_m >= 0])]; cx, cy = (ms[:, 0] + ms[:, 2]) / 2, (ms[:, 1] + ms[:, 3]) / 2
        _, y0, x0 = max(((int(((cx >= x) & (cx < x + cw) & (cy >= y) & (cy < y + ch)).sum()), -y, -x) for y in range(0, H - ch + 1, 8) for x in range(0, B - cw + 1, 8))); y0, x0 = -y0, -x0; print(t, 'window', x0, y0, cw, ch)
        for a, x, z, n in zip(D, ax[2 * row], ax[2 * row + 1], ('baseline (A0)', 'generic (A1)', 'OPTAUG, flat (K)')):
            b, m = M[a][i]; x.imshow(im, cmap='gray', vmin=0, vmax=255); z.imshow(im, cmap='gray', vmin=0, vmax=255); lw = .6
            miss = np.setdiff1d(np.arange(len(G[i])), m[m >= 0]); 
            for q, col, ls in [(q, S1, '-') for q in b[m >= 0]] + [(q, S2, '-') for q in b[m < 0]] + [(q, '#d11141', (0, (2, 1.2))) for q in G[i][miss]]:
                for y, f_ in ((x, 1), (z, 1.8)): y.add_patch(plt.Rectangle(q[:2], q[2] - q[0], q[3] - q[1], fill=False, ec=col, lw=f_ * (lw if col == S1 else .9), ls=ls))
            z.set_xlim(x0, x0 + cw); z.set_ylim(y0 + ch, y0); z.set_xticks([]); z.set_yticks([])
            for e in ('w', INK): x.add_patch(plt.Rectangle((x0, y0), cw, ch, fill=False, ec=e, lw=1.6 if e == 'w' else .9, ls='-' if e == 'w' else (0, (1, 1))))
            for s in z.spines.values(): s.set_visible(True); s.set_color(INK2)
            x.set_title(f'{t}, {n}\n{(m >= 0).sum()} correct, {(m < 0).sum()} false, {len(miss)} missed', color=INK, loc='left'); x.set_xticks([]); x.set_yticks([])
            for s in x.spines.values(): s.set_visible(False)
    h = [plt.Line2D([], [], color=S1, lw=1), plt.Line2D([], [], color=S2, lw=1.3), plt.Line2D([], [], color='#d11141', lw=1.3, ls=(0, (2, 1.2)))]
    fig.legend(h, ['correct (IoU ≥ 0.5)', 'false positive', 'missed label'], loc='lower center', ncol=3, frameon=False, fontsize=FS, labelcolor=INK2)
    fig.savefig(FIG / 'fig_detections.pdf', dpi=300); fig.savefig(FIG / 'fig_detections.png', dpi=200)


def detections_c():
    """Setup C, seed 42, stored boxes, at each model's best-F1 confidence. Same image rule as detections()."""
    import bubblebench_eval as C; from revision_sizes import f1_conf; import torch; from torchvision.ops import box_iou
    it = C.c_list(); G = [g for g, _, _ in C.truth(it)]; M = {}
    for a in ('A0', 'A1', 'K'):
        R = pickle.load(open(EV / f'records_C/{a}_s42_boxes.pkl', 'rb')); th, f1 = f1_conf(R, G); print(a, 'conf', round(th, 3), 'F1', round(f1, 3))
        M[a] = [(b[c >= th], np.asarray(C.F.dl.match(box_iou(torch.tensor(b).double(), torch.tensor(g).double()).numpy(), .5))[c >= th]) for (b, c), g in zip(R, G)]
    f = lambda a: np.array([2 * (m >= 0).sum() / (len(m) + len(g)) for (b, m), g in zip(M[a], G)]); d = f('K') - f('A0'); i = int(np.argsort(d, kind='stable')[len(d) // 2]); print('image', it[i][0].name, 'dF1', d[i].round(3))
    im = cv2.imread(str(it[i][0]), 0); fig, ax = plt.subplots(1, 3, figsize=(W, 2.8))
    for a, x, n in zip(M, ax, ('baseline (A0)', 'generic (A1)', 'OPTAUG, flat (K)')):
        b, m = M[a][i]; x.imshow(im, cmap='gray', vmin=0, vmax=255); miss = np.setdiff1d(np.arange(len(G[i])), m[m >= 0])
        for q, col, ls in [(q, S1, '-') for q in b[m >= 0]] + [(q, S2, '-') for q in b[m < 0]] + [(q, '#d11141', (0, (2, 1.2))) for q in G[i][miss]]:
            x.add_patch(plt.Rectangle(q[:2], q[2] - q[0], q[3] - q[1], fill=False, ec=col, lw=.6 if col == S1 else .9, ls=ls))
        x.set_title(f'{n}\n{(m >= 0).sum()} correct, {(m < 0).sum()} false, {len(miss)} missed', color=INK, loc='left'); x.set_xticks([]); x.set_yticks([])
        for s in x.spines.values(): s.set_visible(False)
    h = [plt.Line2D([], [], color=S1, lw=1), plt.Line2D([], [], color=S2, lw=1.3), plt.Line2D([], [], color='#d11141', lw=1.3, ls=(0, (2, 1.2)))]
    fig.legend(h, ['correct (IoU ≥ 0.5)', 'false positive', 'missed label'], loc='lower center', ncol=3, frameon=False, fontsize=FS, labelcolor=INK2); fig.subplots_adjust(.005, .1, .995, .87, wspace=.02)
    fig.savefig(FIG / 'fig_detections_c.pdf', dpi=300); fig.savefig(FIG / 'fig_detections_c.png', dpi=200)


for k in sys.argv[1:]: globals()[k]()
