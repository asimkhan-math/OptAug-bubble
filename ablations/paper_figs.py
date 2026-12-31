"""Figures for the OPTAUG paper draft (writes to figs/).

fig_optics.pdf     ray deviation D(b) with total reflection, and radial transmittance profiles (optics vs ring control)
fig_examples.pdf   source training crops: original, OPTAUG rendering, OPTAUG full, dark fill, ring control, PhysAug
fig_paired.pdf     seed-paired E differences (A2 minus comparator) on the independent targets, the locked test and the unseen setup
Uses only source (stills train) images for the examples and the saved evaluation JSON files for the numbers.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import optaug as O  # noqa: E402

FIG = ROOT / 'figs'
FIG.mkdir(parents=True, exist_ok=True)
EV = ROOT / 'ablation_runs_final' / 'eval'
OURS = ROOT / 'datasets/ours'

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
S1, S2, S3 = '#257de0', '#f47230', '#00b894'
W, FS = 6.5, 8.5  # width (in) and text size (pt) at the printed size; AIP asks for labels of at least 8 pt
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': FS, 'axes.titlesize': FS, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'lines.linewidth': 2, 'pdf.fonttype': 42})


def smooth(e0, e1, v):
    return O._smoothstep(e0, e1, v)


def profile_optics(rho, rho_c, w=0.04, l_rim=0.2, l_core=0.9):
    outer = 1 - smooth(1 - w, 1 + w, rho)
    core = 1 - smooth(rho_c - w, rho_c + w, rho)
    return 1 - outer + outer * (l_rim + (l_core - l_rim) * core)


def profile_ring(rho, radii, levels, w=0.04):
    outer = 1 - smooth(1 - w, 1 + w, rho)
    inner = levels[0] + sum((levels[i + 1] - levels[i]) * smooth(radii[i] - w, radii[i] + w, rho) for i in range(3))
    return 1 - outer + outer * inner


def fig_optics():
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.2))
    b = np.linspace(0, 1, 1001)
    bt = b[b < 1 / O.N_REL]
    D = np.degrees(2 * (np.arcsin(O.N_REL * bt) - np.arcsin(bt)))
    a = ax[0]
    a.axvspan(1 / O.N_REL, 1, color='#efefef', lw=0)
    a.plot(bt, D, color=INK)
    a.text(0.875, 45, 'total\nreflection', ha='center', va='center', color=INK2)
    for th, c in ((10, S1), (40, S2), (75, S3)):
        rc = O.core_radius(th)
        a.plot([0, rc, rc], [th, th, 0], color=c, lw=1, ls=(0, (3, 2)))
        a.plot(rc, th, 'o', ms=5, color=c, mec='white', mew=1)
        a.text(0.02, th + 2, f'θ = {th}°', color=INK2)
    a.set_xlim(0, 1); a.set_ylim(0, 90)
    a.set_xlabel('normalized impact parameter b'); a.set_ylabel('ray deviation D(b) (degrees)')
    a.set_title('(a) deviation of a transmitted ray', loc='left', color=INK)
    a.grid(axis='y', color=GRID, lw=0.6); a.set_axisbelow(True)

    a = ax[1]
    rho = np.linspace(0, 1.25, 600)
    a.plot(rho, profile_optics(rho, -1), color='#b5b5b5', lw=6, label='flat profile')
    for th, c in ((10, S1), (40, S2), (75, S3)):
        rc = O.core_radius(th)
        a.plot(rho, profile_optics(rho, rc), color=c, label=f'core profile, θ = {th}° (ρc = {rc:.2f})')
    a.plot(rho, profile_ring(rho, [0.2, 0.45, 0.8], [0.6, 0.15, 0.85, 0.35]), color=INK2, lw=1.5,
           ls=(0, (4, 2)), label='ring control (one random draw)')
    a.set_xlim(0, 1.25); a.set_ylim(0, 1.05)
    a.set_xlabel('normalized image radius ρ'); a.set_ylabel('transmittance T(ρ)')
    a.set_title('(b) radial transmittance profiles', loc='left', color=INK)
    a.grid(axis='y', color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=FS, loc='lower center', ncol=2, labelcolor=INK2)
    fig.tight_layout(pad=.4, w_pad=1.5, rect=(0, .2, 1, 1))
    fig.savefig(FIG / 'fig_optics.pdf'); fig.savefig(FIG / 'fig_optics.png', dpi=200)


def fig_examples(names=('train__img_00006.jpg', 'train__img_01103.jpg', 'test__img_00294.jpg')):
    man = [r for r in csv.DictReader(open(OURS / 'split_manifest.csv', encoding='utf8'))
           if r['split'] == 'train' and r['family'] == 'independent']
    avail = {r['new_name'] for r in man}
    names = [n for n in names if n in avail] or [r['new_name'] for r in man[:3]]
    cols = ['original', 'OPTAUG core profile,\nrendering only', 'OPTAUG core profile\n+ imaging aug.', 'OPTAUG flat profile\n+ imaging aug.', 'ring control\n+ imaging aug.', 'PhysAug']
    fig, ax = plt.subplots(len(names), len(cols), figsize=(6.8, 1.2 * len(names) + 0.35), squeeze=False)
    for i, n in enumerate(names):
        img = cv2.imread(str(OURS / 'images/train' / n))
        h, w = img.shape[:2]
        lab = np.loadtxt(OURS / 'labels/train' / (Path(n).stem + '.txt'), ndmin=2)
        bx = np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                       (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)
        rng = np.random.default_rng(100 + i)
        rend = O.bubble(img, bx, np.random.default_rng(200 + i))
        full = O.generic(O.bubble(img, bx, np.random.default_rng(200 + i)), rng)
        fill = O.generic(O.bubble(img, bx, np.random.default_rng(200 + i), profile='fill'), np.random.default_rng(100 + i))
        ring = O.generic(O.bubble(img, bx, np.random.default_rng(300 + i), profile='ring'), np.random.default_rng(400 + i))
        pa = O.physaug(img, np.random.default_rng(500 + i))
        for j, im in enumerate((img, rend, full, fill, ring, pa)):
            a = ax[i, j]
            a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if i == 0:
                a.set_title(cols[j], fontsize=6.5, color=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / 'fig_examples.pdf', dpi=300); fig.savefig(FIG / 'fig_examples.png', dpi=200)
    print('example images:', names)


def paired():
    fin = json.load(open(EV / 'final_physaug_eval.json'))
    tst = json.load(open(EV / 'test_locked_eval.json'))
    new = json.load(open(EV / 'third_setup_eval.json')); g = new['G: A2 minus']
    d_a1 = json.load(open(EV / 'baseline_seeds_eval.json'))['A2-A1']['d']  # n = 8, supplementary seeds
    return {'independent targets (T1, T2)': [fin['H1 A2-P']['d'], fin['H2 A2-R']['d'], d_a1, new['E_ind: A2-K']['d']],
            'locked test (Vt, Ht)': [tst['A2-P']['d'], tst['A2-R']['d'], tst['A2-A1']['d'], None],
            'unseen setup (G)': [g[k]['d'] for k in ('P', 'R', 'A1', 'K')]}


def fig_paired():
    names = ['PhysAug', 'ring control', 'generic aug.', 'flat profile']
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True, sharex=True)
    for a, (title, rows) in zip(ax, paired().items()):
        a.axvline(0, color=AXIS, lw=0.8)
        a.axvline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
        for k, d in enumerate(rows):
            if d is None:
                a.text(1.25, k, 'not evaluated', va='center', fontsize=7, color=INK2)
                continue
            d = np.asarray(d, float); n = len(d)
            m, h = d.mean(), stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            a.plot(d, k + np.linspace(-0.1, 0.1, n), 'o', ms=4.5, color=S1, mec='white', mew=0.8, alpha=0.9)
            a.errorbar(m, k + 0.28, xerr=h, fmt='s', ms=4, color=INK, ecolor=INK, elinewidth=1.2, capsize=2)
            a.text(max(m + h + 0.25, 1.2), k + 0.28, f'{m:+.2f}' + (f' (n = {n})' if n != 8 else ''), va='center', fontsize=7, color=INK)
        a.set_title(title, loc='left', color=INK, fontsize=8)
        a.grid(axis='x', color=GRID, lw=0.6); a.set_axisbelow(True)
    ax[0].set_yticks(range(4)); ax[0].set_yticklabels(['vs ' + n for n in names]); ax[0].set_ylim(3.55, -0.4)
    ax[0].set_xlim(-1, 9); ax[1].set_xlabel('OPTAUG (core profile) minus comparator (AP50-95 points)')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_paired.pdf'); fig.savefig(FIG / 'fig_paired.png', dpi=200)


if __name__ == '__main__':
    fig_optics(); fig_examples(); fig_paired()
    print('written to', FIG)
