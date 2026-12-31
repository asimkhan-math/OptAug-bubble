"""Leakage-free re-split of the bubble dataset (DEIR rev4, data-integrity protocol).

The source contains two families (verified by image correlation on 2026-12-09):
  * video frames, stems `00001`..`00800`: consecutive frames correlate at 0.997, and correlation reaches
    the scene baseline (~0.78) after ~20 frames. These are split CHRONOLOGICALLY into contiguous
    train | val | test segments, dropping a guard band of --guard frames at the start of val and test.
  * independent images, stems `img_NNNNN`: grouped by base stem (stripping `_augN`), merged with exact
    or near-exact duplicates by 64-bit dHash (also vs. horizontal flip, Hamming <= --hash-dist), and
    split by group with a fixed seed.
Augmented copies stay with their original. Val/test keep only original (non-`_aug`) images.
A non-video image that hash-matches a video frame is put in train (conservative).
The source is never modified: files are hard-linked (or copied) into --dst.

Example:
    python ablations/regroup_split.py --src datasets/raw --dst datasets/ours
"""
import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

IMG = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
SPLITS = ('train', 'val', 'test')


def stem_base(stem):
    return re.sub(r'_aug\d+$', '', stem)


def is_video(base):
    return re.fullmatch(r'\d+', base) is not None


def dhash(img):
    a = np.asarray(img.convert('L').resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int(np.packbits((a[:, 1:] > a[:, :-1]).ravel()).view('>u8')[0])


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def place(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def nlabels(lp):
    return sum(1 for ln in open(lp) if ln.strip()) if lp.exists() else 0


def main(o):
    src, dst = Path(o.src), Path(o.dst)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f'{dst} is not empty; choose a new --dst')
    items = []  # (old_split, image_path, label_path, base)
    for s in SPLITS:
        for p in sorted((src / 'images' / s).iterdir()):
            if p.suffix.lower() in IMG:
                items.append((s, p, src / 'labels' / s / (p.stem + '.txt'), stem_base(p.stem)))
    n = len(items)
    vid = np.array([is_video(it[3]) for it in items])
    print(f'{n} images: {vid.sum()} video-family, {(~vid).sum()} independent-family')

    # ---- independent family: stem + hash grouping (hash never links two video frames)
    h = np.zeros(n, np.uint64)
    hf = np.zeros(n, np.uint64)
    for i, it in enumerate(items):
        im = Image.open(it[1])
        h[i], hf[i] = dhash(im), dhash(im.transpose(Image.FLIP_LEFT_RIGHT))
    uf = UF(n)
    first = {}
    for i, it in enumerate(items):
        if it[3] in first:
            uf.union(i, first[it[3]])
        else:
            first[it[3]] = i
    to_train = set()
    merges = 0
    for i in np.nonzero(~vid)[0]:
        d = np.minimum(popcount64(h[i] ^ h), popcount64(h[i] ^ hf))
        d[i] = 99
        for j in np.nonzero(d <= o.hash_dist)[0]:
            if vid[j]:
                to_train.add(int(i))
            elif uf.find(int(i)) != uf.find(int(j)):
                uf.union(int(i), int(j))
                merges += 1
    groups = {}
    for i in np.nonzero(~vid)[0]:
        groups.setdefault(uf.find(int(i)), []).append(int(i))
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print(f'independent family: {len(groups)} groups, {merges} hash merges, largest groups {sizes[:5]}')
    big = max(groups.values(), key=len)
    if len(big) > 50:  # a chained hash component must not become a whole evaluation split: keep it in train
        to_train.update(big)
        print(f'  largest group ({len(big)} images) forced to train')

    # ratios are defined over ORIGINAL images (distinct base stems), the independent sampling unit;
    # offline _aug copies follow their original and are not counted.
    rng = np.random.default_rng(o.seed)
    gids = list(groups)
    norig = {g: len({items[i][3] for i in groups[g]}) for g in gids}
    forced = {g for g in gids if any(i in to_train for i in groups[g])}
    N, F = sum(norig.values()), sum(norig[g] for g in forced)
    p_tr = (o.ratios[0] * N - F) / (N - F)  # train share among non-forced groups so the total hits the target
    p_va = o.ratios[1] * N / (N - F)
    free = [g for g in gids if g not in forced]
    dens = np.array([np.mean([nlabels(items[i][2]) for i in groups[g]]) for g in free])
    bins = np.digitize(dens, np.quantile(dens, [0.2, 0.4, 0.6, 0.8]))
    split_of = {i: 'train' for g in forced for i in groups[g]}
    for b in np.unique(bins):
        idx = [free[k] for k in np.nonzero(bins == b)[0]]
        rng.shuffle(idx)
        tot, c = sum(norig[g] for g in idx), 0
        for g in idx:
            u = (c + norig[g] / 2) / tot
            c += norig[g]
            s = 'train' if u < p_tr else 'val' if u < p_tr + p_va else 'test'
            for i in groups[g]:
                split_of[i] = s

    # ---- video family: chronological contiguous segments with guard bands
    frames = sorted({int(items[i][3]) for i in np.nonzero(vid)[0]})
    nf = len(frames)
    nk = nf - 2 * o.guard  # frames kept; ratios apply to these, guards sit between segments
    ntr, nva = int(round(nk * o.ratios[0])), int(round(nk * o.ratios[1]))
    b1, b2 = ntr + o.guard, ntr + o.guard + nva  # val starts at b1, test starts at b2 + guard
    seg = {}
    for k, f in enumerate(frames):
        seg[f] = 'train' if k < ntr else None if k < b1 else 'val' if k < b2 else None if k < b2 + o.guard else 'test'
    for i in np.nonzero(vid)[0]:
        split_of[int(i)] = seg[int(items[i][3])]
    guard_dropped = sum(1 for i in np.nonzero(vid)[0] if split_of[int(i)] is None)

    # ---- write
    stats = {s: {'images': 0, 'instances': 0, 'video_images': 0, 'dropped_aug': 0, 'dropped_dup': 0} for s in SPLITS}
    rows, seen = [], set()
    for i, (old, ip, lp, base) in enumerate(items):
        s = split_of[i]
        if s is None:
            continue
        if s != 'train' and '_aug' in ip.stem and not o.keep_aug_eval:
            stats[s]['dropped_aug'] += 1
            continue
        if s != 'train' and (s, base) in seen:  # same original present in several old splits: keep one
            stats[s]['dropped_dup'] += 1
            continue
        seen.add((s, base))
        name = f'{old}__{ip.name}'  # unique even if stems collide across old splits
        place(ip, dst / 'images' / s / name)
        if lp.exists():
            place(lp, dst / 'labels' / s / (Path(name).stem + '.txt'))
        stats[s]['images'] += 1
        stats[s]['instances'] += nlabels(lp)
        stats[s]['video_images'] += int(vid[i])
        rows.append([s, base, 'video' if vid[i] else 'independent', old, ip.name, name])

    # ---- verification
    bs = {}
    for s, base, *_ in rows:
        bs.setdefault(base, set()).add(s)
    stems_cross = sum(len(v) > 1 for v in bs.values())
    gap = {}
    for s, base, fam, *_ in rows:
        if fam == 'video':
            gap.setdefault(s, []).append(int(base))
    min_gap = min((abs(a - b) for s1 in gap for s2 in gap if s1 < s2 for a in set(gap[s1]) for b in set(gap[s2])),
                  default=None)
    print(f'verification: base stems in >1 split = {stems_cross}; min frame distance between video splits = {min_gap}')

    with open(dst / 'split_manifest.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['split', 'base', 'family', 'old_split', 'old_name', 'new_name'], *rows])
    report = {'src': str(src), 'seed': o.seed, 'ratios': o.ratios, 'guard_frames': o.guard, 'hash_dist': o.hash_dist,
              'independent_groups': len(groups), 'hash_merges': merges, 'video_frames': nf,
              'video_images_dropped_by_guard': guard_dropped, 'stats': stats,
              'stems_in_multiple_splits': stems_cross, 'min_video_frame_gap_between_splits': min_gap}
    (dst / 'split_report.json').write_text(json.dumps(report, indent=2))
    (dst / 'bubble_grouped.yaml').write_text(
        f"path: {dst.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: ['bubble']\n")
    orig = {sp: len({(r[1]) for r in rows if r[0] == sp}) for sp in SPLITS}
    tot = sum(orig.values())
    report['originals'] = orig
    (dst / 'split_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(stats, indent=2))
    print('originals per split:', orig, {sp: round(orig[sp] / tot, 3) for sp in SPLITS})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--ratios', type=float, nargs=3, default=[0.7, 0.2, 0.1], help='train val test')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--guard', type=int, default=20, help='video frames dropped at each split boundary')
    ap.add_argument('--hash-dist', type=int, default=4)
    ap.add_argument('--keep-aug-eval', action='store_true', help='keep _aug copies in val/test (not recommended)')
    main(ap.parse_args())
