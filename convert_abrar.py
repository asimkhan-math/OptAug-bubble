"""Abrar & Liu 2026 (Zenodo 10.5281/zenodo.24124953, CC BY 4.0), Experimental part only -> YOLO boxes + block manifest.

Box = the annotation's bbox. The 126 mask-only (RLE, iscrowd = 1) annotations are single bubbles (area/bbox ~ pi/4,
checked by eye) and are kept as ordinary objects. Block = recording session: images whose static background detail
(labelled bubbles masked out, high-passed, 1/4 scale) correlates > 0.8, joined into connected components.
Usage: python ablations/convert_abrar.py <extracted> <yolo out>
"""
import collections, csv, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
SRC, DST, THR = Path(sys.argv[1]) / 'new', Path(sys.argv[2]), 0.8
j = json.load(open(next((SRC / 'annotations').glob('*.json')), encoding='utf8'))
im = sorted([i for i in j['images'] if i['file_name'].startswith('Experimental/')], key=lambda i: i['file_name'])
by = collections.defaultdict(list)
for a in j['annotations']:
    by[a['image_id']].append(a['bbox'])
for d in ('images', 'labels'):
    (DST / d / 'all').mkdir(parents=True, exist_ok=True)


def bg(i):
    g = cv2.imdecode(np.fromfile(SRC / i['file_name'], np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    m = np.ones_like(g)
    for x, y, w, h in by[i['id']]:
        m[max(int(y) - 6, 0):int(y + h) + 7, max(int(x) - 6, 0):int(x + w) + 7] = 0
    q = lambda z: cv2.resize(z, (128, z.shape[0] // 4), interpolation=cv2.INTER_AREA)
    return q(np.clip((g - cv2.GaussianBlur(g, (0, 0), 12)) * m, -25, 25)), q(m)


with ThreadPoolExecutor(6) as ex:
    R = list(ex.map(bg, im))
par = list(range(len(im)))


def root(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x


H = np.array([r[0].shape[0] for r in R])
for h in np.unique(H):
    k = np.where(H == h)[0]
    M = np.stack([(R[i][1] > .99).ravel() for i in k]).astype(np.float32); X = np.stack([R[i][0].ravel() for i in k]) * M
    C = (X @ X.T) / np.sqrt((X ** 2 @ M.T) * (M @ (X ** 2).T) + 1e-6)
    for a, b in zip(*np.where(np.triu(C > THR, 1))):
        par[root(k[a])] = root(k[b])
ids = {r: n for n, r in enumerate(dict.fromkeys(root(i) for i in range(len(im))))}
rows = []
for n, i in enumerate(im):
    f = Path(i['file_name']); W, Hh = i['width'], i['height']; dst = DST / 'images/all' / f.name
    if not dst.exists():
        os.link(SRC / f, dst)
    L = [f'0 {(x + w / 2) / W:.6f} {(y + h / 2) / Hh:.6f} {w / W:.6f} {h / Hh:.6f}' for x, y, w, h in by[i['id']]]
    (DST / 'labels/all' / (f.stem + '.txt')).write_text('\n'.join(L) + '\n'); rows.append((f.name, ids[root(n)], W, Hh, len(L)))
with open(DST / 'manifest.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['file', 'block', 'width', 'height', 'n_boxes']); w.writerows(rows)
c = collections.Counter(r[1] for r in rows); print('images', len(rows), 'boxes', sum(r[4] for r in rows), 'blocks', len(c), sorted(c.values(), reverse=True))
