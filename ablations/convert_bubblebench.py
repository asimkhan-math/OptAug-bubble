"""BubbleBench (Cai et al. 2025, github.com/tangao1112/BubbleBench, MIT), real images only -> YOLO boxes + block manifest.

Box = the published bbox. Block = recording (file-name prefix). Also writes, per image, a mask of dark regions that carry
no label (published labels skip most merged clusters); it is used by one secondary endpoint only, never by the primary.
Usage: python ablations/convert_bubblebench.py "<BubbleBench_Cai2025>"
"""
import collections, csv, json, shutil, sys
from pathlib import Path
import cv2, numpy as np
R = Path(sys.argv[1]); D = R / 'yolo'
for d in ('images', 'labels', 'unlabeled'):
    (D / d / 'all').mkdir(parents=True, exist_ok=True)


def unlabeled_dark(g, polys):
    """Dark components (below 0.6 x local background) outside the labels grown by 3 px; specks and the channel wall are dropped."""
    bg = cv2.resize(cv2.medianBlur(cv2.resize(g, (126, 126), interpolation=cv2.INTER_AREA), 31), g.shape[::-1])
    lab = np.zeros_like(g)
    for p in polys:
        cv2.fillPoly(lab, [np.array(p).reshape(-1, 2).round().astype(np.int32)], 1)
    u = (g < 0.6 * np.maximum(bg, 120)).astype(np.uint8) * (1 - cv2.dilate(lab, np.ones((7, 7), np.uint8)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(u)
    keep = [q for q in range(1, n) if st[q, 2] < g.shape[1] / 2 and st[q, 4] >= 100 and min(st[q, 2], st[q, 3]) >= 10
            and st[q, 4] / (st[q, 2] * st[q, 3]) > .3]
    return np.isin(cc, keep).astype(np.uint8) * 255, len(keep)


rows, tot = [], 0
for part in ('train', 'val'):
    j = json.load(open(R / f'raw/annotations/instances_{part}2017.json', encoding='utf8')); by = collections.defaultdict(list)
    for a in j['annotations']:
        by[a['image_id']].append(a)
    for i in j['images']:
        f, W, H = i['file_name'], i['width'], i['height']; src = R / f'raw/{part}2017' / f; stem = Path(f).stem
        shutil.copyfile(src, D / 'images/all' / f)
        L = [f'0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}' for x, y, w, h in (a['bbox'] for a in by[i['id']])]
        (D / 'labels/all' / f'{stem}.txt').write_text('\n'.join(L) + '\n')
        m, k = unlabeled_dark(cv2.imread(str(src), 0), [p for a in by[i['id']] for p in a['segmentation']])
        cv2.imwrite(str(D / 'unlabeled/all' / f'{stem}.png'), m); tot += k
        rows.append((f, int(stem.split('_')[0]), W, H, len(L), k))
rows.sort()
with open(D / 'manifest.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['file', 'block', 'width', 'height', 'n_boxes', 'n_unlabeled_dark']); w.writerows(rows)
c = collections.Counter(r[1] for r in rows)
print('images', len(rows), 'boxes', sum(r[4] for r in rows), 'unlabeled dark regions', tot, 'blocks', len(c), dict(c))
