"""HZDR bubble set (Hessenkemper et al. 2022, CC BY 4.0) -> YOLO boxes. Box = tight bbox of each instance mask
(visible part). Grouped split: contiguous blocks of BLOCK image ids assigned 70/20/10 at random (seed 0)."""
import csv, shutil, sys
from pathlib import Path
import cv2, numpy as np
SRC, DST, BLOCK = Path(sys.argv[1]), Path(sys.argv[2]), 10
imgs = sorted((SRC / 'img').glob('*.png'), key=lambda p: int(p.stem))
blocks = sorted({int(p.stem) // BLOCK for p in imgs}); rng = np.random.default_rng(0); rng.shuffle(blocks)
n = len(blocks); cut = [round(.7 * n), round(.9 * n)]
split = {b: 'train' if i < cut[0] else 'val' if i < cut[1] else 'test' for i, b in enumerate(blocks)}
rows = []
for p in imgs:
    sp = split[int(p.stem) // BLOCK]; m = cv2.imread(str(SRC / 'mask' / p.name), cv2.IMREAD_UNCHANGED); H, W = m.shape
    lines = []
    for i in np.unique(m):
        if not i: continue
        ys, xs = np.where(m == i); x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        lines.append(f'0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}')
    for d in ('images', 'labels'): (DST / d / sp).mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, DST / 'images' / sp / f'hzdr_{p.stem}.png')
    (DST / 'labels' / sp / f'hzdr_{p.stem}.txt').write_text('\n'.join(lines) + '\n')
    rows.append((sp, p.stem, int(p.stem) // BLOCK, len(lines)))
with open(DST / 'split_manifest.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['split', 'orig_id', 'block', 'n_boxes']); w.writerows(rows)
(DST / 'hzdr.yaml').write_text(f'path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [bubble]\n')
for sp in ('train', 'val', 'test'):
    r = [x for x in rows if x[0] == sp]; print(sp, 'images', len(r), 'boxes', sum(x[3] for x in r))
