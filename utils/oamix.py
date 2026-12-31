"""OA-Mix, the augmentation of OA-DG (Lee et al., AAAI 2024), for gray images. Protocol: ablations/OAMIX_protocol.md.

Port of the official code (github.com/WoojuLee24/OA-DG, commit ba6d86e, GPL-3.0; mmdet/datasets/pipelines/oa_mix.py,
bbox_augmentation.py, augmix.py) with the values of its one-stage configuration without OA-Loss
(configs/OA-DG/cityscapes/yolov3_d53_mstrain-1024_20e_oamix.py). Same steps, same order of random draws. Two changes for speed:
one channel is processed, because all three are equal in gray images, and each box transform is computed only where its mask is not zero.
The spectral residual saliency (Hou and Zhang, CVPR 2007) follows staticSaliencySpectralResidual.cpp of OpenCV contrib, which is not installed here.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

SEVERITY, WIDTH = 10, 3
BOX_SCALE, OA_BOX_SCALE = (0.01, 0.1), (0.005, 0.1)  # random regions, share of the image area; aspect ratio from U(1/3, 3)
SPATIAL, SIGMA, SCORE_THRESH = 4, 0.3, 10
OPS = ('autocontrast', 'equalize', 'posterize', 'solarize', 'box rotate', 'box shear', 'box translate', 'bg rotate', 'bg shear', 'bg translate')


def saliency_map(g):
    """Spectral residual at 64 x 64, scaled to a maximum of 1 and resized to the input; the OpenCV calls of the C++ source in the same order."""
    x = cv2.resize(g, (64, 64), interpolation=cv2.INTER_LINEAR_EXACT).astype(np.float64)
    a, ang = cv2.cartToPolar(*cv2.split(cv2.dft(cv2.merge([x, np.zeros_like(x)]))))
    la = cv2.log(a + 1.0)
    c = cv2.dft(cv2.merge(cv2.polarToCart(cv2.exp(la - cv2.blur(la, (3, 3))), ang)), flags=cv2.DFT_INVERSE)
    m = cv2.GaussianBlur(cv2.cartToPolar(*cv2.split(c))[0], (5, 5), 8) ** 2
    return cv2.resize((m / max(m.max(), 1e-300)).astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR_EXACT)


def _score(g, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 - x1 < SPATIAL or y2 - y1 < SPATIAL:
        return -1
    return float(np.mean((saliency_map(g[y1:y2, x1:x2]) * 255).astype(np.uint8)))


def _soft_mask(box, h, w):
    """Blurred box mask, returned as (row slice, column slice, values) of its support; None if it is empty."""
    x1, y1, x2, y2 = (int(v // SPATIAL) for v in box)
    m = np.zeros((h // SPATIAL, w // SPATIAL), np.float32)
    m[y1:y2, x1:x2] = 1.0
    sx, sy = (x2 - x1) * SIGMA / 3 * 2, (y2 - y1) * SIGMA / 3 * 2
    if sx > 0 and sy > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=sx, sigmaY=sy)
    m = cv2.resize(m, (w, h))
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if not len(r):
        return None
    s = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
    return (*s, m[s].copy())


def _ious(b, boxes):
    if not len(boxes):
        return np.zeros(0, np.float32)
    a, b = np.asarray(boxes, np.float32), np.asarray(b, np.float32)
    i = np.maximum(np.minimum(a[:, 2], b[2]) - np.maximum(a[:, 0], b[0]), 0) * np.maximum(np.minimum(a[:, 3], b[3]) - np.maximum(a[:, 1], b[1]), 0)
    return i / np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def _random_boxes(h, w, scale, n, rng):
    out = []
    for _ in range(50):
        if len(out) >= n:
            break
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        s, r = rng.uniform(*scale) * h * w, 3 + (1 / 3 - 3) * rng.random()
        bw, bh = int(np.sqrt(s / r)), int(np.sqrt(s * r))
        if x + bw > w or y + bh > h or _ious((x, y, x + bw, y + bh), out).sum() > 1e-6:
            continue
        out.append((x, y, x + bw, y + bh))
    return out


def _matrix(kind, size, center, rng):
    """Affine matrix of one spatial transform. size: (width, height) that scales the translation."""
    axis = 0 if kind == 'rotate' else kind[1]
    lev = rng.uniform(0.1, SEVERITY)
    if kind == 'rotate':
        d = int(lev * 30 / 10)
        return cv2.getRotationMatrix2D(center, -d if rng.random() > 0.5 else d, 1.0)
    if kind[0] == 'shear':
        v = float(lev) * 0.3 / 10.0
        v = -v if rng.random() > 0.5 else v
        t = 0 if center is None else -v * center[1 - axis]
        return np.float32([[1, -v, -t], [0, 1, 0]] if axis == 0 else [[1, 0, 0], [-v, 1, -t]])
    v = int(lev * (size[axis] / 3) / 10)
    v = -v if rng.random() > 0.5 else v
    return np.float32([[1, 0, -v], [0, 1, 0]] if axis == 0 else [[1, 0, 0], [0, 1, -v]])


def _aug(g, boxes, soft, union, rng):
    """One randomly chosen operation on the whole image, on all labeled boxes, or on the background only."""
    op = OPS[int(rng.choice(len(OPS)))]
    if op == 'autocontrast':
        return np.asarray(ImageOps.autocontrast(Image.fromarray(g)))
    if op == 'equalize':
        return np.asarray(ImageOps.equalize(Image.fromarray(g)))
    if op == 'posterize':
        return np.asarray(ImageOps.posterize(Image.fromarray(g), 4 - int(rng.uniform(0.1, SEVERITY) * 4 / 10)))
    if op == 'solarize':
        return np.asarray(ImageOps.solarize(Image.fromarray(g), 256 - int(rng.uniform(0.1, SEVERITY) * 256 / 10)))
    where, kind = op.split()
    if kind != 'rotate':
        kind = (kind, 0 if rng.random() < 0.5 else 1)
    h, w = g.shape
    if where == 'bg':
        M = _matrix(kind, (w, h), (w / 2, h / 2) if kind == 'rotate' else None, rng)
        keep = np.maximum(union, cv2.warpAffine((union * 255).astype(np.uint8), M, (w, h)) / 255)
        return (keep * g + (1.0 - keep) * cv2.warpAffine(g, M, (w, h))).astype(np.uint8)
    out = g.copy()
    for b, s in zip(boxes, soft):
        x1, y1, x2, y2 = (int(v) for v in b)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        M = np.float64(_matrix(kind, (x2 - x1 + 1, y2 - y1 + 1), ((x1 + x2) / 2., (y1 + y2) / 2.), rng))
        if s is None:
            continue
        ys, xs, m = s
        M[:, 2] -= (xs.start, ys.start)
        q = 1.0 - m
        out[ys, xs] = (out[ys, xs] * q + cv2.warpAffine(out, M, (m.shape[1], m.shape[0])) * (1.0 - q)).astype(np.uint8)
    return out


def oamix(img, boxes, rng):
    g = np.ascontiguousarray(img[..., 0])
    h, w = g.shape
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    ws = np.float32(rng.dirichlet([1.0] * WIDTH))
    regions = _random_boxes(h, w, BOX_SCALE, int(rng.integers(1, 3)), rng)
    score, soft = [_score(g, b) for b in boxes], [_soft_mask(b, h, w) for b in boxes]
    union = np.zeros((h, w), np.float32)
    for s in soft:
        if s is not None:
            union[s[:2]] = np.maximum(union[s[:2]], s[2])
    # multi-level transformation: three chains of one to three steps; each region and the remainder get their own operation
    mix = np.zeros((h, w), np.float32)
    for i in range(WIDTH):
        a = g
        for _ in range(int(rng.integers(1, 4))):
            parts = [_aug(a, boxes, soft, union, rng)[y1:y2, x1:x2] for x1, y1, x2, y2 in regions]
            a = _aug(a, boxes, soft, union, rng).copy()
            for (x1, y1, x2, y2), p in zip(regions, parts):
                a[y1:y2, x1:x2] = p
        mix += ws[i] * a.astype(np.float32)
    # object-aware mixing: labeled boxes with low saliency and a few random regions get their own mixing weight
    target = [(s, c) for s, c in zip(soft, score) if c <= SCORE_THRESH]
    for b in _random_boxes(h, w, OA_BOX_SCALE, min(max(len(target), 1), 5), rng):
        over = [c for i, f, c in zip(_ious(b, boxes), boxes, score) if i > 0 and f[2] - f[0] >= 1 and f[3] - f[1] >= 1]
        target.append(((slice(b[1], b[3]), slice(b[0], b[2]), np.ones((b[3] - b[1], b[2] - b[0]), np.float32)), min(over, default=float('inf'))))
    m = float(rng.beta(1.0, 1.0))
    out, cover = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for s, c in target:
        k = np.float32(rng.uniform(0.0, 0.5 if c <= SCORE_THRESH else 1.0))
        if s is None:
            continue
        r, v = s[:2], s[2]
        top = np.maximum(cover[r], v)
        e = v - (cover[r] + v - top) * 0.5
        out[r] += (1.0 - k) * g[r] * e + k * mix[r] * e
        cover[r] = top
    out += (1.0 - m) * g * (1.0 - cover) + m * mix * (1.0 - cover)
    return np.repeat(np.clip(out, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
