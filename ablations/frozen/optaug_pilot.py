"""Imaging augmentations for the cross-setup pilot (ablations/PILOT_OPTAUG_preregistration.md, section 4).

generic(img)                -> illumination field, tone, space-variant defocus, Poisson-Gaussian noise (each p=0.5)
bubble(img, boxes, rng)     -> re-render each labelled bubble with a geometrical-optics transmittance profile
apply(img, boxes, mode)     -> mode 'generic' (A1) or 'bubble' (A2 = bubble then generic)

img: HxWx3 uint8 (grey stored as BGR); boxes: Nx4 pixel xyxy. Labels are never changed.
"""
import math
import os

import cv2
import numpy as np

N_REL = 1.333
_B = np.linspace(0.0, 1.0 / N_REL - 1e-6, 4001)
_D = np.degrees(2.0 * (np.arcsin(N_REL * _B) - np.arcsin(_B)))  # deviation, monotone in b


def core_radius(theta_deg):
    """Largest normalized impact parameter whose transmitted ray deviates by <= theta."""
    return float(np.interp(theta_deg, _D, _B))


def _grf(h, w, sigma_frac, rng):
    s = max(h, w) * sigma_frac
    k = 4  # work at 1/4 scale
    g = rng.standard_normal((max(h // k, 4), max(w // k, 4))).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), max(s / k, 1.0))
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    return g / (g.std() + 1e-6)


def generic(img, rng):
    x = img[..., 0].astype(np.float32) / 255.0  # grey
    h, w = x.shape
    if rng.random() < 0.5:  # illumination field
        x = x * np.exp(_grf(h, w, rng.uniform(0.08, 0.3), rng) * rng.uniform(0.0, 0.25))
    if rng.random() < 0.5:  # tone
        x = np.clip(x, 0, 1) ** rng.uniform(0.6, 1.6)
        m = float(np.median(x))
        x = m + (x - m) * rng.uniform(0.6, 1.4)
    if rng.random() < 0.5:  # space-variant defocus
        b = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 2.0))
        a = 1.0 / (1.0 + np.exp(-2.0 * _grf(h, w, 0.15, rng)))
        x = a * b + (1 - a) * x
    if rng.random() < 0.5:  # Poisson-Gaussian sensor noise
        k = rng.uniform(20, 200)
        x = rng.poisson(np.clip(x, 0, 1.5) * k).astype(np.float32) / k
        x = x + rng.standard_normal(x.shape).astype(np.float32) * rng.uniform(0, 6) / 255.0
    x = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.repeat(x[..., None], 3, axis=2)


def _smoothstep(e0, e1, v):
    t = np.clip((v - e0) / np.maximum(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def bubble(img, boxes, rng, alpha=None):
    g = img[..., 0].astype(np.float32)
    h, w = g.shape
    bx = np.asarray(boxes, np.float32).reshape(-1, 4)
    if not len(bx):
        return img
    side = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1])
    ok = (np.minimum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) >= 6) & (bx[:, 0] > 1) & (bx[:, 1] > 1) \
        & (bx[:, 2] < w - 2) & (bx[:, 3] < h - 2)
    if not ok.any():
        return img
    # background: grey closing removes dark bubbles (computed at 1/4 scale)
    k = int(min(1.2 * side.max(), max(h, w))) // 4 * 2 + 1
    small = cv2.resize(g, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(k // 4 * 2 + 1, 3),) * 2))
    bg = cv2.GaussianBlur(cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    # one sampled optical setup per image
    if rng.random() < 0.3:
        rho_c = rng.uniform(0.75, 0.9)
    else:
        rho_c = core_radius(math.exp(rng.uniform(math.log(1.0), math.log(82.0))))
    l_rim, l_core = rng.uniform(0.03, 0.5), rng.uniform(0.7, 1.0)
    a_keep = rng.uniform(0.0, 0.3) if alpha is None else alpha
    T = np.ones((h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    for (x1, y1, x2, y2) in bx[ok]:
        cx, cy, ax, ay = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 2, 1), max((y2 - y1) / 2, 1)
        r = (ax + ay) / 2
        X0, X1 = int(max(x1 - 3, 0)), int(min(x2 + 4, w))
        Y0, Y1 = int(max(y1 - 3, 0)), int(min(y2 + 4, h))
        yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
        rho = np.sqrt(((xx + 0.5 - cx) / ax) ** 2 + ((yy + 0.5 - cy) / ay) ** 2)
        wpx = max(rng.uniform(0, 0.15) * r, 0.5) / r  # defocus width in normalized radius
        rc = min(rho_c * rng.uniform(0.9, 1.1), 0.95)
        outer = 1 - _smoothstep(1 - wpx, 1 + wpx, rho)          # 1 inside bubble, 0 outside
        core = 1 - _smoothstep(rc - wpx, rc + wpx, rho)         # 1 inside bright core
        t = 1 - outer + outer * (l_rim + (l_core - l_rim) * core)
        T[Y0:Y1, X0:X1] *= t
        # whole box (+2 px, feathered 1 px) is replaced, so no original edge leaks outside the rendered ellipse
        dx = np.maximum(np.maximum(x1 - (xx + 0.5), (xx + 0.5) - x2), 0)
        dy = np.maximum(np.maximum(y1 - (yy + 0.5), (yy + 0.5) - y2), 0)
        m = 1 - _smoothstep(2.0, 3.0, np.maximum(dx, dy))
        mask[Y0:Y1, X0:X1] = np.maximum(mask[Y0:Y1, X0:X1], m)
    for (x1, y1, x2, y2) in bx[~ok]:  # bubbles not re-rendered keep their original pixels
        mask[int(max(y1, 0)):int(min(y2 + 1, h)), int(max(x1, 0)):int(min(x2 + 1, w))] = 0
    new = bg * T
    new = (1 - a_keep) * new + a_keep * g
    out = mask * new + (1 - mask) * g
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, axis=2)


_RNG = None


def apply(img, boxes, mode=None):
    global _RNG
    mode = mode or os.environ.get('OPTAUG', '')
    if not mode:
        return img
    if _RNG is None:
        _RNG = np.random.default_rng((os.getpid() * 7919 + int(os.environ.get('OPTAUG_SEED', '0'))) % 2 ** 32)
    if mode == 'bubble' and _RNG.random() < 0.5:
        img = bubble(img, boxes, _RNG)
    if mode in ('generic', 'bubble'):
        img = generic(img, _RNG)
    return img
