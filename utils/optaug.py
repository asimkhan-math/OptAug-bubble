"""Imaging augmentations for the cross-setup pilot (ablations/PILOT_OPTAUG_preregistration.md, section 4).

generic(img)                -> illumination field, tone, space-variant defocus, Poisson-Gaussian noise (each p=0.5)
bubble(img, boxes, rng)     -> re-render each labelled bubble with a geometrical-optics transmittance profile
apply(img, boxes, mode)     -> mode 'generic' (A1) or 'bubble' (A2 = bubble then generic)
Final study (ablations/FINAL_PHYSAUG_preregistration.md):
bubble(..., profile='ring') -> matched non-physical control: same boxes, support, background, defocus width, blending
                               and composition; only the radial profile is replaced by 3 random rings / 4 random levels
bubble(..., profile='fill') -> dark-fill control (ablations/THIRD_SETUP_preregistration.md): the optics profile without
                               its bright core, so each bubble is a uniform disc at the rim level; same random draws
bubble(..., profile='mix')  -> mixed-polarity fill (ablations/POLARITY_preregistration.md): 'fill', but in half of the
                               rendered images the contrast is mirrored, T -> 2 - T, so bubbles are brighter than the
                               backlight by the same relative amount; the image is then dimmed just enough not to clip
physaug(img, rng)           -> port of PhysAug_L (Xu et al., AAAI 2025; official code startracker0/PhysAug,
                               mmdet/datasets/transforms/physaug_l.py) with its Cityscapes config values
pasta(img, rng)             -> port of PASTA (Chattopadhyay et al., ICCV 2023; official code prithv1/mmdetection,
                               mmdet/datasets/pipelines/transforms.py) with its Sim10K detection values
                               (ablations/PASTA_preregistration.md)
mode 'fillonly'             -> 'fill' without the generic stage (ablations/RENDER_ONLY_protocol.md)
modes in VARIANTS           -> 'fill' with one choice changed (ablations/RENDER_CHOICES_protocol.md)
mode 'oamix'                -> OA-Mix of Lee et al., AAAI 2024 (utils/oamix.py; ablations/OAMIX_protocol.md)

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


# 'fill' with one choice changed; the random draws are those of 'fill'. keep: factor on the kept original fraction;
# rim: range of the fill level instead of (0.03, 0.5); rect: the fill covers the box instead of the inscribed ellipse
VARIANTS = {'fill_notrace': dict(keep=0.0), 'fill_black': dict(keep=0.0, rim=(0.0, 0.0)), 'fill_rect': dict(rect=True),
            'fill_wide': dict(rim=(0.03, 0.9)), 'fill_all': {}}  # fill_all: every image is rendered


def bubble(img, boxes, rng, alpha=None, profile='optics', keep=1.0, rim=None, rect=False):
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
    if profile == 'ring':  # non-physical: ring radii and levels unrelated to refraction or total reflection
        radii, levels = np.sort(rng.uniform(0.05, 0.95, 3)), rng.uniform(0.03, 1.0, 4)
    elif rng.random() < 0.3:
        rho_c = rng.uniform(0.75, 0.9)
    else:
        rho_c = core_radius(math.exp(rng.uniform(math.log(1.0), math.log(82.0))))
    if profile != 'ring':
        l_rim, l_core = rng.uniform(0.03, 0.5), rng.uniform(0.7, 1.0)
    if rim is not None:
        l_rim = rim[0] + (l_rim - 0.03) / 0.47 * (rim[1] - rim[0])  # same draw, other range
    a_keep = (rng.uniform(0.0, 0.3) if alpha is None else alpha) * keep
    T = np.ones((h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    for (x1, y1, x2, y2) in bx[ok]:
        cx, cy, ax, ay = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 2, 1), max((y2 - y1) / 2, 1)
        r = (ax + ay) / 2
        X0, X1 = int(max(x1 - 3, 0)), int(min(x2 + 4, w))
        Y0, Y1 = int(max(y1 - 3, 0)), int(min(y2 + 4, h))
        yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
        if rect:
            rho = np.maximum(np.abs(xx + 0.5 - cx) / ax, np.abs(yy + 0.5 - cy) / ay)
        else:
            rho = np.sqrt(((xx + 0.5 - cx) / ax) ** 2 + ((yy + 0.5 - cy) / ay) ** 2)
        wpx = max(rng.uniform(0, 0.15) * r, 0.5) / r  # defocus width in normalized radius
        outer = 1 - _smoothstep(1 - wpx, 1 + wpx, rho)          # 1 inside bubble, 0 outside
        if profile == 'ring':
            rk = np.minimum(radii * rng.uniform(0.9, 1.1), 0.95)
            inner = levels[0] + sum((levels[i + 1] - levels[i]) * _smoothstep(rk[i] - wpx, rk[i] + wpx, rho)
                                    for i in range(3))
            t = 1 - outer + outer * inner
        else:
            rc = min(rho_c * rng.uniform(0.9, 1.1), 0.95)
            core = 1 - _smoothstep(rc - wpx, rc + wpx, rho)     # 1 inside bright core
            if profile in ('fill', 'mix'):
                core = 0.0 * core
            t = 1 - outer + outer * (l_rim + (l_core - l_rim) * core)
        T[Y0:Y1, X0:X1] *= t
        # whole box (+2 px, feathered 1 px) is replaced, so no original edge leaks outside the rendered ellipse
        dx = np.maximum(np.maximum(x1 - (xx + 0.5), (xx + 0.5) - x2), 0)
        dy = np.maximum(np.maximum(y1 - (yy + 0.5), (yy + 0.5) - y2), 0)
        m = 1 - _smoothstep(2.0, 3.0, np.maximum(dx, dy))
        mask[Y0:Y1, X0:X1] = np.maximum(mask[Y0:Y1, X0:X1], m)
    for (x1, y1, x2, y2) in bx[~ok]:  # bubbles not re-rendered keep their original pixels
        mask[int(max(y1, 0)):int(min(y2 + 1, h)), int(max(x1, 0)):int(min(x2 + 1, w))] = 0
    gain = 1.0
    if profile == 'mix' and rng.random() < 0.5:  # drawn last, so all other draws are those of 'fill'
        T = 2.0 - T
        gain = 255.0 / max(255.0, float((bg * T * (mask > 0)).max()))  # 1 if nothing was rendered (empty mask)
    new = bg * T
    new = (1 - a_keep) * new + a_keep * g
    out = gain * (mask * new + (1 - mask) * g)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, axis=2)


_PA_GRID = None


def physaug(img, rng):
    """PhysAug_L as in the official code: random 3x3 filter (sigma ~ U(0, 4)) + |.| + per-channel min-max (global
    non-uniform illumination), then one planar wave per channel (freq k/1024, k in 1..1024; direction -pi*U{448 steps of
    [0, 1]}; unit l2 norm on a 1024 grid x 32; strength ~ Exp(mean 0.2)) resized to the image and added; then
    Lambda = 10^U(-3,-1) (1 - e^-U(0,10)) grey levels (<= 0.1, below 8-bit resolution, so it vanishes here as well)."""
    global _PA_GRID
    if _PA_GRID is None:
        g = np.linspace(-512, 512, 1024).astype(np.float32)
        _PA_GRID = np.meshgrid(g, g, indexing='ij')
    X, Y = _PA_GRID
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    K = rng.uniform(0, 4) * rng.standard_normal((3, 3)).astype(np.float32)
    K[1, 1] += 1.0
    f = np.abs(np.stack([cv2.filter2D(x[..., c], -1, K, borderType=cv2.BORDER_CONSTANT) for c in range(3)], -1))
    mn, mx = f.min(axis=(0, 1), keepdims=True), f.max(axis=(0, 1), keepdims=True)
    f = np.nan_to_num((f - mn) / (mx - mn + 1e-5), nan=1.0).clip(0, 1)
    f = (f * 255).astype(np.uint8).astype(np.float32) / 255.0          # official code quantizes here
    phases = -np.pi * np.linspace(0.0, 1.0, 448)
    aug = np.empty_like(f)
    for c in range(3):
        fr, ph = rng.integers(1, 1025) / 1024.0, phases[rng.integers(0, 448)]
        a = 2 * np.pi * fr * np.cos(ph) * X[:, 0]                # X varies along rows (meshgrid 'ij')
        b = 2 * np.pi * fr * np.sin(ph) * Y[0, :] - np.pi / 4
        wave = (np.outer(np.sin(a), np.cos(b)) + np.outer(np.cos(a), np.sin(b))).astype(np.float32)  # = sin(a+b)
        wave *= 32.0 / (np.linalg.norm(wave) + 1e-12)
        aug[..., c] = cv2.resize(rng.exponential(0.2) * wave, (w, h), interpolation=cv2.INTER_LINEAR)
    out = (np.clip(f + aug, 0, 1) * 255).astype(np.uint8).astype(np.float32)
    out += 10 ** rng.uniform(-3, -1) * (1 - math.exp(-rng.uniform(0, 10)))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


_PASTA_SIGMA = {}


def _pasta_sigma(h, w, alpha=3.0, k=2, beta=0.25):
    """Noise SD per spatial frequency, (alpha * d / d_max)^k + beta, on the grid of the official code (which has two zero
    entries for even sizes), shifted to FFT order."""
    if (h, w) not in _PASTA_SIGMA:
        a = [np.arange(-(n // 2), n // 2 + 1) if n % 2 else np.concatenate([np.arange(-(n // 2) + 1, 1), np.arange(0, n // 2)])
             for n in (w, h)]
        xx, yy = np.meshgrid(*a)
        d = np.sqrt(np.square(xx) + np.square(yy))
        _PASTA_SIGMA[h, w] = np.fft.fftshift((d * (alpha / d.max())) ** k + beta).astype(np.float32)
    return _PASTA_SIGMA[h, w]


def pasta(img, rng, noise=None):
    """PASTA as in the official detection code: the amplitude spectrum of each channel is multiplied by N(1, sigma^2) noise,
    independent per channel and frequency, with sigma growing with spatial frequency; the phase is kept. Amplitude times
    noise with the old phase equals spectrum times noise, so the polar form is not needed. Applied to every image."""
    from scipy import fft
    h, w = img.shape[:2]
    x = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    noise = rng.standard_normal((3, h, w), dtype=np.float32) if noise is None else noise
    f = fft.fft2(x, axes=(-2, -1)) * (1.0 + _pasta_sigma(h, w) * noise)
    out = np.clip(fft.ifft2(f, axes=(-2, -1)).real, 0, 1) * 255
    return out.astype(np.uint8).transpose(1, 2, 0)  # truncation as in ToPILImage


_RNG = None


def apply(img, boxes, mode=None):
    global _RNG
    mode = mode or os.environ.get('OPTAUG', '')
    if not mode:
        return img
    if _RNG is None:
        _RNG = np.random.default_rng((os.getpid() * 7919 + int(os.environ.get('OPTAUG_SEED', '0'))) % 2 ** 32)
    if mode == 'physaug':
        return physaug(img, _RNG)
    if mode == 'pasta':
        return pasta(img, _RNG)
    if mode == 'oamix':
        from utils.oamix import oamix
        return oamix(img, boxes, _RNG)
    if mode in VARIANTS:
        if _RNG.random() < (1.0 if mode == 'fill_all' else 0.5):
            img = bubble(img, boxes, _RNG, profile='fill', **VARIANTS[mode])
        return generic(img, _RNG)
    if mode in ('bubble', 'ring', 'fill', 'mix', 'fillonly') and _RNG.random() < 0.5:
        img = bubble(img, boxes, _RNG, profile={'bubble': 'optics', 'fillonly': 'fill'}.get(mode, mode))
    if mode in ('generic', 'bubble', 'ring', 'fill', 'mix'):
        img = generic(img, _RNG)
    return img
