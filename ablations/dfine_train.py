"""D-FINE-S (official code, COCO weights) on the source stills. Protocol: ablations/MODERN_DETECTOR_protocol.md.

The images come from the YOLOv5 training loader (mosaic, affine, OPTAUG hook, HSV, flip), exactly as for Faster R-CNN (frcnn_train.py).
Model, loss, matching, optimizer groups, warmup and EMA are the official ones, used unchanged from ../third_party_dfine/D-FINE.
Mode and augmentation stream: env OPTAUG, OPTAUG_SEED. The EMA weights after the last epoch are kept; nothing is selected.

Usage:  python ablations/dfine_train.py --name M_A0_s42 --seed 42 --epochs N [--val-every 0]
"""
import argparse
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
PROJECT = ROOT / 'ablation_runs_dfine'
OFFICIAL = ROOT.parent / 'third_party_dfine'
CODE, WEIGHTS = OFFICIAL / 'D-FINE', OFFICIAL / 'weights/dfine_s_coco.pth'
CONFIG = CODE / 'configs/dfine/dfine_hgnetv2_s_coco.yml'


def official():
    """Import the official modules without their dataset, logging and profiling parts, which need packages that are not used here."""
    if 'src' not in sys.modules:
        for name in ('src', 'src.misc'):  # packages without their __init__, which would import those parts
            m = types.ModuleType(name); m.__path__ = [str(CODE / name.replace('.', '/'))]; sys.modules[name] = m
        d = types.ModuleType('src.data'); d.DataLoader = torch.utils.data.DataLoader; sys.modules['src.data'] = d
        import importlib
        sys.modules['src.misc'].dist_utils = importlib.import_module('src.misc.dist_utils')
        for name in ('src.core', 'src.nn', 'src.optim', 'src.zoo'):
            importlib.import_module(name)
    return sys.modules['src.core'].YAMLConfig(str(CONFIG), num_classes=1, HGNetv2={'pretrained': False})


def build(pretrained=True):
    """The official D-FINE-S with one class; all COCO tensors of equal shape are loaded, as in the official load_tuning_state."""
    cfg = official(); m = cfg.model
    if pretrained:
        s = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        s = s['ema']['module'] if 'ema' in s else s['model']; own = m.state_dict()
        new = [k for k, v in own.items() if k not in s or s[k].shape != v.shape]
        assert all('score_head' in k or 'denoising_class_embed' in k for k in new), new
        m.load_state_dict({k: v for k, v in s.items() if k in own and k not in new}, strict=False); m.new_layers = new
    return m, cfg


class Detector:
    """Same interface as probe_crossdomain.V5S: BGR image -> boxes (xyxy, original pixels), scores. All 300 boxes, no NMS."""

    def __init__(self, w, dev, sz=640):
        self.m, _ = build(False); self.m.load_state_dict(torch.load(Path(w).with_name('last.pt'), map_location='cpu', weights_only=True))
        self.m.to(dev).eval(); self.dev = dev

    @torch.no_grad()
    def __call__(self, im0):
        from utils.augmentations import letterbox
        from utils.general import scale_boxes
        im = letterbox(im0, 640, auto=False)[0][:, :, ::-1].transpose(2, 0, 1)
        o = self.m(torch.from_numpy(np.ascontiguousarray(im)).to(self.dev).float()[None] / 255)
        b, p = o['pred_boxes'][0] * 640, o['pred_logits'][0, :, 0].sigmoid()
        b = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        b = scale_boxes((640, 640), b, im0.shape); k = p.argsort(descending=True, stable=True)
        return b[k].cpu().numpy(), p[k].cpu().numpy()


def source_ap(w):
    """AP50-95 on S, the source validation stills; no other image set is opened."""
    import final_physaug_eval as F
    F.V5S = Detector; F.ckpt = lambda a, s: Path(w).parents[1]; tag = f'tmp_dfine_{Path(w).parents[1].name}'
    f = F.OUT / tag / 'S_s0.pkl'; f.unlink(missing_ok=True)
    r = F.records('S', 0, {'S': F.target_lists()['S']}, {}, sub=tag)['S']; f.unlink(); f.parent.rmdir()
    return 100 * F.ap_w(r)


def loader(seed, batch):
    """Identical to the loader of frcnn_train.py for the same seed and batch size."""
    from utils.dataloaders import LoadImagesAndLabels, seed_worker
    hyp = yaml.safe_load(open(ROOT / 'data/hyps/hyp.scratch-low.yaml', encoding='utf-8'))
    ds = LoadImagesAndLabels(str(ROOT / 'data/optaug/stills_train.txt'), 640, batch, augment=True, hyp=hyp, stride=32)
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch, shuffle=True, drop_last=True, num_workers=4, pin_memory=True, persistent_workers=True,
                                       collate_fn=LoadImagesAndLabels.collate_fn, worker_init_fn=seed_worker, generator=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--val-every', type=int, default=0)  # source val only; used for the schedule check, not in the study
    o = ap.parse_args()
    assert os.environ.get('OPTAUG_SEED') == str(o.seed), 'set OPTAUG_SEED to the seed'
    random.seed(o.seed); np.random.seed(o.seed); torch.manual_seed(o.seed); torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda:0'); m, cfg = build(); m.to(dev); crit = cfg.criterion.to(dev); dl = loader(o.seed, o.batch)
    opt = cfg.optimizer
    for g in opt.param_groups:  # official values are for batch 32; linear scaling
        g['lr'] *= o.batch / 32; g['initial_lr'] = g['lr']
    from src.optim import LinearWarmup, ModelEMA
    warm = LinearWarmup(torch.optim.lr_scheduler.MultiStepLR(opt, [10 ** 9]), 500); ema = ModelEMA(m, decay=0.9999, warmups=1000)
    amp = torch.cuda.amp.GradScaler(enabled=not o.no_amp); clip = cfg.yaml_cfg['clip_max_norm']; assert clip == 0.1
    out = PROJECT / o.name / 'weights'; out.mkdir(parents=True, exist_ok=True); n = len(dl)
    print(f'{o.name} OPTAUG={os.environ.get("OPTAUG", "")!r} seed {o.seed} images {len(dl.dataset)} it/epoch {n} epochs {o.epochs} batch {o.batch} amp {not o.no_amp} '
          f'new layers {len(m.new_layers)} groups {[(len(g["params"]), round(w, 9), g["weight_decay"]) for g, w in zip(opt.param_groups, warm.warmup_end_values)]}', flush=True)
    for e in range(o.epochs):
        m.train(); crit.train(); t0 = time.time(); tot = torch.zeros((), device=dev); skipped = 0; torch.cuda.reset_peak_memory_stats()
        for im, lab, _, _ in dl:
            x = im.to(dev, non_blocking=True).float() / 255; lab = lab.to(dev)
            T = [{'boxes': lab[lab[:, 0] == j, 2:], 'labels': lab[lab[:, 0] == j, 1].long()} for j in range(len(x))]
            with torch.autocast('cuda', enabled=not o.no_amp):
                y = m(x, targets=T)
            assert torch.isfinite(y['pred_boxes']).all(), 'boxes not finite'  # the official loss would hide this
            with torch.autocast('cuda', enabled=False):
                loss = sum(crit(y, T).values())
            assert torch.isfinite(loss), f'loss {loss}'
            amp.scale(loss).backward(); amp.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
            s0 = amp.get_scale(); amp.step(opt); amp.update(); opt.zero_grad(); skipped += amp.get_scale() < s0
            ema.update(m); warm.step(); tot += loss.detach()
        print(f'epoch {e} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_reserved() / 2**30:.2f}G loss {tot.item() / n:.4f} lr {opt.param_groups[-1]["lr"]:.2e} skipped {skipped}', flush=True)
        last = e == o.epochs - 1
        if last or (o.val_every and (e + 1) % o.val_every == 0):
            s = ema.module.state_dict(); bad = [k for k, v in s.items() if v.is_floating_point() and k != 'decoder.anchors' and not torch.isfinite(v).all()]
            assert not bad, f'weights not finite: {bad[:5]}'
            torch.save(s, out / 'last.pt')
            if o.val_every:
                print(f'epoch {e} source val AP {source_ap(out / "last.pt"):.2f}', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
