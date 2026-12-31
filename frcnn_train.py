"""Faster R-CNN R50-FPN (torchvision, COCO weights) on the source stills. Protocol: ablations/SECOND_DETECTOR_preregistration.md.

The images come from the YOLOv5 training loader (mosaic, affine, OPTAUG hook, HSV, flip), so that only detector, initialization
and optimization differ from the YOLOv5s study. Mode and augmentation stream: env OPTAUG, OPTAUG_SEED. The last checkpoint is kept.

Usage:  python ablations/frcnn_train.py --name D_A0_s42 --seed 42 [--epochs 24] [--val-every 0]
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
PROJECT = ROOT / 'ablation_runs_frcnn'


def build(pretrained=True):
    """Inference limits are those of the YOLOv5s study: confidence 0.001, NMS IoU 0.6, 1000 detections, long side 640."""
    m = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None, weights_backbone=None,
                                min_size=640, max_size=640, box_score_thresh=0.001, box_nms_thresh=0.6, box_detections_per_img=1000)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


class Detector:
    """Same interface as probe_crossdomain.V5S: BGR image -> boxes (xyxy, original pixels), scores."""

    def __init__(self, w, dev, sz=640):
        self.m = build(False); self.m.load_state_dict(torch.load(Path(w).with_name('last.pt'), map_location='cpu', weights_only=True))
        self.m.to(dev).eval(); self.dev = dev

    @torch.no_grad()
    def __call__(self, im0):
        x = torch.from_numpy(np.ascontiguousarray(im0[:, :, ::-1].transpose(2, 0, 1))).to(self.dev).float() / 255
        o = self.m([x])[0]
        return o['boxes'].cpu().numpy(), o['scores'].cpu().numpy()


def source_ap(w):
    import final_physaug_eval as F
    F.V5S = Detector; F.ckpt = lambda a, s: Path(w).parents[1]
    f = F.OUT / 'tmp_frcnn' / 'S_s0.pkl'; f.unlink(missing_ok=True)
    r = F.records('S', 0, {'S': F.target_lists()['S']}, {}, sub='tmp_frcnn')['S']; f.unlink()
    return 100 * F.ap_w(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name'); ap.add_argument('--seed', type=int); ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--lr', type=float, default=0.005)
    ap.add_argument('--val-every', type=int, default=0)  # source val only; used for the schedule check, not in the study
    o = ap.parse_args()
    assert os.environ.get('OPTAUG_SEED') == str(o.seed), 'set OPTAUG_SEED to the seed'
    random.seed(o.seed); np.random.seed(o.seed); torch.manual_seed(o.seed); torch.backends.cudnn.benchmark = True
    from utils.dataloaders import LoadImagesAndLabels, seed_worker
    hyp = yaml.safe_load(open(ROOT / 'data/hyps/hyp.scratch-low.yaml', encoding='utf-8'))
    ds = LoadImagesAndLabels(str(ROOT / 'data/optaug/stills_train.txt'), 640, o.batch, augment=True, hyp=hyp, stride=32)
    g = torch.Generator(); g.manual_seed(o.seed)
    dl = torch.utils.data.DataLoader(ds, o.batch, shuffle=True, drop_last=True, num_workers=4, pin_memory=True, persistent_workers=True,
                                     collate_fn=LoadImagesAndLabels.collate_fn, worker_init_fn=seed_worker, generator=g)
    dev = torch.device('cuda:0'); m = build().to(dev)
    P = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(P, lr=o.lr, momentum=0.9, weight_decay=1e-4)
    n = len(dl); drops = [round(o.epochs * 2 / 3) * n, round(o.epochs * 11 / 12) * n]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, 0.001 + i / 500) * 0.1 ** sum(i >= d for d in drops))
    amp = torch.cuda.amp.GradScaler()
    out = PROJECT / o.name / 'weights'; out.mkdir(parents=True, exist_ok=True)
    print(f'{o.name} OPTAUG={os.environ.get("OPTAUG", "")!r} seed {o.seed} images {len(ds)} it/epoch {n} drops {drops}', flush=True)
    for e in range(o.epochs):
        m.train(); t0 = time.time(); tot = torch.zeros(4, device=dev)
        for im, lab, _, _ in dl:
            x = im.to(dev, non_blocking=True).float() / 255; lab = lab.to(dev); T = []
            for j in range(len(x)):
                b = lab[lab[:, 0] == j, 2:] * 640
                T.append({'boxes': torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1),
                          'labels': torch.ones(len(b), dtype=torch.int64, device=dev)})
            with torch.cuda.amp.autocast():
                L = m(list(x), T); loss = sum(L.values())
            assert torch.isfinite(loss), f'loss {L}'
            opt.zero_grad(); amp.scale(loss).backward(); amp.step(opt); amp.update(); sch.step()
            tot += torch.stack([v.detach().float() for v in L.values()])
        print(f'epoch {e} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G ' +
              ' '.join(f'{k[5:]} {v:.4f}' for k, v in zip(L, (tot / n).tolist())), flush=True)
        last = e == o.epochs - 1
        if last or (o.val_every and (e + 1) % o.val_every == 0):
            torch.save(m.state_dict(), out / 'last.pt')
            if o.val_every:
                print(f'epoch {e} source val AP {source_ap(out / "last.pt"):.2f}', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
