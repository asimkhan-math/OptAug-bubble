"""Evaluate the cross-setup pilot and apply the decision rule (PILOT_OPTAUG_preregistration.md, sections 3 and 6).

Targets: our val video frames, HZDR val (unseen); in-domain: our stills val. COCO AP50-95 at 640.
Writes ablation_runs_optaug/eval/pilot_optaug_eval.json. Evaluates only runs that have finished (.done).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
import evalcore as E  # noqa: E402
from evalcore import V5S  # noqa: E402
dl = E

P = ROOT / 'ablation_runs_optaug'
OUT = P / 'eval' / 'pilot_optaug_eval.json'
SEEDS, ARMS = (42, 1, 2), ('A0', 'A1', 'A2')
EXT = (3, 4, 5)  # WEAK extension, A1 and A2 only (section 8 log)


def load_sets():
    fam = E.family_map()
    ours = E.list_images(E.OURS / 'images/val')
    sets = {'video': [f for f in ours if fam.get(f.name) == 'video'],
            'stills': [f for f in ours if fam.get(f.name) == 'independent'],
            'hzdr': E.list_images(E.HZDR / 'images/val')}
    data = {}
    for k, fs in sets.items():
        data[k] = []
        for f in fs:
            im = cv2.imread(str(f)); h, w = im.shape[:2]
            data[k].append((im, E.load_gt(f, w, h)))
    return data


def evaluate(w, data):
    det = V5S(str(w), torch.device('cuda:0'), 640)
    res = {}
    for k, items in data.items():
        rr = []
        for im, G in items:
            B, S = det(im)
            iou = box_iou(torch.tensor(B), torch.tensor(G)).numpy() if len(B) and len(G) else np.zeros((len(B), len(G)))
            rr.append((S, iou, np.zeros(len(G), int)))
        a = dl.ap(rr)
        res[k] = {'AP': float(a.mean()), 'AP50': float(a[0]), 'AP75': float(a[5])}
    res['E'] = (res['video']['AP'] + res['hzdr']['AP']) / 2
    del det; torch.cuda.empty_cache()
    return res


def decide(R):
    out = {}
    have = [s for s in SEEDS if all(f'{a}_s{s}' in R for a in ARMS)]
    out['seeds_complete'] = have
    if not have:
        return out
    g = lambda a, s, k='E': R[f'{a}_s{s}'][k] if k == 'E' else R[f'{a}_s{s}'][k]['AP']
    d21 = [g('A2', s) - g('A1', s) for s in have]; d20 = [g('A2', s) - g('A0', s) for s in have]
    out['d21'] = [round(100 * x, 2) for x in d21]; out['d20'] = [round(100 * x, 2) for x in d20]
    out['mean_d21'] = round(100 * np.mean(d21), 2); out['mean_d20'] = round(100 * np.mean(d20), 2)
    per_t = {t: round(100 * np.mean([g('A2', s, t) - g('A1', s, t) for s in have]), 2) for t in ('video', 'hzdr')}
    out['A2_minus_A1_per_target'] = per_t
    out['stills_A2_minus_A0'] = round(100 * np.mean([g('A2', s, 'stills') - g('A0', s, 'stills') for s in have]), 2)
    c1 = out['mean_d21'] >= 2.0 and all(x > 0 for x in d21)
    c2 = out['mean_d20'] >= 2.0 and all(x > 0 for x in d20)
    c3 = all(v >= -1.0 for v in per_t.values())
    c4 = out['stills_A2_minus_A0'] >= -1.0
    weak1 = (1.0 <= out['mean_d21'] < 2.0) or (out['mean_d21'] >= 2.0 and sum(x <= 0 for x in d21) == 1)
    out['criteria'] = {'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4}
    ext = [s for s in EXT if all(f'{a}_s{s}' in R for a in ('A1', 'A2'))]
    if ext:
        d21x = d21 + [g('A2', s) - g('A1', s) for s in ext]; allS = have + ext
        out['ext_seeds'] = ext; out['d21_all'] = [round(100 * x, 2) for x in d21x]
        out['mean_d21_all'] = round(100 * np.mean(d21x), 2)
        per6 = {t: round(100 * np.mean([g('A2', s, t) - g('A1', s, t) for s in allS]), 2) for t in ('video', 'hzdr')}
        out['A2_minus_A1_per_target_all'] = per6
        c1x = out['mean_d21_all'] >= 2.0 and all(x > 0 for x in d21x); c3x = all(v >= -1.0 for v in per6.values())
        out['criteria_final'] = {'c1': c1x, 'c2': c2, 'c3': c3x, 'c4': c4}
        out['verdict'] = ('GO' if c1x and c2 and c3x and c4 else 'STOP') if len(ext) == 3 else 'INTERIM extension'
        return out
    if len(have) < 3:
        out['verdict'] = 'INTERIM (rule applies to 3 complete seeds)'
    elif c1 and c2 and c3 and c4:
        out['verdict'] = 'GO'
    elif weak1 and c2 and c3 and c4:
        out['verdict'] = 'WEAK'
    else:
        out['verdict'] = 'STOP'
    return out


if __name__ == '__main__':
    R = json.load(open(OUT)) if OUT.exists() else {}
    data = None
    for s in SEEDS + EXT:
        for a in (ARMS if s in SEEDS else ('A1', 'A2')):
            name = f'{a}_s{s}'
            if name in R or not (P / 'logs' / f'O_{name}.done').exists():
                continue
            data = data or load_sets()
            R[name] = evaluate(P / f'O_{name}' / 'weights' / 'best.pt', data)
            r = R[name]
            print(f'{name}: E {r["E"]:.4f} | video {r["video"]["AP"]:.4f} hzdr {r["hzdr"]["AP"]:.4f} stills {r["stills"]["AP"]:.4f}', flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    R['_decision'] = decide({k: v for k, v in R.items() if not k.startswith('_')})
    json.dump(R, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(R['_decision'], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
