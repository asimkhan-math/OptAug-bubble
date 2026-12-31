"""Q2 and Q3 of ablations/REVISION2_analysis_plan.md (CPU, about 10 s)."""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats
O = Path(__file__).resolve().parents[1] / 'ablation_runs_final' / 'eval'; J = lambda f: json.load(open(O / f'{f}.json'))
a, g, p, q, r, t, k0, o, c = map(J, ('final_physaug_eval', 'third_setup_eval', 'polarity_eval', 'pasta_eval', 'frcnn_eval', 'test_locked_eval', 'render_only_eval', 'oamix_eval', 'bubblebench_eval'))
C = {'T1,T2 A2-P': a['H1 A2-P']['d'], 'T1,T2 A2-R': a['H2 A2-R']['d'], 'held-out A2-P': t['A2-P']['d'], 'held-out A2-R': t['A2-R']['d'],
     **{f'G A2-{k}': g['G: A2 minus'][k]['d'] for k in ('A0', 'A1', 'P', 'R')}, 'T1,T2 A2-K': g['E_ind: A2-K']['d'], 'T1,T2 K-M': p['primary E_ind: K-M']['d'],
     'T1,T2 A2-PASTA': q['primary E_ind: A2-PASTA']['d'], 'F. R-CNN K-A0': r['primary E_ind: K-A0']['d'], 'F. R-CNN K-A1': r['primary E_ind: K-A1']['d'],
     'T1,T2 K0-A0': k0['primary E_ind: K0-A0']['d'],  # added 2026-12-26 (RENDER_ONLY_protocol.md, section 6)
     'T1,T2 K-OAMIX': o['primary E_ind: K-OAMIX']['d']}  # added 2026-12-26 (OAMIX_protocol.md, section 6)
C.update({f'C K-{k}': c['primary: K minus'][k]['d'] for k in ('A0', 'A1')})  # added 2026-12-26 (BUBBLEBENCH_protocol.md)
P = sorted((stats.ttest_1samp(d, 0).pvalue, k) for k, d in C.items()); m, adj, out = len(P), 0, {}
for i, (pv, k) in enumerate(P): adj = max(adj, min(1, (m - i) * pv)); out[k] = [float(np.mean(C[k])), pv, adj]; print(f'{k:16s} mean {np.mean(C[k]):+.2f} p {pv:.2g} Holm {adj:.2g}')
print(m, 'comparisons')
rng, N, n = np.random.default_rng(0), 400000, 1.333; b = np.linspace(0, 1 / n, 100001); D = np.degrees(2 * (np.arcsin(np.clip(n * b, 0, 1)) - np.arcsin(b)))
rc = np.where(rng.random(N) < .3, rng.uniform(.75, .9, N), np.interp(np.exp(rng.uniform(0, math.log(82), N)), D, b)); w = rng.uniform(0, .15, N)
rb = np.minimum(rc * rng.uniform(.9, 1.1, N), .95); A = rb ** 2
core = {'median area share': np.median(A), 'share of draws with area < 10%': (A < .1).mean(), 'share narrower than blur (rho_c < w)': (rb < w).mean(), 'median radius': np.median(rb), 'area > 50%': (A > .5).mean()}
print({k: round(float(v), 3) for k, v in core.items()}); json.dump({'holm': out, 'core': core}, open(O / 'revision_holm_core.json', 'w'), indent=1, default=float)
