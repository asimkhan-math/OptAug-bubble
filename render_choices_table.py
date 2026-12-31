"""LaTeX rows of the table on the choices of the rendering, from the stored result (no detector is run)."""
import json
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parents[1] / 'ablation_runs_final' / 'eval' / 'render_choices_eval.json'))
ARMS, SET = ('KNT', 'KBL', 'KRE', 'KWI', 'KAL'), ('Vv', 'Hv', 'E_dev')
num = lambda x: f'{x:+.2f}' if x else '0.00'
iv = lambda c: '[' + ','.join(f'{x:.2f}' for x in c) + ']'
ci = lambda c: f'${num(c["mean"])}$ ${iv(c["ci95_t"])}$'

for a in ('A0', 'A1', 'K') + ARMS:
    m = R['mean_sd'][a]; print(a, *[f'{x:.2f}\\spm{s:.2f}' for x, s in [m[t][0] for t in SET] + [m['E_dev'][1], m['E_dev'][2], m['S'][0]]], sep=' & ', end=' \\\\\n')
print('\\midrule')
for a in ARMS:
    c, e = R[f'{a}-K'], R[f'{a}-K']['E_dev AP50-95']
    print(a, ci(e), f'${iv(e["ci95_boot_seed_x_block"])}$', R['summary'][f'{a}-K']['p_holm'], *[ci(c[f'{t} AP50-95']) for t in ('Vv', 'Hv')], sep=' & ', end=' \\\\\n')
print('\\midrule')
for a in ARMS:
    c, g, z = R[f'{a}-K'], R[f'{a}-A1']['E_dev AP50-95'], R[f'{a}-A0']['E_dev AP50-95']
    print(a, *[ci(c[k]) for k in ('E_dev AP50', 'E_dev AP75', 'S AP50-95')], ci(g), f'${iv(g["ci95_boot_seed_x_block"])}$', ci(z), sep=' & ', end=' \\\\\n')
