"""Table with both training sources side by side, from the stored evaluation records (no detector is run)."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boxfit_eval as X  # noqa: E402

METRICS = ('AP50-95', 'AP50', 'AP75')
NAME = {'Vv': 'Vv (our video)', 'Hv': 'Hv (HZDR)', 'S': 'S (synthetic)'}


def ci(d):
    d = np.asarray(d); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return f'${d.mean():+.2f}$ $[{d.mean() - h:.2f},{d.mean() + h:.2f}]$'


def rows(arms, targets, source):
    tab = X.table(X.Q.load(arms)); g = lambda a, t, j: np.array([np.mean([tab[a, s][u][j] for u in t]) for s in X.SEEDS])
    for t, label in [((u,), NAME[u]) for u in targets] + [(targets, 'Mean of the two'), ((source,), f'{NAME[source]}, source val')]:
        for j, m in enumerate(METRICS):
            v = [g(a, t, j) for a in arms]
            print(' & '.join([label if j == 0 else '', m] + [f'{x.mean():.2f}\\spm{x.std(ddof=1):.2f}' for x in v] + [ci(v[2] - v[1]), ci(v[2] - v[0])]) + ' \\\\')


if __name__ == '__main__':
    rows(('A0', 'A1', 'K'), ('Vv', 'Hv'), 'S'); print('\\midrule'); rows(('HA0', 'HA1', 'HK'), ('Vv', 'S'), 'Hv')
