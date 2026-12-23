"""Level 2. Errors of real samples from the two halves of each pool, compared at every sample size.

Reads one file per survey. Each holds, for half A (which chose the predictors) and half B, the mean absolute error in
percentage points of real samples at each sample size (`mae`, averaged over outcomes, draws and the ten splits) and the
share of samples whose regression could be fitted with all five predictors (`usable_share`).

Writes results.json. `rows` has one entry per sample size: the mean error over the ten surveys in each half, the
difference A minus B with a 95 percent interval from resampling the surveys, the number of surveys in which A had the
larger error and the usable shares. `equal_error` gives the sample size from half B with the same error as 100, 200 and
325 respondents from half A, read from monotone fits of the two curves."""
import json

import numpy as np

from ... import paths

NAME = 'predictor_selection'
FILES = ('results.json',)
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
SEED = 611            # of the bootstrap over surveys
RESAMPLES = 2000


def pava(values):
    """Fit a non-decreasing sequence by pooling adjacent blocks."""
    blocks = []
    for value in values:
        blocks.append((float(value), 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right, n_right = blocks.pop()
            left, n_left = blocks.pop()
            count = n_left + n_right
            blocks.append(((left * n_left + right * n_right) / count, count))
    return np.array([value for value, count in blocks for _ in range(count)])


def equal_error_size(curve_a, curve_b, grid, n):
    """Size on the monotone B curve with the error of the monotone A curve at n (interpolated in the log size)."""
    a = -np.asarray(pava(-np.asarray(curve_a)))
    b = -np.asarray(pava(-np.asarray(curve_b)))
    v = a[list(grid).index(n)]
    lg = np.log(grid)
    if v >= b[0]:
        return float(grid[0])
    if v <= b[-1]:
        return float(grid[-1])
    k = int(np.argmax(b <= v))
    if b[k - 1] == b[k]:
        return float(grid[k])
    fr = (b[k - 1] - v) / (b[k - 1] - b[k])
    return float(np.exp(lg[k - 1] + fr * (lg[k] - lg[k - 1])))


def main():
    st = {p: json.loads((paths.PER_SURVEY / NAME / f'{p}.json').read_text()) for p in SURVEYS}
    grid = sorted(set.intersection(*[set(s['grid']) for s in st.values()]))
    A = np.array([[st[p]['mae']['A'][str(n)] for n in grid] for p in SURVEYS])
    B = np.array([[st[p]['mae']['B'][str(n)] for n in grid] for p in SURVEYS])
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(SURVEYS), (RESAMPLES, len(SURVEYS)))
    rows = []
    for k, n in enumerate(grid):
        d = A[:, k] - B[:, k]
        bd = d[boot].mean(1)
        rows.append({'n': n, 'A': float(A[:, k].mean()), 'B': float(B[:, k].mean()), 'diff': float(d.mean()),
                     'lo': float(np.percentile(bd, 2.5)), 'hi': float(np.percentile(bd, 97.5)),
                     'surveys_A_larger': int((d > 0).sum()),
                     'usable_A': float(np.mean([st[p]['usable_share']['A'][str(n)] for p in SURVEYS])),
                     'usable_B': float(np.mean([st[p]['usable_share']['B'][str(n)] for p in SURVEYS]))})
    eq = {}
    for n in (100, 200, 325):
        if n in grid:
            point = equal_error_size(A.mean(0), B.mean(0), grid, n)
            bs = [equal_error_size(A[i].mean(0), B[i].mean(0), grid, n) for i in boot]
            eq[n] = {'size_on_B': point, 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}
    res = {'grid': grid, 'rows': rows, 'equal_error': eq,
           'mean_predictors_shared_with_full_pool':
               float(np.mean([st[p]['mean_predictors_shared_with_full_pool'] for p in SURVEYS])),
           'outcome_splits_dropped': int(sum(st[p]['outcome_splits_dropped'] for p in SURVEYS))}
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(res, indent=1))
