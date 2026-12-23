"""Level 2. Mean errors, equivalent sample sizes and their intervals from the per-survey errors.

Reads one file per survey. Each holds, for every statistic, model and method, the error of the estimate (`score`), the
mean error of real samples at each of the 26 sample sizes (`curve`) and the number of items scored (`count`), and for
every statistic the share of real-sample measurements that could be computed at each size (`coverage`).

Writes results.csv, one row per statistic, model and method (Table 8, and the sentence on relationship strength without
the small-sample correction), and eligibility.json, the share of usable measurements by sample size averaged over the
surveys, from which the smallest sample size of each curve is chosen."""
import csv
import json

import numpy as np

from ... import paths

NAME = 'equivalent_sample_sizes'
FILES = ('results.csv', 'eligibility.json')
SURVEYS = (
    'ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22',
    'ou_tc22', 'hajj2012', 'sussex_music2024', 'covidistress2020', 'nhis2023_adult',
)
GRID = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80,
                 100, 130, 160, 200, 250, 325, 400, 500, 650])
TASKS = ('shares', 'relationships', 'regression', 'groups', 'uncorrected')
SEED = 605            # of the bootstrap over surveys
RESAMPLES = 2000
USABLE = .95          # a curve starts at the smallest size with this share of usable measurements there and above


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


def invert(curve, score, grid):
    """Sample size at which the monotone fit of the real-sample curve reaches `score`, on the log sample size scale.

    Outside the range of the curve the nearest end of the grid is returned with the flag 'below' or 'above'."""
    ascending = pava(-curve)
    if -score < ascending[0]:
        return grid[0], 'below'
    if -score > ascending[-1]:
        return grid[-1], 'above'
    return np.exp(np.interp(-score, ascending, np.log(grid))), 'within'


def summarize(surveys, output):
    """Pool the surveys, invert the real-sample curve and bootstrap the surveys. Writes the two files into `output`."""
    # Each of the ten surveys is the only wave of its series in this comparison.
    # Resampling the ten series therefore resamples the ten surveys.
    rng = np.random.default_rng(SEED)
    draws = rng.choice(len(surveys), size=(RESAMPLES, len(surveys)), replace=True)
    weights = np.array([np.bincount(draw, minlength=len(surveys)) for draw in draws])
    coverage = {task: np.mean([s['coverage'][task] for s in surveys], axis=0) for task in TASKS}
    starts = {task: int(np.flatnonzero(np.minimum.accumulate(v[::-1])[::-1] >= USABLE)[0])
              for task, v in coverage.items()}
    starts['uncorrected'] = max(starts['relationships'], starts['uncorrected'])
    results = []
    for rows in zip(*(s['records'] for s in surveys)):
        task, model, route = (rows[0][k] for k in ('task', 'model', 'route'))
        assert all((r['task'], r['model'], r['route']) == (task, model, route) for r in rows)
        grid = GRID[starts[task]:]
        curve = np.asarray([r['curve'][starts[task]:] for r in rows], float)
        val = np.array([r['score'] for r in rows])
        counts = np.array([r['count'] for r in rows])
        wt = counts if task == 'groups' else np.ones_like(counts)
        assert np.all(np.isfinite(curve)) and np.all(np.isfinite(val))
        mean = np.average(val, weights=wt)
        mean_curve = np.average(curve, axis=0, weights=wt)
        n, flag = invert(mean_curve, mean, grid)
        benchmark_200 = -pava(-mean_curve)[grid.tolist().index(200)]
        bw = weights * wt
        be = bw @ val / bw.sum(1)
        bc = (bw @ curve) / bw.sum(1)[:, None]
        bn = [invert(c, e, grid)[0] for c, e in zip(bc, be)]
        lo, hi = np.percentile(bn, [2.5, 97.5])
        error_lo, error_hi = np.percentile(be, [2.5, 97.5])
        results.append(dict(task=task, model=model, route=route, error=mean, equivalent=n, lo=lo, hi=hi, flag=flag,
                            minimum=int(grid[0]), count=int(counts.sum()), total=sum(r.get('total', 1) for r in rows),
                            error_lo=error_lo, error_hi=error_hi, real_200=benchmark_200))
    with (output / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    (output / 'eligibility.json').write_text(
        json.dumps({'grid': GRID.tolist(), 'usable': {k: v.tolist() for k, v in coverage.items()}}, indent=2))


def main():
    surveys = [json.loads((paths.PER_SURVEY / NAME / (name + '.json')).read_text()) for name in SURVEYS]
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    summarize(surveys, output)
