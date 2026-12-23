"""Level 2. Mean errors in regression effects on the post-cutoff surveys, with intervals, from the per-outcome errors.

Reads two files per survey. `effects/<survey>.json` holds, for every outcome, the real effects, the error of predicting
zero for every effect, the effects and errors of each model's personas and direct estimate, and the mean error of real
samples at each of the 26 sample sizes with the share of samples in which the regression could be fitted.
`spec/<survey>.json` holds the event and the five predictors of every outcome.

Writes results.json and spec.json. results.json has, for four sets of outcomes (all, never asked before training, asked
in earlier waves, all but the National Health Interview Survey) and each model, the mean errors of the direct
estimate, the personas and the baseline, their differences, the error of a real sample of 200 and counts of outcomes
(Table 1 row 2, Table 12). An outcome counts equally within its survey and the surveys count equally. Intervals come
from resampling outcomes within each survey. spec.json joins the four per-survey files (the numbers of outcomes)."""
import json

import numpy as np

from ... import paths

NAME = 'postcutoff_regressions'
FILES = ('results.json', 'spec.json')
SURVEYS = ('hps2607', 'nhis2025', 'hps2609', 'dach_ai2026')
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
# outcomes of questions first asked after the models were trained
NEVER_ASKED = {'hps2609': ('T1', 'T2', 'T3', 'T4', 'T5', 'T6'), 'dach_ai2026': ('T1', 'T2', 'T3', 'T4', 'T5')}
SETS = {'all': lambda survey, outcome: True,
        'never_asked': lambda survey, outcome: outcome in NEVER_ASKED.get(survey, ()),
        'asked_before': lambda survey, outcome: outcome not in NEVER_ASKED.get(survey, ()),
        'without_nhis2025': lambda survey, outcome: survey != 'nhis2025'}
GRID = np.array((1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80,
                 100, 130, 160, 200, 250, 325, 400, 500, 650))
SEED = 610            # of the resampling, started afresh for every set of outcomes and model
RESAMPLES = 2000
USABLE = .95          # a curve starts at the smallest size with this share of usable real samples there and above


def pava(values):
    """Fit a non-decreasing sequence by pooling adjacent blocks."""
    blocks = []
    for v in values:
        blocks.append((float(v), 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            r, nr = blocks.pop()
            l, nl = blocks.pop()
            blocks.append(((l * nl + r * nr) / (nl + nr), nl + nr))
    return np.array([v for v, c in blocks for _ in range(c)])


def invert(curve, score, grid):
    """Sample size at which the monotone fit of the real-sample curve reaches `score`, on the log sample size scale.

    Outside the range of the curve the nearest end of the grid is returned with the flag 'below' or 'above'."""
    asc = pava(-curve)
    if -score < asc[0]:
        return float(grid[0]), 'below'
    if -score > asc[-1]:
        return float(grid[-1]), 'above'
    return float(np.exp(np.interp(-score, asc, np.log(grid)))), 'within'


def analyse(effects, model, subset, rng):
    """Pooled errors of one model on the outcomes that `subset(survey, outcome)` selects. None if it has none."""
    per = {}
    for survey, s in effects.items():
        if model not in s['models']:
            continue
        rows = [(o['direct'][model]['mae'], o['personas'][model]['mae'], o['zero_mae'], o['real_curve_mae'],
                 o['real_usable'], o['personas'][model]['usable'])
                for outcome, o in s['outcomes'].items() if subset(survey, outcome)]
        if rows:
            per[survey] = rows
    if not per:
        return None
    surveys = list(per)

    def pooled(pick):
        d = np.mean([np.mean([r[0] for r in pick[p]]) for p in surveys])
        pe = np.mean([np.mean([r[1] for r in pick[p]]) for p in surveys])
        z = np.mean([np.mean([r[2] for r in pick[p]]) for p in surveys])
        cu = np.mean([np.mean([r[3] for r in pick[p]], axis=0) for p in surveys], axis=0)
        return d, pe, z, cu
    d, pe, z, cu = pooled(per)
    us = np.mean([np.mean([r[4] for r in per[p]], axis=0) for p in surveys], axis=0)
    start = int(np.flatnonzero(np.minimum.accumulate(us[::-1])[::-1] >= USABLE)[0])
    g = GRID[start:]

    def eq(c, v):
        return invert(c[start:], v, g)
    boot = []
    for _ in range(RESAMPLES):
        pick = {p: [per[p][i] for i in rng.integers(0, len(per[p]), len(per[p]))] for p in surveys}
        bd, bp, bz, bc = pooled(pick)
        boot.append((bd, bp, bz, bd - bp, bd - bz, bp - bz, eq(bc, bd)[0], eq(bc, bp)[0], eq(bc, bz)[0]))
    B = np.array(boot)

    def ci(k):
        return np.percentile(B[:, k], [2.5, 97.5]).tolist()
    n = sum(len(v) for v in per.values())
    allr = [r for v in per.values() for r in v]
    return {'surveys': surveys, 'outcomes': n, 'minimum_n': int(g[0]),
            'direct': [float(d), *ci(0)], 'personas': [float(pe), *ci(1)], 'zero': [float(z), *ci(2)],
            'direct_minus_personas': [float(d - pe), *ci(3)], 'direct_minus_zero': [float(d - z), *ci(4)],
            'personas_minus_zero': [float(pe - z), *ci(5)],
            'equivalent_direct': [*eq(cu, d), *ci(6)], 'equivalent_personas': [*eq(cu, pe), *ci(7)],
            'equivalent_zero': [*eq(cu, z), *ci(8)],
            'real_200': float(-pava(-cu)[list(GRID).index(200)]), 'usable_by_n': us.tolist(),
            'outcomes_direct_closer': int(sum(r[0] < r[1] for r in allr)),
            'outcomes_direct_beats_zero': int(sum(r[0] < r[2] for r in allr)),
            'outcomes_personas_beat_zero': int(sum(r[1] < r[2] for r in allr)),
            'persona_fits_usable': int(sum(bool(r[5]) for r in allr))}


def summarize(effects):
    """The summary of every set of outcomes and model. A model without outcomes in a set is left out of it."""
    results = {name: {} for name in SETS}
    for name, subset in SETS.items():
        for model in MODELS:
            r = analyse(effects, model, subset, np.random.default_rng(SEED))
            if r:
                results[name][model] = r
    return results


def combine(specs):
    """The events and predictors of the four surveys in one file, with the number of outcomes."""
    combined = {'surveys': specs}
    combined['n_outcomes'] = sum(len(v['outcomes']) for v in specs.values())
    return combined


def main():
    source = paths.PER_SURVEY / NAME
    effects = {survey: json.loads((source / 'effects' / f'{survey}.json').read_text()) for survey in SURVEYS}
    specs = {survey: json.loads((source / 'spec' / f'{survey}.json').read_text()) for survey in SURVEYS}
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(summarize(effects), indent=1))
    (output / 'spec.json').write_text(json.dumps(combine(specs), indent=1))
