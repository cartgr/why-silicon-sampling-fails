"""Level 2. Count the questions and pairs that each analysis of the main comparison keeps.

Reads the per-survey aggregates of the main comparison (results/per_survey/main_comparison/) and applies the rules of
its analysis to them. Writes item_counts.json, with one count per survey and the totals over the ten surveys:

questions          coded questions, and those kept in the main comparison (a direct estimate of the answer shares from
                   all six models). `missing_by_model` counts the questions without a direct estimate from each model.
pairs              all question-outcome pairs, those with a defined held-out relationship strength, and those kept (a
                   direct estimate from all six models).
covariance_pairs   all pairs, those whose covariance can be measured among the held-out respondents, and those measured
                   in every population of the covariance comparison. `removed_by` counts the pairs each population
                   cannot measure, `kept_with_reference_strength` the kept pairs with a defined held-out strength."""
import json

import numpy as np

from ... import paths
from ..main_comparison import analyse as comparison

NAME = 'item_counts'
FILES = ('item_counts.json',)
POPULATIONS = ['R', 'FX'] + [f'{a}|{m}' for a in ('P', 'C') for m in comparison.MODELS]
MIN_ROWS = 100          # rows a pair needs for its covariance to be measured
REAL_DRAWS = 50         # draws of the real sample of 200


def parts_ok(z, pop):
    """Pairs of one population with a covariance, and for real samples with one in at least half of the draws."""
    B = z[f'{pop}|covB'].astype(float)
    if B.ndim == 2:
        return np.isfinite(B).sum(0) >= B.shape[0] // 2
    return np.isfinite(B)


def main():
    Z = comparison.load()
    out = {'surveys': comparison.SURVEYS, 'min_rows': MIN_ROWS, 'real_draws': REAL_DRAWS}
    q = {'coded': [], 'kept': [], 'missing_by_model': {m: 0 for m in comparison.MODELS}}
    p = {'all': [], 'reference_defined': [], 'kept': [], 'missing_by_model': {m: 0 for m in comparison.MODELS}}
    c = {'all': [], 'held_out': [], 'kept': [], 'removed_by': {k: 0 for k in POPULATIONS},
         'kept_with_reference_strength': 0}
    for s in comparison.SURVEYS:
        z = Z[s]
        tq = np.isfinite(comparison.truth_of(z, 'shares'))
        base_q, _ = comparison.sets(z, 'shares')
        q['coded'].append(int(tq.size))
        q['kept'].append(int(base_q.sum()))
        tv = np.isfinite(comparison.truth_of(z, 'relationships'))
        base_p, _ = comparison.sets(z, 'relationships')
        p['all'].append(int(tv.size))
        p['reference_defined'].append(int(tv.sum()))
        p['kept'].append(int(base_p.sum()))
        for m in comparison.MODELS:
            q['missing_by_model'][m] += int((tq & ~comparison.defined(z, f'D|{m}', 'shares')).sum())
            p['missing_by_model'][m] += int((tv & ~comparison.defined(z, f'D|{m}', 'relationships')).sum())
        t = parts_ok(z, 'TRUTH')
        ok = t.copy()
        for k in POPULATIONS:
            ko = parts_ok(z, k)
            c['removed_by'][k] += int((t & ~ko).sum())
            ok &= ko
        c['all'].append(int(t.size))
        c['held_out'].append(int(t.sum()))
        c['kept'].append(int(ok.sum()))
        c['kept_with_reference_strength'] += int((ok & tv).sum())
    for d in (q, p, c):
        for k in list(d):
            if isinstance(d[k], list):
                d[k + '_total'] = int(sum(d[k]))
    out['questions'], out['pairs'], out['covariance_pairs'] = q, p, c
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'item_counts.json').write_text(json.dumps(out, indent=1))
