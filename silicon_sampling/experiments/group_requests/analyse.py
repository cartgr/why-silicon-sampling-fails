"""Level 2. Ten personas per request against one per request, pooled over the ten surveys.

Reads, per survey,
from_persona_variants/<survey>.npz   V__ten_per_request_<model>: relationship strength (Cramer's V) of every
                                        question-outcome pair among the 200 personas generated ten per request
from_persona_variants/<survey>.json  number of those personas whose reply was read in full
main_comparison/<survey>.npz       the same strengths among the 500 held-out respondents (TRUTH|V) and among the
                                        200 personas generated one per request (P|<model>|V)
and from_four_statistics/real_sample_curves.json: rank correlation reached by real samples of 1 to 650 respondents on
the pairs of a named estimate (per survey, mean over random samples at each size), and the stored rank correlations and
equivalent sample size of each model's direct estimate.

Writes
results.json   models / <model> / one_per_request, ten_per_request, direct: rank correlation `rho` with interval and
               `equivalent` number of real respondents with interval; ten_minus_one: the paired difference in rho.
table.csv      the six rows, rounded.

Intervals are 95 percent, from 2,000 resamples of the surveys. The statistics are those of the backstories
experiment."""
import json

import numpy as np

from ... import paths
from ..backstories.analyse import (RESAMPLES, SEED, SURVEYS, difference, direct_row, per_survey_correlations,
                                   persona_row, series_draws)

NAME = 'group_requests'
FILES = ('results.json', 'table.csv')
MODELS = ('luna', 'haiku')
ROWS = ('one_per_request', 'ten_per_request', 'direct')
COLUMNS = ('model', 'population', 'n_personas', 'rho', 'lo', 'hi', 'equivalent', 'eq_lo', 'eq_hi', 'flag',
           'curve_route', 'equivalent_allpairs_curve', 'rho_V0', 'equivalent_V0_fmt', 'n_surveys',
           'mean_pairs_per_survey', 'n_draws_undefined')


def analyse(info, ten, main, curves):
    """All results. `info`, `ten` and `main` hold one item per survey, in the order of SURVEYS."""
    draws = series_draws(SURVEYS, SEED, RESAMPLES)
    held_out = [z['TRUTH|V'] for z in main]
    res = {'surveys': list(SURVEYS), 'models': {}}
    for model in MODELS:
        name = f'personas|{model}'
        one, r_one = persona_row(model, per_survey_correlations([z[f'P|{model}|V'] for z in main], held_out),
                                 curves, name, draws)
        ten_strengths = [z[f'V__ten_per_request_{model}'] for z in ten]
        group, r_group = persona_row(model, per_survey_correlations(ten_strengths, held_out), curves, name, draws)
        group['people_fully_parsed'] = int(sum(j['models'][model]['people_fully_parsed'] for j in info))
        res['models'][model] = {'one_per_request': one, 'ten_per_request': group,
                                'ten_minus_one': difference(r_group, r_one, draws),
                                'direct': direct_row(model, curves, draws)[0]}
    return res


def cell(row, column):
    v = row.get(column)
    if column == 'equivalent':
        v = row['equivalent_fmt']
    elif column == 'equivalent_allpairs_curve':
        v = row['equivalent_allpairs_fmt']
    elif column in ('eq_lo', 'eq_hi'):
        v = 'beyond 650' if (v is not None and np.isinf(v)) else (
            None if v is None else (f'{v:.1f}' if v < 10 else f'{v:.0f}'))
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.4f}'
    s = str(v)
    return f'"{s}"' if (',' in s or ' ' in s) else s


def write_table(file, res):
    lines = [','.join(COLUMNS)]
    for model in MODELS:
        for population in ROWS:
            row = dict(res['models'][model][population], population=population)
            lines.append(','.join(cell(row, c) for c in COLUMNS))
    file.write_text('\n'.join(lines) + '\n')


def main():
    folder = paths.PER_SURVEY / NAME
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    info, ten, main_comparison = [], [], []
    for survey in SURVEYS:
        info.append(json.loads((folder / 'from_persona_variants' / f'{survey}.json').read_text()))
        with np.load(folder / 'from_persona_variants' / f'{survey}.npz', allow_pickle=False) as z:
            ten.append({k: z[k] for k in z.files})
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{survey}.npz', allow_pickle=False) as z:
            main_comparison.append({k: z[k] for k in z.files})
    curves = json.loads((folder / 'from_four_statistics' / 'real_sample_curves.json').read_text())['relationships']
    res = analyse(info, ten, main_comparison, curves)
    (output / 'results.json').write_text(json.dumps(res, indent=1) + '\n')
    write_table(output / 'table.csv', res)
