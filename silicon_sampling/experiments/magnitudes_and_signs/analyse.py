"""Level 2. Pool the per-survey measures over the ten surveys, with bootstrap intervals over surveys.

Reads one file per survey with
  values             the survey's value of each measure that is pooled as a mean over surveys: mean absolute error,
                     slope and mean signed error of relationship strength (V), share of correct signs and mean
                     absolute error of the rank correlation (rho), slope of the regression effects, for each model
                     and method;
  sums               numerator and denominator of each measure of group differences, which is pooled as one ratio
                     over all group differences of the ten surveys: mean absolute error, share of correct signs among
                     the real differences of at least two standard errors, slope;
  real_samples_650   the slopes of 50 real samples of 650 respondents (for group differences, numerators and
                     denominator).
and from_four_statistics/regression_effects.csv, the rank correlation, mean absolute error and share of correct signs of
the regression effects with their intervals, which the table repeats.

Writes table_magnitudes.csv, one row per measure, model and method with value and 95 percent interval (Table 9 uses
R1_mae_V, R3_sign_accuracy_rho, E2_sign_accuracy_effects_stored and G2_sign_accuracy_gap, the paragraph "Magnitudes" the
three slopes), and real_sample_slopes.json, the mean slope of the real samples of 650 (same paragraph).

The mean error and the slope of the direct estimates of group differences are not in the per-survey files yet, so the
table has no such rows."""
import csv
import io
import json

import numpy as np

from ... import paths

NAME = 'magnitudes_and_signs'
FILES = ('table_magnitudes.csv', 'real_sample_slopes.json')
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus', 'qwen3b', 'qwen7b', 'qwen14b')
ROUTES = ('direct', 'personas')
SEED = 579            # of the bootstrap over surveys
RESAMPLES = 2000
REAL_SAMPLE, REAL_DRAWS = 650, 50
NAN = float('nan')
# measure -> (group of the table, how the surveys are pooled, key in the regression summary)
MEASURES = {'R1_mae_V': ('relationships', 'mean', None),
            'R2_slope_V': ('relationships', 'mean', None),
            'R2_mean_signed_error_V': ('relationships', 'mean', None),
            'R3_sign_accuracy_rho': ('relationships', 'mean', None),
            'R4_mae_rho': ('relationships', 'mean', None),
            'G1_mae_gap': ('group_differences', 'ratio', None),
            'G2_sign_accuracy_gap': ('group_differences', 'ratio', None),
            'G3_slope_gap': ('group_differences', 'ratio', None),
            'E0_spearman_effects_stored': ('regression_effects', 'copied', 'spearman'),
            'E1_mae_effects_pp_stored': ('regression_effects', 'copied', 'mae'),
            'E2_sign_accuracy_effects_stored': ('regression_effects', 'copied', 'sign'),
            'E3_slope_effects': ('regression_effects', 'mean', None)}
REGRESSION_MODEL = {'qwen3b': 'qwen3', 'qwen7b': 'qwen7', 'qwen14b': 'qwen14'}   # model names in the regression summary


def survey_resamples(surveys, seed, resamples):
    """Resampled survey indices. Series of surveys are drawn with replacement, then the surveys within each series.

    Two waves of one survey programme form a series. Each of the ten surveys is the only wave of its series here."""
    rng = np.random.default_rng(seed)
    series = {}
    for i, survey in enumerate(surveys):
        series.setdefault('ou_' + survey[3:5] if survey.startswith('ou_') else survey, []).append(i)
    names = list(series)
    draws = []
    for _ in range(resamples):
        pick = rng.choice(len(names), len(names), replace=True)
        idx = []
        for k in pick:
            x = series[names[k]]
            idx += list(rng.choice(x, len(x), replace=True))
        draws.append(np.array(idx))
    return draws


def pooled(rn, rd, W):
    """Sum of the numerators over sum of the denominators, with the 2.5th and 97.5th percentiles over the resamples."""
    if rd.sum() <= 0:
        return NAN, NAN, NAN
    val = float(rn.sum() / rd.sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        vb = (W @ rn) / (W @ rd)
    vb = vb[np.isfinite(vb)]
    return val, float(np.percentile(vb, 2.5)), float(np.percentile(vb, 97.5))


def mean_parts(rv):
    """A mean over the surveys where the value is defined, written as numerators and denominators."""
    rv = np.asarray(rv, float)
    fin = np.isfinite(rv)
    return np.where(fin, rv, 0.0), fin.astype(float)


def num(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 'nan'
    return 'inf' if x == float('inf') else f'{x:.6g}'


def real_sample_slopes(S):
    """Mean over the draws of the slope of a real sample of 650, pooled over surveys as the measure itself is."""
    out = {}
    for measure in ('R2_slope_V', 'G3_slope_gap', 'E3_slope_effects'):
        if MEASURES[measure][1] == 'mean':
            dn = np.array([s['real_samples_650'][measure] for s in S], float)
            dd = np.ones(len(S))
        else:
            dn = np.array([s['real_samples_650'][measure]['numerators'] for s in S], float)
            dd = np.array([s['real_samples_650'][measure]['denominator'] for s in S], float)
        rows = dn.sum(0) / dd.sum()
        out[measure] = float((np.add.reduceat(rows, [0], axis=-1) / np.array([REAL_DRAWS], float))[0])
    return out


def main():
    folder = paths.PER_SURVEY / NAME
    S = [json.loads((folder / f'{p}.json').read_text()) for p in SURVEYS]
    with (folder / 'from_four_statistics' / 'regression_effects.csv').open() as f:
        copied = {(r['measure'], r['model'], r['route']): r for r in csv.DictReader(f)}
    draws = survey_resamples(SURVEYS, SEED, RESAMPLES)
    W = np.zeros((len(draws), len(SURVEYS)))
    for b, d in enumerate(draws):
        np.add.at(W[b], d, 1.0)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['use', 'measure', 'model', 'route', 'value', 'lo', 'hi'])
    for measure, (use, pooling, key) in MEASURES.items():
        for m in MODELS:
            for route in ROUTES:
                if pooling == 'copied':
                    r = copied[key, REGRESSION_MODEL.get(m, m), route]
                    row = float(r['value']), float(r['value_lo']), float(r['value_hi'])
                elif pooling == 'mean':
                    rv = [NAN if s['values'][measure][m][route] is None else s['values'][measure][m][route] for s in S]
                    row = pooled(*mean_parts(rv), W)
                elif route in S[0]['sums'][measure][m]:
                    parts = np.array([s['sums'][measure][m][route] for s in S], float)
                    row = pooled(parts[:, 0], parts[:, 1], W)
                else:
                    continue
                w.writerow([use, measure, m, route, num(row[0]), num(row[1]), num(row[2])])
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'table_magnitudes.csv').write_text(buf.getvalue())
    (output / 'real_sample_slopes.json').write_text(json.dumps(
        {'sample_size': REAL_SAMPLE, 'draws': REAL_DRAWS, 'slopes': real_sample_slopes(S)}, indent=1) + '\n')
