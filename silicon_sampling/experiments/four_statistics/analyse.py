"""Level 2. Accuracy of direct estimates and of 200 personas on the four statistics, from per-survey aggregates.

Reads, per survey,
main_comparison/<survey>.npz   statistics of the held-out respondents (TRUTH) and, for each of the six commercial
                                    models, of the direct estimate (D|<model>) and of the 200 personas (P|<model>):
                                    tvq total variation distance of the answer shares of each question from the
                                    held-out shares, V relationship strength of each question-outcome pair, gap
                                    difference between two demographic groups for each outcome and contrast, eff the
                                    five regression effects of each outcome.

Writes
accuracy.json   <model> / direct or personas / statistic / {est, lo, hi, per_survey}. `shares` is the mean total
                variation distance over questions, averaged over surveys. `relationships` is the Spearman rank
                correlation of the strengths with the held-out strengths over a survey's pairs, averaged over surveys.
                `regression` is the rank correlation of the five effects of a regression with the held-out effects,
                averaged over a survey's regressions and then over surveys. `groups` is one rank correlation over the
                group differences of all ten surveys together, and its per_survey values are the rank correlations
                within each survey. lo and hi bound the 95 percent interval from resampling the surveys."""
import json

import numpy as np
from scipy.stats import spearmanr

from ... import paths

NAME = 'four_statistics'
FILES = ('accuracy.json',)
SURVEYS = (
    'ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22',
    'ou_tc22', 'hajj2012', 'sussex_music2024', 'covidistress2020', 'nhis2023_adult',
)
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
ESTIMATES = {'direct': 'D', 'personas': 'P'}
RESAMPLES = 4000
RESAMPLES_GROUPS = 1000     # the group differences use the first 1,000 resamples
SEED = 563                  # resamples for answer shares, relationships and group differences
SEED_REGRESSION = 565       # resamples for regression effects


def rank_correlation(a, b):
    """Spearman rank correlation over the items both sides have. Undefined below five items or if a side is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(spearmanr(a[ok], b[ok])[0])


def effect_rank_correlation(effects, held_out):
    """Spearman rank correlation of the five effects of one regression, 0 if either side is constant."""
    if np.unique(effects).size < 2 or np.unique(held_out).size < 2:
        return 0.0
    return float(spearmanr(effects, held_out)[0])


def series_of(survey):
    """Waves of one survey series are resampled together."""
    return 'ou_' + survey[3:5] if survey.startswith('ou_') else survey


def series_draws(surveys, seed, count):
    """Two-stage bootstrap: series with replacement, then the surveys of each drawn series with replacement."""
    rng = np.random.default_rng(seed)
    series = {}
    for i, survey in enumerate(surveys):
        series.setdefault(series_of(survey), []).append(i)
    names = list(series)
    draws = []
    for _ in range(count):
        pick = rng.choice(len(names), len(names), replace=True)
        index = []
        for k in pick:
            members = series[names[k]]
            index += list(rng.choice(members, len(members), replace=True))
        draws.append(np.array(index))
    return draws


def mean_and_interval(values, draws):
    """Mean over surveys with the 2.5th and 97.5th percentiles of the resampled means."""
    values = np.asarray(values, float)
    means = np.array([np.nanmean(values[draw]) for draw in draws])
    means = means[np.isfinite(means)]
    lo, hi = np.percentile(means, 2.5), np.percentile(means, 97.5)
    return {'est': float(np.nanmean(values)), 'lo': float(lo), 'hi': float(hi),
            'per_survey': dict(zip(SURVEYS, values.tolist()))}


def pooled_and_interval(estimate, held_out, draws):
    """One rank correlation over the items of all surveys, recomputed on each resample of the surveys."""
    def pooled(index):
        return rank_correlation(np.concatenate([estimate[i] for i in index]),
                                np.concatenate([held_out[i] for i in index]))

    resampled = np.array([pooled(draw) for draw in draws])
    return {'est': pooled(range(len(SURVEYS))), 'lo': float(np.nanpercentile(resampled, 2.5)),
            'hi': float(np.nanpercentile(resampled, 97.5)),
            'per_survey': {s: rank_correlation(e, h) for s, e, h in zip(SURVEYS, estimate, held_out)}}


def accuracy(stats):
    """The four accuracy measures of every model and estimate. `stats` holds one dictionary of arrays per survey."""
    draws = series_draws(SURVEYS, SEED, RESAMPLES)
    draws_regression = series_draws(SURVEYS, SEED_REGRESSION, RESAMPLES)
    held_out = {k: [z[f'TRUTH|{k}'] for z in stats] for k in ('V', 'gap', 'eff')}
    out = {}
    for model in MODELS:
        out[model] = {}
        for estimate, population in ESTIMATES.items():
            of = {k: [z[f'{population}|{model}|{k}'] for z in stats] for k in ('tvq', 'V', 'gap', 'eff')}
            effects = [float(np.mean([effect_rank_correlation(e, h) for e, h in zip(est, truth)]))
                       for est, truth in zip(of['eff'], held_out['eff'])]
            out[model][estimate] = {
                'shares': mean_and_interval([float(np.nanmean(t)) for t in of['tvq']], draws),
                'relationships': mean_and_interval([rank_correlation(v, h) for v, h in zip(of['V'], held_out['V'])],
                                                   draws),
                'groups': pooled_and_interval(of['gap'], held_out['gap'], draws[:RESAMPLES_GROUPS]),
                'regression': mean_and_interval(effects, draws_regression),
            }
    return out


def main():
    folder = paths.PER_SURVEY / NAME
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    for survey in SURVEYS:
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{survey}.npz', allow_pickle=False) as z:
            stats.append({k: z[k] for k in z.files})
    (output / 'accuracy.json').write_text(json.dumps(accuracy(stats), indent=1) + '\n')
