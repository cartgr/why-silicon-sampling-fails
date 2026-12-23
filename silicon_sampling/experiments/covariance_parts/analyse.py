"""Level 2. Shares of covariance within and between profiles, differences in error from the baseline, sizes of effects.

Reads three inputs.

- One file per survey with the covariance parts of every (question, outcome) pair, one row per pair. Arrays `B2|...`
  and `B3|...` have six columns: the total covariance, the part between profiles from the cross-fitted ridge
  regression on the demographic facts, the same part from least squares fitted and evaluated on the same rows, the
  number of rows, and the parts between and within the eight demographic groups. `B2|T` is the pool of real
  respondents, `B3|R` ten real samples of 200, `B3|P|<model>` the 200 personas of a model and `B3|P2000|<model>` its
  2,000 personas. Arrays `B1|...` have four columns for rows whose exact profile occurs at least twice: the total
  covariance and its within-profile part (both unbiased), the number of rows and the number of profiles.
  `B1|REAL|<model>` holds the real respondents whose profiles the 2,000 personas of the model were given and
  `B1|P|<model>` one persona for each of them.
- From the main comparison, one file per survey with the regression effects (outcomes by five predictors) of the
  held-out respondents (`TRUTH|eff`) and of every population, in percentage points.
- From the main comparison's summary, the error of every population on every survey.

Writes four files.

results.json       Shares of covariance within profiles. `B2`: real respondents, three definitions of a profile.
                   `B3`: each population's own covariance. `B1`: identical profiles, and the personas' parts
                   regressed on the real parts. Each result is [value, lower, upper, surveys, pairs].
partA.json         `A1`: mean error over the ten surveys and paired differences between populations (Table 5), each
                   [mean, lower, upper]. `A2`: share of regression effects that are zero and the size of the others
                   relative to the real effects, pooled over all effects (Table 19, last columns).
effects.csv        Every regression effect with its real value (the points of Figure 3).
effects_corr.json  Correlation of estimated with real effects for the four panels of Figure 3.

Intervals are 95 percent intervals from 2,000 resamples of the surveys."""
import csv
import json

import numpy as np

from ... import paths

NAME = 'covariance_parts'
FILES = ('results.json', 'partA.json', 'effects.csv', 'effects_corr.json')
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LARGE = ('luna', 'haiku')          # the models with 2,000 personas
SEED = 605                         # of the resampling of surveys
SEED_CORRELATIONS = 614            # of the resampling of surveys for the correlations of Figure 3
RESAMPLES = 2000
ZERO = 1e-9                        # an effect smaller than this in absolute value is zero (rounding error of the fit)


# ------------------------------------------------------------------ shares of covariance within profiles (results.json)
def resampled(per_survey, statistic):
    """Value of `statistic` on the pairs of all surveys, its interval over resampled surveys, surveys and pairs used.

    per_survey: one array per survey with one row per pair. Surveys without pairs are left out."""
    per_survey = [a for a in per_survey if a.size]
    k = len(per_survey)
    rng = np.random.default_rng(SEED)
    point = statistic(np.concatenate(per_survey))
    b = [statistic(np.concatenate([per_survey[i] for i in rng.choice(k, k)])) for _ in range(RESAMPLES)]
    return [float(point), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)), k,
            int(sum(len(a) for a in per_survey))]


def slope(a):
    """Slope through the origin of the first column on the second."""
    return float((a[:, 0] * a[:, 1]).sum() / (a[:, 1] ** 2).sum())


def absolute_share(a):
    """Share of the first column in the summed absolute values of the two columns."""
    return float(np.abs(a[:, 0]).sum() / (np.abs(a[:, 0]).sum() + np.abs(a[:, 1]).sum()))


def within_share(parts, key, between):
    """Share of a population's own covariance that lies within profiles.

    key: the array of the population. between: the column holding the part between profiles. The within-profile part
    of a pair is its total covariance minus that part. Draws of a population are pooled as further pairs."""
    with_total, with_between = [], []
    for survey in SURVEYS:
        a = parts[survey][key]
        a = a.reshape(-1, a.shape[-1])
        ok = np.isfinite(a[:, 0]) & np.isfinite(a[:, between])
        t, b = a[ok, 0], a[ok, between]
        with_total.append(np.column_stack([t - b, t]))
        with_between.append(np.column_stack([t - b, b]))
    return {'within_share_slope': resampled(with_total, slope),
            'within_share_abs': resampled(with_between, absolute_share)}


def identical_profiles(parts, model):
    """Respondents with identical profiles and the personas given their profiles, on the pairs measured in both.

    The real within-profile share, and the slope of each part of the personas' covariance on the same part of the
    real covariance."""
    share, share_abs, within, between, total, surveys = [], [], [], [], [], {}
    for survey in SURVEYS:
        r, p = parts[survey][f'B1|REAL|{model}'], parts[survey][f'B1|P|{model}']
        ok = np.isfinite(r[:, 0]) & np.isfinite(p[:, 0])
        if not ok.any():
            continue
        tr, wr, tp, wp = r[ok, 0], r[ok, 1], p[ok, 0], p[ok, 1]
        share.append(np.column_stack([wr, tr]))
        share_abs.append(np.column_stack([wr, tr - wr]))
        within.append(np.column_stack([wp, wr]))
        between.append(np.column_stack([tp - wp, tr - wr]))
        total.append(np.column_stack([tp, tr]))
        surveys[survey] = {'pairs': int(ok.sum()), 'median_rows': float(np.median(r[ok, 2])),
                           'median_profiles': float(np.median(r[ok, 3]))}
    return {'real_within_share_slope': resampled(share, slope),
            'real_within_share_abs': resampled(share_abs, absolute_share),
            'persona_within_on_real': resampled(within, slope), 'persona_between_on_real': resampled(between, slope),
            'persona_total_on_real': resampled(total, slope), 'surveys': surveys}


def shares(parts):
    """Everything in results.json. Columns of the arrays: 1 ridge regression, 2 least squares, 4 eight groups."""
    real = {'crossfit': within_share(parts, 'B2|T', 1), 'insample': within_share(parts, 'B2|T', 2),
            'eight_groups': within_share(parts, 'B2|T', 4)}
    own = {'real200_crossfit': within_share(parts, 'B3|R', 1),
           'real200_eight_groups': within_share(parts, 'B3|R', 4)}
    for m in MODELS:
        own[f'personas_{m}_crossfit'] = within_share(parts, f'B3|P|{m}', 1)
        own[f'personas_{m}_eight_groups'] = within_share(parts, f'B3|P|{m}', 4)
    for m in LARGE:
        own[f'p2000_{m}_crossfit'] = within_share(parts, f'B3|P2000|{m}', 1)
        own[f'p2000_{m}_insample'] = within_share(parts, f'B3|P2000|{m}', 2)
    real['per_survey_crossfit_abs'] = {}
    for survey in SURVEYS:
        a = parts[survey]['B2|T']
        ok = np.isfinite(a[:, 0]) & np.isfinite(a[:, 1])
        real['per_survey_crossfit_abs'][survey] = absolute_share(np.column_stack([a[ok, 0] - a[ok, 1], a[ok, 1]]))
    return {'B2': real, 'B3': own, 'B1': {m: identical_profiles(parts, m) for m in LARGE}}


# ------------------------------------------------------------------ differences in error, sizes of effects (partA.json)
def mean_interval(v, draws):
    """Mean of ten per-survey values and its interval over resampled surveys."""
    v = np.asarray(v, float)
    b = v[draws].mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def differences(errors, statistic, draws):
    """Mean errors and paired differences for one statistic.

    errors: (statistic, population, model, survey) -> error, unavailable estimates counted as zero."""
    def per_survey(population, model=''):
        if model == 'MEAN6':
            return np.mean([per_survey(population, m) for m in MODELS], 0)
        return np.array([errors[(statistic, population, model, s)] for s in SURVEYS])

    def ci(v):
        return mean_interval(v, draws)

    z, real = per_survey('ZERO'), per_survey('R')
    out = {'zero': ci(z), 'real200': ci(real), 'real200_minus_zero': ci(real - z)}
    for population, name in (('P', 'personas'), ('C', 'corrected'), ('D', 'direct')):
        for m in MODELS + ('MEAN6',):
            v = per_survey(population, m)
            out[f'{name}_{m}'] = ci(v)
            out[f'{name}_{m}_minus_zero'] = ci(v - z)
            out[f'{name}_{m}_minus_real200'] = ci(v - real)
            out[f'{name}_{m}_surveys_below_zero'] = int((v < z).sum())
    out['direct_MEAN6_minus_personas_MEAN6'] = ci(per_survey('D', 'MEAN6') - per_survey('P', 'MEAN6'))
    out['corrected_MEAN6_minus_personas_MEAN6'] = ci(per_survey('C', 'MEAN6') - per_survey('P', 'MEAN6'))
    for population, name in (('S', 'shuffled'), ('FX', 'bestguess')):
        v = per_survey(population)
        out[name] = ci(v)
        out[f'{name}_minus_zero'] = ci(v - z)
        out[f'{name}_minus_real200'] = ci(v - real)
    for m in LARGE:
        out[f'p2000_{m}'] = ci(per_survey('P2000', m))
        out[f'p2000_{m}_minus_p200'] = ci(per_survey('P2000', m) - per_survey('P', m))
        out[f'p2000_{m}_minus_zero'] = ci(per_survey('P2000', m) - z)
        out[f'tenanswers_{m}'] = ci(per_survey('ZA', m))
        out[f'tenanswers_{m}_minus_same_people'] = ci(per_survey('ZA', m) - per_survey('Z0', m))
        out[f'tenanswers_{m}_minus_zero'] = ci(per_survey('ZA', m) - z)
    return out


EFFECT_SIZES = ('share_exactly_zero', 'nonzero_mean_abs_estimate', 'nonzero_mean_abs_real', 'nonzero_ratio',
                'nonzero_share_abs_ge_50', 'nonzero_mean_abs_error', 'nonzero_error_of_zero', 'pooled_mean_abs_error',
                'pooled_mean_abs_real', 'pooled_mean_abs_estimate', 'share_abs_ge_50_all', 'real_share_abs_ge_50_all')


def effect_sizes(effects, estimates, draws):
    """Zero effects and the size of the others, pooled over all effects of all surveys.

    estimates(survey) -> effects with shape (..., outcomes, 5). A leading axis holds draws or models, over which the
    counts and sums are averaged. The surveys' counts and sums are added, also in each resample of the surveys."""
    acc = []
    for s in SURVEYS:
        t = effects[s]['TRUTH|eff']
        e = np.asarray(estimates(s), float)
        e = e.reshape((-1,) + t.shape)
        ok = np.isfinite(e) & np.isfinite(t)[None]
        zero = ok & (np.abs(e) < ZERO)
        nz = ok & (np.abs(e) >= ZERO)
        tt = np.broadcast_to(t[None], e.shape)
        d = e.shape[0]
        acc.append([ok.sum() / d, zero.sum() / d, nz.sum() / d, np.abs(e[nz]).sum() / d, np.abs(tt[nz]).sum() / d,
                    (np.abs(e[nz]) >= 50).sum() / d, np.abs(e[nz] - tt[nz]).sum() / d, np.abs(e[ok] - tt[ok]).sum() / d,
                    np.abs(tt[ok]).sum() / d, np.abs(e[ok]).sum() / d, (np.abs(e[ok]) >= 50).sum() / d,
                    (np.abs(tt[ok]) >= 50).sum() / d])
    acc = np.array(acc)

    def f(a):
        n, nzero, nnz, se, st, big, err, err_all, t_all, e_all, big_all, tbig_all = a
        return [nzero / n, se / nnz, st / nnz, (se / nnz) / (st / nnz), big / nnz, err / nnz, st / nnz, err_all / n,
                t_all / n, e_all / n, big_all / n, tbig_all / n]
    point = f(acc.sum(0))
    boot = np.array([f(acc[b].sum(0)) for b in draws])
    return {k: [float(point[i]), float(np.nanpercentile(boot[:, i], 2.5)), float(np.nanpercentile(boot[:, i], 97.5))]
            for i, k in enumerate(EFFECT_SIZES)}


def differences_and_sizes(errors, effects):
    """Everything in partA.json."""
    def six_models(population):
        return lambda s: np.stack([effects[s][f'{population}|{m}|eff'] for m in MODELS])

    draws = np.random.default_rng(SEED).choice(10, size=(RESAMPLES, 10))
    a1 = {statistic: differences(errors, statistic, draws) for statistic in ('regression', 'relationships')}
    a2 = {'real200': effect_sizes(effects, lambda s: effects[s]['R|eff'], draws),
          'shuffled': effect_sizes(effects, lambda s: effects[s]['S|eff'], draws),
          'bestguess': effect_sizes(effects, lambda s: effects[s]['FX|eff'], draws)}
    for m in MODELS:
        a2[f'personas_{m}'] = effect_sizes(effects, lambda s, m=m: effects[s][f'P|{m}|eff'], draws)
        a2[f'corrected_{m}'] = effect_sizes(effects, lambda s, m=m: effects[s][f'C|{m}|eff'], draws)
        a2[f'direct_{m}'] = effect_sizes(effects, lambda s, m=m: effects[s][f'D|{m}|eff'], draws)
    for population, name in (('P', 'personas'), ('C', 'corrected'), ('D', 'direct')):
        a2[f'{name}_pooled6'] = effect_sizes(effects, six_models(population), draws)
    return {'A1': a1, 'A2': a2}


# ------------------------------------------------------------------ each effect against its real value (effects.csv)
def effect_rows(effects):
    """One row per effect: population, model, survey, outcome, predictor, real effect, estimate (four decimals).

    Populations: R the first real sample of 200, D direct estimates, P personas, C corrected personas. An effect is
    listed where both the real effect and the estimate exist."""
    rows = []
    for s in SURVEYS:
        t = effects[s]['TRUTH|eff']
        populations = [('R', '', effects[s]['R|eff'][0])]
        for m in MODELS:
            populations += [('D', m, effects[s][f'D|{m}|eff']), ('P', m, effects[s][f'P|{m}|eff']),
                            ('C', m, effects[s][f'C|{m}|eff'])]
        for population, m, e in populations:
            e = np.array(e, float)            # a copy: rounding errors are set to zero in it
            for o in range(t.shape[0]):
                for j in range(t.shape[1]):
                    if np.isfinite(t[o, j]) and np.isfinite(e[o, j]):
                        if abs(e[o, j]) < ZERO:
                            e[o, j] = 0.0
                        rows.append([population, m, s, o, j, f'{t[o, j]:.4f}', f'{e[o, j]:.4f}'])
    return rows


# ------------------------------------------------------------------ correlations of Figure 3 (effects_corr.json)
def pearson(t, e):
    """Correlation of the estimates with the real effects."""
    return float(np.corrcoef(t, e)[0, 1])


def ranks(v):
    """Ranks from 1. Equal values share the mean of their ranks."""
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2)[inverse]


def spearman(t, e):
    """Rank correlation: the correlation of the ranks."""
    return float(np.corrcoef(np.column_stack((ranks(t), ranks(e))), rowvar=0)[1, 0])


def correlations(rows):
    """Correlation of the estimates with the real effects as listed in effects.csv, by population and by model.

    The interval of the pooled correlation resamples the surveys. One generator serves the four populations in turn."""
    rng = np.random.default_rng(SEED_CORRELATIONS)
    out = {}
    for population in 'RDPC':
        kept = [r for r in rows if r[0] == population]
        t = np.array([float(r[5]) for r in kept])
        e = np.array([float(r[6]) for r in kept])
        sv = np.array([r[2] for r in kept])
        md = np.array([r[1] for r in kept])
        names = sorted(set(sv))
        idx = {s: np.where(sv == s)[0] for s in names}
        bs = []
        for _ in range(RESAMPLES):
            ii = np.concatenate([idx[s] for s in rng.choice(names, len(names))])
            bs.append(pearson(t[ii], e[ii]))
        out[population] = dict(
            n=len(t), pearson=pearson(t, e), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            spearman=spearman(t, e),
            per_model={m: dict(n=int((md == m).sum()), pearson=pearson(t[md == m], e[md == m]),
                               spearman=spearman(t[md == m], e[md == m])) for m in sorted(set(md)) if m})
    return out


def main():
    folder = paths.PER_SURVEY / NAME
    parts, effects = {}, {}
    for s in SURVEYS:
        with np.load(folder / f'{s}.npz') as z:
            parts[s] = {k: z[k] for k in z.files}
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{s}.npz') as z:
            effects[s] = {k: z[k] for k in z.files}
    errors = {}
    with (paths.RESULTS / 'main_comparison' / 'analysis1.csv').open() as f:
        for r in csv.DictReader(f):
            if r['variant'] == 'zero' and r['survey'] in SURVEYS and r['statistic'] in ('regression', 'relationships'):
                errors[(r['statistic'], r['population'], r['model'], r['survey'])] = float(r['error'])
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(shares(parts), indent=1))
    (output / 'partA.json').write_text(json.dumps(differences_and_sizes(errors, effects), indent=1))
    rows = effect_rows(effects)
    with (output / 'effects.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['population', 'model', 'survey', 'outcome', 'predictor', 'real', 'estimate'])
        writer.writerows(rows)
    (output / 'effects_corr.json').write_text(json.dumps(correlations(rows), indent=1))
