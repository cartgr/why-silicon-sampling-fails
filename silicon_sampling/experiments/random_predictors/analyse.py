"""Level 2. From the regression effects of each survey to the error of every population on the random questions.

Reads one file of regression effects per survey (outcomes by five predictors, in percentage points, with a leading axis
where a population was drawn several times) and writes results.json:

errors                  mean absolute error of each population, mean over the ten surveys with its 95 percent interval
minus_zero              the same error minus the error of the no-relationship baseline, survey by survey
minus_real200           the same error minus the error of a real sample of 200, survey by survey
surveys_below_zero      number of surveys in which the population has a smaller error than the baseline
zero_share_and_ratio    share of effects that are exactly zero, and mean size of the others relative to the real effects
n_regressions           number of regressions (96)

Table 1 (row 3) and Table 6 report the errors. Appendix D reports the differences, the share of persona effects that are
zero and the size of the others."""
import json

import numpy as np

from ... import paths

NAME = 'random_predictors'
FILES = ['results.json']
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LUNA_AND_HAIKU = ('luna', 'haiku')


def interval(values, resamples):
    """Mean over the ten surveys and its 95 percent interval over resamples of the surveys."""
    v = np.asarray(values, float)
    b = v[resamples].mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def error(effects, key):
    """Mean absolute error of one population in each survey. Repeated draws of the population are averaged."""
    out = []
    for s in SURVEYS:
        t = effects[s]['TRUTH|eff']
        e = np.asarray(effects[s][f'{key}|eff'], float).reshape((-1,) + t.shape)
        out.append(float(np.nanmean(np.abs(e - t[None]))))
    return np.array(out)


def zero_share(effects, keys):
    """Share of effects that are exactly zero and the mean size of the others relative to the real effects, pooled."""
    e = np.concatenate([np.asarray(effects[s][f'{k}|eff'], float).ravel() for s in SURVEYS for k in keys])
    t = np.concatenate([np.broadcast_to(
        effects[s]['TRUTH|eff'],
        np.asarray(effects[s][f'{k}|eff']).reshape((-1,) + effects[s]['TRUTH|eff'].shape).shape).ravel()
        for s in SURVEYS for k in keys])
    z = np.abs(e) < 1e-9
    return float(z.mean()), float(np.abs(e[~z]).mean() / np.abs(t[~z]).mean())


def main():
    effects = {s: np.load(paths.PER_SURVEY / NAME / f'{s}.npz') for s in SURVEYS}
    resamples = np.random.default_rng(605).choice(10, size=(2000, 10))

    zero = np.array([float(np.mean(np.abs(effects[s]['TRUTH|eff']))) for s in SURVEYS])
    real = error(effects, 'R')
    rows = {'zero': zero, 'real200': real, 'shuffled': error(effects, 'S'), 'bestguess': error(effects, 'FX')}
    for population, name in (('D', 'direct'), ('P', 'personas'), ('C', 'corrected')):
        per = [error(effects, f'{population}|{m}') for m in MODELS]
        for m, v in zip(MODELS, per):
            rows[f'{name}_{m}'] = v
        rows[f'{name}_MEAN6'] = np.mean(per, 0)
    for population, name in (('P', 'personas'), ('P2000', 'p2000'), ('Z0', 'other_respondents'), ('ZA', 'tenanswers')):
        per = [error(effects, f'{population}|{m}') for m in LUNA_AND_HAIKU]
        rows[f'{name}_MEAN2'] = np.mean(per, 0)
        for m, v in zip(LUNA_AND_HAIKU, per):
            rows[f'{name}_{m}'] = v

    results = {
        'errors': {k: interval(v, resamples) for k, v in rows.items()},
        'minus_zero': {k: interval(v - zero, resamples) for k, v in rows.items() if k != 'zero'},
        'minus_real200': {k: interval(v - real, resamples) for k, v in rows.items() if k not in ('zero', 'real200')},
        'surveys_below_zero': {k: int((v < zero).sum()) for k, v in rows.items() if k != 'zero'},
        'zero_share_and_ratio': {'real200': zero_share(effects, ['R']), 'bestguess': zero_share(effects, ['FX']),
                                 'personas_pooled6': zero_share(effects, [f'P|{m}' for m in MODELS]),
                                 'corrected_pooled6': zero_share(effects, [f'C|{m}' for m in MODELS]),
                                 'direct_pooled6': zero_share(effects, [f'D|{m}' for m in MODELS])},
        'n_regressions': int(sum(effects[s]['TRUTH|eff'].shape[0] for s in SURVEYS))}
    out = paths.OUTPUT / 'results' / NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(results, indent=1))
