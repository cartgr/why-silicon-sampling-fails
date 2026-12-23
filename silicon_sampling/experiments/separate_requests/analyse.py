"""Level 2. From the regression effects of each survey to Table 20 and the differences in Appendix D.

Reads, per survey, the regression effects (outcomes by five predictors, in percentage points) and the fit records of
four ways of putting the six answers together, each with a leading axis of 20 draws except the first:

SAME     all six answers from the request that completes the whole questionnaire
SAMEM    the same, with an outcome set to missing for the personas whose separate request gave no outcome
SEP      the outcome from a separate request, the five predictors from the whole questionnaire
ALLSEP   every answer from its own request

It also reads the real effects and the direct estimates of the six models from the main comparison, which decide the
outcomes that are scored. Writes results.json. For Luna and Haiku and each of the four: the mean absolute error, the
share of effects that are exactly zero, the size of the other effects relative to the real ones and the share of
outcomes whose regression could not be fitted. Then the paired differences in error, the share of personas whose
separate request gave the same outcome and the share with no outcome. Every value is a mean over the ten surveys with
its 95 percent interval over resamples of the surveys."""
import json

import numpy as np

from ... import paths

NAME = 'separate_requests'
FILES = ['results.json']
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LUNA_AND_HAIKU = ('luna', 'haiku')
SOURCES = ('SAME', 'SAMEM', 'SEP', 'ALLSEP')


def fitted(record):
    """A regression is fitted when its design has rank five and its outcome is not constant."""
    return (record[..., 1] == 5) & (record[..., 2] == 0)


def scored(main_effects, s):
    """Outcomes of the main comparison: real effects finite and the direct estimates of the six models defined."""
    b = np.isfinite(main_effects[s]['TRUTH|eff']).all(-1)
    for m in MODELS:
        b &= np.isfinite(main_effects[s][f'D|{m}|eff']).all(-1)
    return b


def interval(values, resamples):
    """Mean over the ten surveys and its 95 percent interval over resamples of the surveys."""
    v = np.asarray(values, float)
    b = v[resamples].mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def error(effects, main_effects, key):
    """Mean absolute error in each survey: over the five effects, then the scored outcomes and the draws."""
    out = []
    for s in SURVEYS:
        t, e, b = effects[s]['TRUTH|eff'], np.asarray(effects[s][key], float), scored(main_effects, s)
        e = e.reshape((-1,) + t.shape)
        out.append(np.abs(e - t[None]).mean(-1)[:, b].mean())
    return np.array(out)


def baseline_error(effects, main_effects):
    """Error in each survey of predicting zero for every effect."""
    return np.array([np.abs(effects[s]['TRUTH|eff']).mean(-1)[scored(main_effects, s)].mean() for s in SURVEYS])


def sizes(effects, key, resamples):
    """Share of effects that are exactly zero and size of the others relative to the real effects, over all surveys."""
    acc = []
    for s in SURVEYS:
        t = effects[s]['TRUTH|eff']
        e = np.asarray(effects[s][key], float).reshape((-1,) + t.shape)
        ok = np.isfinite(e) & np.isfinite(t)[None]
        nz = ok & (np.abs(e) >= 1e-9)
        tt = np.broadcast_to(t[None], e.shape)
        d = e.shape[0]
        acc.append([ok.sum() / d, (ok & ~nz).sum() / d, np.abs(e[nz]).sum() / d, np.abs(tt[nz]).sum() / d])
    acc = np.array(acc)

    def f(a):
        return [a[1] / a[0], a[2] / a[3]]
    pt, bs = f(acc.sum(0)), np.array([f(acc[b].sum(0)) for b in resamples])
    return {'zero_share': [pt[0], *np.percentile(bs[:, 0], [2.5, 97.5])],
            'ratio': [pt[1], *np.percentile(bs[:, 1], [2.5, 97.5])]}


def not_fitted(effects, main_effects, key):
    """Share of scored outcomes in each survey whose regression could not be fitted."""
    return np.array([1 - fitted(np.asarray(effects[s][key]).reshape((-1,) + effects[s]['TRUTH|eff'].shape[:1] + (6,))
                                )[:, scored(main_effects, s)].mean() for s in SURVEYS])


def main():
    effects = {s: np.load(paths.PER_SURVEY / NAME / f'{s}.npz') for s in SURVEYS}
    main_effects = {s: np.load(paths.PER_SURVEY / 'main_comparison' / f'{s}.npz') for s in SURVEYS}
    resamples = np.random.default_rng(605).choice(10, size=(2000, 10))

    def err(key):
        return error(effects, main_effects, key)

    def zero_err():
        return baseline_error(effects, main_effects)

    results = {'baseline_error': interval(zero_err(), resamples)}
    for m in LUNA_AND_HAIKU:
        r = {}
        for source in SOURCES:
            r[source] = {'error': interval(err(f'{source}|{m}|eff'), resamples),
                         **{k: [float(x) for x in v]
                            for k, v in sizes(effects, f'{source}|{m}|eff', resamples).items()},
                         'not_fitted': interval(not_fitted(effects, main_effects, f'{source}|{m}|flag'), resamples)}
        r['SEP_minus_SAMEM_error'] = interval(err(f'SEP|{m}|eff') - err(f'SAMEM|{m}|eff'), resamples)
        r['ALLSEP_minus_SAMEM_error'] = interval(err(f'ALLSEP|{m}|eff') - err(f'SAMEM|{m}|eff'), resamples)
        r['SEP_minus_baseline_error'] = interval(err(f'SEP|{m}|eff') - zero_err(), resamples)
        r['ALLSEP_minus_baseline_error'] = interval(err(f'ALLSEP|{m}|eff') - zero_err(), resamples)
        r['event_agreement'] = interval([np.nanmean(effects[s][f'agree|{m}']) for s in SURVEYS], resamples)
        r['outcome_missing_separate'] = interval([np.nanmean(effects[s][f'miss|{m}']) for s in SURVEYS], resamples)
        r['error_by_survey'] = {source: [float(x) for x in err(f'{source}|{m}|eff')]
                                for source in ('SAMEM', 'SEP', 'ALLSEP')}
        results[m] = r
    out = paths.OUTPUT / 'results' / NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(results, indent=1))
