"""Level 2. From the per-survey statistics of each run to the comparison of temperatures.

Reads, for each of the ten surveys, the statistics of five populations of 200 Luna personas (T10 and T15: temperature
1.0 and 1.5 at top-p .98, T15P: temperature 1.5 at top-p 1, STORED_NONE and STORED_LOW: the two stored runs at the
default temperature) and, from the main comparison, the held-out values, the direct estimates and the covariance
between demographic groups of the populations compared there. Writes results_all_arms.json:

pops               for each population the mean over the ten surveys, with its 95 percent interval over resamples of
                   the surveys, of the regression error (percentage points), the relationship strength error, the
                   answer share error, the share choosing the group's most common answer, and descriptions of the
                   regression effects and of the covariance within demographic groups
minus_T10          the same measures for T15 and T15P minus T10, survey by survey
covariance_pairs   number of question-outcome pairs behind the covariance measures

Errors are over the items for which every model gave a direct estimate, as in the main comparison, and a persona value
that cannot be computed counts as zero. The paper reports pops/T10 and pops/T15 (share choosing the most common
answer) and minus_T10/T15 and minus_T10/T15P (regression error)."""
import json
import warnings

import numpy as np

from ... import paths

NAME = 'temperature'
FILES = ['results_all_arms.json']
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
POPULATIONS = ('T10', 'T15', 'T15P', 'STORED_NONE', 'STORED_LOW')
ARMS = ('T15', 'T15P')
COMPARED = ['R'] + [f'P|{m}' for m in MODELS] + [f'C|{m}' for m in MODELS] + ['FX']      # of the main comparison
STATISTICS = ('shares', 'relationships', 'regression')
KEY = {'shares': 'tvq', 'relationships': 'V', 'regression': 'eff'}
RESAMPLES = np.random.default_rng(605).choice(len(SURVEYS), size=(2000, len(SURVEYS)), replace=True)


def fit_ok(flag):
    """Regressions fitted with all five predictors and a varying event."""
    return (flag[..., 1] == 5) & (flag[..., 2] == 0)


def truth_of(z, stat):
    if stat == 'shares':
        return np.zeros(z['D|luna|tvq'].shape)          # a share distance is already an error
    return z[f'TRUTH|{KEY[stat]}']


def kept(z, stat):
    """Items with a held-out value and a direct estimate from every model."""
    t = truth_of(z, stat)
    base = np.isfinite(t).all(-1) if stat == 'regression' else np.isfinite(t)
    for m in MODELS:
        v = z[f'D|{m}|{KEY[stat]}']
        base = base & (np.isfinite(v).all(-1) if stat == 'regression' else np.isfinite(v))
    return base


def item_error(z, pop, stat):
    """Absolute error per item. A relationship strength that cannot be computed counts as zero."""
    t = truth_of(z, stat)
    if pop == 'ZERO':
        v = np.zeros(t.shape)
    else:
        v = z[f'{pop}|{KEY[stat]}'].astype(float)
    if stat == 'regression':
        return np.abs(v - t).mean(-1)
    if stat == 'shares':
        return v
    v = np.where(np.isfinite(v), v, 0.0)
    return np.abs(v - t)


def survey_error(z, pop, stat, mask):
    """Mean error of one population in one survey over the items of the mask."""
    if not mask.any():
        return np.nan
    e = item_error(z, pop, stat)[..., mask]
    den = int(np.isfinite(e).sum())
    return float(np.nansum(e) / den) if den else np.nan


def percentiles(bs):
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def interval_mean(v):
    v = np.asarray(v, float)
    return [float(v.mean()), *percentiles(v[RESAMPLES].mean(1))]


def interval_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return [float(num.sum() / den.sum()), *percentiles(np.array([num[b].sum() / den[b].sum() for b in RESAMPLES]))]


def interval_ratio_difference(n1, d1, n0, d0):
    n1, d1, n0, d0 = (np.asarray(x, float) for x in (n1, d1, n0, d0))
    return [float(n1.sum() / d1.sum() - n0.sum() / d0.sum()),
            *percentiles(np.array([n1[b].sum() / d1[b].sum() - n0[b].sum() / d0[b].sum() for b in RESAMPLES]))]


def between(z, pop):
    """Covariance between demographic groups per pair. Draws are averaged where at least half are defined."""
    B = z[f'{pop}|covB'].astype(float)
    if B.ndim == 2:
        ok = np.isfinite(B).sum(0) >= B.shape[0] // 2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # pairs that no draw defines
            B = np.where(ok, np.nanmean(B, 0), np.nan)
    return B


def main():
    Z, J = {}, {}
    for s in SURVEYS:
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{s}.npz') as z:
            Z[s] = {k: z[k] for k in z.files}
        with np.load(paths.PER_SURVEY / NAME / f'{s}.npz') as z:
            Z[s].update({k: z[k] for k in z.files})
        J[s] = json.loads((paths.PER_SURVEY / NAME / f'{s}.json').read_text())
    R = {'pops': {}, 'minus_T10': {}}
    per = {pop: {} for pop in POPULATIONS + ('ZERO',)}
    for stat in STATISTICS:
        masks = {s: kept(Z[s], stat) for s in SURVEYS}
        for pop in POPULATIONS + (('ZERO',) if stat == 'regression' else ()):
            per[pop][stat] = np.array([survey_error(Z[s], pop, stat, masks[s]) for s in SURVEYS])

    def sizes(pop):
        acc = []
        for s in SURVEYS:
            t = Z[s]['TRUTH|eff']
            e = np.asarray(Z[s][f'{pop}|eff'], float)
            ok = np.isfinite(e) & np.isfinite(t)
            nz = ok & (np.abs(e) >= 1e-9)
            acc.append([ok.sum(), (ok & ~nz).sum(), np.abs(e[nz]).sum(), np.abs(t[nz]).sum()])
        return np.array(acc, float)

    def not_fitted(pop):
        return np.array([1 - fit_ok(Z[s][f'{pop}|flag'])[kept(Z[s], 'regression')].mean() for s in SURVEYS])
    cov = {}
    for s in SURVEYS:
        tb, tw = Z[s]['TRUTH|covB'].astype(float), Z[s]['TRUTH|covW'].astype(float)
        ok = np.isfinite(tb)
        for k in COMPARED:
            ok &= np.isfinite(between(Z[s], k))
        for pop in POPULATIONS:
            ok &= np.isfinite(Z[s][f'{pop}|covW'].astype(float))
        sdT = Z[s]['TRUTH|sdx'].astype(float) * Z[s]['TRUTH|sdy'].astype(float)
        cov[s] = (tw, ok, sdT, ok & np.isfinite(sdT) & (sdT > 0))
    R['covariance_pairs'] = {'raw': int(sum(cov[s][1].sum() for s in SURVEYS)),
                             'standardised': int(sum(cov[s][3].sum() for s in SURVEYS))}

    def cov_terms(pop):
        out = {k: [] for k in ('raw_num', 'raw_den', 'own_num', 'own_den', 'sd_own', 'sd_real', 'const', 'n')}
        for s in SURVEYS:
            tw, ok, sdT, o = cov[s]
            w = Z[s][f'{pop}|covW'].astype(float)
            sd = Z[s][f'{pop}|sdx'].astype(float) * Z[s][f'{pop}|sdy'].astype(float)
            out['raw_num'].append((w[ok] * tw[ok]).sum()); out['raw_den'].append((tw[ok] ** 2).sum())
            pos = np.isfinite(sd) & (sd > 0)
            with np.errstate(invalid='ignore', divide='ignore'):
                x = np.where(pos, w / sd, 0.0)[o]
            t = tw[o] / sdT[o]
            out['own_num'].append((x * t).sum()); out['own_den'].append((t * t).sum())
            out['sd_own'].append(np.where(pos, sd, 0.0)[o].sum()); out['sd_real'].append(sdT[o].sum())
            out['const'].append((~pos)[o].sum()); out['n'].append(o.sum())
        return {k: np.array(v, float) for k, v in out.items()}
    T = {}
    for pop in POPULATIONS:
        sz, ct = sizes(pop), cov_terms(pop)
        sig = [J[s][pop]['signature'] for s in SURVEYS]
        T[pop] = {'sz': sz, 'ct': ct, 'S1': np.array([x['S1'] for x in sig]),
                  'Hp': np.array([x['S2_H_pop'] for x in sig]), 'Hr': np.array([x['S2_H_real'] for x in sig]),
                  'nf': not_fitted(pop)}
        parse = [J[s][pop]['parse'] for s in SURVEYS]
        R['pops'][pop] = {
            'regression_error': interval_mean(per[pop]['regression']),
            'regression_minus_baseline': interval_mean(per[pop]['regression'] - per['ZERO']['regression']),
            'zero_share': interval_ratio(sz[:, 1], sz[:, 0]), 'relative_size': interval_ratio(sz[:, 2], sz[:, 3]),
            'not_fitted': interval_mean(T[pop]['nf']),
            'relationship_error': interval_mean(per[pop]['relationships']),
            'share_error': interval_mean(per[pop]['shares']),
            'share_most_common_answer': interval_mean(T[pop]['S1']),
            'variety': interval_ratio(T[pop]['Hp'], T[pop]['Hr']),
            'sd_product_over_real': interval_ratio(ct['sd_own'], ct['sd_real']),
            'within_slope_raw': interval_ratio(ct['raw_num'], ct['raw_den']),
            'within_slope_own_scale': interval_ratio(ct['own_num'], ct['own_den']),
            'pairs_with_a_constant_answer': interval_ratio(ct['const'], ct['n']),
            'answers_valid_share': float(np.mean([J[s][pop]['answers_valid_share'] for s in SURVEYS])),
            'outcomes_valid_share': float(np.mean([J[s][pop]['outcomes_valid_share'] for s in SURVEYS])),
            'personas_failed_parse': int(sum(x['personas_failed'] for x in parse)),
            'answers_unparsed': int(sum(x['answers_unparsed'] for x in parse)),
            'regression_error_by_survey': [float(x) for x in per[pop]['regression']]}
    b = T['T10']
    for arm in ARMS:
        a = T[arm]
        D = {'regression_error': interval_mean(per[arm]['regression'] - per['T10']['regression']),
             'relationship_error': interval_mean(per[arm]['relationships'] - per['T10']['relationships']),
             'share_error': interval_mean(per[arm]['shares'] - per['T10']['shares']),
             'zero_share': interval_ratio_difference(a['sz'][:, 1], a['sz'][:, 0], b['sz'][:, 1], b['sz'][:, 0]),
             'relative_size': interval_ratio_difference(a['sz'][:, 2], a['sz'][:, 3], b['sz'][:, 2], b['sz'][:, 3]),
             'not_fitted': interval_mean(a['nf'] - b['nf']),
             'share_most_common_answer': interval_mean(a['S1'] - b['S1']),
             'variety': interval_ratio_difference(a['Hp'], a['Hr'], b['Hp'], b['Hr'])}
        for k, (nu, de) in {'within_slope_raw': ('raw_num', 'raw_den'),
                            'within_slope_own_scale': ('own_num', 'own_den'),
                            'sd_product_over_real': ('sd_own', 'sd_real')}.items():
            D[k] = interval_ratio_difference(a['ct'][nu], a['ct'][de], b['ct'][nu], b['ct'][de])
        D['surveys_with_lower_regression_error'] = int((per[arm]['regression'] < per['T10']['regression']).sum())
        R['minus_T10'][arm] = D
    out = paths.OUTPUT / 'results' / NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results_all_arms.json').write_text(json.dumps(R, indent=1))
