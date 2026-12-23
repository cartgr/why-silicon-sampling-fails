"""Level 2. Slopes of each population's covariance parts on the held-out parts, standardised in three ways.

Reads two files per survey, each with one value per (question, outcome) pair and, for the real samples of 200, a
leading axis of 50 draws.

- From the main comparison: the covariance between and within the eight demographic groups (`<population>|covB`,
  `<population>|covW`) among held-out respondents (`TRUTH`), in the real samples (`R`), among the 200 personas of each
  model (`P|<model>`), the corrected personas (`C|<model>`) and in the best-guess population (`FX`), and the standard
  deviations of the two coded answers among held-out respondents (`TRUTH|sdx`, `TRUTH|sdy`).
- From this experiment: the standard deviations of the two coded answers in every population (`<population>|sdx`,
  `<population>|sdy`), on the rows that enter the population's covariance.

Writes results.json.

pairs_common, pairs_standardised   pairs measurable among held-out respondents and in every population, and those of
                                   them whose two answers both vary among held-out respondents
slopes                             version -> population -> part -> [slope, lower, upper, pairs]
minus_real_sample_within           version -> population -> within-group slope minus that of the real sample of 200,
                                   [difference, lower, upper], paired over the resamples
descriptives                       population -> share of pairs with an answer that never varies, and the product of
                                   standard deviations relative to the held-out respondents

The held-out parts are always divided by the held-out standard deviations. The versions differ in how the
population's parts are standardised: `stored` by the held-out standard deviations (the standardised scale of the main
comparison), `own_zero` by the population's own standard deviations with zero where an answer never varies (the
version the paper reports), `own_defined` by its own standard deviations on the pairs where both answers vary.
Each slope is fitted through the origin to the pairs of all ten surveys. Intervals are 95 percent intervals from 2,000
resamples of the surveys."""
import json
import warnings

import numpy as np

from ... import paths

NAME = 'covariance_standardised'
FILES = ('results.json',)
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
POPULATIONS = ['R'] + [f'P|{m}' for m in MODELS] + [f'C|{m}' for m in MODELS] + ['FX']
PARTS = ('within', 'between', 'total')
VERSIONS = ('stored', 'own_zero', 'own_defined')
SEED = 605            # of the resampling of surveys
RESAMPLES = 2000


def averaged_parts(cov, population):
    """Covariance between and within the demographic groups, one value per pair.

    A population with several draws is averaged over the draws in which the pair is measurable. The pair is kept if
    it is measurable in at least half of the draws."""
    B, W = cov[f'{population}|covB'].astype(float), cov[f'{population}|covW'].astype(float)
    if B.ndim == 2:
        ok = np.isfinite(B).sum(0) >= B.shape[0] // 2
        with np.errstate(invalid='ignore'):
            B, W = np.where(ok, np.nanmean(B, 0), np.nan), np.where(ok, np.nanmean(W, 0), np.nan)
    return B, W


def own_standardised(cov, sds, population, version):
    """The population's parts divided by the product of its own two standard deviations.

    Returns (between, within, share of draws in which an answer never varies, mean product of standard deviations),
    one value per pair. Where the product is zero the standardised parts are zero (`own_zero`) or missing."""
    B, W = cov[f'{population}|covB'].astype(float), cov[f'{population}|covW'].astype(float)
    sd = sds[f'{population}|sdx'].astype(float) * sds[f'{population}|sdy'].astype(float)
    meas = np.isfinite(B)
    pos = meas & np.isfinite(sd) & (sd > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        b = np.where(pos, B / sd, np.where(meas, 0.0 if version == 'own_zero' else np.nan, np.nan))
        w = np.where(pos, W / sd, np.where(meas, 0.0 if version == 'own_zero' else np.nan, np.nan))
    if B.ndim == 2:
        if version == 'own_zero':
            ok = meas.sum(0) >= B.shape[0] // 2
        else:
            ok = (meas.sum(0) >= B.shape[0] // 2) & (pos.sum(0) >= B.shape[0] // 2)
        with np.errstate(invalid='ignore'):
            b = np.where(ok, np.nanmean(np.where(np.isfinite(b), b, np.nan), 0), np.nan)
            w = np.where(ok, np.nanmean(w, 0), np.nan)
        zero_share = np.where(meas.sum(0) > 0, (meas & ~pos).sum(0) / np.maximum(meas.sum(0), 1), np.nan)
        sdm = np.where(pos.sum(0) > 0, np.nansum(np.where(pos, sd, 0.0), 0) / np.maximum(pos.sum(0), 1), 0.0)
    else:
        zero_share = np.where(meas, (~pos).astype(float), np.nan)
        sdm = np.where(pos, sd, 0.0)
    return b, w, zero_share, sdm


def summarize(cov, sds):
    """Everything in results.json. cov, sds: survey -> arrays of the main comparison and of this experiment."""
    draws = np.random.default_rng(SEED).choice(len(SURVEYS), size=(RESAMPLES, len(SURVEYS)), replace=True)
    base = {}
    for p in SURVEYS:
        tb, tw = averaged_parts(cov[p], 'TRUTH')
        ok = np.isfinite(tb)
        for k in POPULATIONS:
            ok &= np.isfinite(averaged_parts(cov[p], k)[0])
        sdT = cov[p]['TRUTH|sdx'].astype(float) * cov[p]['TRUTH|sdy'].astype(float)
        base[p] = (tb, tw, ok, sdT, ok & np.isfinite(sdT) & (sdT > 0))
    n_common = int(sum(base[p][2].sum() for p in SURVEYS))
    n_std = int(sum(base[p][4].sum() for p in SURVEYS))
    res = {}
    for version in VERSIONS:
        for k in POPULATIONS:
            comp = {}
            for p in SURVEYS:
                tb, tw, ok, sdT, o = base[p]
                if version == 'stored':
                    b, w = averaged_parts(cov[p], k)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        b, w = b / sdT, w / sdT
                    use = o
                    zs = sm = None
                else:
                    b, w, zs, sm = own_standardised(cov[p], sds[p], k, version)
                    use = o & np.isfinite(w)
                comp[p] = (b, w, use, zs, sm)
            for part in PARTS:
                num, den, npairs = np.zeros(len(SURVEYS)), np.zeros(len(SURVEYS)), 0
                for i, p in enumerate(SURVEYS):
                    tb, tw, ok, sdT, o = base[p]
                    b, w, use, _, _ = comp[p]
                    with np.errstate(invalid='ignore', divide='ignore'):
                        t = {'between': tb, 'within': tw, 'total': tb + tw}[part][use] / sdT[use]
                    x = {'between': b, 'within': w, 'total': b + w}[part][use]
                    num[i], den[i] = (x * t).sum(), (t * t).sum()
                    npairs += int(use.sum())
                bs = np.array([num[b_].sum() / den[b_].sum() for b_ in draws if den[b_].sum() > 0])
                res[(version, k, part)] = {'slope': float(num.sum() / den.sum()), 'lo': float(np.percentile(bs, 2.5)),
                                           'hi': float(np.percentile(bs, 97.5)), 'pairs': npairs,
                                           'num': num, 'den': den}
            if version == 'own_zero':
                zsum = sum(float(np.nansum(comp[p][3][base[p][4]])) for p in SURVEYS)
                own_product = sum(float(comp[p][4][base[p][4]].sum()) for p in SURVEYS)
                real_product = sum(float(base[p][3][base[p][4]].sum()) for p in SURVEYS)
                res[('descr', k)] = {'share_of_pairs_with_a_constant_answer': zsum / n_std,
                                     'own_sd_product_over_real': own_product / real_product}
    diff = {}
    for version in ('own_zero', 'own_defined'):
        rr = res[(version, 'R', 'within')]
        for k in POPULATIONS[1:]:
            rk = res[(version, k, 'within')]
            bs = np.array([rk['num'][b_].sum() / rk['den'][b_].sum() - rr['num'][b_].sum() / rr['den'][b_].sum()
                           for b_ in draws])
            diff[(version, k)] = [rk['slope'] - rr['slope'], float(np.percentile(bs, 2.5)),
                                  float(np.percentile(bs, 97.5))]
    return {'pairs_common': n_common, 'pairs_standardised': n_std,
            'slopes': {v: {k: {part: [res[(v, k, part)][x] for x in ('slope', 'lo', 'hi', 'pairs')] for part in PARTS}
                           for k in POPULATIONS} for v in VERSIONS},
            'minus_real_sample_within': {v: {k: diff[(v, k)] for k in POPULATIONS[1:]}
                                         for v in ('own_zero', 'own_defined')},
            'descriptives': {k: res[('descr', k)] for k in POPULATIONS}}


def main():
    folder = paths.PER_SURVEY / NAME
    cov, sds = {}, {}
    for p in SURVEYS:
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{p}.npz') as z:
            cov[p] = {k: z[k] for k in z.files}
        with np.load(folder / f'{p}.npz') as z:
            sds[p] = {k: z[k] for k in z.files}
    with warnings.catch_warnings():
        # A pair that is measurable in no draw has no mean, and a part divided by a zero standard deviation is not
        # finite. Both are left out of every sum, so the warnings they raise say nothing.
        warnings.simplefilter('ignore', RuntimeWarning)
        result = summarize(cov, sds)
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(result, indent=1))
