"""Level 2. How well personas with ten real answers rank relationship strengths, pooled over the ten surveys.

Reads, per survey, main_comparison/<survey>.npz: relationship strength (Cramer's V) of every question-outcome pair
among the 500 held-out respondents (TRUTH|V), among the 200 personas with profiles only (Z0|<model>|V), among the same
personas with ten real answers added (ZA|<model>|V) and in the model's direct estimate (D|<model>|V), and ANCHOR|q,
which marks the ten questions whose answers were supplied. Pairs are stored question by question.
And pooled_real_sample_curves.json: for each estimate and set of pairs, the rank correlation reached by real samples of
1 to 650 respondents on the pairs the estimate defines, mean over random samples and over the ten surveys.

Writes results.json: pair_counts, and per model
agreement     rank correlation with the held-out strengths, mean over surveys with 95 percent interval, for each
              estimate (Z0, ZA, direct) on the pairs of the ten supplied questions (PA) and of the other questions (PN)
equivalents   the number of real respondents `n` whose rank correlation equals `value`, with the curve used
differences   paired differences between estimates, and the gain on PA minus the gain on PN
size          mean strength on the PA pairs, its ratio to the held-out mean and the difference from it
per_survey    the rank correlations by survey

Intervals come from 4,000 resamples of the surveys."""
import json

import numpy as np

from ... import paths
from ..additional_surveys.analyse import GRID, equiv, fmt, pava
from ..backstories.analyse import SURVEYS, rank_correlation, series_draws

NAME = 'real_answers_supplied'
FILES = ('results.json',)
MODELS = ('luna', 'haiku')
ESTIMATES = {'Z0': 'Z0', 'ZA': 'ZA', 'direct': 'D'}      # name here, name of the population in the main comparison
SETS = ('PA', 'PN')
SEED = 567
RESAMPLES = 4000
FIT_FROM, FIT_TO = 25, 650                               # sizes used if a value lies beyond the largest sample


def mean_and_interval(vals, draws):
    """Mean over surveys with the 2.5th and 97.5th percentiles of the resampled means."""
    vals = np.asarray(vals, float)
    if not np.isfinite(vals).any():
        return {'est': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n': 0}
    est = float(np.nanmean(vals))
    bs = np.array([np.nanmean(vals[d]) for d in draws])
    bs = bs[np.isfinite(bs)]
    return {'est': est, 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'n': int(np.isfinite(vals).sum())}


def analyse(stats, curves):
    """All results. `stats` holds one dictionary of arrays per survey, in the order of SURVEYS."""
    draws = series_draws(SURVEYS, SEED, RESAMPLES)
    G = np.array(GRID, float)
    per = {m: {r: {s: [] for s in SETS} for r in ESTIMATES} for m in MODELS}
    size = {m: {r: [] for r in tuple(ESTIMATES) + ('truth',)} for m in MODELS}
    pair_counts = {}
    for survey, z in zip(SURVEYS, stats):
        Vt = z['TRUTH|V']
        inA = np.repeat(z['ANCHOR|q'], Vt.size // z['ANCHOR|q'].size)
        masks = {'PA': inA, 'PN': ~inA}
        pair_counts[survey] = {'PA': int(inA.sum()), 'PN': int((~inA).sum())}
        for m in MODELS:
            for r, population in ESTIMATES.items():
                V = z[f'{population}|{m}|V']
                for stn, msk in masks.items():
                    S = msk & np.isfinite(V) & np.isfinite(Vt)
                    per[m][r][stn].append(rank_correlation(V[S], Vt[S]))
                S = masks['PA'] & np.isfinite(V) & np.isfinite(Vt)
                size[m][r].append(float(np.mean(V[S])) if S.any() else np.nan)
            S = masks['PA'] & np.isfinite(Vt)
            size[m]['truth'].append(float(np.mean(Vt[S])) if S.any() else np.nan)
    res = {'surveys': list(SURVEYS), 'pair_counts': pair_counts, 'models': {}}
    for m in MODELS:
        R = {'agreement': {}, 'equivalents': {}, 'differences': {}, 'size': {}, 'per_survey': {}}
        for r in ESTIMATES:
            for stn in SETS:
                v = np.array(per[m][r][stn], float)
                R['agreement'][f'{r}|{stn}'] = mean_and_interval(v, draws)
                R['per_survey'][f'{r}|{stn}'] = dict(zip(SURVEYS, v.tolist()))
                pooled = np.array(curves[m][f'{r}|{stn}'], float)
                iso = pava(pooled)
                n0, flag = equiv(G, iso, pooled, float(np.nanmean(v)), FIT_FROM, FIT_TO)
                R['equivalents'][f'{r}|{stn}'] = {
                    'value': float(np.nanmean(v)), 'n': n0, 'flag': flag, 'text': fmt(n0, flag),
                    'pooled_curve': dict(zip(map(str, GRID), pooled.tolist())),
                    'pooled_isotonic': dict(zip(map(str, GRID), iso.tolist()))}
        za_pa, z0_pa = np.array(per[m]['ZA']['PA'], float), np.array(per[m]['Z0']['PA'], float)
        za_pn, z0_pn = np.array(per[m]['ZA']['PN'], float), np.array(per[m]['Z0']['PN'], float)
        di_pa = np.array(per[m]['direct']['PA'], float)
        R['differences'] = {'ZA_minus_Z0_PA': mean_and_interval(za_pa - z0_pa, draws),
                            'ZA_minus_Z0_PN': mean_and_interval(za_pn - z0_pn, draws),
                            'gain_PA_minus_gain_PN': mean_and_interval((za_pa - z0_pa) - (za_pn - z0_pn), draws),
                            'ZA_minus_direct_PA': mean_and_interval(za_pa - di_pa, draws)}
        for r in tuple(ESTIMATES) + ('truth',):
            R['size'][f'mean_V_PA|{r}'] = mean_and_interval(np.array(size[m][r], float), draws)
        tv = np.array(size[m]['truth'], float)
        for r in ESTIMATES:
            rv = np.array(size[m][r], float)
            R['size'][f'ratio_PA|{r}'] = float(np.nanmean(rv) / np.nanmean(tv))
            R['size'][f'diff_PA|{r}_minus_truth'] = mean_and_interval(rv - tv, draws)
        res['models'][m] = R
    return res


def main():
    folder = paths.PER_SURVEY / NAME
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    for survey in SURVEYS:
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{survey}.npz', allow_pickle=False) as z:
            stats.append({k: z[k] for k in z.files})
    curves = json.loads((folder / 'pooled_real_sample_curves.json').read_text())['models']
    (output / 'results.json').write_text(json.dumps(analyse(stats, curves), indent=1) + '\n')
