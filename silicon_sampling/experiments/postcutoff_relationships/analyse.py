"""Level 2. The summary of the two post-cutoff surveys from the per-survey scores.

Reads one file per survey. For every model it holds the scores of the personas and, where the model gave one, of the
direct estimate: the answer-share score (one minus the mean total variation distance, `U1`), the rank correlation of
relationship strengths with the real ones (`U3`), each with the mean score of real samples at the 26 sample sizes
(`curve_raw`) and the equivalent sample size within the survey, the comparison on the questions and pairs both methods
cover (`common`), the scores of 200 observations drawn from the direct estimate (`drawn`), and 95 percent intervals
from resampling the questions of the survey (`intervals`).

Writes results.json, which holds the per-survey files (`per_survey`, the source of Table 13) and for each model and
method the mean score over the two surveys with its equivalent sample size (`pooled`), and table.csv, one row per
survey, model and method with the scores, intervals and equivalent sample sizes."""
import json

import numpy as np
from scipy.optimize import curve_fit

from ... import paths

NAME = 'postcutoff_relationships'
FILES = ('results.json', 'table.csv')
SURVEYS = ('hps2607', 'nhis2025')
MODELS = ('haiku', 'luna', 'sol', 'astra', 'sonnet', 'opus')
GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 325, 400, 500, 650)
FIT_MIN_N = 25        # the curve beyond the largest sample size is fitted on the sizes from here up


def pava(y):
    """Fit a non-decreasing sequence by pooling adjacent blocks."""
    y = [float(v) for v in y]
    out = []
    for b in [[v, 1] for v in y]:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, w2 = out.pop()
            v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    res = []
    for v, w in out:
        res += [v] * w
    return np.array(res)


def powfit(ns, y, lo, hi):
    """Fit y = y_inf - c * n ** (-a) to the curve on the sample sizes from lo to hi. None if it cannot be fitted."""
    ns = np.asarray(ns, float)
    y = np.asarray(y, float)
    m = (ns >= lo) & (ns <= hi) & np.isfinite(y)
    x, yy = ns[m], y[m]
    if x.size < 4:
        return None

    def f(n, yi, c, a):
        return yi - c * n ** (-a)
    p0 = (yy[-1] + 0.5 * (yy[-1] - yy[0]) + 1e-3, max(1e-6, (yy[-1] - yy[0]) * x[0] ** 0.5 * 2), 0.5)
    try:
        par, _ = curve_fit(f, x, yy, p0=p0, bounds=([-np.inf, 0.0, 1e-3], [np.inf, np.inf, 5.0]), maxfev=20000)
    except Exception:
        return None
    return {'y_inf': float(par[0]), 'c': float(par[1]), 'a': float(par[2])}


def equiv(grid, iso, raw, t):
    """Number of real respondents whose mean score equals `t`, and how it was found.

    `iso` is the monotone fit of the real-sample curve `raw` over the sample sizes `grid`. Within the curve the size is
    interpolated on the log scale. Above it, the size comes from the fitted tail of the curve."""
    grid = np.asarray(grid, float)
    fit_hi = grid[-1]
    if not np.isfinite(t) or not np.isfinite(iso).all():
        return float('nan'), 'nan'
    if t < iso[0]:
        return 1.0, 'worse than one respondent'
    if t <= iso[-1]:
        j = int(np.flatnonzero(iso >= t)[0])
        if j == 0:
            return float(grid[0]), 'interpolated'
        lx = np.log(grid[j - 1]) + (t - iso[j - 1]) * (np.log(grid[j]) - np.log(grid[j - 1])) / (iso[j] - iso[j - 1])
        return float(np.exp(lx)), 'interpolated'
    ft = powfit(grid, raw, FIT_MIN_N, fit_hi)
    if ft is None:
        return float('inf'), f'above {int(grid[-1])} (no fit)'
    if t >= ft['y_inf']:
        return float('inf'), 'beyond any sample size of this design'
    return float((ft['c'] / (ft['y_inf'] - t)) ** (1.0 / ft['a'])), 'extrapolated'


def fmt_eq(v, flag):
    """An equivalent sample size as printed: one decimal below 10, none above, or the flag if it is not a number."""
    if flag in ('interpolated', 'extrapolated'):
        return f'{v:.1f}' if v < 10 else f'{v:.0f}'
    return flag


def pool(per_survey):
    """Mean score over the surveys for each model and method, converted with the mean of the surveys' curves."""
    grid = np.array(GRID, float)
    pooled = {}
    for m in MODELS:
        pm = {}
        for route in ('personas', 'direct'):
            if route not in per_survey[SURVEYS[0]]['models'][m]:
                continue
            for U, key in (('U1', 'score'), ('U3', 'rho')):
                vals = [per_survey[p]['models'][m][route][U][key] for p in SURVEYS]
                cur = np.mean([per_survey[p]['models'][m][route][U]['curve_raw'] for p in SURVEYS], axis=0)
                e, f = equiv(grid, pava(cur), cur, float(np.mean(vals)))
                pm[f'{route}|{U}'] = {'value': float(np.mean(vals)), 'equivalent': e, 'flag': f, 'fmt': fmt_eq(e, f)}
        pooled[m] = pm
    return pooled


def table(per_survey):
    """One line per survey, model and method."""
    L = ['model,survey,route,answer_share_score,answer_share_equivalent,rho,rho_lo,rho_hi,relationship_equivalent,'
         'eq_lo,eq_hi,n_pairs,m3']
    for p in SURVEYS:
        for m in MODELS:
            c = per_survey[p]['models'][m]
            for route, tag in (('personas', 'p'), ('direct', 'd')):
                if route not in c:
                    continue
                iv = c['intervals']
                L.append(','.join(str(x) for x in (
                    m, p, route, f"{c[route]['U1']['score']:.4f}", c[route]['U1']['fmt'],
                    f"{c[route]['U3']['rho']:.4f}",
                    f"{iv[f'{tag}_rho']['lo']:.4f}", f"{iv[f'{tag}_rho']['hi']:.4f}", c[route]['U3']['fmt'],
                    f"{iv[f'{tag}_eq']['lo']:.1f}", f"{iv[f'{tag}_eq']['hi']:.1f}", c[route]['U3']['n_pairs'],
                    f"{c['personas']['m3']:.4f}" if route == 'personas' else '')))
    return '\n'.join(L) + '\n'


def main():
    per_survey = {p: json.loads((paths.PER_SURVEY / NAME / f'{p}.json').read_text()) for p in SURVEYS}
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    results = {'per_survey': per_survey, 'pooled': pool(per_survey)}
    (output / 'results.json').write_text(json.dumps(results, indent=1))
    (output / 'table.csv').write_text(table(per_survey))
