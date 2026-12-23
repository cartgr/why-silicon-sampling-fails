"""Level 2. Pooled accuracy of direct estimates and personas on the 24 additional surveys and on the original ten.

Reads one file per survey. For each method (direct estimate or personas) and model it holds the score on answer shares
(1 - mean total variation distance), the score on relationship strength (Spearman rank correlation with the held-out
respondents), the mean of the same two scores over real samples of each of 26 sizes, and the group differences of the
held-out respondents and of each method.

Answer shares and relationship strength are averaged over the surveys. Group differences are pooled: one rank
correlation over the differences of all surveys. Each pooled score is converted to the size of the real sample that
scores the same, and both are given 95 percent intervals from a bootstrap that resamples survey series and then the
surveys within each series.

Real samples of group differences are pooled over surveys in the same way, so their scores exist only for a set of
surveys. One further file per set holds them, as means over the samples of each size: for the set itself and for each
of the first 1,000 resamples of the bootstrap. That file therefore belongs to SEED and to the order of the surveys.

Writes additional_24.json and original_10.json (Table 7: `value` and `value_interval` of each method, where the table
prints 1 - value for answer shares, and `direct_vs_personas` for the numbers of surveys on which the direct estimate
scored higher). Needs SciPy for the rank correlations and for the fit beyond the largest sample size."""
import json
import warnings

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from ... import paths

NAME = 'additional_surveys'
FILES = ('additional_24.json', 'original_10.json')
ORIGINAL = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
            'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
ADDITIONAL = ('anes2024', 'c19prc_uk2020', 'canada_ces2021', 'fed_shed2025', 'gfs_us2022', 'nationscape', 'ou_fl24',
              'ou_fl25', 'ou_tc21', 'ou_tc23', 'ou_tc24', 'ou_tc25', 'ou_ww22', 'ou_ww23', 'ou_ww24', 'ou_ww25',
              'ou_wx17', 'ou_wx18', 'ou_wx19', 'ou_wx20', 'ou_wx21', 'ou_wx23', 'ou_wx24', 'ou_wx25')
SETS = {'additional_24': ADDITIONAL, 'original_10': ORIGINAL}
MODELS = ('luna', 'haiku')
ROUTES = [f'{route}|{model}' for model in MODELS for route in ('direct', 'personas')]
GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 325, 400, 500, 650)
FIT_FROM = 25               # the fit beyond the largest sample size uses the sizes from here up
SEED = 600                  # of the bootstrap
RESAMPLES = 4000
RESAMPLES_GROUPS = 1000     # group differences use the first 1,000 resamples


def spear(a, b):
    """Spearman rank correlation. Missing with fewer than five pairs or a constant side."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(spearmanr(a[ok], b[ok])[0])


def pava(y):
    """Non-decreasing least-squares fit with equal weights."""
    y = [float(v) for v in y]
    blocks = [[v, 1] for v in y]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, w2 = out.pop(); v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    res = []
    for v, w in out:
        res += [v] * w
    return np.array(res)


def powfit(ns, y, lo, hi):
    """y(n) = y_inf - c n^(-a) by least squares on lo <= n <= hi. Returns (y_inf, c, a), or None without a fit."""
    ns = np.asarray(ns, float); y = np.asarray(y, float)
    m = (ns >= lo) & (ns <= hi) & np.isfinite(y)
    x, yy = ns[m], y[m]
    if x.size < 4:
        return None
    f = lambda n, yi, c, a: yi - c * n ** (-a)  # noqa: E731
    p0 = (yy[-1] + 0.5 * (yy[-1] - yy[0]) + 1e-3, max(1e-6, (yy[-1] - yy[0]) * x[0] ** 0.5 * 2), 0.5)
    try:
        par, _ = curve_fit(f, x, yy, p0=p0, bounds=([-np.inf, 0.0, 1e-3], [np.inf, np.inf, 5.0]), maxfev=20000)
    except Exception:                                      # noqa: BLE001
        return None
    return float(par[0]), float(par[1]), float(par[2])


def equiv(grid, iso, raw, t, fit_lo, fit_hi):
    """Size of the real sample whose score on the non-decreasing curve `iso` equals t, and how it was found.

    Between two sizes the size is interpolated on the log scale. Above the curve it comes from the fit to `raw`."""
    grid = np.asarray(grid, float)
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
    fit = powfit(grid, raw, fit_lo, fit_hi)
    if fit is None:
        return float('inf'), f'above {int(grid[-1])} (no fit)'
    y_inf, c, a = fit
    if t >= y_inf:
        return float('inf'), 'beyond any sample size of this design'
    return float((c / (y_inf - t)) ** (1.0 / a)), 'extrapolated'


def fmt(v, flag):
    if flag == 'interpolated' or flag == 'extrapolated':
        return f'{v:.1f}' if v < 10 else f'{v:.0f}'
    return flag


def interval(vals, flags):
    """95 percent interval of the equivalent sample sizes of the resamples, an unbounded one counted as 1e12."""
    vals = np.asarray(vals, float)
    fin = np.where(np.isinf(vals), 1e12, vals)
    fin = fin[np.isfinite(fin)]
    if fin.size == 0:
        return {}
    lo, hi = np.percentile(fin, [2.5, 97.5])
    f = lambda z: 'beyond' if z >= 1e11 else (f'{z:.1f}' if z < 10 else f'{z:.0f}')  # noqa: E731
    fl = np.asarray(flags)
    return {'lo': float(lo), 'hi': float(hi), 'lo_fmt': f(lo), 'hi_fmt': f(hi), 'n': int(fin.size),
            'share_worse_than_one': float(np.mean(fl == 'worse than one respondent')),
            'share_extrapolated': float(np.mean(fl == 'extrapolated')),
            'share_beyond': float(np.mean(fl == 'beyond any sample size of this design'))}


def series_of(survey):
    """The yearly waves of one weather survey form a series. Every other survey is its own series."""
    return 'ou_' + survey[3:5] if survey.startswith('ou_') else survey


def series_bootstrap(surveys, seed, nb):
    """Resample the series with replacement, then the surveys within each drawn series. Returns index arrays."""
    rng = np.random.default_rng(seed)
    ser = {}
    for i, p in enumerate(surveys):
        ser.setdefault(series_of(p), []).append(i)
    names = list(ser)
    draws = []
    for _ in range(nb):
        pick = rng.choice(len(names), len(names), replace=True)
        idx = []
        for k in pick:
            x = ser[names[k]]; idx += list(rng.choice(x, len(x), replace=True))
        draws.append(np.array(idx))
    return draws


def load(survey):
    """The aggregates of one survey. Those of the original ten come from the experiment that first analysed them."""
    folder = paths.PER_SURVEY / NAME
    if survey in ORIGINAL:
        folder = folder / 'from_four_statistics'
    with np.load(folder / f'{survey}.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if list(d['routes']) != ROUTES or tuple(d['sample_sizes']) != GRID:
        raise SystemExit(f'{survey}: methods or sample sizes differ from this analysis')
    return d


def load_group_curves(name, surveys):
    """Scores of real samples on group differences for one set of surveys: the set and its first resamples."""
    with np.load(paths.PER_SURVEY / NAME / f'group_curves_{name}.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if list(d['routes']) != ROUTES or tuple(d['sample_sizes']) != GRID or list(d['surveys']) != list(surveys):
        raise SystemExit(f'{name}: methods, sample sizes or surveys differ from this analysis')
    return d


def summarize(name):
    """The summary of one set of surveys."""
    S = list(SETS[name])
    G = np.array(GRID, float)
    draws = series_bootstrap(S, SEED, RESAMPLES)
    Z = [load(p) for p in S]
    pooled = load_group_curves(name, S)
    res = {'surveys': S, 'seed': SEED, 'B_boot': len(draws), 'use_cases': {}}
    data = {}
    for U, stat in (('U1', 'answer_share'), ('U3', 'relationship')):
        data[U] = {rk: {'vals': np.array([z[f'{stat}_score'][i] for z in Z], float),
                        'curves': np.array([z[f'{stat}_curve'][i] for z in Z], float),
                        'n_set': [int(z[f'{stat}_count'][i]) for z in Z]} for i, rk in enumerate(ROUTES)}
    real = [np.asarray(z['group_gaps_real'], float) for z in Z]
    u2 = {}
    for i, rk in enumerate(ROUTES):
        rv = [np.asarray(z['group_gaps'][i], float) for z in Z]
        allr = np.concatenate(rv); allt = np.concatenate(real)
        msk = [np.isfinite(a) & np.isfinite(b) for a, b in zip(rv, real)]
        u2[rk] = {'rv': rv, 'msk': msk, 'value': spear(allr, allt), 'n_entries': int(sum(m_.sum() for m_ in msk)),
                  'curve': pooled['curve'][i], 'resampled_curve': pooled['resampled_curve'][i],
                  'resampled_count': pooled['resampled_count'][i]}

    def u2_resample(rk, b, idx):
        """Pooled rank correlation of one resample of the surveys and the real-sample scores stored for it."""
        e = u2[rk]
        t = np.concatenate([real[i][e['msk'][i]] for i in idx])
        if t.size != e['resampled_count'][b]:
            raise SystemExit(f'{name}: the stored real-sample scores of {rk} belong to other resamples')
        rvv = np.concatenate([e['rv'][i][e['msk'][i]] for i in idx])
        return spear(rvv, t), e['resampled_curve'][b]

    boot_equiv = {}
    for U in ('U1', 'U2', 'U3'):
        rows = {}
        for rk in ROUTES:
            if U == 'U2':
                tval, cur_raw = u2[rk]['value'], u2[rk]['curve']
            else:
                vals, curves = data[U][rk]['vals'], data[U][rk]['curves']
                cur_raw = np.nanmean(curves, axis=0)
                tval = float(np.nanmean(vals))
            iso = pava(cur_raw)
            v, f = equiv(G, iso, cur_raw, tval, FIT_FROM, max(GRID))
            bv, bf, bt = [], [], []
            for b, d in enumerate(draws[:RESAMPLES_GROUPS] if U == 'U2' else draws):
                if U == 'U2':
                    tb, cb = u2_resample(rk, b, list(d))
                else:
                    tb = float(np.nanmean(vals[d])); cb = np.nanmean(curves[d], axis=0)
                vb, fb = equiv(G, pava(cb), cb, tb, FIT_FROM, max(GRID))
                bv.append(vb); bf.append(fb); bt.append(tb)
            rows[rk] = {'route': rk.split('|')[0], 'model': rk.split('|')[1], 'value': tval, 'equiv': v, 'flag': f,
                        'fmt': fmt(v, f), 'interval': interval(bv, bf),
                        'value_interval': [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))],
                        'curve_raw': cur_raw.tolist(), 'curve_isotonic': iso.tolist()}
            boot_equiv[U, rk] = np.where(np.isinf(np.asarray(bv, float)), 1e12, np.asarray(bv, float))
            if U != 'U2':
                rows[rk]['value_per_survey'] = dict(zip(S, data[U][rk]['vals'].tolist()))
                rows[rk]['n_set_per_survey'] = dict(zip(S, data[U][rk]['n_set']))
            else:
                rows[rk]['n_entries'] = u2[rk]['n_entries']
        res['use_cases'][U] = rows
    # per model: is the direct estimate ahead, and in which share of the resamples
    res['direct_vs_personas'] = {}
    for U in ('U1', 'U2', 'U3'):
        for m in MODELS:
            a, b = res['use_cases'][U][f'direct|{m}'], res['use_cases'][U][f'personas|{m}']
            ba, bb = boot_equiv[U, f'direct|{m}'], boot_equiv[U, f'personas|{m}']
            row = {'direct_equiv': a['equiv'], 'personas_equiv': b['equiv'],
                   'direct_ahead': bool(a['equiv'] > b['equiv']),
                   'boot_share_direct_ahead': float(np.mean(ba > bb)),
                   'boot_share_personas_ahead': float(np.mean(bb > ba))}
            if U != 'U2':
                va, vb_ = a['value_per_survey'], b['value_per_survey']
                row['surveys_direct_better'] = int(sum(va[p] > vb_[p] for p in S))
                row['n_surveys'] = len(S)
            res['direct_vs_personas'][f'{U}|{m}'] = row
    return res


def main():
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # means over surveys without a score
        for name in SETS:
            (output / f'{name}.json').write_text(json.dumps(summarize(name), ensure_ascii=False, indent=1))
