"""Level 2. Measures of each persona population pooled over the ten surveys, and paired differences between populations.

Populations, for each of Luna and Haiku:
  STORED    the 200 personas per survey of the main experiment
  TREAT     200 new personas for the same profiles, consistency instruction removed
  CONTROL   new personas with the original prompt, collected the same day (200 profiles per survey for Luna, 150
            for Haiku)
  STOREDc, TREATc   STORED and TREAT restricted to the profiles of CONTROL, when CONTROL has fewer than 200

Reads, per survey:
  <survey>.npz   for every population (key prefix <model>__<population>__)
      V        strength of each question-outcome pair (bias-corrected Cramer's V, NaN where undefined)
      X3       sums behind the excess, by bin of pairs (rows 0 to 3) and over all pairs (row 4)
      T3, T3real, T3c_<family>, <model>__T3creal_<family>
               participation ratio and share of the first principal component of the answers within groups, for the
               population and for 20 real samples of 200; "c": on the questions usable in every population of a family
      TVQ      distance of each question's answer shares from those of the 500 held-out respondents
      SIG      share choosing the group's most common answer, within-group entropy of the population and of real
               respondents, share of answer options never chosen (first four entries)
      R3curve, R1curve   accuracy of real samples at the 26 sample sizes on the pairs and questions on which the
               population is scored (rank correlation of strengths, and one minus the mean distance of answer shares)
  <survey>.json  the number of control personas per model and the counts of answers that could not be read
  from_four_statistics/<survey>.npz      strengths among the held-out respondents, and in 50 real samples of 160
                                         and of 200
  from_relationship_excess/<survey>.npz  bin of each pair, strengths in 20 real samples of 200 and their excess sums

Writes results.json. For each model and population, every measure is averaged over the surveys with a 95 percent
interval from resampling the surveys:
  E          the excess; E_real the same in real samples of 200
  S1, S2, S7 share choosing the group's most common answer, within-group entropy relative to real respondents, share of
             answer options never chosen
  R3         rank correlation of the strengths with the held-out strengths and its equivalent sample size
  R1         one minus the mean distance of answer shares, and its equivalent sample size
  F, PR      share of the first principal component and participation ratio (Fc, PRc on the common questions)
  I, SL, LF  intercept and slope of persona strength regressed on held-out strength, and mean strength on the fifth of
             pairs with the weakest held-out strength, each minus the same quantity in real samples
  bins       mean strength relative to real samples, by the share of real respondents giving a question's most
             common answer
`comparisons` holds the differences between populations, paired by survey. The paper reports E, S1 and the equivalent
sample size of R3 for STORED and TREAT, E_real, and the interval of TREAT minus STORED for E.

Needs SciPy (Spearman correlation with average ranks, and a curve fit beyond the largest sample size)."""
import json
import warnings

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from ... import paths

NAME = 'consistency_instruction'
FILES = ('results.json',)
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ('luna', 'haiku')
GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 325, 400, 500, 650)
FIT_MIN_N = 25                             # the fit beyond the largest sample size uses sizes from 25
BENCHMARK_SIZE = {200: 200, 150: 160}      # size of the real samples that 200 or 150 personas are compared with
BIN_NAMES = ('[0,.5)', '[.5,.65)', '[.65,.8)', '[.8,1]')
SEED, RESAMPLES = 599, 2000                # of the bootstrap over surveys
NAN = float('nan')
SCALARS = ('E', 'F', 'PR', 'I', 'SL', 'LF', 'S1', 'S2', 'S7', 'Fc', 'PRc')


def series_of(p):
    return 'ou_' + p[3:5] if p.startswith('ou_') else p


def bootstrap_draws(P, seed, nb):
    """Two-stage bootstrap as draws of survey indices: series with replacement, then surveys within each series."""
    rng = np.random.default_rng(seed)
    ser = {}
    for i, p in enumerate(P):
        ser.setdefault(series_of(p), []).append(i)
    names = list(ser)
    draws = []
    for _ in range(nb):
        pick = rng.choice(len(names), len(names), replace=True)
        idx = []
        for k in pick:
            x = ser[names[k]]
            idx += list(rng.choice(x, len(x), replace=True))
        draws.append(np.array(idx))
    return draws


def z0(v):
    return np.where(np.isfinite(v), v, 0.0)


def nm(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else NAN


def rat(a, b):
    return a / b if (np.isfinite(a) and np.isfinite(b) and b != 0) else NAN


def det(a):
    """From the sums [n, nHg, nHga, nHga_perm, m_ga, n_ga, m_g, n_g, m_perm, n_perm]: the share of entropy within groups
    that the answer removes, the same after shuffling within groups, their difference (the excess), and four more."""
    with np.errstate(divide='ignore', invalid='ignore'):
        D = 1 - a[..., 2] / a[..., 1]
        Dp = 1 - a[..., 3] / a[..., 1]
        mga, mg = a[..., 4] / a[..., 5], a[..., 6] / a[..., 7]
        mgap = a[..., 8] / a[..., 9]
    return np.stack([D, Dp, D - Dp, mga, mg, mga - mg, mga - mgap], -1)


def ols(x, y):
    if x.size < 10 or np.unique(x).size < 2:
        return NAN, NAN
    b, a = np.polyfit(x, y, 1)
    return float(b), float(a)


def spear(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(spearmanr(a[ok], b[ok])[0])


def pava(y):
    """Isotonic (non-decreasing) least-squares fit with equal weights."""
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


def equiv_read(iso, t):
    """Sample size at which the isotonic curve of real samples reaches t (interpolated in the log size): (n, flag)."""
    G = np.asarray(GRID, float)
    iso = np.asarray(iso, float)
    if not np.isfinite(t) or not np.isfinite(iso).all():
        return float('nan'), 'nan'
    if t < iso[0]:
        return 1.0, 'worse than one respondent'
    if t <= iso[-1]:
        j = int(np.flatnonzero(iso >= t)[0])
        if j == 0:
            return float(G[0]), 'interpolated'
        lx = np.log(G[j - 1]) + (t - iso[j - 1]) * (np.log(G[j]) - np.log(G[j - 1])) / (iso[j] - iso[j - 1])
        return float(np.exp(lx)), 'interpolated'
    return float('inf'), 'beyond 650'


def fmt_eq(n, flag):
    if flag == 'interpolated':
        return f'{n:.1f}' if n < 10 else f'{n:.0f}'
    return flag


def powfit(ns, y, lo, hi):
    """y(n) = y_inf - c n^(-a) by least squares on lo <= n <= hi; returns dict or None."""
    ns = np.asarray(ns, float); y = np.asarray(y, float)
    m = (ns >= lo) & (ns <= hi) & np.isfinite(y)
    x, yy = ns[m], y[m]
    if x.size < 4:
        return None
    f = lambda n, yi, c, a: yi - c * n ** (-a)  # noqa: E731
    p0 = (yy[-1] + 0.5 * (yy[-1] - yy[0]) + 1e-3, max(1e-6, (yy[-1] - yy[0]) * x[0] ** 0.5 * 2), 0.5)
    try:
        par, cov = curve_fit(f, x, yy, p0=p0, bounds=([-np.inf, 0.0, 1e-3], [np.inf, np.inf, 5.0]), maxfev=20000)
    except Exception:                                      # noqa: BLE001
        return None
    return {'y_inf': float(par[0]), 'c': float(par[1]), 'a': float(par[2])}


def equiv(grid, iso, raw, t, fit_lo, fit_hi):
    """As equiv_read, but beyond the largest sample size the size is read from a power law fitted to the raw curve."""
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
    if t >= fit['y_inf']:
        return float('inf'), 'beyond any sample size of this design'
    return float((fit['c'] / (fit['y_inf'] - t)) ** (1.0 / fit['a'])), 'extrapolated'


def fmt(v, flag):
    if flag == 'interpolated' or flag == 'extrapolated':
        return f'{v:.1f}' if v < 10 else f'{v:.0f}'
    return flag


class Boot:
    """Estimates over the ten surveys with percentile intervals over the bootstrap draws."""

    def __init__(self, draws):
        self.draws = draws
        self.all = np.arange(len(SURVEYS))

    def stat(self, f):
        est = f(self.all)
        bs = np.array([f(d) for d in self.draws], float)
        fin = bs[np.isfinite(bs)]
        return {'est': float(est), 'lo': float(np.percentile(fin, 2.5)) if fin.size else NAN,
                'hi': float(np.percentile(fin, 97.5)) if fin.size else NAN}

    def mean(self, x):
        x = np.asarray(x, float)
        o = self.stat(lambda ix: nm(x[ix]))
        o['n_surveys'] = int(np.isfinite(x).sum())
        o['per_survey'] = [None if not np.isfinite(v) else float(v) for v in x]
        return o


def pooled(draws, vals, curves):
    """Mean rank correlation over the surveys with its interval, and its equivalent sample size on the pooled curve."""
    vals, curves = np.asarray(vals, float), np.asarray(curves, float)
    est = float(np.nanmean(vals)) if np.isfinite(vals).any() else float('nan')
    raw = np.nanmean(curves, axis=0)
    iso = pava(raw)
    n, f = equiv_read(iso, est)
    bs, be = [], []
    for d in draws:
        if not np.isfinite(vals[d]).any():
            continue
        v = float(np.nanmean(vals[d]))
        bs.append(v)
        be.append(equiv_read(pava(np.nanmean(curves[d], axis=0)), v)[0])
    bs, be = np.array(bs), np.array(be)
    fin = np.where(np.isinf(be), 1e12, be)
    elo, ehi = np.percentile(fin, [2.5, 97.5])
    return {'rho': est, 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'n_surveys': int(np.isfinite(vals).sum()), 'equivalent': n, 'flag': f, 'fmt': fmt_eq(n, f),
            'eq_lo': float(elo) if elo < 1e11 else float('inf'), 'eq_hi': float(ehi) if ehi < 1e11 else float('inf'),
            'share_beyond': float(np.mean(np.isinf(be))),
            'per_survey': dict(zip(SURVEYS, [None if not np.isfinite(v) else float(v) for v in vals]))}


def score(draws, Vpop, Vt, curves):
    """Rank correlation of a population's strengths with the held-out strengths on the pairs defined in both."""
    vals, npairs = [], []
    for p in SURVEYS:
        vt = Vt[p]
        V = np.asarray(Vpop[p], float)
        S = np.isfinite(V) & np.isfinite(vt)
        vals.append(spear(V[S], vt[S]))
        npairs.append(int(S.sum()))
    o = pooled(draws, vals, curves)
    o['n_pairs'] = int(sum(npairs))
    o['n_pairs_per_survey'] = dict(zip(SURVEYS, npairs))
    o['_vals'] = np.asarray(vals, float)
    return o


def diff(draws, a, b):
    d = a['_vals'] - b['_vals']
    bs = np.array([np.nanmean(d[ix]) for ix in draws if np.isfinite(d[ix]).any()])
    return {'est': float(np.nanmean(d)), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'a_above_b_on': int(np.nansum(d > 0)), 'n_surveys': int(np.isfinite(d).sum())}


def main():
    folder = paths.PER_SURVEY / NAME
    ST, S8, Vt, VV, info = {}, {}, {}, {}, {}
    for p in SURVEYS:
        z = np.load(folder / f'{p}.npz')
        ST[p] = {k: z[k] for k in z.files}
        z8 = np.load(folder / 'from_relationship_excess' / f'{p}.npz')
        S8[p] = {k: z8[k] for k in ('pbin', 'VD', 'X3_real')}
        z6 = np.load(folder / 'from_four_statistics' / f'{p}.npz')
        Vt[p] = np.asarray(z6['held_out_V'], float)
        VV[p] = {n: z6[f'strength_n{n}'] for n in (160, 200)}
        info[p] = json.loads((folder / f'{p}.json').read_text())
    draws = bootstrap_draws(SURVEYS, SEED, RESAMPLES)
    BT = Boot(draws)
    G = np.array(GRID, float)
    with warnings.catch_warnings():                     # some cells have no real sample, their mean is not used
        warnings.simplefilter('ignore', RuntimeWarning)
        real_E = np.array([np.nanmean(det(S8[p]['X3_real']), axis=0)[4, 2] for p in SURVEYS])
    res = {'seed': SEED, 'B_boot': RESAMPLES, 'surveys': SURVEYS, 'models': {}}

    def meas(name, n_pop, fam):
        """The per-survey values of every measure of one population. fam: its family of common questions."""
        m_ = name.split('__')[0]
        o = {'n_pop': n_pop}
        o['E'] = np.array([det(ST[p][f'{name}__X3'])[4, 2] for p in SURVEYS])
        o['E_real'] = real_E
        t3 = np.array([ST[p][f'{name}__T3'] for p in SURVEYS], float)
        t3r = np.array([np.nanmean(ST[p][f'{name}__T3real'], axis=0) for p in SURVEYS], float)
        o['PR'], o['F'], o['PR_real'], o['F_real'] = t3[:, 0], t3[:, 1], t3r[:, 0], t3r[:, 1]
        c3 = np.array([ST[p][f'{name}__T3c_{fam}'] for p in SURVEYS], float)
        c3r = np.array([np.nanmean(ST[p][f'{m_}__T3creal_{fam}'], axis=0) for p in SURVEYS], float)
        o['PRc'], o['Fc'], o['PRc_real'], o['Fc_real'] = c3[:, 0], c3[:, 1], c3r[:, 0], c3r[:, 1]
        # ---- strength among personas regressed on strength among the held-out respondents, against real samples
        nref = BENCHMARK_SIZE[n_pop]
        sl, ic, sb, ib, lp, lr = [], [], [], [], [], []
        for p in SURVEYS:
            vm, vt = np.asarray(ST[p][f'{name}__V'], float), Vt[p]
            S = np.isfinite(vm) & np.isfinite(vt)
            real = np.asarray(VV[p][nref], float)
            b, a = ols(vt[S], vm[S])
            bb = np.array([ols(vt[S], v[S]) for v in real])
            sl.append(b); ic.append(a); sb.append(nm(bb[:, 0])); ib.append(nm(bb[:, 1]))
            if S.sum() >= 10:
                Lm = S & (vt <= np.quantile(vt[S], 0.2))
                lp.append(float(vm[Lm].mean())); lr.append(float(real[:, Lm].mean()))
            else:
                lp.append(NAN); lr.append(NAN)
        sl, ic, sb, ib, lp, lr = (np.array(v, float) for v in (sl, ic, sb, ib, lp, lr))
        o.update({'slope': sl, 'intercept': ic, 'I': ic - ib, 'SL': sl - sb, 'LF': lp - lr})
        # ---- bins
        mP, mR = np.full((10, 4), NAN), np.full((10, 4), NAN)
        for i, p in enumerate(SURVEYS):
            V, VD, pb = np.asarray(ST[p][f'{name}__V'], float), S8[p]['VD'], S8[p]['pbin']
            for b in range(4):
                mk = pb == b
                if mk.any():
                    mP[i, b] = z0(V[mk]).sum() / mk.sum()
                    mR[i, b] = z0(VD[:, mk]).sum(1).mean() / mk.sum()
        o['mP'], o['mR'] = mP, mR
        sg = np.array([ST[p][f'{name}__SIG'] for p in SURVEYS], float)
        o['S1'], o['S2'], o['S7'] = sg[:, 0], sg[:, 1] / sg[:, 2], sg[:, 3]
        o['R3'] = score(draws, {p: ST[p][f'{name}__V'] for p in SURVEYS}, Vt,
                        [ST[p][f'{name}__R3curve'] for p in SURVEYS])
        # ---- answer shares, against real samples on the population's own questions
        vals, curves = [], []
        for p in SURVEYS:
            tq = np.asarray(ST[p][f'{name}__TVQ'], float)
            Sq = np.isfinite(tq)
            vals.append(1.0 - float(np.nanmean(tq)) if Sq.any() else NAN)
            curves.append(ST[p][f'{name}__R1curve'])
        vals, curves = np.array(vals, float), np.array(curves, float)
        raw = np.nanmean(curves, axis=0)
        v, f = equiv(G, pava(raw), raw, float(np.nanmean(vals)), FIT_MIN_N, max(GRID))
        be = []
        for d in draws:
            cb = np.nanmean(curves[d], axis=0)
            be.append(equiv(G, pava(cb), cb, float(np.nanmean(vals[d])), FIT_MIN_N, max(GRID))[0])
        be = np.where(np.isinf(be), 1e12, np.array(be, float))
        o['R1'] = {'vals': vals, 'value': float(np.nanmean(vals)), 'equivalent': v, 'flag': f, 'fmt': fmt(v, f),
                   'eq_lo': float(np.percentile(be, 2.5)), 'eq_hi': float(np.percentile(be, 97.5))}
        return o

    def bins_stat(o):
        return {bn: BT.stat(lambda ix, b=b: rat(nm(o['mP'][ix, b]), nm(o['mR'][ix, b])))
                for b, bn in enumerate(BIN_NAMES)}

    def bins_diff(a, b_):
        return {bn: BT.stat(lambda ix, b=b: rat(nm(a['mP'][ix, b]), nm(a['mR'][ix, b]))
                            - rat(nm(b_['mP'][ix, b]), nm(b_['mR'][ix, b])))
                for b, bn in enumerate(BIN_NAMES)}

    def summary(o):
        s = {k: BT.mean(o[k]) for k in SCALARS}
        s['E_minus_real'] = BT.mean(o['E'] - o['E_real'])
        s['F_minus_real'] = BT.mean(o['F'] - o['F_real'])
        s['PR_minus_real'] = BT.mean(o['PR'] - o['PR_real'])
        s['E_real'], s['F_real'], s['PR_real'] = BT.mean(o['E_real']), BT.mean(o['F_real']), BT.mean(o['PR_real'])
        s['bins'] = bins_stat(o)
        s['R3'] = {k: v for k, v in o['R3'].items() if not k.startswith('_')}
        s['R1'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o['R1'].items()}
        s['n_pop'] = o['n_pop']
        return s

    def compare(a, b_):
        """a minus b, paired by survey."""
        d = {k: BT.mean(a[k] - b_[k]) for k in SCALARS}
        d['bins'] = bins_diff(a, b_)
        d['R3_rho'] = diff(draws, a['R3'], b_['R3'])
        d['R1_value'] = BT.mean(a['R1']['vals'] - b_['R1']['vals'])
        d['E_share_removed'] = BT.stat(lambda ix: rat(nm(b_['E'][ix]) - nm(a['E'][ix]),
                                                      nm(b_['E'][ix]) - nm(a['E_real'][ix])))
        d['F_share_removed'] = BT.stat(lambda ix: rat(nm(b_['F'][ix]) - nm(a['F'][ix]),
                                                      nm(b_['F'][ix]) - nm(a['F_real'][ix])))
        return d

    POP = {}
    for m in MODELS:
        POP[f'{m}__STORED'] = meas(f'{m}__STORED', 200, 'full')
        res['models'][m] = {'STORED': summary(POP[f'{m}__STORED'])}
    for m in MODELS:
        (nc,) = {info[p]['control_personas'][m] for p in SURVEYS}
        R = res['models'][m]
        R['n_c'] = nc
        POP[f'{m}__TREAT'] = meas(f'{m}__TREAT', 200, 'full')
        POP[f'{m}__CONTROL'] = meas(f'{m}__CONTROL', nc, 'full' if nc == 200 else 'sub')
        R['TREAT'], R['CONTROL'] = summary(POP[f'{m}__TREAT']), summary(POP[f'{m}__CONTROL'])
        if nc < 200:
            for src in ('STORED', 'TREAT'):
                POP[f'{m}__{src}c'] = meas(f'{m}__{src}c', nc, 'sub')
                R[f'{src}c'] = summary(POP[f'{m}__{src}c'])
        T, Cc, S = POP[f'{m}__TREAT'], POP[f'{m}__CONTROL'], POP[f'{m}__STORED']
        Sc = S if nc == 200 else POP[f'{m}__STOREDc']
        Tc = T if nc == 200 else POP[f'{m}__TREATc']
        R['comparisons'] = {'CONTROL_minus_STOREDc': compare(Cc, Sc), 'TREAT_minus_STORED': compare(T, S),
                            'TREATc_minus_CONTROL': compare(Tc, Cc), 'TREATc_minus_STOREDc': compare(Tc, Sc)}
        R['parse'] = {p: {f'parse_{k}': v for k, v in info[p]['parse'].items() if k.startswith(m)} for p in SURVEYS}
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
