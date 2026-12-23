"""Level 2. Pool the per-survey measures of the fine-tuned models over the ten surveys and compare with the base model.

Reads, for every model and prompt format, one file of per-survey measures (`populations/`): within-group answer entropy
of the personas and of real respondents, the share choosing the group's most common answer, accuracy, fidelity loss and
further descriptive measures. Reads the relationship strength of every pair of question and outcome among the personas
(`relationships/`) and among the real respondents, the real-sample curve of the rank correlation of relationship
strength, and the summaries of the training runs (`training/`).

Names. `TEXT` is plain text, `SFT` instructions, `PREF` preference pairs, `CORRECT` exam questions with the logarithmic
score, `SFT+PREF` and `SFT+CORRECT` a second stage after the first instruction run (their runs are `SFTPREF_s0` and
`SFTCORRECT_s0`). `<data>_s<run>_step<k>` is a run after k training steps. `BASE_lora` is the base model as read for
this experiment and `BASE` the same model as an earlier experiment stored it, `INST` is the vendor's instruction-tuned
model. A name without a suffix is the plain-text prompt (`INST__plain`: the same, read again for this experiment),
`__ha` the assistant format, `__rev` plain text with the answer options in reverse order and `__avg` the average of
the two option orders.

Writes results.json. `pops` has the pooled measures of every model and format with intervals, `arms` the same for each
kind of training after averaging its runs survey by survey (Table 18: `M0c_exact_ratio` is variety, in the assistant
format under `<arm>_step2000__ha`, and `M0_exact_ratio` variety in plain text under `<arm>_step2000`), `M7` and
`M7_arms` the rank correlation of relationship strength with the real respondents and its equivalent sample size,
`predictions` the comparisons with the base model and between stages, `training`, `lr` and `prep` the summaries of the
training runs, the choice of learning rate and the counts of the training data."""
import json
import warnings

import numpy as np

from ... import paths

NAME = 'training_objectives'
FILES = ('results.json',)
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
BASE = 'BASE_lora'
RUNS_OF = {'TEXT': ['TEXT_s0'], 'SFT': ['SFT_s0', 'SFT_s1'], 'PREF': ['PREF_s0', 'PREF_s1'], 'CORRECT': ['CORRECT_s0'],
           'SFT+PREF': ['SFTPREF_s0'], 'SFT+CORRECT': ['SFTCORRECT_s0']}
RUNS = [r for runs in RUNS_OF.values() for r in runs]
SUFFIXES = ['_step500', '_step1000', '_step2000', '_step2000__ha', '_step2000__rev', '_step2000__avg']
DATASETS = ('text', 'sft', 'pref', 'correct')
PILOTS = [f'pilot_{d}_lr{rate}' for d in DATASETS for rate in ('1e-4', '3e-4')]
SOURCES = ('', 'from_persona_variants')
SEED = 591                       # of the two bootstraps over surveys
RESAMPLES = 4000
RESAMPLES_RELATIONSHIPS = 2000
POOLED = (('M1_top_probability', 'top'), ('M2_two_draws_agree', 'm2'), ('M3_share_most_common_drawn', 'S1_drawn'),
          ('M3_share_most_common_exact', 'S1_exact'), ('M4_options_never_chosen', 'S7_drawn'), ('M5_accuracy', 'A'),
          ('M6_fidelity_loss', 'D'), ('M8_tv_to_real_shares', 'tv'), ('M9_first_listed_option', 'first'),
          ('ref_inv_k', 'inv_k'), ('ref_real_first_listed', 'real_first'), ('ref_accuracy_faithful', 'A_faithful'),
          ('ref_accuracy_bestguess', 'A_bestguess'), ('ref_fidelity_loss_bestguess', 'D_bestguess'))
MINUS_BASE = (('M5_accuracy', 'A'), ('M6_fidelity_loss', 'D'), ('M3_share_most_common_drawn', 'S1_drawn'),
              ('M1_top_probability', 'top'), ('M8_tv_to_real_shares', 'tv'), ('M9_first_listed_option', 'first'))


# ---------------------------------------------------------------- inputs
def find(folder, file):
    """A file of this experiment or of the earlier experiment whose stored models it also scores."""
    for source in SOURCES:
        f = paths.PER_SURVEY / NAME / source / folder / file
        if f.is_file():
            return f
    raise FileNotFoundError(f'{folder}/{file}')


def load(*parts):
    return json.loads(paths.PER_SURVEY.joinpath(NAME, *parts).read_text())


def arr(P, k):
    return np.array([P['per_survey'][p].get(k, np.nan) for p in SURVEYS], float)


def average(Ps):
    """The runs of one kind of training averaged survey by survey, measure by measure."""
    per = {}
    for p in SURVEYS:
        ks = [k for k, v in Ps[0]['per_survey'][p].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        per[p] = {k: float(np.mean([P['per_survey'][p][k] for P in Ps])) for k in ks
                  if all(k in P['per_survey'][p] for P in Ps)}
        per[p]['kind'] = 'full' if all(P['per_survey'][p]['kind'] == 'full' for P in Ps) else 'light'
    return {'per_survey': per}


# ---------------------------------------------------------------- resampling of surveys
def series_of(p):
    """Waves of one survey series are resampled together."""
    return 'ou_' + p[3:5] if p.startswith('ou_') else p


def series_draws(P, seed, nb):
    """Two-stage bootstrap: series with replacement, then the surveys of each drawn series with replacement."""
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


def nanmean0(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, axis=axis)


def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return [None, None]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


class Pool:
    """Means, differences and ratios of means over the surveys, with percentile intervals from shared draws."""

    def __init__(self, P):
        self.P = list(P)
        self.draws = series_draws(self.P, SEED, RESAMPLES)

    def stat(self, f):
        est = f(np.arange(len(self.P)))
        bs = np.array([f(d) for d in self.draws], float)
        lo, hi = pct(bs)
        return {'est': float(est), 'lo': lo, 'hi': hi}

    def mean(self, x):
        x = np.asarray(x, float)
        o = self.stat(lambda ix: float(nanmean0(x[ix])))
        o['per_survey'] = dict(zip(self.P, [None if not np.isfinite(v) else float(v) for v in x]))
        o['n_finite'] = int(np.isfinite(x).sum())
        return o

    def diff(self, x, y):
        d = np.asarray(x, float) - np.asarray(y, float)
        o = self.mean(d)
        o['n_surveys_positive'] = int(np.nansum(d > 0))
        return o

    def ratio(self, num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        return self.stat(lambda ix: float(nanmean0(num[ix]) / nanmean0(den[ix])))


def block(PO, P, base=None):
    """Pooled measures of one model and prompt format, and its paired differences from the base model."""
    b = {}
    kind = P['per_survey'][SURVEYS[0]]['kind']
    if kind == 'full':
        b['M0_exact_ratio'] = PO.ratio(arr(P, 'Hx_all'), arr(P, 'Hr_all'))
        b['M0_sampled_ratio'] = PO.ratio(arr(P, 'Hs_all'), arr(P, 'Hr_all'))
        b['M0_exact_entropy'] = PO.mean(arr(P, 'Hx_all'))
    b['M0c_exact_ratio'] = PO.ratio(arr(P, 'Hx_c'), arr(P, 'Hr_c'))
    b['M0c_sampled_ratio'] = PO.ratio(arr(P, 'Hs_c'), arr(P, 'Hr_c'))
    b['M0c_exact_entropy'] = PO.mean(arr(P, 'Hx_c'))
    for k, kk in POOLED:
        b[k] = PO.mean(arr(P, kk))
    if base is not None:
        d = {}
        if kind == 'full' and base['per_survey'][SURVEYS[0]]['kind'] == 'full':
            d['M0_exact_entropy'] = PO.diff(arr(P, 'Hx_all'), arr(base, 'Hx_all'))
        d['M0c_exact_entropy'] = PO.diff(arr(P, 'Hx_c'), arr(base, 'Hx_c'))
        for k, kk in MINUS_BASE:
            d[k] = PO.diff(arr(P, kk), arr(base, kk))
        b['minus_BASE'] = d
    return b


# ---------------------------------------------------------------- relationship strength: rank correlation, equivalent
def ranks(x):
    """Ranks from one. Tied values share the mean of their ranks."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]


def spear(a, b):
    """Spearman's rank correlation of the pairs defined in both. Missing below five pairs or if one side is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(np.corrcoef(np.array([ranks(a[ok]), ranks(b[ok])]))[1, 0])


def rho_of(name, real):
    """Per survey, the rank correlation of a model's relationship strengths with the real ones, and the pairs scored."""
    z = np.load(find('relationships', f'{name}.npz'))
    x, n = [], 0
    for p in SURVEYS:
        V, Vt = np.asarray(z[f'V__{p}'], float), real[p]
        S = np.isfinite(V) & np.isfinite(Vt)
        x.append(spear(V[S], Vt[S]))
        n += int(S.sum())
    return np.array(x, float), n


def pava(y):
    """Isotonic (non-decreasing) least-squares fit with equal weights."""
    y = [float(v) for v in y]
    blocks = [[v, 1] for v in y]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, w2 = out.pop()
            v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    res = []
    for v, w in out:
        res += [v] * w
    return np.array(res)


def equiv_read(grid, iso, t):
    """Sample size at which the monotone real-sample curve reaches t, interpolated on the log sample size: (n, flag)."""
    G = np.asarray(grid, float)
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


def pooled_with_equiv(per_survey, curve, draws):
    """Mean rank correlation over the surveys, its interval, the equivalent real sample size and its interval."""
    x = np.asarray(per_survey, float)
    ok = np.isfinite(x)
    est = float(np.nanmean(x)) if ok.any() else float('nan')
    grid = curve['grid']
    iso = np.asarray(curve['curve_isotonic'], float)
    per = np.array([curve['curves_per_survey'][p] for p in SURVEYS], float)
    n, f = equiv_read(grid, iso, est)
    bs, be = [], []
    for d in draws:
        xd = x[d]
        if not np.isfinite(xd).any():
            continue
        v = float(np.nanmean(xd))
        bs.append(v)
        cb = np.nanmean(per[d], axis=0)
        be.append(equiv_read(grid, pava(cb), v)[0])
    bs, be = np.array(bs), np.array(be)
    fin = np.where(np.isinf(be), 1e12, be)
    elo, ehi = (np.percentile(fin, [2.5, 97.5]) if fin.size else (np.nan, np.nan))
    return {'rho': est, 'lo': float(np.percentile(bs, 2.5)) if bs.size else float('nan'),
            'hi': float(np.percentile(bs, 97.5)) if bs.size else float('nan'), 'n_surveys': int(ok.sum()),
            'equivalent': n, 'flag': f, 'fmt': fmt_eq(n, f), 'curve_route': curve['route'],
            'eq_lo': float(elo) if elo < 1e11 else float('inf'), 'eq_hi': float(ehi) if ehi < 1e11 else float('inf'),
            'share_beyond': float(np.mean(np.isinf(be))) if be.size else float('nan'),
            'per_survey': dict(zip(SURVEYS, [None if not np.isfinite(v) else float(v) for v in x]))}


# ---------------------------------------------------------------- the summary
def main():
    PO = Pool(SURVEYS)
    names = ['BASE', 'INST', BASE, 'INST__plain']
    for x in (BASE, 'INST'):
        names += [f'{x}__ha', f'{x}__rev', f'{x}__avg']
    names += [f'{r}{sfx}' for r in RUNS for sfx in SUFFIXES]
    pops = {n: load('populations', f'{n}.json') for n in names}
    res = {'B_boot': RESAMPLES, 'seed': SEED, 'populations_present': sorted(pops), 'base_reference': BASE}
    B = pops[BASE]

    def ref_for(n):
        if n == BASE:
            return None
        if n == 'INST__plain' or '__' not in n:
            return B
        return pops.get(BASE + n[n.index('__'):])
    res['pops'] = {n: block(PO, P, ref_for(n)) for n, P in pops.items()}

    # ---------------- each kind of training: the mean over its runs, survey by survey
    arms = {f'{a}{sfx}': average([pops[f'{r}{sfx}'] for r in runs]) for a, runs in RUNS_OF.items() for sfx in SUFFIXES}
    res['arm_seeds'] = {a: list(runs) for a, runs in RUNS_OF.items()}
    res['arms'] = {n: block(PO, P, ref_for(n)) for n, P in arms.items()}

    # ---------------- relationship strength
    real = {}
    for p in SURVEYS:
        stored = load('from_four_statistics', 'real_relationships', f'{p}.json')
        real[p] = np.asarray(stored['pops']['real500']['V'], float)
    curve = load('from_four_statistics', 'real_sample_curve.json')
    rho, npair = {}, {}
    for n in ['BASE', 'INST', BASE] + [f'{r}_step2000' for r in RUNS]:
        rho[n], npair[n] = rho_of(n, real)
    draws = series_draws(SURVEYS, SEED, RESAMPLES_RELATIONSHIPS)
    res['M7'] = {n: dict(pooled_with_equiv(v, curve, draws), pairs_scored=npair[n]) for n, v in rho.items()}
    arho = {a: np.mean([rho[f'{r}_step2000'] for r in runs], axis=0) for a, runs in RUNS_OF.items()}
    res['M7_arms'] = {a: pooled_with_equiv(v, curve, draws) for a, v in arho.items()}
    res['M7_minus_BASE'] = {n: PO.diff(v, rho[BASE]) for n, v in rho.items() if n != BASE}
    res['M7_arms_minus_BASE'] = {a: PO.diff(v, rho[BASE]) for a, v in arho.items()}

    # ---------------- comparisons after 2,000 steps, plain-text prompt
    full = {a: arms[f'{a}_step2000'] for a in RUNS_OF}

    def d0(x, y):
        return PO.diff(arr(x, 'Hx_all'), arr(y, 'Hx_all'))

    def ratio(a):
        return res['arms'][f'{a}_step2000']['M0_exact_ratio']['est']
    rb = res['pops'][BASE]['M0_exact_ratio']['est']
    pr = {}
    p1 = {}
    for a in ('SFT', 'PREF', 'CORRECT'):
        p1[a] = {'difference_in_exact_entropy': d0(full[a], B), 'ratio': ratio(a), 'seeds': list(RUNS_OF[a])}
    pr['P1'] = dict(p1, BASE_ratio=rb)
    # the second stages start from the first instruction run, so they are compared with it and with the mean of both
    S0 = pops['SFT_s0_step2000']
    p2 = {}
    for a in ('SFT+PREF', 'SFT+CORRECT'):
        p2[a] = {'difference_from_SFT_seed0': d0(full[a], S0),
                 'difference_from_SFT_arm_mean': d0(full[a], full['SFT']), 'ratio': ratio(a)}
    pr['P2'] = dict(p2, SFT_seed0_ratio=res['pops']['SFT_s0_step2000']['M0_exact_ratio']['est'])
    pr['P3'] = {'difference_in_exact_entropy': d0(full['TEXT'], B), 'ratio_TEXT': ratio('TEXT'), 'ratio_BASE': rb}
    p4, p5 = {}, {}
    for a in RUNS_OF:
        p4[a] = {'accuracy_minus_BASE': PO.diff(arr(full[a], 'A'), arr(B, 'A')),
                 'fidelity_loss_minus_BASE': PO.diff(arr(full[a], 'D'), arr(B, 'D'))}
        after = [res['arms'][f'{a}_step{k}']['M0c_exact_ratio']['est'] for k in (500, 1000, 2000)]
        p5[a] = {'M0c_BASE_500_1000_2000': [res['pops'][BASE]['M0c_exact_ratio']['est']] + after}
    pr['P4'], pr['P5'] = p4, p5
    res['predictions'] = pr

    res['training'] = {r: load('training', f'{r}.json') for r in sorted(RUNS + PILOTS)}
    res['lr'] = {d: load('training', f'learning_rate_{d}.json') for d in DATASETS}
    res['prep'] = load('training', 'data_preparation.json')
    out = paths.OUTPUT / 'results' / NAME / 'results.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
