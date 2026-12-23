"""Level 2. Luna's personas with a life story or an individual instruction, pooled over the ten surveys.

Reads, per survey,
<survey>.npz                        V__<population>: relationship strength (Cramer's V) of every question-outcome pair
                                    among the 200 personas of the population
<survey>.json                       per population: mean total variation distance of the answer shares from the held-out
                                    shares, the components of the uniformity measures, counts of pairs and of unparsed
                                    answers
main_comparison/<survey>.npz   TRUTH|V: the same strengths among the 500 held-out respondents
and from_four_statistics/real_sample_curves.json: accuracy of real samples of 1 to 650 respondents (per survey, mean
over random samples at each size) on the pairs or questions of a named estimate, and the stored values of Luna's
direct estimate.

Writes
results.json   populations / <population> / relationships (rank correlation `rho` with interval, `equivalent` number of
               real respondents with interval), shares (1 minus the mean distance, and its equivalent), signatures
               (`S1` share choosing the group's most common answer, `S2` entropy within groups, `S3` differences
               between groups, `S4` relationship strength, each relative to real respondents, `S7` share of answer
               options never chosen); direct (Luna's direct estimate); differences between populations.
table.csv      the same numbers, one row per population, rounded.

The populations are reasoning_low (the 200 personas of the main comparison), reasoning_off, life_story and
specific_individual. Intervals are 95 percent, from 2,000 resamples of the surveys."""
import csv
import json

import numpy as np
from scipy.stats import spearmanr

from ... import paths

NAME = 'backstories'
FILES = ('results.json', 'table.csv')
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
POPULATIONS = ('reasoning_low', 'reasoning_off', 'life_story', 'specific_individual')
GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 325, 400, 500, 650)
CURVE = 'personas|luna'          # real samples are scored on the pairs that Luna's 200 personas define
ALL_PAIRS_CURVE = 'direct|sol'   # the stored curve with the largest set of pairs
SEED = 580
RESAMPLES = 2000
COMPONENTS = ('S1', 'S2_H_pop', 'S2_H_real', 'S3_num', 'S3_den', 'S4qo_pop', 'S4qo_real', 'S4qq_pop', 'S4qq_real',
              'S4qo_pop_vs500', 'S4qo_500', 'S5', 'S5_impute', 'S6', 'S6_acc_profile', 'S6_acc_cell', 'S7',
              'missing_share')
SIGNATURES = ('S1', 'S2', 'S3', 'S4', 'S7')
PARSE = ('personas_not_fully_parsed', 'answers_unparsed', 'outcomes_unparsed')
PAIRS = (('life_story', 'reasoning_low'), ('life_story', 'reasoning_off'), ('specific_individual', 'reasoning_low'),
         ('specific_individual', 'reasoning_off'), ('reasoning_off', 'reasoning_low'))


def rank_correlation(a, b):
    """Spearman rank correlation over the items both sides have. Undefined below five items or if a side is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(spearmanr(a[ok], b[ok])[0])


def correlation_shared_pairs(V, Vt):
    """Rank correlation of strengths with the held-out strengths over the pairs defined in both, and their number."""
    V, Vt = np.asarray(V, float), np.asarray(Vt, float)
    S = np.isfinite(V) & np.isfinite(Vt)
    return rank_correlation(V[S], Vt[S]), int(S.sum())


def correlation_zero_filled(V, Vt):
    """The same with an undefined strength counted as zero, over all pairs defined among the held-out respondents."""
    V, Vt = np.asarray(V, float), np.asarray(Vt, float)
    S = np.isfinite(Vt)
    a = np.where(np.isfinite(V[S]), V[S], 0.0)
    b = Vt[S]
    if a.size < 5 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return 0.0, int(S.sum())
    return float(spearmanr(a, b)[0]), int(S.sum())


def per_survey_correlations(strengths, held_out):
    """Both rank correlations of one population in every survey, and the numbers of shared pairs."""
    r, r0, npairs = [], [], []
    for V, Vt in zip(strengths, held_out):
        a, n = correlation_shared_pairs(V, Vt)
        b, _ = correlation_zero_filled(V, Vt)
        r.append(a)
        r0.append(b)
        npairs.append(n)
    return np.array(r, float), np.array(r0, float), npairs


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


def read_equivalent(iso, t):
    """Sample size at which a non-decreasing real-sample curve reaches the value t, log-linear between grid sizes."""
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


def equivalent_text(n, flag):
    if flag == 'interpolated':
        return f'{n:.1f}' if n < 10 else f'{n:.0f}'
    return flag


def series_of(survey):
    """Waves of one survey series are resampled together."""
    return 'ou_' + survey[3:5] if survey.startswith('ou_') else survey


def series_draws(surveys, seed, count):
    """Two-stage bootstrap: series with replacement, then the surveys of each drawn series with replacement."""
    rng = np.random.default_rng(seed)
    series = {}
    for i, survey in enumerate(surveys):
        series.setdefault(series_of(survey), []).append(i)
    names = list(series)
    draws = []
    for _ in range(count):
        pick = rng.choice(len(names), len(names), replace=True)
        index = []
        for k in pick:
            members = series[names[k]]
            index += list(rng.choice(members, len(members), replace=True))
        draws.append(np.array(index))
    return draws


def pooled_with_equivalent(per_survey, curve, name, draws):
    """Mean rank correlation over surveys, its interval, the equivalent sample size on a real-sample curve and its
    interval. In each resample the curve is the mean of the drawn surveys' curves, made non-decreasing."""
    x = np.asarray(per_survey, float)
    ok = np.isfinite(x)
    est = float(np.nanmean(x)) if ok.any() else float('nan')
    iso = np.asarray(curve['curve_isotonic'], float)
    per = np.array([curve['curves_per_survey'][s] for s in SURVEYS], float)
    n, f = read_equivalent(iso, est)
    bs, be = [], []
    for d in draws:
        xd = x[d]
        if not np.isfinite(xd).any():
            continue
        v = float(np.nanmean(xd))
        bs.append(v)
        cb = np.nanmean(per[d], axis=0)
        be.append(read_equivalent(pava(cb), v)[0])
    bs, be = np.array(bs), np.array(be)
    fin = np.where(np.isinf(be), 1e12, be)
    elo, ehi = (np.percentile(fin, [2.5, 97.5]) if fin.size else (np.nan, np.nan))
    return {'rho': est, 'lo': float(np.percentile(bs, 2.5)) if bs.size else float('nan'),
            'hi': float(np.percentile(bs, 97.5)) if bs.size else float('nan'), 'n_surveys': int(ok.sum()),
            'equivalent': n, 'flag': f, 'fmt': equivalent_text(n, f), 'curve_route': name,
            'eq_lo': float(elo) if elo < 1e11 else float('inf'), 'eq_hi': float(ehi) if ehi < 1e11 else float('inf'),
            'per_survey': dict(zip(SURVEYS, [None if not np.isfinite(v) else float(v) for v in x]))}


def persona_row(model, correlations, curves, name, draws):
    """Row of a population of 200 personas. `correlations` comes from per_survey_correlations. Returns the row and the
    per-survey rank correlations."""
    r, r0, npairs = correlations
    pe = pooled_with_equivalent(r, curves[name], name, draws)
    na, fa = read_equivalent(np.asarray(curves[ALL_PAIRS_CURVE]['curve_isotonic'], float), pe['rho'])
    v0 = pooled_with_equivalent(r0, curves[name], name, draws)
    return {'model': model, 'n_personas': 200, 'rho': pe['rho'], 'lo': pe['lo'], 'hi': pe['hi'],
            'equivalent': pe['equivalent'], 'equivalent_fmt': pe['fmt'], 'eq_lo': pe['eq_lo'], 'eq_hi': pe['eq_hi'],
            'flag': pe['flag'], 'curve_route': name, 'equivalent_allpairs_curve': na,
            'equivalent_allpairs_fmt': equivalent_text(na, fa), 'rho_V0': v0['rho'], 'equivalent_V0_fmt': v0['fmt'],
            'n_surveys': pe['n_surveys'], 'mean_pairs_per_survey': float(np.mean(npairs)),
            'total_pairs': float(np.sum(npairs)), 'n_draws_undefined': 0, 'per_survey': pe['per_survey']}, r


def direct_row(model, curves, draws):
    """Row of a model's direct estimate: stored rank correlations and equivalent, interval from these resamples."""
    name = f'direct|{model}'
    stored = curves[name]
    r = np.array([stored['per_survey'][s] for s in SURVEYS], float)
    pe = pooled_with_equivalent(r, stored, name, draws)
    na, fa = read_equivalent(np.asarray(curves[ALL_PAIRS_CURVE]['curve_isotonic'], float), pe['rho'])
    return {'model': model, 'n_personas': None, 'rho': pe['rho'], 'lo': pe['lo'], 'hi': pe['hi'],
            'equivalent': stored['equiv'], 'equivalent_fmt': stored['fmt'], 'eq_lo': pe['eq_lo'], 'eq_hi': pe['eq_hi'],
            'flag': stored['flag'], 'curve_route': name, 'equivalent_allpairs_curve': na,
            'equivalent_allpairs_fmt': equivalent_text(na, fa), 'rho_V0': None, 'equivalent_V0_fmt': None,
            'n_surveys': pe['n_surveys'], 'mean_pairs_per_survey': None, 'total_pairs': None, 'n_draws_undefined': 0,
            'per_survey': pe['per_survey']}, r


def difference(ra, rb, draws):
    """Mean paired difference of two populations' per-survey rank correlations with its interval."""
    d = np.asarray(ra, float) - np.asarray(rb, float)
    bs = np.array([np.nanmean(d[ix]) for ix in draws if np.isfinite(d[ix]).any()])
    return {'est': float(np.nanmean(d)), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'n_surveys_positive': int(np.nansum(d > 0)), 'n_surveys': int(np.isfinite(d).sum())}


def shares_pooled(x, curve, draws):
    """Mean of 1 minus the answer-share distance over surveys, with its equivalent sample size and intervals."""
    iso = np.asarray(curve['curve_isotonic'], float)
    per = np.array([curve['curves_per_survey'][s] for s in SURVEYS], float)
    x = np.asarray(x, float)
    est = float(np.mean(x))
    n, f = read_equivalent(iso, est)
    bs, be = [], []
    for d in draws:
        v = float(np.mean(x[d]))
        bs.append(v)
        be.append(read_equivalent(pava(np.nanmean(per[d], axis=0)), v)[0])
    be = np.where(np.isinf(be), 1e12, be)
    return {'value': est, 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)), 'equivalent': n,
            'flag': f, 'fmt': equivalent_text(n, f), 'eq_lo': float(np.percentile(be, 2.5)),
            'eq_hi': float(np.percentile(be, 97.5)), 'mean_tv': 1.0 - est}


def pooled_signatures(comp, ix=None):
    """Uniformity measures from their per-survey components. `ix` selects surveys (a resample)."""
    g = (lambda k: comp[k]) if ix is None else (lambda k: comp[k][ix])
    m = lambda k: float(np.nanmean(g(k)))  # noqa: E731
    return {'S1': m('S1'), 'S2': m('S2_H_pop') / m('S2_H_real'),
            'S3': float(np.nansum(g('S3_num')) / np.nansum(g('S3_den'))),
            'S4': m('S4qo_pop') / m('S4qo_real'), 'S5': m('S5'), 'S6': m('S6'), 'S7': m('S7'),
            'S4qq': m('S4qq_pop') / m('S4qq_real'), 'S4_500': m('S4qo_pop_vs500') / m('S4qo_500'),
            'S5imp': m('S5_impute'), 'V_qo': m('S4qo_pop'), 'V_qq': m('S4qq_pop'), 'H_pop': m('S2_H_pop'),
            'acc_profile': m('S6_acc_profile'), 'acc_cell': m('S6_acc_cell'), 'missing': m('missing_share')}


def analyse(info, strengths, held_out, curves):
    """All results. `info`, `strengths` and `held_out` hold one item per survey, in the order of SURVEYS."""
    draws = series_draws(SURVEYS, SEED, RESAMPLES)
    res = {'surveys': list(SURVEYS), 'real_sample_curve': CURVE, 'populations': {}}
    rho = {}
    for pop in POPULATIONS:
        st = [j['pops'][pop] for j in info]
        row, rho[pop] = persona_row('luna', per_survey_correlations([z[f'V__{pop}'] for z in strengths], held_out),
                                    curves['relationships'], CURVE, draws)
        shares = shares_pooled([1.0 - s['u1_mean_tv_questions'] for s in st], curves['shares'][CURVE], draws)
        comp = {k: np.array([s['signature_components'][k] for s in st], float) for k in COMPONENTS}
        sig = pooled_signatures(comp)
        bsig = [pooled_signatures(comp, ix) for ix in draws]
        sci = {k: [float(np.percentile([b[k] for b in bsig], 2.5)), float(np.percentile([b[k] for b in bsig], 97.5))]
               for k in SIGNATURES}
        res['populations'][pop] = {
            'relationships': row, 'shares': shares, 'signatures': {k: sig[k] for k in SIGNATURES},
            'signature_intervals': sci, 'signatures_all': sig,
            'pairs_defined_total': int(sum(s['n_pairs_defined'] for s in st)),
            'pairs_total': int(sum(j['n_pairs'] for j in info)),
            'answers_valid_share': float(np.mean([s['answers_valid_share'] for s in st])),
            'parse': {k: int(sum(s['parse'].get(k, 0) for s in st)) for k in PARSE}}
    row, rho['direct'] = direct_row('luna', curves['relationships'], draws)
    e1 = curves['shares']['direct|luna']
    res['direct'] = {'relationships': row,
                     'shares': {'value': e1['value'], 'equivalent': e1['equiv'], 'fmt': e1['fmt']}}
    res['differences'] = {}
    for a, b in PAIRS:
        s1 = np.array([j['pops'][a]['signature_components']['S1'] - j['pops'][b]['signature_components']['S1']
                       for j in info])
        bs = [float(np.mean(s1[ix])) for ix in draws]
        res['differences'][f'{a} - {b}'] = {
            'rho': difference(rho[a], rho[b], draws),
            'S1': {'est': float(np.mean(s1)), 'lo': float(np.percentile(bs, 2.5)),
                   'hi': float(np.percentile(bs, 97.5))}}
    res['differences']['direct - life_story'] = {'rho': difference(rho['direct'], rho['life_story'], draws)}
    res['differences']['direct - specific_individual'] = {
        'rho': difference(rho['direct'], rho['specific_individual'], draws)}
    return res


def write_table(file, res):
    cols = ['population', 'rho', 'rho_lo', 'rho_hi', 'equivalent', 'eq_lo', 'eq_hi', 'pairs_defined', 'rho_V0',
            'equivalent_V0', 'u1_value', 'u1_equivalent', 'u1_eq_lo', 'u1_eq_hi', 'S1_most_common', 'S2_entropy_rel',
            'S7_never_chosen', 'S4_strength_rel', 'S3_group_diff_rel', 'personas_not_fully_parsed', 'answers_unparsed',
            'outcomes_unparsed']
    with file.open('w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(cols)
        for pop in POPULATIONS:
            e = res['populations'][pop]
            u, u1, s = e['relationships'], e['shares'], e['signatures']
            w.writerow([pop, f"{u['rho']:.4f}", f"{u['lo']:.4f}", f"{u['hi']:.4f}", f"{u['equivalent']:.1f}",
                        f"{u['eq_lo']:.1f}", f"{u['eq_hi']:.1f}", e['pairs_defined_total'], f"{u['rho_V0']:.4f}",
                        u['equivalent_V0_fmt'], f"{u1['value']:.4f}", f"{u1['equivalent']:.2f}", f"{u1['eq_lo']:.2f}",
                        f"{u1['eq_hi']:.2f}", f"{s['S1']:.3f}", f"{s['S2']:.3f}", f"{s['S7']:.3f}", f"{s['S4']:.3f}",
                        f"{s['S3']:.3f}", e['parse']['personas_not_fully_parsed'], e['parse']['answers_unparsed'],
                        e['parse']['outcomes_unparsed']])
        u, u1 = res['direct']['relationships'], res['direct']['shares']
        w.writerow(['direct', f"{u['rho']:.4f}", f"{u['lo']:.4f}", f"{u['hi']:.4f}", f"{u['equivalent']:.1f}",
                    f"{u['eq_lo']:.1f}", f"{u['eq_hi']:.1f}", '', '', '', f"{u1['value']:.4f}",
                    f"{u1['equivalent']:.2f}"] + [''] * 10)


def main():
    folder = paths.PER_SURVEY / NAME
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    info, strengths, held_out = [], [], []
    for survey in SURVEYS:
        info.append(json.loads((folder / f'{survey}.json').read_text()))
        with np.load(folder / f'{survey}.npz', allow_pickle=False) as z:
            strengths.append({k: z[k] for k in z.files})
        with np.load(paths.PER_SURVEY / 'main_comparison' / f'{survey}.npz', allow_pickle=False) as z:
            held_out.append(z['TRUTH|V'])
    curves = json.loads((folder / 'from_four_statistics' / 'real_sample_curves.json').read_text())
    res = analyse(info, strengths, held_out, curves)
    (output / 'results.json').write_text(json.dumps(res, indent=1) + '\n')
    write_table(output / 'table.csv', res)
