"""Level 2. Errors of every population, the covariance split and the regression diagnostics, from per-survey aggregates.

Reads, per survey, the statistics of every population for each question, group difference, question-outcome pair and
outcome and the mean error of real samples of 26 sizes (<survey>.npz and <survey>.json), the same mean error for
regression effects (from_four_statistics/) and the share of usable real-sample measurements at each sample size
(from_equivalent_sample_sizes/).

Writes
analysis1.csv   Mean error of each population on each statistic, per survey and pooled over the ten surveys, with a 95
                percent interval from resampling the surveys, the equivalent number of real respondents and the share of
                items the population could not compute. Table 1 row 1, Figure 2, Tables 4 and 21.
analysis2.csv   For each population, the slope through the origin of its between-group, within-group and total
                covariance on those of the held-out respondents, over all question-outcome pairs, raw and divided by
                the held-out standard deviations. Section 4.2 and Table 19.
analysis3.csv   Per population: size of the estimated effects, shares of effects with the wrong sign and exactly zero,
                shares of regressions that fail in each of three ways, errors with those regressions excluded, and the
                size of relationship strength. Table 19 and "The Main Comparison in Full".
results.json    The pooled rows of analysis1.csv and analysis3.csv, the number of items each rule keeps and the smallest
                sample size of each real-sample curve.

Arrays are named <population>|<statistic> or <population>|<model>|<statistic>. Populations: TRUTH the 500 held-out
respondents, R real samples of 200 (50 draws), P 200 personas, P2000 2,000 personas, C 200 personas with answer shares
corrected within demographic groups, S real samples with answers shuffled within groups (20 draws), FX the best-guess
population built from real data, Z0 200 personas of other respondents, ZA the same with ten real answers added to each
profile, D the direct estimate. In the output, ZA_other and Z0_other are ZA and Z0 on the questions that are not among
the ten, ZERO is the no-relationship baseline and the model MEAN is the mean over the models of a population.
Statistics: tvq total variation distance of the answer shares of a question from the held-out shares, gap difference
between two demographic groups, V bias-corrected Cramer's V of a pair, eff the five regression effects of an outcome in
percentage points, flag the state of each regression (rows, rank, constant event, a predictor answer with one value of
the event only, a fitted probability at or outside 0 or 1, events), covB and covW the covariance of a pair between and
within groups. CURVE|<statistic>|<rule> is the mean error of real samples at each of the 26 sample sizes of GRID, the
mean taken over 200 draws at each size up to 25 and over 50 draws at each larger size, on the items the rule keeps.

A statistic that a population cannot compute is handled by one of two rules (column `variant`). `zero` counts it as
zero, on every item with a held-out value and a direct estimate from all six models. This is the rule of the paper's
tables. `drop` keeps only the items that every population can compute."""
import csv
import json
import warnings

import numpy as np

from ... import paths

NAME = 'main_comparison'
FILES = ('analysis1.csv', 'analysis2.csv', 'analysis3.csv', 'results.json')
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
TWO = ('luna', 'haiku')                 # the models with 2,000 personas and with personas given ten real answers
GRID = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80,
                 100, 130, 160, 200, 250, 325, 400, 500, 650])
STATS = ('shares', 'groups', 'relationships', 'regression')
KEY = {'shares': 'tvq', 'groups': 'gap', 'relationships': 'V', 'regression': 'eff'}
USABLE = .95                            # a real-sample curve starts at the smallest size with this share usable
RESAMPLES = 2000
SEED = 605                              # of the bootstrap over surveys
BOOT = np.random.default_rng(SEED).choice(len(SURVEYS), size=(RESAMPLES, len(SURVEYS)), replace=True)
BW = np.array([np.bincount(b, minlength=len(SURVEYS)) for b in BOOT]).astype(float)


def pava(values):
    """Fit a non-decreasing sequence by pooling adjacent blocks."""
    blocks = []
    for value in values:
        blocks.append((float(value), 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right, n_right = blocks.pop()
            left, n_left = blocks.pop()
            count = n_left + n_right
            blocks.append(((left * n_left + right * n_right) / count, count))
    return np.array([value for value, count in blocks for _ in range(count)])


def invert(curve, score, grid):
    """Sample size at which the monotone fit of the real-sample curve reaches `score`, on the log sample size scale.

    Outside the range of the curve the nearest end of the grid is returned with the flag 'below' or 'above'."""
    ascending = pava(-curve)
    if -score < ascending[0]:
        return float(grid[0]), 'below'
    if -score > ascending[-1]:
        return float(grid[-1]), 'above'
    return float(np.exp(np.interp(-score, ascending, np.log(grid)))), 'within'


def load():
    """The per-survey aggregates of the ten surveys."""
    folder = paths.PER_SURVEY / NAME
    Z = {}
    for p in SURVEYS:
        z = dict(np.load(folder / f'{p}.npz'))
        z['info'] = json.loads((folder / f'{p}.json').read_text())
        Z[p] = z
    return Z


def fit_ok(flag):
    """Regressions of full rank with a varying event."""
    return (flag[..., 1] == 5) & (flag[..., 2] == 0)


def defined(z, pop, stat):
    """Items of a single population with a value (for regressions, a fit of full rank with a varying event)."""
    if stat == 'regression':
        if f'{pop}|flag' in z:
            return fit_ok(z[f'{pop}|flag'])
        return np.isfinite(z[f'{pop}|eff']).all(-1)
    return np.isfinite(z[f'{pop}|{KEY[stat]}'])


def truth_of(z, stat):
    """The held-out value of every item of a statistic."""
    if stat == 'shares':
        return np.zeros(z['D|luna|tvq'].shape)          # a share distance is already an error
    return z[f'TRUTH|{KEY[stat]}']


def sets(z, stat):
    """The items scored under the two rules: those with a held-out value and all six direct estimates, and the subset
    of them that every population can compute."""
    t = truth_of(z, stat)
    base = np.isfinite(t).all(-1) if stat == 'regression' else np.isfinite(t)
    for m in MODELS:
        base = base & defined(z, f'D|{m}', stat)
    drop = base.copy()
    for pop in ['FX'] + [f'{a}|{m}' for a in ('P', 'C') for m in MODELS]:
        drop &= defined(z, pop, stat)
    return base, drop


def item_err(z, pop, stat, variant):
    """Absolute error per item (leading draw axis for R and S), NaN where the row has no value under the variant."""
    t = truth_of(z, stat)
    if pop == 'ZERO':
        v = np.zeros(t.shape)
    else:
        v = z[f'{pop}|{KEY[stat]}'].astype(float)
    if stat == 'regression':
        e = np.abs(v - t).mean(-1)
        if variant == 'drop' and f'{pop}|flag' in z:
            e = np.where(fit_ok(z[f'{pop}|flag']), e, np.nan)
        return e
    if stat == 'shares':
        return v
    if variant == 'zero':
        v = np.where(np.isfinite(v), v, 0.0)
    return np.abs(v - t)


def survey_value(z, pop, stat, variant, mask):
    """(mean error, number of items, share of items of the mask without a value) for one survey."""
    if not mask.any():
        return np.nan, 0, np.nan
    e = item_err(z, pop, stat, variant)[..., mask]
    if stat == 'regression' and f'{pop}|flag' in z:
        missing = 1 - fit_ok(z[f'{pop}|flag'])[..., mask].mean()
    elif pop == 'ZERO':
        missing = 0.0
    elif stat != 'regression':
        missing = 1 - np.isfinite(z[f'{pop}|{KEY[stat]}'].astype(float))[..., mask].mean()
    else:
        missing = 1 - np.isfinite(e).mean()
    if e.ndim == 2:
        den = np.isfinite(e).sum(1)
        val = (np.nansum(e, 1)[den > 0] / den[den > 0]).mean() if (den > 0).any() else np.nan
        n = float(den.mean())
    else:
        den = int(np.isfinite(e).sum())
        val = float(np.nansum(e) / den) if den else np.nan
        n = den
    return float(val), n, float(missing)


def real_curve(z, stat, variant, mask, regression_curve):
    """Mean error of real samples of one survey at every grid size, on the items of the mask (the items the variant
    keeps). For regression effects the curve is stored for all outcomes with failed fits counted as zero only."""
    if not mask.any():
        return None
    if stat == 'regression':
        return np.array([regression_curve[str(n)] for n in GRID]) if mask.all() and variant == 'zero' else None
    return z[f'CURVE|{stat}|{variant}']


def pooled(vals, wts, curves, start):
    """Pooled error with its interval and equivalent sample size. vals, wts over surveys (NaN = survey without one)."""
    vals, wts = np.asarray(vals, float), np.asarray(wts, float)
    ok = np.isfinite(vals) & (wts > 0)
    if not ok.any():
        return None
    w = np.where(ok, wts, 0.0)
    v = np.where(ok, vals, 0.0)
    mean = (w * v).sum() / w.sum()
    bw = BW * w
    good = bw.sum(1) > 0
    be = (bw[good] @ v) / bw[good].sum(1)
    res = {'error': float(mean), 'lo': float(np.percentile(be, 2.5)), 'hi': float(np.percentile(be, 97.5)),
           'surveys': int(ok.sum())}
    if curves is not None and all(curves[i] is not None for i in np.flatnonzero(ok)):
        grid = GRID[start:]
        cur = np.array([curves[i][start:] if ok[i] else np.zeros(len(grid)) for i in range(len(SURVEYS))], float)
        if np.isfinite(cur[ok]).all():
            mc = (w @ cur) / w.sum()
            n, flag = invert(mc, mean, grid)
            bc = (bw[good] @ cur) / bw[good].sum(1)[:, None]
            bn = [invert(c, e, grid)[0] for c, e in zip(bc, be)]
            res.update({'equivalent': n, 'eq_lo': float(np.percentile(bn, 2.5)),
                        'eq_hi': float(np.percentile(bn, 97.5)), 'eq_flag': flag,
                        'real_200_curve': float(-pava(-mc)[grid.tolist().index(200)])})
    return res


def errors(Z, start, regression_curves):
    """Mean error of every population on the four statistics under both rules. Returns the rows of analysis1.csv and
    the pooled results by (variant, statistic, population, model)."""
    rows, table = [], {}
    populations = ([('R', None)] + [('P', m) for m in MODELS] + [('P2000', m) for m in TWO] + [('C', m) for m in MODELS]
                   + [('S', None), ('FX', None)] + [(a, m) for a in ('ZA', 'Z0', 'ZA_other', 'Z0_other') for m in TWO]
                   + [('D', m) for m in MODELS] + [('ZERO', None)])
    fields = ('error', 'lo', 'hi', 'equivalent', 'eq_lo', 'eq_hi', 'eq_flag', 'share_uncomputable', 'surveys')
    for variant in ('drop', 'zero'):
        for stat in STATS:
            masks = {p: sets(Z[p], stat)[0 if variant == 'zero' else 1] for p in SURVEYS}
            base_n = sum(int(sets(Z[p], stat)[0].sum()) for p in SURVEYS)
            n_items = sum(int(m.sum()) for m in masks.values())
            table[(variant, stat, 'n_items')] = (n_items, base_n)
            curves = [real_curve(Z[p], stat, variant, masks[p], regression_curves[p]) for p in SURVEYS]
            per_model = {}
            for pop, m in populations:
                if pop == 'ZERO' and stat == 'shares':
                    continue
                row = {'variant': variant, 'statistic': stat, 'population': pop, 'model': m or ''}
                vals, wts, miss = [], [], []
                for p in SURVEYS:
                    z = Z[p]
                    key = pop.replace('_other', '') + (f'|{m}' if m else '')
                    mask = masks[p]
                    if pop.endswith('_other'):
                        if stat in ('groups', 'regression'):
                            vals.append(np.nan)
                            wts.append(0)
                            miss.append(np.nan)
                            continue
                        anc = z['ANCHOR|q'] if stat == 'shares' else np.repeat(z['ANCHOR|q'], z['info']['n_outcomes'])
                        mask = mask & ~anc
                    v, n, ms = survey_value(z, key, stat, variant, mask)
                    vals.append(v)
                    wts.append(n if stat == 'groups' else (1.0 if np.isfinite(v) else 0.0))
                    miss.append(ms)
                    rows.append({**row, 'survey': p, 'n_items': n, 'error': v, 'share_uncomputable': ms})
                r = pooled(vals, wts, None if pop.endswith('_other') else curves, start[stat])
                if r is None:
                    continue
                r['share_uncomputable'] = float(np.nanmean(miss))
                table[(variant, stat, pop, m)] = r
                rows.append({**row, 'survey': 'ALL', 'n_items': sum(wts) if stat == 'groups' else '',
                             **{k: r.get(k, '') for k in fields}})
                if m:
                    per_model.setdefault(pop, []).append((vals, wts, miss))
            for pop, lst in per_model.items():
                row = {'variant': variant, 'statistic': stat, 'population': pop, 'model': 'MEAN'}
                vv = np.array([x[0] for x in lst], float)
                ww = np.array([x[1] for x in lst], float)
                with np.errstate(invalid='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)        # the mean over no model is NaN
                    vals = np.nanmean(vv, 0)
                    wts = np.nanmean(np.where(np.isfinite(vv), ww, np.nan), 0)
                wts = np.where(np.isfinite(wts), wts, 0.0)
                r = pooled(vals, wts, None if pop.endswith('_other') else curves, start[stat])
                if r is None:
                    continue
                r['share_uncomputable'] = float(np.nanmean([x[2] for x in lst]))
                table[(variant, stat, pop, 'MEAN')] = r
                rows.append({**row, 'survey': 'ALL', 'n_items': '', **{k: r.get(k, '') for k in fields}})
                for i, p in enumerate(SURVEYS):
                    if np.isfinite(vals[i]):
                        rows.append({**row, 'survey': p, 'n_items': '', 'error': float(vals[i]),
                                     'share_uncomputable': float(np.nanmean([x[2][i] for x in lst]))})
    return rows, table


def covariance_slopes(Z):
    """How much of the held-out covariance between and within groups each population reproduces. Returns the rows of
    analysis2.csv."""
    rows = []

    def parts(z, pop):
        """Between and within parts of every pair. For real samples, the mean over the draws that measure the pair,
        where at least half of them do."""
        B, W = z[f'{pop}|covB'].astype(float), z[f'{pop}|covW'].astype(float)
        if B.ndim == 2:
            ok = np.isfinite(B).sum(0) >= B.shape[0] // 2
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)            # the mean over no draw is NaN
                B, W = np.where(ok, np.nanmean(B, 0), np.nan), np.where(ok, np.nanmean(W, 0), np.nan)
        return B, W

    def slopes(pop_keys, truth_key, label):
        """Slopes through the origin of each population's part on the real part, pooled over all pairs measured in
        every population, raw and standardised, and the within-group share of the real covariance."""
        data = {}
        for p in SURVEYS:
            z = Z[p]
            tb, tw = parts(z, truth_key)
            ok = np.isfinite(tb)
            ps = {k: parts(z, k) for k in pop_keys}
            for k in pop_keys:
                ok &= np.isfinite(ps[k][0])
            sd = Z[p]['TRUTH|sdx'] * Z[p]['TRUTH|sdy']
            data[p] = (tb, tw, ps, ok, sd)
        used = [p for p in SURVEYS if data[p][3].any()]
        idx = [SURVEYS.index(p) for p in used]
        bsel = [[i for i in b if i in idx] for b in BOOT]
        for scale in ('raw', 'standardised'):
            for k in pop_keys:
                for part in ('between', 'within', 'total'):
                    row = {'analysis': label, 'scale': scale, 'population': k, 'part': part}
                    num, den = np.zeros(len(SURVEYS)), np.zeros(len(SURVEYS))
                    for p in used:
                        tb, tw, ps, ok, sd = data[p]
                        o = ok & (np.isfinite(sd) & (sd > 0) if scale == 'standardised' else True)
                        s = sd[o] if scale == 'standardised' else 1.0
                        t = {'between': tb, 'within': tw, 'total': tb + tw}[part][o] / s
                        x = {'between': ps[k][0], 'within': ps[k][1], 'total': ps[k][0] + ps[k][1]}[part][o] / s
                        num[SURVEYS.index(p)], den[SURVEYS.index(p)] = (x * t).sum(), (t * t).sum()
                        rows.append({**row, 'survey': p, 'pairs': int(o.sum()),
                                     'slope': float((x * t).sum() / (t * t).sum()) if (t * t).sum() > 0 else ''})
                    bs = [num[b].sum() / den[b].sum() for b in bsel if len(b) and den[b].sum() > 0]
                    rows.append({**row, 'survey': 'ALL', 'pairs': int(sum(data[p][3].sum() for p in used)),
                                 'slope': float(num.sum() / den.sum()), 'lo': float(np.percentile(bs, 2.5)),
                                 'hi': float(np.percentile(bs, 97.5)), 'surveys': len(used)})
            # within-group share of the real covariance
            num, den, aw, ab = (np.zeros(len(SURVEYS)) for _ in range(4))
            for p in used:
                tb, tw, ps, ok, sd = data[p]
                o = ok & (np.isfinite(sd) & (sd > 0) if scale == 'standardised' else True)
                s = sd[o] if scale == 'standardised' else 1.0
                b, w_ = tb[o] / s, tw[o] / s
                i = SURVEYS.index(p)
                num[i], den[i] = (w_ * (b + w_)).sum(), ((b + w_) ** 2).sum()
                aw[i], ab[i] = np.abs(w_).sum(), np.abs(b).sum()
            for name, a, b in (('real within share (slope of within on total)', num, den),
                               ('real within share (summed absolute parts)', aw, aw + ab)):
                bs = [a[x].sum() / b[x].sum() for x in bsel if len(x) and b[x].sum() > 0]
                rows.append({'analysis': label, 'scale': scale, 'population': truth_key, 'part': name, 'survey': 'ALL',
                             'slope': float(a.sum() / b.sum()), 'lo': float(np.percentile(bs, 2.5)),
                             'hi': float(np.percentile(bs, 97.5)), 'surveys': len(used)})

    slopes(['R'] + [f'P|{m}' for m in MODELS] + [f'C|{m}' for m in MODELS] + ['FX'], 'TRUTH', 'eight groups')
    for m in TWO:
        # the first persona of each respondent against the same respondents, grouped by exact profile
        slopes([f'SP|{m}'], f'SPREAL|{m}', f'same profile {m}')
    return rows


def regression_diagnostics(Z):
    """Size, sign and failures of the regressions of each population, and the size of its relationship strength.
    Returns the rows of analysis3.csv and the values pooled over the ten surveys by (population, measure)."""
    rows, pooled_values = [], {}
    meas = ('mean_abs_real_effect', 'mean_abs_estimated_effect', 'wrong_sign_share', 'exactly_zero_share',
            'degenerate_one_valued_answer', 'degenerate_rank_or_constant_event', 'degenerate_fitted_at_0_or_1',
            'degenerate_any', 'mae_all', 'zero_mae_all', 'mae_excl_rank_or_constant', 'zero_mae_same_outcomes_a',
            'outcomes_kept_a', 'mae_excl_any', 'zero_mae_same_outcomes_b', 'outcomes_kept_b', 'mean_real_V_defined',
            'mean_estimated_V_defined', 'pairs_defined_share', 'mean_real_V_all', 'mean_estimated_V_zero_rule')
    for pop in ['R'] + [f'P|{m}' for m in MODELS] + ['FX'] + [f'D|{m}' for m in MODELS]:
        row = {'population': pop.split('|')[0], 'model': pop.split('|')[1] if '|' in pop else ''}
        per = {k: [] for k in meas}
        for p in SURVEYS:
            z = Z[p]
            base = sets(z, 'regression')[0]
            t = z['TRUTH|eff'][base]
            e = z[f'{pop}|eff'][..., base, :].astype(float)
            v = {'mean_abs_real_effect': np.abs(t).mean(), 'mean_abs_estimated_effect': np.abs(e).mean(),
                 'wrong_sign_share': (e * t < 0).mean(), 'exactly_zero_share': (e == 0).mean()}
            err = np.abs(e - t).mean(-1)
            zerr = np.broadcast_to(np.abs(t).mean(-1), err.shape)
            v['mae_all'], v['zero_mae_all'] = err.mean(), zerr.mean()
            if f'{pop}|flag' in z:
                fl = z[f'{pop}|flag'][..., base, :]
                nofit = ~fit_ok(fl)
                sep, oob = fl[..., 3] == 1, fl[..., 4] == 1
                anyd = nofit | sep | oob
                v.update({'degenerate_one_valued_answer': sep.mean(), 'degenerate_rank_or_constant_event': nofit.mean(),
                          'degenerate_fitted_at_0_or_1': oob.mean(), 'degenerate_any': anyd.mean()})
                for tag, bad, name in (('a', nofit, 'mae_excl_rank_or_constant'), ('b', anyd, 'mae_excl_any')):
                    keep = ~bad
                    v[f'outcomes_kept_{tag}'] = keep.mean() * base.sum()
                    v[name] = err[keep].mean() if keep.any() else np.nan
                    v[f'zero_mae_same_outcomes_{tag}'] = zerr[keep].mean() if keep.any() else np.nan
            bV = sets(z, 'relationships')[0]
            tv_, pv = z['TRUTH|V'][bV], z[f'{pop}|V'][..., bV].astype(float)
            d = np.isfinite(pv)
            v['pairs_defined_share'] = d.mean()
            v['mean_estimated_V_defined'] = np.nanmean(pv) if d.any() else np.nan
            v['mean_real_V_defined'] = (np.broadcast_to(tv_, pv.shape)[d]).mean() if d.any() else np.nan
            v['mean_real_V_all'] = tv_.mean()
            v['mean_estimated_V_zero_rule'] = np.where(d, pv, 0.0).mean()
            for k in meas:
                x = float(v[k]) if k in v else np.nan
                per[k].append(x)
                rows.append({'survey': p, **row, 'measure': k, 'value': x})
        for k in meas:
            with np.errstate(invalid='ignore'):
                if k.startswith('outcomes_kept'):
                    val = float(np.nansum(per[k]))
                else:
                    val = float(np.nanmean(per[k])) if np.isfinite(per[k]).any() else np.nan
            pooled_values[(pop, k)] = val
            rows.append({'survey': 'ALL', **row, 'measure': k, 'value': val})
    return rows, pooled_values


def write_csv(file, fieldnames, rows):
    with file.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder = paths.PER_SURVEY / NAME
    Z = load()
    usable = json.loads((folder / 'from_equivalent_sample_sizes' / 'eligibility.json').read_text())['usable']
    start = {s: int(np.flatnonzero(np.minimum.accumulate(np.array(usable[s])[::-1])[::-1] >= USABLE)[0]) for s in STATS}
    regression_curves = json.loads((folder / 'from_four_statistics' / 'real_sample_regression_errors.json').read_text())
    rows1, table = errors(Z, start, regression_curves)
    rows2 = covariance_slopes(Z)
    rows3, diagnostics = regression_diagnostics(Z)
    rep = [Z[p]['info']['personas200_rows_in_repeated_profiles'] for p in SURVEYS]
    notes = ['Same-profile split for Sol, Astra, Sonnet and Opus: not computable. These models have 200 personas per '
             f'survey only, and the rows in repeated profiles among the 200 number {rep} over the ten surveys, below '
             'the 100 rows a pair needs.']
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'analysis1.csv', ['variant', 'statistic', 'population', 'model', 'survey', 'n_items', 'error',
                                         'lo', 'hi', 'equivalent', 'eq_lo', 'eq_hi', 'eq_flag', 'share_uncomputable',
                                         'surveys'], rows1)
    write_csv(output / 'analysis2.csv', ['analysis', 'scale', 'population', 'part', 'survey', 'pairs', 'slope', 'lo',
                                         'hi', 'surveys'], rows2)
    write_csv(output / 'analysis3.csv', ['survey', 'population', 'model', 'measure', 'value'], rows3)
    (output / 'results.json').write_text(json.dumps(
        {'notes': notes, 'starts': {s: int(GRID[start[s]]) for s in STATS},
         'analysis1': {'|'.join(str(x) for x in k): v for k, v in table.items()},
         'analysis3': {'|'.join(k): v for k, v in diagnostics.items()}}, indent=1, default=float))
