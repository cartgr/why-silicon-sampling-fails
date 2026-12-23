"""Level 2. Signatures, agreement between pairs, and accuracy and fidelity loss, pooled over the surveys.

Reads one JSON file per survey with three blocks, and one NPZ file for each survey in which profiles repeat.

`signatures`: for each population (`real200` a real sample of 200, averaged over 20 samples, `FORECAST-X` the
best-guess population built from real data, `persona|<model>` 200 personas) the components of the signatures in that
survey: `S1` mean share choosing the group's most common answer, `S2_H_pop` and `S2_H_real` mean entropy within
groups in the population and among the 500 held-out respondents, `S3_num` and `S3_den` summed absolute group
differences in the population and among the held-out respondents, `S4qo_pop` and `S4qo_real` mean relationship
strength in the population and in real samples of the same size, `S7` share of options nobody chose.

`agreement`: for each population of 2,000 personas whether the survey has enough pairs of personas with the same
profile (`qualifies`), their number (`n_dup_pairs`) and the share of questions on which two personas with the same
profile (`A_run`), two personas of the same group with different profiles (`A_cellP`) and two real respondents of the
same group (`A_cellR`) agree. The NPZ file holds 4,000 values of each rate from resampling within the survey.

`accuracy_and_fidelity`: for each population (`200:<model>` and `2000:<model>` personas, `stated:<model>` direct
estimates) means over the entries of the survey (one question in one group each): accuracy `A`, fidelity loss `D`,
the highest accuracy possible at that fidelity loss `FD`, the accuracy of sampling from the real answer shares `AS`,
the share of the most common real answer `pmax`, accuracy `AF` and fidelity loss `DF` of the best-guess population,
under `samp` accuracy and fidelity loss of real samples of 200 on the same entries, and `frontier`, the highest
accuracy possible at fidelity losses 0, .01, ..., 1. `sampler_own` holds the same for real samples of 200 on all their
own entries.

Writes signatures.json (Table 15: `S1` most common answer, `S2` entropy within groups, `S7` answers never chosen, `S3`
group differences, `S4` relationship strength), agreement.json (Table 16) and accuracy_and_fidelity.csv (Table 17:
`mean_A`, `mean_D` and `position`, the share of the way from the real sample to the best-guess population, with
`sampler_A`, `sampler_D`, `forecast_A` and `forecast_D` for the two reference rows). Intervals resample the surveys."""
import csv
import io
import json
import warnings

import numpy as np

from ... import paths

NAME = 'best_guess'
FILES = ('signatures.json', 'agreement.json', 'accuracy_and_fidelity.csv')
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
MODELS = ('qwen3b', 'qwen7b', 'qwen14b', 'luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
MODELS_2000 = ('qwen3b', 'qwen7b', 'qwen14b', 'haiku', 'luna')      # models with 2,000 personas per survey
DIRECT = ('luna', 'haiku')                                         # models whose direct estimates by group are scored
SIGNATURE_POPULATIONS = ('real200', 'FORECAST-X') + tuple(f'persona|{m}' for m in MODELS)
COMPONENTS = ('S1', 'S2_H_pop', 'S2_H_real', 'S3_num', 'S3_den', 'S4qo_pop', 'S4qo_real', 'S7')
SIGNATURES = ('S1', 'S2', 'S3', 'S4', 'S7')
AGREEMENT_POPULATIONS = ('luna2000', 'haiku2000', 'qwen3b2000', 'qwen7b2000', 'qwen14b2000')
RATES = ('A_run', 'A_cellP', 'A_cellR')
MEANS = ('A', 'D', 'FD', 'AS', 'pmax', 'AF', 'DF')
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)                     # fidelity losses at which the frontier is stored
SEED = 571                                                         # of the bootstrap over surveys
RESAMPLES = 4000
NAN = float('nan')


def survey_resamples(surveys, seed, resamples):
    """Resampled survey indices: series of surveys are drawn with replacement, then the surveys within each series.

    Two waves of one survey programme form a series. Each of the ten surveys is the only wave of its series here."""
    rng = np.random.default_rng(seed)
    series = {}
    for i, survey in enumerate(surveys):
        series.setdefault('ou_' + survey[3:5] if survey.startswith('ou_') else survey, []).append(i)
    names = list(series)
    draws = []
    for _ in range(resamples):
        pick = rng.choice(len(names), len(names), replace=True)
        idx = []
        for k in pick:
            x = series[names[k]]
            idx += list(rng.choice(x, len(x), replace=True))
        draws.append(np.array(idx))
    return draws


# ------------------------------------------------------------------ signatures (Table 15)
def pooled(comp, ix=None):
    """Signatures from the components of the selected surveys (all surveys if `ix` is None)."""
    g = (lambda k: comp[k]) if ix is None else (lambda k: comp[k][ix])
    m = lambda k: float(np.nanmean(g(k)))  # noqa: E731
    return {'S1': m('S1'), 'S2': m('S2_H_pop') / m('S2_H_real'),
            'S3': float(np.nansum(g('S3_num')) / np.nansum(g('S3_den'))),
            'S4': m('S4qo_pop') / m('S4qo_real'), 'S7': m('S7')}


def percentile_interval(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v.size else [None, None]


def signatures(surveys):
    comp = {k: {c: np.array([s['signatures'][k].get(c, np.nan) for s in surveys], float) for c in COMPONENTS}
            for k in SIGNATURE_POPULATIONS}
    est = {k: pooled(comp[k]) for k in SIGNATURE_POPULATIONS}
    draws = survey_resamples(SURVEYS, SEED, RESAMPLES)
    boot = {k: [pooled(comp[k], d) for d in draws] for k in SIGNATURE_POPULATIONS}
    return {k: {s: {'est': est[k][s], 'ci': percentile_interval([b[s] for b in boot[k]])} for s in SIGNATURES}
            for k in SIGNATURE_POPULATIONS}


# ------------------------------------------------------------------ agreement between pairs (Table 16)
def nanmean(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, axis=axis)


def estimate_and_interval(est, bs):
    bs = np.asarray(bs, float)
    fin = bs[np.isfinite(bs)]
    lo, hi = (float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))) if fin.size else (None, None)
    return {'est': None if est is None or not np.isfinite(est) else float(est), 'lo': lo, 'hi': hi}


def agreement(surveys, resampled):
    """Mean agreement rates over the surveys with repeated profiles.

    Each bootstrap replicate resamples those surveys and takes, for every survey drawn, the replicate's own
    within-survey resample of the rate."""
    out = {}
    for pop in AGREEMENT_POPULATIONS:
        qualifying = [p for p, s in zip(SURVEYS, surveys) if s['agreement'][pop]['qualifies']]
        records = {p: s['agreement'][pop] for p, s in zip(SURVEYS, surveys)}
        within = {k: np.stack([resampled[p][f'{pop}__{k}'] for p in qualifying]) for k in RATES}   # surveys x resamples
        draws = np.asarray(survey_resamples(qualifying, SEED, RESAMPLES))                          # resamples x surveys
        bidx = np.arange(draws.shape[0])[:, None]
        rates = {}
        for k in RATES:
            point = np.array([records[p][k] for p in qualifying], float)
            rates[k] = estimate_and_interval(float(np.mean(point)), nanmean(within[k][draws, bidx], axis=1))
        out[pop] = {'qualifying_surveys': qualifying,
                    'n_dup_pairs_qualifying': int(sum(records[p]['n_dup_pairs'] for p in qualifying)), 'pooled': rates}
    return out


# ------------------------------------------------------------------ accuracy and fidelity loss (Table 17)
def num(x):
    return NAN if x is None else float(x)


def nm(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else NAN


def ratio(a, b):
    return a / b if (np.isfinite(a) and np.isfinite(b) and b != 0) else NAN


def arrays_of(recs):
    """Per-survey arrays of one population (missing where the survey has no entries)."""
    a = {k: np.array([num(r.get(k)) if r and r.get('n_entries', 0) > 0 else NAN for r in recs], float) for k in MEANS}
    a['sA'] = np.array([num(r['samp']['A']) if r and r.get('n_entries', 0) > 0 and r.get('samp') else NAN
                        for r in recs], float)
    a['sD'] = np.array([num(r['samp']['D']) if r and r.get('n_entries', 0) > 0 and r.get('samp') else NAN
                        for r in recs], float)
    a['n'] = np.array([r.get('n_entries', 0) if r else 0 for r in recs], float)
    a['frontier'] = np.array([np.asarray(r['frontier'], float) if r and r.get('n_entries', 0) > 0
                              else np.full(GRID.size, NAN) for r in recs])
    return a


def accuracy_and_fidelity(surveys):
    """The table as text: one row per population and a last row for real samples of 200 on their own entries."""
    draws = survey_resamples(SURVEYS, SEED, RESAMPLES)
    everything = np.arange(len(SURVEYS))

    def mean(x, interval=False):
        x = np.asarray(x, float)
        f = lambda ix: float(np.nanmean(x[ix])) if np.isfinite(x[ix]).any() else NAN  # noqa: E731
        if not interval:
            return float(f(everything))
        fin = np.array([f(d) for d in draws], float)
        fin = fin[np.isfinite(fin)]
        return (float(f(everything)), float(np.percentile(fin, 2.5)) if fin.size else NAN,
                float(np.percentile(fin, 97.5)) if fin.size else NAN)

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['population', 'n_entries', 'mean_A', 'A_lo', 'A_hi', 'mean_D', 'D_lo', 'D_hi', 'A_S_sum_p2',
                'sampler_A', 'sampler_D', 'forecast_A', 'forecast_D', 'frontier_end_A_pmax',
                'frontier_end_D_1_minus_pmax', 'F_at_D', 'EFF', 'position'] + [f'F_d{d:.2f}' for d in GRID])
    blocks = [s['accuracy_and_fidelity'] for s in surveys]
    for name in [f'200:{m}' for m in MODELS] + [f'2000:{m}' for m in MODELS_2000] + [f'stated:{m}' for m in DIRECT]:
        a = arrays_of([b['pops'].get(name) for b in blocks])
        ix = everything
        eff = float(ratio(nm(a['A'][ix]) - nm(a['AS'][ix]), nm(a['FD'][ix]) - nm(a['AS'][ix])))
        position = float(ratio(nm(a['D'][ix]) - nm(a['sD'][ix]), nm(a['DF'][ix]) - nm(a['sD'][ix])))
        pmax = mean(a['pmax'])
        w.writerow([name, int(a['n'].sum())]
                   + [f'{x:.6f}' for x in (*mean(a['A'], interval=True), *mean(a['D'], interval=True), mean(a['AS']),
                                           mean(a['sA']), mean(a['sD']), mean(a['AF']), mean(a['DF']), pmax, 1 - pmax,
                                           mean(a['FD']), eff, position)]
                   + [f'{x:.6f}' for x in np.nanmean(a['frontier'], 0)])
    own_recs = [b['sampler_own'] for b in blocks]
    own = {k: np.array([num(r[k]) if r else NAN for r in own_recs], float) for k in MEANS}
    own['frontier'] = np.array([np.asarray(r['frontier'], float) if r else np.full(GRID.size, NAN) for r in own_recs])
    ix = everything
    eff = float(ratio(nm(own['A'][ix]) - nm(own['AS'][ix]), nm(own['FD'][ix]) - nm(own['AS'][ix])))
    A, D, pmax = mean(own['A'], interval=True), mean(own['D'], interval=True), mean(own['pmax'])
    w.writerow(['real_draws_200 (own entries)', '']
               + [f'{x:.6f}' for x in (*A, *D, mean(own['AS']), A[0], D[0], mean(own['AF']), mean(own['DF']), pmax,
                                       1 - pmax, mean(own['FD']), eff, 0.0)]
               + [f'{x:.6f}' for x in np.nanmean(own['frontier'], 0)])
    return buf.getvalue()


def main():
    folder = paths.PER_SURVEY / NAME
    surveys = [json.loads((folder / f'{survey}.json').read_text()) for survey in SURVEYS]
    resampled = {survey: np.load(folder / f'{survey}.npz', allow_pickle=False) for survey in SURVEYS
                 if (folder / f'{survey}.npz').is_file()}
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    (output / 'signatures.json').write_text(json.dumps(signatures(surveys), indent=1))
    (output / 'agreement.json').write_text(json.dumps(agreement(surveys, resampled), indent=1))
    (output / 'accuracy_and_fidelity.csv').write_text(accuracy_and_fidelity(surveys))
