"""Level 2. Accuracy and fidelity loss under the match and the closeness reward, pooled over the ten surveys.

Reads one file per survey. For every population (`200:<model>` for 200 personas, `stated:<model>` for direct
estimates), set of entries (`all` questions, `ord3` ordered questions with three or more options, `ord4` with four or
more) and reward (`match`, `close`) it holds means over the entries of the survey (one question in one demographic
group each): accuracy `A`, fidelity loss `D`, the highest accuracy possible at that fidelity loss `FD`, the accuracy
of sampling from the real answer shares `AS`, accuracy `AFt` and fidelity loss `DFt` of the best-guess population, and
under `samp` accuracy and fidelity loss of real samples of 200 on the same entries.

Writes frontier_closeness.csv, one row per population, set of entries and reward, and results.json with the same
quantities and their 95 percent intervals. `closure` is the share of the possible gain in accuracy that a population
achieves, (A - AS) / (FD - AS), computed from the means over surveys. `share_of_cost_paid` places its fidelity loss
between the real sample (0) and the best-guess population (1), and `share_of_bestguess_gain` does the same for
accuracy. Intervals resample the surveys."""
import csv
import json

import numpy as np

from ... import paths

NAME = 'closeness_reward'
FILES = ('frontier_closeness.csv', 'results.json')
SURVEYS = ('ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult')
MODELS = ('qwen3b', 'qwen7b', 'qwen14b', 'luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
DIRECT = ('luna', 'haiku')            # models whose direct estimates of answer shares by group are scored
ENTRIES = ('all', 'ord3', 'ord4')
REWARDS = ('match', 'close')
SEED = 597                            # of the bootstrap over surveys
RESAMPLES = 4000
MEANS = ('A', 'D', 'A_faithful', 'F_at_D', 'A_bestguess_T', 'D_bestguess_T', 'A_real200_same_entries',
         'D_real200_same_entries')
INTERVALS = ('closure', 'share_of_cost_paid', 'share_of_bestguess_gain', 'A_minus_real200')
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


def mean_of(x, ix):
    """Mean of the selected surveys, ignoring surveys without a value."""
    x = np.asarray(x, float)[ix]
    return float(np.nanmean(x)) if np.isfinite(x).any() else NAN


def closure(a, a_sampling, f, ix):
    """Share of the possible gain in accuracy over sampling from the real answer shares."""
    num, den = mean_of(a, ix) - mean_of(a_sampling, ix), mean_of(f, ix) - mean_of(a_sampling, ix)
    return num / den if den > 0 else NAN


def summarize(surveys, output):
    """Pool the per-survey means and bootstrap the surveys. Writes the two files into `output`."""
    draws = survey_resamples(SURVEYS, SEED, RESAMPLES)
    everything = np.arange(len(SURVEYS))

    def interval(f):
        est = f(everything)
        bs = np.array([f(d) for d in draws], float)
        fin = bs[np.isfinite(bs)]
        return {'est': float(est), 'lo': float(np.percentile(fin, 2.5)) if fin.size else NAN,
                'hi': float(np.percentile(fin, 97.5)) if fin.size else NAN}

    def mean(x):
        return interval(lambda ix: mean_of(x, ix))

    def values(population, entries, reward, key, real_sample=False):
        v = []
        for s in surveys:
            x = s['pops'][population][entries][reward]
            if x.get('n_entries', 0) == 0:
                v.append(NAN)
            elif real_sample:
                v.append(x['samp'][key] if x.get('samp') else NAN)
            else:
                v.append(x[key])
        return np.array(v, float)

    result = {'n_entries': {entries: int(sum(s['n_entries_set'][entries] for s in surveys)) for entries in ENTRIES},
              'pops': {}}
    rows = []
    for population in [f'200:{m}' for m in MODELS] + [f'stated:{m}' for m in DIRECT]:
        result['pops'][population] = {}
        for entries in ENTRIES:
            e = {}
            A = {rw: values(population, entries, rw, 'A') for rw in REWARDS}
            AS = {rw: values(population, entries, rw, 'AS') for rw in REWARDS}
            FD = {rw: values(population, entries, rw, 'FD') for rw in REWARDS}
            AF = {rw: values(population, entries, rw, 'AFt') for rw in REWARDS}
            DF = {rw: values(population, entries, rw, 'DFt') for rw in REWARDS}
            SA = {rw: values(population, entries, rw, 'A', real_sample=True) for rw in REWARDS}
            D = values(population, entries, 'match', 'D')
            SD = values(population, entries, 'match', 'D', real_sample=True)
            count = int(sum(s['pops'][population][entries]['match'].get('n_entries', 0) for s in surveys))
            for rw in REWARDS:
                e[rw] = {
                    'n_entries': count, 'A': mean(A[rw]), 'D': mean(D), 'A_faithful': mean(AS[rw]),
                    'F_at_D': mean(FD[rw]), 'A_bestguess_T': mean(AF[rw]), 'D_bestguess_T': mean(DF[rw]),
                    'A_real200_same_entries': mean(SA[rw]), 'D_real200_same_entries': mean(SD),
                    'A_minus_real200': interval(lambda ix, rw=rw: mean_of(A[rw], ix) - mean_of(SA[rw], ix)),
                    'closure': interval(lambda ix, rw=rw: closure(A[rw], AS[rw], FD[rw], ix)),
                    'share_of_cost_paid': interval(
                        lambda ix, rw=rw: (mean_of(D, ix) - mean_of(SD, ix)) / (mean_of(DF[rw], ix) - mean_of(SD, ix))),
                    'share_of_bestguess_gain': interval(
                        lambda ix, rw=rw: (mean_of(A[rw], ix) - mean_of(SA[rw], ix))
                        / (mean_of(AF[rw], ix) - mean_of(SA[rw], ix)))}
                rows.append([population, entries, rw, count] + [e[rw][k]['est'] for k in MEANS]
                            + [x for k in INTERVALS for x in (e[rw][k]['est'], e[rw][k]['lo'], e[rw][k]['hi'])])
            e['closure_close_minus_match'] = interval(
                lambda ix: closure(A['close'], AS['close'], FD['close'], ix)
                - closure(A['match'], AS['match'], FD['match'], ix))
            e['gain_share_close_minus_match'] = interval(
                lambda ix: (mean_of(A['close'], ix) - mean_of(SA['close'], ix))
                / (mean_of(AF['close'], ix) - mean_of(SA['close'], ix))
                - (mean_of(A['match'], ix) - mean_of(SA['match'], ix))
                / (mean_of(AF['match'], ix) - mean_of(SA['match'], ix)))
            result['pops'][population][entries] = e
    with (output / 'frontier_closeness.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['population', 'entries', 'reward', 'n_entries', 'A', 'D', 'A_faithful', 'F_at_D', 'A_bestguess_T',
                    'D_bestguess_T', 'A_real200', 'D_real200']
                   + [f'{k}{s}' for k in INTERVALS for s in ('', '_lo', '_hi')])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3]] + [f'{x:.6f}' for x in r[4:]])
    (output / 'results.json').write_text(json.dumps(result, indent=1))


def main():
    surveys = [json.loads((paths.PER_SURVEY / NAME / f'{survey}.json').read_text()) for survey in SURVEYS]
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    summarize(surveys, output)
