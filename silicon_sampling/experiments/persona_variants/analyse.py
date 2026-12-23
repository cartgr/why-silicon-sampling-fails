"""Level 2. How well other ways of generating personas rank relationship strengths, from per-survey aggregates.

Reads, per survey,
<survey>.npz                        relationship strength (bias-corrected Cramer's V) of every question-outcome pair
                                    in a population of personas, NaN where it is undefined: personas_<n>|<model> for
                                    the first n of 2,000 personas (for Sol, Astra, Sonnet and Opus the 200 of the main
                                    experiment only), corrected_shares|<model>, one_question|<model>,
                                    temperature_1|qwen7b, temperature_1.5|qwen7b, reasoning_none|luna and
                                    ten_per_request|<model>.
<survey>.json                       real_samples: the rank correlation with the held-out strengths and the number of
                                    pairs scored, averaged over 20 real samples of 200 from the pool, as drawn and with
                                    the answers shuffled within demographic groups. bayes_error: for the 200 personas
                                    of each of nine models the number of entries (one question in one demographic
                                    group), the rank correlation and least-squares line of fidelity loss on Bayes error
                                    over the entries and the two means. entropy: mean entropy within groups of a
                                    population of personas and of the held-out respondents over the same entries, and
                                    the number of entries.
from_four_statistics/<survey>.npz   held_out, the strengths among the held-out respondents. direct|<model>, the rank
                                    correlation of the model's direct estimates with them. real_samples|<route>|<model>,
                                    the mean rank correlation of real samples of each of the 26 sizes with them, on the
                                    pairs defined for the model's direct estimate or for its 200 personas.

Writes
relationship_ranking.csv   one row per population: rank correlation with the held-out strengths averaged over the ten
                           surveys (rho, with lo and hi), the equivalent number of real respondents (equivalent, with
                           eq_lo and eq_hi) and the mean number of pairs scored per survey. Values rounded for print.
bayes_error.csv            one row per model: rank correlation and slope of fidelity loss on Bayes error, 200 personas.
entropy.csv                within-group entropy relative to the held-out respondents, one and ten personas per request.
results.json               the same at full precision (ranking, bayes_error, entropy, the latter also at the two
                           temperatures), and differences: paired differences in rank correlation between populations.

A population is scored on the pairs for which its strength and the held-out strength are both defined. Its equivalent
sample size is the size at which the monotone fit of the real-sample curve reaches its rank correlation, interpolated in
the log of the size. The curve is that of the same model: of its 200 personas for every population of personas, of its
direct estimate for the direct estimate. The real samples are read on the curve of Sol's direct estimate, which holds
every pair defined among the held-out respondents. That curve was built from samples of the same pool, so the real
sample as drawn returns about 200 by construction. All intervals are 95 percent intervals from resampling the ten
surveys."""
import json

import numpy as np

from ... import paths

NAME = 'persona_variants'
FILES = ('relationship_ranking.csv', 'bayes_error.csv', 'entropy.csv', 'results.json')
SURVEYS = (
    'ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22',
    'ou_tc22', 'hajj2012', 'sussex_music2024', 'covidistress2020', 'nhis2023_adult',
)
GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 325, 400, 500, 650)
SIZES = (25, 50, 100, 200, 500, 1000, 2000)
MODELS = ('qwen3b', 'qwen7b', 'qwen14b', 'haiku', 'luna')        # with 2,000 personas
NINE = ('qwen3b', 'qwen7b', 'qwen14b', 'luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
COMMERCIAL = NINE[3:]
SEED = 580            # of the bootstrap over surveys
RESAMPLES = 2000
NAN = float('nan')
COLUMNS = ('comparison', 'model', 'population', 'n_personas', 'rho', 'lo', 'hi', 'equivalent', 'eq_lo', 'eq_hi', 'flag',
           'n_surveys', 'mean_pairs_per_survey')
FIELDS = COLUMNS[:8] + ('equivalent_fmt',) + COLUMNS[8:] + ('total_pairs', 'per_survey')     # of a row in results.json


# ------------------------------------------------------------------ resampling the surveys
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


def mean_and_interval(values, draws):
    """Mean over surveys with the 2.5th and 97.5th percentiles of the resampled means."""
    x = np.asarray(values, float)
    bs = np.array([np.nanmean(x[ix]) for ix in draws if np.isfinite(x[ix]).any()])
    return {'est': float(np.nanmean(x)), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'n_surveys': int(np.isfinite(x).sum())}


def difference(ra, rb, draws):
    """Mean paired difference of two populations' per-survey rank correlations with its interval."""
    d = np.asarray(ra, float) - np.asarray(rb, float)
    bs = np.array([np.nanmean(d[ix]) for ix in draws if np.isfinite(d[ix]).any()])
    return {'est': float(np.nanmean(d)), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'n_surveys_positive': int(np.nansum(d > 0)), 'n_surveys': int(np.isfinite(d).sum())}


def ratio_and_interval(num, den, draws):
    """Ratio of two means over surveys with its interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = float(np.nanmean(num) / np.nanmean(den))
    bs = np.array([np.nanmean(num[ix]) / np.nanmean(den[ix]) for ix in draws])
    return {'est': est, 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'mean_H_pop': float(np.nanmean(num)), 'mean_H_real': float(np.nanmean(den))}


# ------------------------------------------------------------------ ranking of relationship strengths
def ranks(v):
    """Ranks from 1. Equal values share the mean of their ranks."""
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2)[inverse]


def rank_correlation(a, b):
    """Spearman rank correlation. Undefined below five items or if a side is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return float('nan')
    return float(np.corrcoef(np.column_stack((ranks(a[ok]), ranks(b[ok]))), rowvar=0)[1, 0])


def ranking_accuracy(strengths, held_out):
    """Rank correlation over the pairs defined on both sides, and the number of such pairs."""
    V, Vt = np.asarray(strengths, float), np.asarray(held_out, float)
    S = np.isfinite(V) & np.isfinite(Vt)
    return rank_correlation(V[S], Vt[S]), int(S.sum())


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


def equivalent_size(iso, t):
    """Sample size at which a monotone real-sample curve reaches the value t, and how it was obtained."""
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


def printed(n, flag):
    """An equivalent sample size as the tables print it: one decimal below 10, none from 10."""
    return (f'{n:.1f}' if n < 10 else f'{n:.0f}') if flag == 'interpolated' else flag


def pooled(per_survey, curves, draws):
    """Mean rank correlation over the surveys and its equivalent sample size on the real-sample curves, with intervals.

    `curves` holds one row per survey. The resampled surveys bring their curves with them."""
    x = np.asarray(per_survey, float)
    ok = np.isfinite(x)
    est = float(np.nanmean(x)) if ok.any() else float('nan')
    n, f = equivalent_size(pava(np.nanmean(curves, axis=0)), est)
    bs, be = [], []
    for d in draws:
        xd = x[d]
        if not np.isfinite(xd).any():
            continue
        v = float(np.nanmean(xd))
        bs.append(v)
        cb = np.nanmean(curves[d], axis=0)
        be.append(equivalent_size(pava(cb), v)[0])
    bs, be = np.array(bs), np.array(be)
    fin = np.where(np.isinf(be), 1e12, be)
    elo, ehi = (np.percentile(fin, [2.5, 97.5]) if fin.size else (np.nan, np.nan))
    return {'rho': est, 'lo': float(np.percentile(bs, 2.5)) if bs.size else float('nan'),
            'hi': float(np.percentile(bs, 97.5)) if bs.size else float('nan'),
            'equivalent': n, 'equivalent_fmt': printed(n, f),
            'eq_lo': float(elo) if elo < 1e11 else float('inf'), 'eq_hi': float(ehi) if ehi < 1e11 else float('inf'),
            'flag': f, 'n_surveys': int(ok.sum()),
            'per_survey': dict(zip(SURVEYS, [None if not np.isfinite(v) else float(v) for v in x]))}


class Ranking:
    """The rows of the ranking table. Each method adds a row and returns the rank correlation of each survey."""

    def __init__(self, data, draws):
        self.data, self.draws, self.rows = data, draws, []

    def curves(self, route, model):
        return np.array([d['shared'][f'real_samples|{route}|{model}'] for d in self.data], float)

    def personas(self, comparison, model, population, n_personas, key):
        scored = [ranking_accuracy(d['own'][key], d['shared']['held_out']) for d in self.data]
        r, pairs = np.array([s[0] for s in scored], float), [s[1] for s in scored]
        row = dict({'comparison': comparison, 'model': model, 'population': population, 'n_personas': n_personas},
                   **pooled(r, self.curves('personas', model), self.draws),
                   mean_pairs_per_survey=float(np.mean(pairs)), total_pairs=float(np.sum(pairs)))
        self.rows.append(row)
        return r

    def real(self, population, key):
        parts = [d['scalars']['real_samples'][key] for d in self.data]
        r, pairs = np.array([p['rank_correlation'] for p in parts], float), [p['pairs'] for p in parts]
        row = dict({'comparison': 'real_samples', 'model': 'real', 'population': population, 'n_personas': 200},
                   **pooled(r, self.curves('direct', 'sol'), self.draws),
                   mean_pairs_per_survey=float(np.mean(pairs)), total_pairs=float(np.sum(pairs)))
        self.rows.append(row)
        return r

    def direct(self, comparison, model):
        r = np.array([d['shared'][f'direct|{model}'] for d in self.data], float)
        row = dict({'comparison': comparison, 'model': model, 'population': 'direct estimate', 'n_personas': None},
                   **pooled(r, self.curves('direct', model), self.draws), mean_pairs_per_survey=None, total_pairs=None)
        self.rows.append(row)
        return r


def ranking(data, draws):
    """The ranking table and the paired differences the paper reports."""
    table = Ranking(data, draws)
    differences = {k: {} for k in ('personas_2000_minus_direct', 'personas_2000_minus_personas_200',
                                   'corrected_minus_as_generated', 'shuffled_minus_as_drawn',
                                   'one_question_minus_whole_questionnaire', 'temperature_1.5_minus_1',
                                   'reasoning_none_minus_low', 'ten_per_request_minus_one')}
    for model in MODELS:
        first = {n: table.personas('number_of_personas', model, f'personas, first {n}', n, f'personas_{n}|{model}')
                 for n in SIZES}
        direct = table.direct('number_of_personas', model)
        differences['personas_2000_minus_direct'][model] = difference(first[2000], direct, draws)
        differences['personas_2000_minus_personas_200'][model] = difference(first[2000], first[200], draws)
    for model in COMMERCIAL:
        generated = table.personas('corrected_shares', model, 'as generated', 200, f'personas_200|{model}')
        corrected = table.personas('corrected_shares', model, 'answer shares corrected within groups', 200,
                                   f'corrected_shares|{model}')
        differences['corrected_minus_as_generated'][model] = difference(corrected, generated, draws)
    drawn = table.real('real sample of 200', 'as_drawn')
    shuffled = table.real('real sample of 200, answers shuffled within groups', 'shuffled')
    differences['shuffled_minus_as_drawn']['real'] = difference(shuffled, drawn, draws)
    for model in ('luna', 'haiku'):
        whole = table.personas('request_format', model, 'whole questionnaire in one request', 200,
                               f'personas_200|{model}')
        one = table.personas('request_format', model, 'one question per request', 200, f'one_question|{model}')
        differences['one_question_minus_whole_questionnaire'][model] = difference(one, whole, draws)
    cool = table.personas('temperature', 'qwen7b', 'temperature 1', 200, 'temperature_1|qwen7b')
    warm = table.personas('temperature', 'qwen7b', 'temperature 1.5', 200, 'temperature_1.5|qwen7b')
    differences['temperature_1.5_minus_1']['qwen7b'] = difference(warm, cool, draws)
    low = table.personas('reasoning', 'luna', 'reasoning effort low', 200, 'personas_200|luna')
    none = table.personas('reasoning', 'luna', 'reasoning switched off', 200, 'reasoning_none|luna')
    differences['reasoning_none_minus_low']['luna'] = difference(none, low, draws)
    for model in ('luna', 'haiku'):
        one = table.personas('personas_per_request', model, 'one persona per request', 200, f'personas_200|{model}')
        ten = table.personas('personas_per_request', model, 'ten personas of one group per request', 200,
                             f'ten_per_request|{model}')
        differences['ten_per_request_minus_one'][model] = difference(ten, one, draws)
        table.direct('personas_per_request', model)
    return table.rows, differences


def ranking_csv(rows):
    lines = [','.join(COLUMNS)]
    for r in rows:
        vals = []
        for c in COLUMNS:
            v = r.get(c)
            if c == 'equivalent':
                v = r['equivalent_fmt']
            elif c in ('eq_lo', 'eq_hi'):
                v = 'beyond 650' if (v is not None and np.isinf(v)) else (
                    None if v is None else (f'{v:.1f}' if v < 10 else f'{v:.0f}'))
            if v is None:
                vals.append('')
            elif isinstance(v, float):
                vals.append(f'{v:.4f}')
            else:
                s = str(v)
                vals.append(f'"{s}"' if (',' in s or ' ' in s) else s)
        lines.append(','.join(vals))
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ fidelity loss against Bayes error
def bayes_error(data, draws):
    """Per model, the rank correlation and the line of fidelity loss on Bayes error, averaged over the surveys."""
    out = {}
    for model in NINE:
        R = [d['scalars']['bayes_error'][model] for d in data]
        o = {'n_entries': int(sum(r['n'] for r in R)), 'n_surveys': int(sum(r['spearman'] is not None for r in R))}
        for k in ('spearman', 'slope', 'intercept', 'mean_x', 'mean_y'):
            o[k] = mean_and_interval([NAN if r.get(k) is None else float(r[k]) for r in R], draws)
        out[model] = o
    return out


def bayes_error_csv(table):
    lines = ['model,n_personas,n_entries,spearman,sp_lo,sp_hi,slope,sl_lo,sl_hi,intercept,mean_bayes_error_e,'
             'mean_fidelity_loss_E']
    for m, o in table.items():
        lines.append(f"{m},200,{o['n_entries']},{o['spearman']['est']:.4f},{o['spearman']['lo']:.4f},"
                     f"{o['spearman']['hi']:.4f},{o['slope']['est']:.4f},{o['slope']['lo']:.4f},{o['slope']['hi']:.4f},"
                     f"{o['intercept']['est']:.4f},{o['mean_x']['est']:.4f},{o['mean_y']['est']:.4f}")
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ entropy within groups
def entropy(data, draws):
    """Mean within-group entropy of each population divided by that of the held-out respondents on the same entries."""
    out = {}
    for name in data[0]['scalars']['entropy']:
        parts = [d['scalars']['entropy'][name] for d in data]
        hp, hr = np.array([p['personas'] for p in parts]), np.array([p['held_out'] for p in parts])
        out[name] = dict(ratio_and_interval(hp, hr, draws), n_entries=int(np.sum([p['entries'] for p in parts])))
    return out


def entropy_csv(table):
    lines = ['population,model,ratio_to_the_500,lo,hi,mean_entropy_nats,mean_entropy_of_the_500_same_entries,n_entries']
    for model in ('luna', 'haiku'):
        for key, label in ((f'personas_200|{model}', 'one persona per request'),
                           (f'ten_per_request|{model}', 'ten personas of one group per request')):
            v = table[key]
            lines.append(f"\"{label}\",{model},{v['est']:.4f},{v['lo']:.4f},{v['hi']:.4f},{v['mean_H_pop']:.4f},"
                         f"{v['mean_H_real']:.4f},{v['n_entries']}")
    return '\n'.join(lines) + '\n'


def main():
    folder = paths.PER_SURVEY / NAME
    output = paths.OUTPUT / 'results' / NAME
    output.mkdir(parents=True, exist_ok=True)
    data = []
    for survey in SURVEYS:
        with np.load(folder / f'{survey}.npz', allow_pickle=False) as z:
            own = {k: z[k] for k in z.files}
        with np.load(folder / 'from_four_statistics' / f'{survey}.npz', allow_pickle=False) as z:
            shared = {k: z[k] for k in z.files}
        data.append({'own': own, 'shared': shared, 'scalars': json.loads((folder / f'{survey}.json').read_text())})
    draws = series_draws(SURVEYS, SEED, RESAMPLES)
    rows, differences = ranking(data, draws)
    bayes, ratios = bayes_error(data, draws), entropy(data, draws)
    (output / 'relationship_ranking.csv').write_text(ranking_csv(rows))
    (output / 'bayes_error.csv').write_text(bayes_error_csv(bayes))
    (output / 'entropy.csv').write_text(entropy_csv(ratios))
    results = {'surveys': list(SURVEYS), 'seed': SEED, 'resamples': RESAMPLES,
               'ranking': [{k: r[k] for k in FIELDS} for r in rows], 'differences': differences,
               'bayes_error': bayes, 'entropy': ratios}
    (output / 'results.json').write_text(json.dumps(results, indent=1) + '\n')
