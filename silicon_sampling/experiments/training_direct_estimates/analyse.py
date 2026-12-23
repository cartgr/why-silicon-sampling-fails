"""Level 2. Mean errors of the direct estimates, the personas and equal shares over the ten surveys, with intervals.

Reads one file per model. For each prompt format (`ha` assistant format, `plain` plain text, `rev` plain text with the
answer options reversed) and each estimate (`state` the stated percentages, `state_mode` the most probable stated
number, `free` the answer without a profile, `persona` the 200 personas) it holds one score per survey: the mean total
variation distance from the real answer shares among all respondents (`tv_whole`) and within the demographic groups
(`tv_group`), the same for equal shares (`uniform_...`), the numbers of entries scored and the mean largest share.
`meta` describes the stated numbers (probability on valid numbers, sum of the stated percentages).

Writes results.json: `arms` has the means over surveys with percentile intervals and the paired differences between
the estimates of one model, `contrasts` the paired differences between models, `per_survey` the scores as read."""
import hashlib
import json

import numpy as np

from ... import paths

NAME = 'training_direct_estimates'
FILES = ('results.json',)
SURVEYS = ['ces2024', 'wong_irma2017', 'tornado_qrs', 'ds3095_dorian2019', 'ou_wx22', 'ou_tc22', 'hajj2012',
           'sussex_music2024', 'covidistress2020', 'nhis2023_adult']
MODELS = ['BASE', 'CORRECT', 'EXAMR', 'SFTPREF', 'INST', 'SFT', 'PREF']
CONTRASTS = {'EXAMR_minus_CORRECT': ('EXAMR', 'CORRECT'), 'SFTPREF_minus_BASE': ('SFTPREF', 'BASE'),
             'EXAMR_minus_BASE': ('EXAMR', 'BASE'), 'CORRECT_minus_BASE': ('CORRECT', 'BASE'),
             'INST_minus_BASE': ('INST', 'BASE'), 'SFT_minus_BASE': ('SFT', 'BASE'),
             'PREF_minus_BASE': ('PREF', 'BASE')}
SEED = 595            # of the bootstrap over surveys
RESAMPLES = 4000


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(x) for x in parts).encode()).digest()[:8], 'big')


def draws(seed):
    """Surveys resampled with replacement."""
    return np.random.default_rng(seed_of(seed, 'boot')).integers(0, len(SURVEYS), (RESAMPLES, len(SURVEYS)))


def ci(x, D):
    """Mean over the surveys and the 2.5th and 97.5th percentiles of the resampled means."""
    x = np.asarray(x, float)
    bs = x[D].mean(1)
    return {'est': float(x.mean()), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}


def arr(per, est, key):
    return np.array([per[est][p].get(key, np.nan) for p in SURVEYS], float)


def main():
    D = draws(SEED)
    R = {'arms': {}, 'per_survey': {}}
    data = {}
    for arm in MODELS:
        pa = json.loads((paths.PER_SURVEY / NAME / f'{arm}.json').read_text())
        data[arm] = pa
        R['per_survey'][arm] = pa
        A = {}
        for kind, per in pa.items():
            a = {}
            for est in ('state', 'state_mode', 'free', 'persona'):
                for key in ('tv_whole', 'tv_group', 'max_share'):
                    x = arr(per, est, key)
                    if np.isfinite(x).all():
                        a[f'{est}_{key}'] = ci(x, D)
            for key in ('uniform_whole', 'uniform_group', 'max_share_real'):
                x = arr(per, 'state', key)
                if np.isfinite(x).all():
                    a[key] = ci(x, D)
            for key in ('digit_mass', 'coherence_sum', 'coherence_abs_dev', 'number_entropy'):
                a[key] = float(np.mean([per['meta'][p][key] for p in SURVEYS]))
            for lvl in ('whole', 'group'):
                k = f'tv_{lvl}'
                xs, xu = arr(per, 'state', k), arr(per, 'state', f'uniform_{lvl}')
                xp, xf = arr(per, 'persona', k), arr(per, 'free', k)
                if np.isfinite(xs).all():
                    a[f'state_minus_uniform_{lvl}'] = ci(xs - xu, D)
                    if np.isfinite(xp).all():
                        a[f'state_minus_persona_{lvl}'] = ci(xs - xp, D)
                        a[f'persona_minus_uniform_{lvl}'] = ci(xp - xu, D)
                    if np.isfinite(xf).all():
                        a[f'free_minus_persona_{lvl}'] = ci(xf - xp, D) if np.isfinite(xp).all() else None
                        a[f'state_minus_free_{lvl}'] = ci(xs - xf, D)
            A[kind] = a
        R['arms'][arm] = A

    def diff(a, b, kind, lvl, est):
        x, y = arr(data[a][kind], est, f'tv_{lvl}'), arr(data[b][kind], est, f'tv_{lvl}')
        return ci(x - y, D) if np.isfinite(x).all() and np.isfinite(y).all() else None

    R['contrasts'] = {}
    for name, (a, b) in CONTRASTS.items():
        R['contrasts'][name] = {f'{est}_{kind}_{lvl}': diff(a, b, kind, lvl, est) for est in ('state', 'free')
                                for kind in ('ha', 'plain', 'rev') for lvl in ('group', 'whole')}
    out = paths.OUTPUT / 'results' / NAME / 'results.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
