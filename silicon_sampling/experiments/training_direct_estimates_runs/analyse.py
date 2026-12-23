"""Level 2. Three-run means of the error of the direct estimates and of the personas, with intervals over the surveys.

Reads runs.json: for runs 1 and 2 of each objective (`CORRECT` logarithmic score, `EXAMR` reward for the chosen answer)
the error by survey of the direct estimates (`state_by_survey`) and of the personas (`persona_by_survey`), both the mean
total variation distance from the real answer shares within the demographic groups in the assistant format. Run 0 of
each objective, the base model and the model trained on instructions and then preference pairs are read from the
per-survey files of `training_direct_estimates`.

Three values in runs.json are not per-survey scores. They are produced together with them from the model outputs and
are passed on unchanged: the two descriptions of the stated numbers of runs 1 and 2 (`digit_mass`, `coherence_sum`,
already averaged over the surveys) and `all_checks_pass`.

Writes results.json: `runs` has one record per objective and run, `objectives` the three-run means with percentile
intervals and their differences from the base model, from equal shares and from the personas, `reference` the means of
the comparison models."""
import json

import numpy as np

from ... import paths
from ..training_direct_estimates.analyse import ci, draws

NAME = 'training_direct_estimates_runs'
FILES = ('results.json',)
OBJECTIVES = ('CORRECT', 'EXAMR')
SEED = 620            # of the bootstrap over surveys
LITTLE = 0.03         # a three-run mean within this distance of the base model counts as changed little


def main():
    folder = paths.PER_SURVEY / NAME
    new = json.loads((folder / 'runs.json').read_text())
    S10 = new['surveys']
    P5 = {m: json.loads((folder / 'from_training_direct_estimates' / f'{m}.json').read_text())
          for m in ('BASE', 'CORRECT', 'EXAMR', 'SFTPREF')}

    def vec(per, key):
        return np.array([per[p][key] for p in S10], float)

    D = draws(SEED)
    R = {'surveys': S10, 'runs': {}, 'objectives': {}}
    base = vec(P5['BASE']['ha']['state'], 'tv_group')
    uni = vec(P5['BASE']['ha']['state'], 'uniform_group')
    R['reference'] = {'base_state': float(base.mean()), 'uniform': float(uni.mean()),
                      'sftpref_state': float(vec(P5['SFTPREF']['ha']['state'], 'tv_group').mean()),
                      'base_persona': float(vec(P5['BASE']['ha']['persona'], 'tv_group').mean()),
                      'sftpref_persona': float(vec(P5['SFTPREF']['ha']['persona'], 'tv_group').mean())}
    for obj in OBJECTIVES:
        st = {0: vec(P5[obj]['ha']['state'], 'tv_group')}
        pe = {0: vec(P5[obj]['ha']['persona'], 'tv_group')}
        dm = {0: float(np.mean([P5[obj]['ha']['meta'][p]['digit_mass'] for p in S10]))}
        co = {0: float(np.mean([P5[obj]['ha']['meta'][p]['coherence_sum'] for p in S10]))}
        for s in (1, 2):
            a = new['runs'][f'{obj}_s{s}']
            st[s] = np.array(a['state_by_survey'], float)
            pe[s] = np.array(a['persona_by_survey'], float)
            dm[s] = a['digit_mass']
            co[s] = a['coherence_sum']
        for s in (0, 1, 2):
            R['runs'][f'{obj}_s{s}'] = {'state_tv_group': float(st[s].mean()), 'persona_tv_group': float(pe[s].mean()),
                                        'digit_mass': dm[s], 'coherence_sum': co[s],
                                        'state_by_survey': st[s].tolist(), 'persona_by_survey': pe[s].tolist()}
        # three-run mean, per survey
        ms, mp = np.mean([st[s] for s in (0, 1, 2)], 0), np.mean([pe[s] for s in (0, 1, 2)], 0)
        R['objectives'][obj] = {'state_three_run_mean': ci(ms, D), 'persona_three_run_mean': ci(mp, D),
                                'state_runs': [float(st[s].mean()) for s in (0, 1, 2)],
                                'persona_runs': [float(pe[s].mean()) for s in (0, 1, 2)],
                                'state_minus_base': ci(ms - base, D), 'state_minus_uniform': ci(ms - uni, D),
                                'state_minus_persona': ci(ms - mp, D),
                                'changed_little': bool(abs(ms.mean() - base.mean()) <= LITTLE)}
    R['all_checks_pass'] = new['all_checks_pass']
    out = paths.OUTPUT / 'results' / NAME / 'results.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
