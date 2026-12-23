"""Regression effects on the surveys released after training (Table 12 of the built paper): the
block "Never asked before", the numbers of outcomes not yet checked, and the counts of outcomes in the paragraph before
the table. The block "All" of the table is checked in numbers.py."""
M4 = ('luna', 'sol', 'astra', 'haiku')
LABEL = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus'}
# model: personas, direct estimate, difference with its interval, as printed in the block "Never asked before"
NEVER_ASKED = {'luna': (18.1, 11.3, -6.7, -8.7, -4.9), 'sol': (32.8, 10.9, -21.9, -41.5, -6.6),
               'astra': (32.5, 10.6, -21.9, -35.7, -10.6), 'haiku': (30.1, 13.6, -16.4, -33.1, -2.8)}


def run(check, ci, J, C):
    results = J('postcutoff_regressions', 'results.json')
    every, new = results['all'], results['never_asked']
    for m, outcomes in (('sol', 26), ('astra', 26), ('haiku', 26), ('opus', 10)):
        check('Table 12', f'all outcomes, {LABEL[m]}, number of outcomes', outcomes, every[m]['outcomes'], 0)
    for m, (personas, direct, difference, low, high) in NEVER_ASKED.items():
        where, row = 'Table 12', f'outcomes never asked before, {LABEL[m]}'
        if m != 'luna':                                      # the count for Luna is checked in numbers.py
            check(where, f'{row}, number of outcomes', 11, new[m]['outcomes'], 0)
        check(where, f'{row}, personas', personas, new[m]['personas'][0])
        check(where, f'{row}, direct estimate', direct, new[m]['direct'][0])
        ci(where, f'{row}, direct minus personas', (difference, low, high), new[m]['direct_minus_personas'])
    where = 'Sec. 3, App. D'
    check(where, 'models whose advantage persists on the outcomes never asked before (interval below zero, of four)', 4,
          sum(new[m]['direct_minus_personas'][2] < 0 for m in M4), 0)
    check(where, 'models with lower mean error for direct estimates, interval excluding zero (of six)', 6,
          sum(v['direct_minus_personas'][2] < 0 for v in every.values()), 0)

    where = 'App. D'
    closer = [every[m]['outcomes_direct_closer'] for m in M4]
    what = 'outcomes on which direct estimates are more accurate'
    check(where, f'{what}, lowest of four models (of 26)', 21, min(closer), 0)
    check(where, f'{what}, highest of four models (of 26)', 26, max(closer), 0)
    for m in ('sonnet', 'opus'):
        check(where, f'{what}, {LABEL[m]} (of ten)', 9, every[m]['outcomes_direct_closer'], 0)
    usable = [every[m]['persona_fits_usable'] for m in M4]
    what = 'persona regressions in which the event and all five predictors vary'
    check(where, f'{what}, lowest of four models (of 26)', 4, min(usable), 0)
    check(where, f'{what}, highest of four models (of 26)', 15, max(usable), 0)
