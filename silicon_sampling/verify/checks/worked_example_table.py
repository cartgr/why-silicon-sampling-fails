"""The worked example for all six commercial models (Table 24 of the built paper) and the
appendix paragraph before it ("The Example of Figure 1 for Every Model"). The numbers of Figure 1 and of the
introduction are checked separately."""
from decimal import ROUND_HALF_UP, Decimal

M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
# model: share who evacuate (direct estimate, personas), relationship (direct estimate, personas; None is printed
# "none"), then the personas' top-answer share and number of distinct answers within groups
TABLE = {'luna': (.64, 1.00, .29, None, .79, 2.9), 'sol': (.62, 1.00, .22, None, .56, 2.9),
         'astra': (.59, 1.00, .36, None, .80, 2.2), 'haiku': (.79, .98, .28, .21, .97, 1.8),
         'sonnet': (.57, .98, .37, .79, .91, 1.8), 'opus': (.47, .80, .32, .96, .79, 2.4)}


def half_up(share, decimals):
    """A share of 200 personas can end exactly on a half (195 of 200 is .975). The paper rounds it up."""
    return float(Decimal(repr(share)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def run(check, ci, J, C):
    d = J('worked_example', 'example.json')
    q = d['questions'][d['choice']['chosen']]
    real = q['REAL']
    check('App. D', 'questions whose text concerns worry, risk or safety', 14, d['pool_size'], 0)
    check('App. D', 'the chosen question has the strongest relationship among them (rank)', 1, q['rank_on_T'], 0)
    stated = [q['models'][m]['ASKED']['rate_yes_implied_overall'] for m in M6]
    check('App. D', 'direct estimates, lowest share who evacuated (percent)', 47, 100 * min(stated), 0)
    check('App. D', 'direct estimates, highest share who evacuated (percent)', 79, 100 * max(stated), 0)
    check('App. D', 'real respondents, share who evacuated (percent)', 63, 100 * real['rate_yes_all_valid_outcome'], 0)
    check('App. D', 'direct estimates give a positive share to all five answers (1 = yes)', 1,
          all(min(q['models'][m]['ASKED']['shares']) > 0 for m in M6), 0)
    evac = sorted(q['models'][m]['PERSONAS']['rate_yes_all_valid_outcome'] for m in M6)
    check('App. D', 'personas, fifth-lowest of six shares who evacuate is at least 97 percent (1 = yes)', 1,
          evac[1] >= .97, 0)
    everyone = [m for m in M6 if q['models'][m]['PERSONAS']['rate_yes_all_valid_outcome'] == 1]
    check('App. D', 'all personas evacuate for Luna, Sol and Astra only (1 = yes)', 1,
          everyone == ['luna', 'sol', 'astra'], 0)
    check('App. D', 'Opus personas, share who evacuate (four fifths)', .8,
          q['models']['opus']['PERSONAS']['rate_yes_all_valid_outcome'], 1)

    check('Table 24', 'real respondents, share who evacuate', .63, real['rate_yes_all_valid_outcome'], 2)
    check('Table 24', 'real respondents, relationship', .42, real['V'], 2)
    own = real['cell_means_own_cells']
    check('Table 24', 'real respondents, top-answer share within groups', .34, own['top_share'], 2)
    check('Table 24', 'real respondents, distinct answers within groups', 5.0, own['n_distinct'])
    for m, (ds, ps, dv, pv, top, distinct) in TABLE.items():
        a, p = q['models'][m]['ASKED'], q['models'][m]['PERSONAS']
        check('Table 24', f'{m}, direct estimate, share who evacuate', ds, a['rate_yes_implied_overall'], 2)
        check('Table 24', f'{m}, personas, share who evacuate (a half rounds up)', ps,
              half_up(p['rate_yes_all_valid_outcome'], 2), 2)
        check('Table 24', f'{m}, direct estimate, relationship', dv, a['V'], 2)
        if pv is None:
            check('Table 24', f'{m}, personas, no relationship can be computed (1 = yes)', 1, p['V'] is None, 0)
        else:
            check('Table 24', f'{m}, personas, relationship', pv, p['V'], 2)
        own = p['cell_means_own_cells']
        check('Table 24', f'{m}, personas, top-answer share within groups', top, own['top_share'], 2)
        check('Table 24', f'{m}, personas, distinct answers within groups', distinct, own['n_distinct'])
