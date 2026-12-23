"""The worked example of the introduction: the numbers printed in Figure 1, in its caption and in
the paragraph that describes it. The figure itself is rebuilt by figures.py. The table of the same example for all six
models (Table 24) and the appendix paragraph before it are checked separately."""


def run(check, ci, J, C):
    d = J('worked_example', 'example.json')
    q = d['questions'][d['choice']['chosen']]
    real = q['REAL']
    check('Sec. 1', 'share who evacuated among those who thought flooding extremely likely (percent)', 88,
          100 * real['by_answer'][0]['rate_yes'], 0)
    check('Sec. 1', 'share who evacuated among those who thought flooding extremely unlikely (percent)', 26,
          100 * real['by_answer'][4]['rate_yes'], 0)
    astra = q['models']['astra']['PERSONAS']
    check('Sec. 1, Figure 1', 'Astra personas, share giving the most common answer about flooding (four-fifths)', .8,
          max(astra['shares']), 1)
    check('Sec. 1, Figure 1', 'Astra personas, share who evacuate', 1.00, astra['rate_yes_all_valid_outcome'], 2)
    check('Figure 1', 'Astra personas with an answer on evacuation (all 200)', 200, astra['n_valid_outcome'], 0)
    asked = q['models']['astra']['ASKED']
    check('Figure 1', 'real respondents, share who evacuated, printed in the panel (percent)', 63,
          100 * real['rate_yes_all_valid_outcome'], 0)
    check('Figure 1', 'Astra asked directly, share who evacuated, printed in the panel (percent)', 59,
          100 * asked['rate_yes_implied_overall'], 0)
    check('Figure 1', 'Astra personas, share who evacuated, printed in the panel (percent)', 100,
          100 * astra['rate_yes_all_valid_outcome'], 0)
    rates = asked['rate_yes']
    check('Sec. 1', 'Astra asked directly: evacuation declines from each level of risk to the next (1 = yes)', 1,
          all(a > b for a, b in zip(rates, rates[1:])), 0)
