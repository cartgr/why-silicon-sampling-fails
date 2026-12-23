"""The paragraph "Do separate requests agree?" of the appendix (between Tables 11 and 12 of the
built paper): how far the answer shares of an outcome implied by separate direct estimates lie from their average and
from the real shares."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')


def run(check, ci, J, C):
    rows = {r['model']: r for r in C('direct_estimate_agreement', 'agreement.csv')}
    where = 'App. D, Do separate requests agree?'
    pairs = J('item_counts', 'item_counts.json')['pairs']['all_total']
    check(where, 'questions paired with each outcome, mean over the 48 outcomes (about 120)', 120,
          pairs / int(rows['luna']['n_outcomes']), 0)
    spread = [float(rows[m]['disp_model']) for m in M6]
    check(where, 'mean total variation distance from the average, lowest of six models', .03, min(spread), 2)
    check(where, 'mean total variation distance from the average, highest of six models', .08, max(spread), 2)
    real = [float(rows[m]['tv_to_500']) for m in M6]
    check(where, 'mean total variation distance from the real shares, lowest of six models', .11, min(real), 2)
    check(where, 'mean total variation distance from the real shares, highest of six models', .21, max(real), 2)
    for family in (M6[:3], M6[3:]):
        ordered = [float(rows[m]['disp_model']) for m in family]
        check(where, f'estimates agree more closely the larger the model, {family[0]} to {family[2]} (1 = yes)', 1,
              ordered == sorted(ordered, reverse=True), 0)
