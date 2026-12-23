"""Numbers of the main comparison that numbers.py does not check yet: what the text says about
Figure 2 (errors by model size) and the paragraphs "When a statistic is undefined" and "How accurate are the
baselines?" of the appendix section "The Main Comparison in Full" (around Tables 4 and 5 of the built paper)."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')


def run(check, ci, J, C):
    rows = [r for r in C('main_comparison', 'analysis1.csv') if r['survey'] == 'ALL']
    table = {(r['variant'], r['statistic'], r['population'], r['model']): r for r in rows}

    def error(variant, statistic, population, model=''):
        return float(table[variant, statistic, population, model]['error'])

    items = J('main_comparison', 'results.json')['analysis1']

    # Figure 2 and the sentence on it in Sec. 3: smallest and largest model of each family, regression effects
    where = 'Sec. 3, Figure 2'
    for small, large in (('luna', 'astra'), ('haiku', 'opus')):
        check(where, f'direct estimates of {large} have a smaller regression error than those of {small} (1 = yes)', 1,
              error('zero', 'regression', 'D', large) < error('zero', 'regression', 'D', small), 0)
        check(where, f'personas of {large} have no smaller regression error than those of {small} (1 = yes)', 1,
              error('zero', 'regression', 'P', large) >= error('zero', 'regression', 'P', small), 0)

    # Items of the comparison, and the items left when every population must yield an estimate
    where = 'App. D, When a statistic is undefined'
    check('App. D, Scoring', 'outcomes in the main comparison', 48, items['zero|regression|n_items'][0], 0)
    check(where, 'pairs for which every population yields an estimate', 1129, items['drop|relationships|n_items'][0], 0)
    check(where, 'outcomes for which every population yields an estimate', 4, items['drop|regression|n_items'][0], 0)
    on_four = (('R', '', 'real sample of 200', 11.8), ('D', 'MEAN', 'direct estimates', 15.9),
               ('C', 'MEAN', 'corrected personas', 19.6), ('FX', '', 'best-guess population', 21.5),
               ('S', '', 'shuffled real sample', 21.7), ('ZERO', '', 'no-relationship baseline', 23.1),
               ('P', 'MEAN', 'uncorrected personas', 29.4))
    for population, model, name, paper in on_four:
        check(where, f'regression error on these four outcomes, {name}', paper,
              error('drop', 'regression', population, model))
    order = [error('drop', 'regression', population, model) for population, model, _, _ in on_four]
    check(where, 'the seven errors on these four outcomes rise in the order the text lists them (1 = yes)', 1,
          order == sorted(order), 0)
    excluded = {r['model']: float(r['value']) for r in C('main_comparison', 'analysis3.csv')
                if r['survey'] == 'ALL' and r['population'] == 'P' and r['measure'] == 'mae_excl_rank_or_constant'}
    what = 'persona error with failed regressions excluded'
    check(where, f'{what}, lowest of six models', 33.7, min(excluded[m] for m in M6))
    check(where, f'{what}, highest of six models', 60.4, max(excluded[m] for m in M6))

    # The baselines
    where = 'App. D, How accurate are the baselines?'
    zero = table['zero', 'regression', 'ZERO', '']
    ci(where, 'real respondents matching the no-relationship baseline on regression effects', (104, 76, 155),
       (float(zero['equivalent']), float(zero['eq_lo']), float(zero['eq_hi'])), 0)
    no_difference = 100 * error('drop', 'groups', 'ZERO')
    check(where, 'error of predicting no difference between groups (points)', 6.2, no_difference)
    check(where, 'group comparisons behind that error', 139, items['drop|groups|n_items'][0], 0)
    gain = [no_difference - 100 * error('drop', 'groups', 'D', m) for m in ('sol', 'astra', 'sonnet', 'opus')]
    check(where, 'reduction of that error by direct estimates, smallest of Sol, Astra, Sonnet and Opus', 1.1, min(gain))
    check(where, 'reduction of that error by direct estimates, largest of Sol, Astra, Sonnet and Opus', 1.8, max(gain))
    check(where, 'models whose personas have a smaller group-difference error than the baseline (count)', 0,
          sum(100 * error('drop', 'groups', 'P', m) < no_difference for m in M6), 0)
    # Ten real answers added to each profile: answer-share error on the questions the personas still had to answer.
    for model, label, paper in (('luna', 'Luna', .046), ('haiku', 'Haiku', .030)):
        check('App. D, Adding real answers to profiles', f'{label}: fall in answer-share error on the remaining questions',
              paper, error('drop', 'shares', 'Z0_other', model) - error('drop', 'shares', 'ZA_other', model), 3)
