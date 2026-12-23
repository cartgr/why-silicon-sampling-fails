"""What the appendix says about how the table of errors and equivalent sample sizes was built
(Table 3 of the built paper, which figures.py generates): the sizes of real samples tested, where each curve starts,
the items both methods can be scored on, and the equivalent sample sizes without the small-sample correction."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
STARTS = (('shares', 'answer shares', 3), ('relationships', 'relationships', 50),
          ('regression', 'regression effects', 40), ('groups', 'group differences', 15))


def run(check, ci, J, C):
    rows = {(r['task'], r['model'], r['route']): r for r in C('equivalent_sample_sizes', 'results.csv')}
    usable = J('equivalent_sample_sizes', 'eligibility.json')
    sizes = usable['grid']
    where = 'App. C, Equivalent sample size'
    check(where, 'sizes of real samples tested', 26, len(sizes), 0)
    check(where, 'smallest size tested', 1, min(sizes), 0)
    check(where, 'largest size tested', 650, max(sizes), 0)
    for task, name, start in STARTS:
        starts = {float(rows[task, m, route]['minimum']) for m in M6 for route in ('direct', 'personas')}
        check(where, f'{name}, smallest usable sample size, lowest over models and methods', start, min(starts), 0)
        check(where, f'{name}, smallest usable sample size, highest over models and methods', start, max(starts), 0)
        share = usable['usable'][task]
        first = next(n for k, n in enumerate(sizes) if min(share[k:]) >= .95)
        check(where, f'{name}, smallest size with 95 percent of measurements usable there and at every larger size',
              start, first, 0)
    for route, low, high in (('direct', 137, 228), ('personas', 70, 103)):
        plain = [float(rows['uncorrected', m, route]['equivalent']) for m in M6]
        what = f'equivalent sample size for relationships without the small-sample correction, {route}'
        check(where, f'{what}, lowest of six models', low, min(plain), 0)
        check(where, f'{what}, highest of six models', high, max(plain), 0)

    where = 'App. C, Relationships'
    pairs = [int(rows['relationships', m, 'direct']['count']) for m in M6]
    check(where, 'pairs with strengths defined for both methods, fewest by model', 3118, min(pairs), 0)
    check(where, 'pairs with strengths defined for both methods, most by model', 4743, max(pairs), 0)
    where = 'App. C, Differences between groups'
    groups = rows['groups', 'luna', 'direct']
    check(where, 'group differences available to both methods', 139, groups['count'], 0)
    check(where, 'group differences in all', 144, groups['total'], 0)
