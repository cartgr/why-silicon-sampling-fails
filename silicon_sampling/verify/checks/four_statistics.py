"""The table of rank correlations in "Rankings, Signs and Sizes" (Table 8 of the built paper)
and the counts of survey-model comparisons that direct estimates win ("How often do direct estimates win?")."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LABEL = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus',
         'qwen3b': 'Qwen 3B', 'qwen7b': 'Qwen 7B', 'qwen14b': 'Qwen 14B'}
STATISTICS = ('relationships', 'regression', 'groups')
# model: estimate: (value, lower bound, upper bound) for relationships, regression effects, group differences
TABLE = {
    'luna': {'direct': ((.33, .22, .45), (.47, .34, .59), (.16, -.13, .46)),
             'personas': ((.18, .08, .30), (.08, -.04, .19), (.33, -.01, .59))},
    'sol': {'direct': ((.43, .33, .55), (.45, .33, .58), (.48, .17, .69)),
            'personas': ((.14, .05, .26), (.14, .00, .28), (.42, .20, .60))},
    'astra': {'direct': ((.48, .38, .60), (.51, .39, .62), (.50, .24, .69)),
              'personas': ((.16, .06, .28), (.18, .06, .31), (.48, .30, .62))},
    'haiku': {'direct': ((.28, .18, .39), (.17, .00, .34), (.24, -.01, .47)),
              'personas': ((.21, .11, .34), (.15, .02, .29), (.30, -.02, .54))},
    'sonnet': {'direct': ((.43, .32, .56), (.41, .26, .56), (.43, .16, .67)),
               'personas': ((.23, .12, .35), (.05, -.05, .16), (.50, .29, .65))},
    'opus': {'direct': ((.49, .39, .60), (.53, .39, .66), (.52, .26, .72)),
             'personas': ((.23, .13, .35), (.20, .12, .28), (.55, .37, .67))},
    'qwen3b': {'direct': ((.05, -.03, .13), (-.05, -.23, .14), (-.06, -.14, .06)),
               'personas': ((.13, .03, .24), (.07, -.09, .23), (.02, -.21, .24))},
    'qwen7b': {'direct': ((.00, -.07, .08), (-.08, -.17, .03), (.14, -.04, .31)),
               'personas': ((.13, .02, .26), (.16, -.01, .33), (.14, -.05, .36))},
    'qwen14b': {'direct': ((.11, .03, .20), (.15, -.00, .32), (.13, -.13, .35)),
                'personas': ((.18, .08, .29), (.23, .09, .38), (.33, .12, .51))},
}
# Table 7, block "Original ten surveys", the two statistics whose intervals the caption takes from Table 8:
# (statistic, model): direct, personas, each (value, lower, upper)
ORIGINAL_TEN = {
    ('relationships', 'luna'): ((.33, .22, .45), (.18, .08, .30)),
    ('relationships', 'haiku'): ((.28, .18, .39), (.21, .11, .34)),
    ('groups', 'luna'): ((.16, -.13, .46), (.33, -.01, .59)),
    ('groups', 'haiku'): ((.24, -.01, .47), (.30, -.02, .54)),
}


def run(check, ci, J, C):
    commercial = J('four_statistics', 'accuracy.json')
    rows = {**commercial, **J('four_statistics', 'accuracy_open_models.json')}
    for model, estimates in TABLE.items():
        for estimate, cells in estimates.items():
            for statistic, paper in zip(STATISTICS, cells):
                v = rows[model][estimate][statistic]
                ci('Table 8', f'{LABEL[model]}, {estimate}, {statistic}, rank correlation', paper,
                   (v['est'], v['lo'], v['hi']), 2)

    def wins(statistic, lower_is_better=False):
        n = 0
        for model in M6:
            d, p = (commercial[model][e][statistic]['per_survey'] for e in ('direct', 'personas'))
            n += sum((d[s] < p[s]) if lower_is_better else (d[s] > p[s]) for s in d)
        return n

    where = 'App., How often do direct estimates win?'
    check(where, 'comparisons with lower answer-share error for direct estimates (of 60)', 60, wins('shares', True), 0)
    check(where, 'comparisons with relationships ranked better by direct estimates', 55, wins('relationships'), 0)
    check(where, 'comparisons with regression effects ranked better by direct estimates', 52, wins('regression'), 0)
    check(where, 'comparisons with group differences ranked better by direct estimates', 34, wins('groups'), 0)
    for (statistic, model), cells in ORIGINAL_TEN.items():
        for estimate, paper in zip(('direct', 'personas'), cells):
            v = commercial[model][estimate][statistic]
            ci('Table 7, original ten surveys', f'{LABEL[model]}, {estimate}, {statistic}, rank correlation', paper,
               (v['est'], v['lo'], v['hi']), 2)
