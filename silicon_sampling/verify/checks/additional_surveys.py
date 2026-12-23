"""The table "Accuracy on 24 additional surveys and the original ten" (Table 7 of the built
paper) and the counts of surveys in the paragraph before it.

The stored score of answer shares is one minus the total variation distance, so the printed error is one minus the
stored value and its interval is reversed. For relationships and group differences on the original ten surveys the
table repeats the values and intervals of the table of rank correlations (Table 8). Those 24 numbers are checked with
that table and are not repeated here."""
LABEL = {'luna': 'Luna', 'haiku': 'Haiku'}
STATISTIC = {'U1': 'answer shares, total variation distance', 'U3': 'relationships, rank correlation',
             'U2': 'group differences, rank correlation'}
# (statistic, model): direct, personas, each (value, lower bound, upper bound) as printed
ADDITIONAL_24 = {
    ('U1', 'luna'): ((.14, .12, .15), (.43, .35, .46)),
    ('U1', 'haiku'): ((.16, .15, .17), (.37, .29, .40)),
    ('U3', 'luna'): ((.38, .29, .45), (.21, .12, .29)),
    ('U3', 'haiku'): ((.30, .21, .38), (.22, .14, .35)),
    ('U2', 'luna'): ((.34, .15, .61), (.30, .16, .49)),
    ('U2', 'haiku'): ((.19, -.00, .44), (.31, .06, .61)),
}
# The original ten: answer shares only (see above for the other two statistics).
ORIGINAL_10 = {
    ('U1', 'luna'): ((.14, .12, .17), (.45, .36, .53)),
    ('U1', 'haiku'): ((.18, .15, .20), (.42, .32, .51)),
}


def run(check, ci, J, C):
    def printed(statistic, cell):
        """The stored score and its interval in the form the table prints."""
        value, (low, high) = cell['value'], cell['value_interval']
        return (1 - value, 1 - high, 1 - low) if statistic == 'U1' else (value, low, high)

    for where, file, table in (('Table 7, 24 additional surveys', 'additional_24.json', ADDITIONAL_24),
                               ('Table 7, original ten surveys', 'original_10.json', ORIGINAL_10)):
        scores = J('additional_surveys', file)['use_cases']
        for (statistic, model), cells in table.items():
            for estimate, paper in zip(('direct', 'personas'), cells):
                ci(where, f'{LABEL[model]}, {estimate}, {STATISTIC[statistic]}', paper,
                   printed(statistic, scores[statistic][f'{estimate}|{model}']), 2)

    more = J('additional_surveys', 'additional_24.json')
    where = 'App. D, Another 24 surveys'
    check(where, 'additional surveys', 24, len(more['surveys']), 0)
    better = more['direct_vs_personas']
    for model in ('luna', 'haiku'):
        check(where, f'{LABEL[model]}, surveys with answer shares more accurate when asked directly (all 24)', 24,
              better[f'U1|{model}']['surveys_direct_better'], 0)
    check(where, 'Luna, surveys with relationships ranked more accurately by direct estimates', 22,
          better['U3|luna']['surveys_direct_better'], 0)
    check(where, 'Haiku, surveys with relationships ranked more accurately by direct estimates', 17,
          better['U3|haiku']['surveys_direct_better'], 0)
    waves = sum(name.startswith('ou_') for name in more['surveys'])
    check(where, 'additional surveys that are waves of the weather surveys', 18, waves, 0)
