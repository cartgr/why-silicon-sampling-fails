"""The table of strength errors and correct signs in "Rankings, Signs and Sizes" (Table 9 of the
built paper) and the slopes of the paragraph "Magnitudes" that follows it."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LABEL = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus',
         'qwen3b': 'Qwen 3B', 'qwen7b': 'Qwen 7B', 'qwen14b': 'Qwen 14B'}
# Columns of the table: (measure in the result file, what it is, decimals printed)
COLUMNS = (('R1_mae_V', 'relationship strength, mean absolute error', 3),
           ('R3_sign_accuracy_rho', 'relationships, share with correct sign', 2),
           ('E2_sign_accuracy_effects_stored', 'regression effects, share with correct sign', 2),
           ('G2_sign_accuracy_gap', 'group differences, share with correct sign', 2))
# model: (direct, personas) for each of the four columns, as printed
TABLE = {
    'luna': ((.068, .110), (.86, .57), (.95, .30), (.58, .57)),
    'sol': ((.059, .124), (.90, .49), (.98, .35), (.77, .55)),
    'astra': ((.056, .133), (.91, .58), (.99, .37), (.77, .67)),
    'haiku': ((.078, .121), (.77, .72), (.81, .61), (.62, .73)),
    'sonnet': ((.061, .134), (.88, .74), (.98, .47), (.77, .76)),
    'opus': ((.057, .153), (.90, .78), (.99, .60), (.79, .88)),
    'qwen3b': ((.163, .128), (.46, .68), (.81, .78), (.23, .53)),
    'qwen7b': ((.161, .121), (.62, .70), (.78, .59), (.57, .53)),
    'qwen14b': ((.102, .118), (.75, .75), (.83, .72), (.51, .65)),
}


def run(check, ci, J, C):
    rows = C('magnitudes_and_signs', 'table_magnitudes.csv') + C('magnitudes_and_signs', 'direct_group_differences.csv')
    value = {(r['measure'], r['model'], r['route']): float(r['value']) for r in rows}
    for model, cells in TABLE.items():
        for (measure, what, nd), (direct, personas) in zip(COLUMNS, cells):
            check('Table 9', f'{LABEL[model]}, direct, {what}', direct, value[measure, model, 'direct'], nd)
            check('Table 9', f'{LABEL[model]}, personas, {what}', personas, value[measure, model, 'personas'], nd)

    # Slopes of the estimates on the real values, through the origin. Below one means magnitudes are understated.
    where = 'App. D, Magnitudes'
    ranges = (('R2_slope_V', 'relationship strength', .58, .88), ('E3_slope_effects', 'regression effects', .20, .59),
              ('G3_slope_gap', 'group differences', .14, .30))
    for measure, what, low, high in ranges:
        slopes = [value[measure, m, 'direct'] for m in M6]
        check(where, f'slope of direct estimates, {what}, lowest of six models', low, min(slopes), 2)
        check(where, f'slope of direct estimates, {what}, highest of six models', high, max(slopes), 2)
    below = sum(value[measure, m, 'direct'] < 1 for measure, *_ in ranges for m in M6)
    check(where, 'slopes of direct estimates below one (of 18: three statistics, six models)', 18, below, 0)
    real = J('magnitudes_and_signs', 'real_sample_slopes.json')
    check(where, 'size of the real sample for the reference slopes', 650, real['sample_size'], 0)
    for (measure, what, _, _), v in zip(ranges, (.83, .81, .62)):
        check(where, f'slope of a real sample of 650, {what}', v, real['slopes'][measure], 2)
