"""Level 1, numbers. Check the numbers stated in the paper against the summary results in results/.

Every check recomputes a number from a stored summary file, rounds it as the paper does and compares it with the value
printed in the paper. The report names the place in the paper and the quantity for each number."""
import csv
import json
from pathlib import Path

from .. import paths

M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')


def main(results=None, report=None):
    """Run every check. Returns 0 if all pass and 1 otherwise."""
    R = Path(results or paths.RESULTS)
    report = Path(report or paths.OUTPUT / 'numbers_report.md')
    rows, fails = [], 0

    def J(*p):
        return json.loads(R.joinpath(*p).read_text())

    def C(*p):
        with R.joinpath(*p).open() as f:
            return list(csv.DictReader(f))

    def check(where, what, paper, value, nd=1):
        """paper: the number as printed. value: the recomputed number. nd: decimals the paper prints."""
        nonlocal fails
        ok = abs(round(float(value), nd) - float(paper)) < 0.5 * 10 ** (-nd) + 1e-12
        fails += not ok
        rows.append((where, what, paper, f'{float(value):.{nd + 2}f}', 'ok' if ok else 'MISMATCH'))


    # ---------------------------------------------------------------- main comparison (main_comparison)
    A1 = {(r['statistic'], r['population'], r['model']): float(r['error']) for r in C('main_comparison', 'analysis1.csv')
          if r['variant'] == 'zero' and r['survey'] == 'ALL'}
    reg = lambda pop, m='': A1[('regression', pop, m)]
    rel = lambda pop, m='': A1[('relationships', pop, m)]
    for where in ('Abstract, Sec. 1, Sec. 3, Table 1 row 1',):
        check(where, 'regression error, 200 personas, mean of six models', 32.2, reg('P', 'MEAN'))
        check(where, 'regression error, no-relationship baseline', 18.5, reg('ZERO'))
        check(where, 'regression error, direct estimates, mean of six models', 12.5, reg('D', 'MEAN'))
        check(where, 'regression error, real sample of 200', 13.9, reg('R'))
    gaps = [reg('P', m) - reg('ZERO') for m in M6]
    check('Sec. 3', 'smallest gap of personas over the baseline (rounded to points)', 10, min(gaps), 0)
    check('Sec. 3', 'largest gap of personas over the baseline (rounded to points)', 17, max(gaps), 0)
    check('Sec. 3', 'relationship strength error, personas', .130, rel('P', 'MEAN'), 3)
    check('Sec. 3', 'relationship strength error, baseline', .116, rel('ZERO'), 3)
    check('Sec. 3', 'relationship strength error, real sample', .067, rel('R'), 3)
    check('Sec. 3', 'relationship strength error, direct estimates', .063, rel('D', 'MEAN'), 3)
    check('Sec. 4.2, Table 21', 'regression error, corrected personas', 17.3, reg('C', 'MEAN'))
    check('Table 21', 'relationship strength error, corrected personas', .091, rel('C', 'MEAN'), 3)
    check('Table 21', 'regression error, 200 personas, Luna and Haiku', 31.2, (reg('P', 'luna') + reg('P', 'haiku')) / 2)
    check('Table 21', 'regression error, 2,000 personas, Luna and Haiku', 29.0, reg('P2000', 'MEAN'))
    check('Sec. 6, Table 21', 'regression error, personas of other respondents', 32.0, reg('Z0', 'MEAN'))
    check('Sec. 6, Table 21', 'regression error, with ten real answers', 28.5, reg('ZA', 'MEAN'))
    check('Table 21', 'relationship error, 200 personas, Luna and Haiku', .116, (rel('P', 'luna') + rel('P', 'haiku')) / 2, 3)
    check('Table 21', 'relationship error, 2,000 personas', .105, rel('P2000', 'MEAN'), 3)
    check('Table 21', 'relationship error, other respondents', .119, rel('Z0', 'MEAN'), 3)
    check('Table 21', 'relationship error, with ten real answers', .117, rel('ZA', 'MEAN'), 3)
    check('Sec. 4.2, Table 21', 'regression error, shuffled real sample', 19.3, reg('S'))
    check('Table 21', 'relationship error, shuffled real sample', .107, rel('S'), 3)
    check('Sec. 4.2, Table 21', 'regression error, best-guess population', 22.2, reg('FX'))
    check('Table 21', 'relationship error, best-guess population', .106, rel('FX'), 3)
    check('App. D', 'lowest persona regression error by model', 28.9, min(reg('P', m) for m in M6))
    check('App. D', 'highest persona regression error by model', 35.3, max(reg('P', m) for m in M6))

    # ---------------------------------------------------------------- paired differences and effect sizes (covariance_parts)
    PA = J('covariance_parts', 'partA.json')
    a1, a2 = PA['A1']['regression'], PA['A2']
    a1v = PA['A1']['relationships']


    def ci(where, what, paper, v, nd=1):
        for p, x, lab in zip(paper, v, ('', ', lower bound', ', upper bound')):
            check(where, what + lab, p, x, nd)


    ci('Sec. 3, App. D', "Haiku's direct estimate minus baseline", (-2.1,), a1['direct_haiku_minus_zero'][:1])
    check('Sec. 3', 'interval for Haiku includes zero (upper bound above zero)', 1, float(a1['direct_haiku_minus_zero'][2] > 0), 0)
    for m in M6:
        check('Sec. 3', f'surveys on which the direct estimate of {m} beats the baseline', 8 if m == 'haiku' else 10, a1[f'direct_{m}_surveys_below_zero'], 0)
    check('App. D', 'most surveys on which any model\'s personas beat the baseline', 1, max(a1[f'personas_{m}_surveys_below_zero'] for m in M6), 0)
    ci('Table 5', 'direct estimates minus baseline', (-6.0, -7.7, -4.3), a1['direct_MEAN6_minus_zero'])
    ci('Table 5', 'personas minus baseline', (13.7, 11.0, 17.3), a1['personas_MEAN6_minus_zero'])
    ci('Table 5, Sec. 4.2', 'corrected personas minus baseline', (-1.2, -2.3, 0.0), a1['corrected_MEAN6_minus_zero'])
    ci('Table 5', 'shuffled real sample minus baseline', (.8, -.4, 2.1), a1['shuffled_minus_zero'])
    ci('Table 5, Sec. 4.2', 'best-guess population minus baseline', (3.7, .6, 7.3), a1['bestguess_minus_zero'])
    ci('Table 5', 'relationship strength, personas minus baseline', (.014, -.011, .034), a1v['personas_MEAN6_minus_zero'], 3)
    ci('Table 5', 'relationship strength, corrected minus baseline', (-.025, -.056, -.004), a1v['corrected_MEAN6_minus_zero'], 3)
    ci('Table 5', 'relationship strength, shuffled minus baseline', (-.009, -.019, .002), a1v['shuffled_minus_zero'], 3)
    ci('App. D', 'direct estimates minus real sample', (-1.5, -3.4, .3), a1['direct_MEAN6_minus_real200'])
    ci('App. D', 'corrected personas minus real sample', (3.4, 1.3, 5.5), a1['corrected_MEAN6_minus_real200'])
    ci('App. D', 'baseline error with interval', (18.5, 16.4, 20.7), a1['zero'])
    check('Sec. 1, Sec. 4.2, Fig. 3', 'share of persona effects exactly zero (percent)', 41, 100 * a2['personas_pooled6']['share_exactly_zero'][0], 0)
    ci('Sec. 1, Sec. 4.2, App. D', 'size of nonzero persona effects relative to real', (2.4, 2.0, 2.9), a2['personas_pooled6']['nonzero_ratio'])
    check('Sec. 4.2', 'share of real-sample effects exactly zero is below 1 percent', 0, 100 * a2['real200']['share_exactly_zero'][0], 0)
    check('Sec. 4.2', 'size of nonzero real-sample effects relative to real', 1.15, a2['real200']['nonzero_ratio'][0], 2)
    check('Sec. 4.2, App. D', 'share of best-guess effects exactly zero (percent)', 53, 100 * a2['bestguess']['share_exactly_zero'][0], 0)
    ci('Sec. 4.2, App. D', 'size of nonzero best-guess effects relative to real', (1.25, .92, 1.80), a2['bestguess']['nonzero_ratio'], 2)
    z = [100 * a2[f'personas_{m}']['share_exactly_zero'][0] for m in M6]
    check('App. D', 'lowest share of zero effects by model (percent)', 24, min(z), 0)
    check('App. D', 'highest share of zero effects by model (percent)', 57, max(z), 0)
    check('App. D', 'nonzero persona effects of 50 points or more (percent)', 29, 100 * a2['personas_pooled6']['nonzero_share_abs_ge_50'][0], 0)
    check('App. D', 'nonzero real-sample effects of 50 points or more (percent)', 7, 100 * a2['real200']['nonzero_share_abs_ge_50'][0], 0)
    check('App. D', 'held-out effects of 50 points or more (percent)', 3, 100 * a2['real200']['real_share_abs_ge_50_all'][0], 0)
    check('App. D', 'share of corrected effects exactly zero', 0, a2['corrected_pooled6']['share_exactly_zero'][0], 2)
    cr = [a2[f'corrected_{m}']['nonzero_ratio'][0] for m in M6]
    check('App. D', 'smallest corrected effect size relative to real', .62, min(cr), 2)
    check('App. D', 'largest corrected effect size relative to real', .82, max(cr), 2)

    # ---------------------------------------------------------------- covariance within and between profiles
    W = J('covariance_parts', 'results.json')
    ci('Sec. 4.2, App. D', 'within-profile share, eight groups', (.93, .92, .95), W['B2']['eight_groups']['within_share_slope'][:3], 2)
    ci('Sec. 4.2, App. D', 'within-profile share, ridge regression on the facts', (.90, .86, .94), W['B2']['crossfit']['within_share_slope'][:3], 2)
    check('App. D', 'within-profile share, least squares on its own sample', .79, W['B2']['insample']['within_share_slope'][0], 2)
    ci('Abstract, Sec. 4.2, App. D', 'within-profile share, exact profiles', (.75, .71, .79), W['B1']['luna']['real_within_share_slope'][:3], 2)
    check('App. D', 'pairs in the within-profile share, eight groups', 5507, W['B2']['eight_groups']['within_share_slope'][4], 0)
    check('App. D', 'pairs in the within-profile share, ridge regression', 5507, W['B2']['crossfit']['within_share_slope'][4], 0)
    check('App. D', 'pairs in the within-profile share, exact profiles', 1917, W['B1']['luna']['real_within_share_slope'][4], 0)
    check('App. D', 'surveys in the within-profile share, exact profiles', 4, W['B1']['luna']['real_within_share_slope'][3], 0)
    check('Sec. 4.2, App. D', 'Luna personas, share of real within-profile covariance', .02, W['B1']['luna']['persona_within_on_real'][0], 2)
    check('Sec. 4.2, App. D', 'Haiku personas, share of real within-profile covariance', .03, W['B1']['haiku']['persona_within_on_real'][0], 2)
    btw = [1 - W['B3'][f'personas_{m}_crossfit']['within_share_slope'][0] for m in M6]
    check('Sec. 4.2', "between-profile share of the personas' own covariance, mean of six (percent)", 57, 100 * sum(btw) / 6, 0)
    check('App. D', 'lowest between-profile share among personas', .39, min(btw), 2)
    check('App. D', 'highest between-profile share among personas', .72, max(btw), 2)
    check('Sec. 4.2, App. D', 'between-profile share in real samples of 200', .06, 1 - W['B3']['real200_crossfit']['within_share_slope'][0], 2)
    check('App. D', 'between-profile share, 2,000 Luna personas', .60, 1 - W['B3']['p2000_luna_crossfit']['within_share_slope'][0], 2)
    check('App. D', 'between-profile share, 2,000 Haiku personas', .74, 1 - W['B3']['p2000_haiku_crossfit']['within_share_slope'][0], 2)
    S2 = {(r['scale'], r['population']): float(r['slope']) for r in C('main_comparison', 'analysis2.csv')
          if r['analysis'] == 'eight groups' and r['part'] == 'within' and r['survey'] == 'ALL'}
    check('Sec. 4.2', 'real sample, share of within-group covariance reproduced (percent)', 88, 100 * S2[('raw', 'R')], 0)
    check('Sec. 4.2', 'best-guess population, share reproduced (percent)', 10, 100 * S2[('raw', 'FX')], 0)
    check('Sec. 4.2', 'personas, share reproduced, mean of six (percent)', 7, 100 * sum(S2[('raw', f'P|{m}')] for m in M6) / 6, 0)
    # Standardised comparison: each covariance divided by the standard deviations of its own population (covariance_standardised)
    OS = J('covariance_standardised', 'results.json')
    own = {k: v['within'][0] for k, v in OS['slopes']['own_zero'].items()}
    st = [100 * own[f'P|{m}'] for m in M6]
    check('Sec. 4.2', 'personas, standardised share reproduced, lowest (percent)', 45, min(st), 0)
    check('Sec. 4.2', 'personas, standardised share reproduced, highest (percent)', 77, max(st), 0)
    check('Sec. 4.2', 'real sample, standardised share reproduced (percent)', 90, 100 * own['R'], 0)
    sdp = [100 * OS['descriptives'][f'P|{m}']['own_sd_product_over_real'] for m in M6]
    check('App. D', 'personas, product of standard deviations relative to real, lowest (percent)', 9, min(sdp), 0)
    check('App. D', 'personas, product of standard deviations relative to real, highest (percent)', 19, max(sdp), 0)
    dif = {m: OS['minus_real_sample_within']['own_zero'][f'P|{m}'] for m in M6}
    check('App. D', 'standardised slope minus the real sample, smallest shortfall', .14, min(-dif[m][0] for m in M6), 2)
    check('App. D', 'standardised slope minus the real sample, largest shortfall', .45, max(-dif[m][0] for m in M6), 2)
    check('App. D', 'models whose shortfall interval excludes zero (Luna, Sol, Astra, Haiku)', 4, sum(dif[m][2] < 0 for m in M6), 0)
    check('App. D', 'shortfall interval excludes zero for Sonnet or Opus (count)', 0, sum(dif[m][2] < 0 for m in ('sonnet', 'opus')), 0)
    check('App. D', 'pairs in the standardised comparison', 4751, OS['pairs_standardised'], 0)
    cst = [100 * OS['descriptives'][f'P|{m}']['share_of_pairs_with_a_constant_answer'] for m in M6]
    check('App. D', 'personas, pairs with a constant answer, lowest (percent)', 13, min(cst), 0)
    check('App. D', 'personas, pairs with a constant answer, highest (percent)', 42, max(cst), 0)
    dfd = [OS['slopes']['own_defined'][f'P|{m}']['within'][0] for m in M6]
    check('App. D', 'standardised slope without constant pairs, lowest', .55, min(dfd), 2)
    check('App. D', 'standardised slope without constant pairs, highest', .82, max(dfd), 2)
    for m, v in zip(M6, (.55, .49, .45, .63, .69, .77)):
        check('Table 19', f'standardised within-group slope, {m} personas', v, own[f'P|{m}'], 2)
    for m, v in zip(M6, (.25, .26, .23, .33, .39, .48)):
        check('Table 19', f'standardised within-group slope, corrected {m} personas', v, own[f'C|{m}'], 2)
    check('Table 19', 'standardised within-group slope, best guesses', .22, own['FX'], 2)

    # Luna personas by temperature (temperature)
    TP = J('temperature', 'results_all_arms.json')
    check('App. D', 'Luna, share choosing the most common answer at temperature 1', .90, TP['pops']['T10']['share_most_common_answer'][0], 2)
    check('App. D', 'Luna, share choosing the most common answer at temperature 1.5', .89, TP['pops']['T15']['share_most_common_answer'][0], 2)
    d15, d15p = TP['minus_T10']['T15']['regression_error'], TP['minus_T10']['T15P']['regression_error']
    check('App. D', 'Luna, change in regression error at temperature 1.5 is below one point (1 = yes)', 1, abs(d15[0]) < 1, 0)
    check('App. D', 'Luna, change in regression error at temperature 1.5, interval low', -2.5, d15[1])
    check('App. D', 'Luna, change in regression error at temperature 1.5, interval high', 4.7, d15[2])
    check('App. D', 'Luna, change at temperature 1.5 and top-p 1 is below one point (1 = yes)', 1, abs(d15p[0]) < 1, 0)
    check('App. D', 'Luna, change at temperature 1.5 and top-p 1, interval low', -6.8, d15p[1])
    check('App. D', 'Luna, change at temperature 1.5 and top-p 1, interval high', 6.5, d15p[2])

    # ---------------------------------------------------------------- questions and pairs kept by each analysis (item_counts)
    IC = J('item_counts', 'item_counts.json')
    check('App. C', 'coded questions', 1183, IC['questions']['coded_total'], 0)
    check('App. D', 'questions in the main comparison', 1064, IC['questions']['kept_total'], 0)
    check('App. C', 'pairs with a defined reference value', 5620, IC['pairs']['reference_defined_total'], 0)
    check('App. D', 'pairs in the main comparison', 5014, IC['pairs']['kept_total'], 0)
    for kind in ('questions', 'pairs'):
        mm = IC[kind]['missing_by_model']
        check('App. D', f'{kind} most often lacking a direct estimate from Sonnet (1 = yes)', 1, mm['sonnet'] == max(mm.values()), 0)
    check('App. D', 'all question-outcome pairs', 5763, IC['covariance_pairs']['all_total'], 0)
    check('App. D', 'pairs measurable in every population', 4771, IC['covariance_pairs']['kept_total'], 0)
    check('App. D', 'measurable pairs with both answers varying among held-out respondents', 4751, IC['covariance_pairs']['kept_with_reference_strength'], 0)
    check('App. D', 'minimum respondents for a measurable pair', 100, IC['min_rows'], 0)
    check('App. D', 'draws of the real sample', 50, IC['real_draws'], 0)

    # ---------------------------------------------------------------- requests and costs (requests_and_costs)
    CT = {r['model'].lower(): r for r in C('requests_and_costs', 'table_part3.csv')}
    T10 = {'luna': (2022, 1.10, 1366, 0.68, 1.6), 'sol': (2000, 17.96, 1372, 11.64, 1.5), 'astra': (2000, 106.01, 1366, 55.63, 1.9),
           'haiku': (2000, 1.21, 1366, 0.60, 2.0), 'sonnet': (2000, 23.48, 1366, 10.62, 2.2), 'opus': (2000, 44.32, 1366, 28.38, 1.6)}
    for m, (pr, pu, dr, du, ratio) in T10.items():
        check('Table 10', f'{m}, persona requests', pr, CT[m]['personas_requests'], 0)
        check('Table 10', f'{m}, persona cost in dollars', pu, CT[m]['personas_usd'], 2)
        check('Table 10', f'{m}, direct requests', dr, CT[m]['direct_all_requests'], 0)
        check('Table 10', f'{m}, direct cost in dollars', du, CT[m]['direct_all_usd'], 2)
        check('Table 10', f'{m}, personas over direct', ratio, CT[m]['personas_over_direct_usd'])
    check('App. D', 'Luna personas resent', 22, int(CT['luna']['personas_requests']) - 2000, 0)
    check('App. D', 'Sol direct questions resent', 6, int(CT['sol']['direct_all_requests']) - int(CT['astra']['direct_all_requests']), 0)

    # ---------------------------------------------------------------- random predictors (random_predictors)
    RP = J('random_predictors', 'results.json')
    e = lambda k: RP['errors'][k][0] if isinstance(RP['errors'][k], list) else RP['errors'][k]
    check('Table 1 row 3, Table 6', 'random questions, personas', 26.8, e('personas_MEAN6'))
    check('Table 1 row 3, Table 6', 'random questions, baseline', 13.8, e('zero'))
    check('Table 1 row 3, Table 6', 'random questions, direct estimates', 10.5, e('direct_MEAN6'))
    check('Table 1 row 3, Table 6', 'random questions, real sample of 200', 12.5, e('real200'))
    ci('App. D', 'random questions, direct minus baseline', (-3.3, -4.9, -1.8), RP['minus_zero']['direct_MEAN6'])
    ci('App. D', 'random questions, direct minus real sample', (-2.0, -3.4, -.3), RP['minus_real200']['direct_MEAN6'])
    ci('App. D', 'random questions, personas minus baseline', (13.0, 7.8, 18.9), RP['minus_zero']['personas_MEAN6'])
    ci('App. D', 'random questions, corrected personas minus baseline', (.8, -1.3, 2.3), RP['minus_zero']['corrected_MEAN6'])
    zr = RP['zero_share_and_ratio']['personas_pooled6']
    check('App. D', 'random questions, share of persona effects zero (percent)', 47, 100 * zr[0], 0)
    check('App. D', 'random questions, size of nonzero persona effects', 2.8, zr[1])
    check('App. D', 'number of random regressions', 96, RP['n_regressions'], 0)

    # ---------------------------------------------------------------- answers from separate requests (separate_requests)
    SO = J('separate_requests', 'results.json')
    T8 = {'luna': {'SAME': (28.9, .54, 2.24, .71), 'SEP': (26.2, .47, 1.60, .65), 'ALLSEP': (21.7, .45, 1.30, .62)},
          'haiku': {'SAME': (33.6, .24, 2.11, .33), 'SEP': (33.0, .22, 1.80, .34), 'ALLSEP': (24.6, .20, 1.46, .24)}}
    for m, arms in T8.items():
        for arm, (er, zs, ra, nf) in arms.items():
            check('Table 20', f'{m} {arm} error', er, SO[m][arm]['error'][0])
            check('Table 20', f'{m} {arm} share of effects zero', zs, SO[m][arm]['zero_share'][0], 2)
            check('Table 20', f'{m} {arm} relative magnitude', ra, SO[m][arm]['ratio'][0], 2)
            check('Table 20', f'{m} {arm} not fitted', nf, SO[m][arm]['not_fitted'][0], 2)
    neg = lambda v: (-v[0], -v[2], -v[1])
    ci('App. D', 'Luna, reduction with the outcome separate', (2.6, -4.7, 12.1), neg(SO['luna']['SEP_minus_SAMEM_error']))
    ci('App. D', 'Haiku, reduction with the outcome separate', (.6, -5.5, 6.4), neg(SO['haiku']['SEP_minus_SAMEM_error']))
    ci('Sec. 4.2, App. D', 'Luna, reduction with every answer separate', (7.2, .8, 16.0), neg(SO['luna']['ALLSEP_minus_SAMEM_error']))
    ci('Sec. 4.2, App. D', 'Haiku, reduction with every answer separate', (9.0, 3.5, 15.5), neg(SO['haiku']['ALLSEP_minus_SAMEM_error']))
    check('App. D', 'Luna, error above the baseline with every answer separate', 3.2, SO['luna']['ALLSEP_minus_baseline_error'][0])
    check('App. D', 'Haiku, error above the baseline with every answer separate', 6.2, SO['haiku']['ALLSEP_minus_baseline_error'][0])
    check('App. D', 'Luna, separate request gives the same outcome (percent)', 89, 100 * SO['luna']['event_agreement'][0], 0)
    check('App. D', 'Haiku, separate request gives the same outcome (percent)', 82, 100 * SO['haiku']['event_agreement'][0], 0)
    check('Sec. 4.2', 'Luna, relative magnitude, one request (one decimal)', 2.2, SO['luna']['SAME']['ratio'][0])
    check('Sec. 4.2', 'Luna, relative magnitude, separate requests (one decimal)', 1.3, SO['luna']['ALLSEP']['ratio'][0])
    check('Sec. 4.2', 'Haiku, relative magnitude, one request (one decimal)', 2.1, SO['haiku']['SAME']['ratio'][0])
    check('Sec. 4.2', 'Haiku, relative magnitude, separate requests (one decimal)', 1.5, SO['haiku']['ALLSEP']['ratio'][0])

    # ---------------------------------------------------------------- Figure 4 annotations
    EC = J('covariance_parts', 'effects_corr.json')
    for pop, name, r in (('R', 'real sample', .76), ('D', 'direct estimates', .70), ('P', 'personas', .32), ('C', 'corrected personas', .40)):
        check('Fig. 3', f'correlation of real and estimated effects, {name}', r, EC[pop]['pearson'], 2)
        check('Fig. 3', f'number of points, {name}', 240 if pop == 'R' else 1440, EC[pop]['n'], 0)

    # ---------------------------------------------------------------- post-cutoff surveys (postcutoff_regressions)
    PC = J('postcutoff_regressions', 'results.json')['all']
    M4 = ('luna', 'sol', 'astra', 'haiku')
    check('Table 1 row 2', 'post-cutoff, personas, mean of four models', 34.6, sum(PC[m]['personas'][0] for m in M4) / 4)
    check('Table 1 row 2', 'post-cutoff, direct estimates, mean of four models', 13.7, sum(PC[m]['direct'][0] for m in M4) / 4)
    check('Table 1 row 2', 'post-cutoff, baseline', 19.5, PC['luna']['zero'][0])
    check('Table 1 row 2', 'post-cutoff, real sample of 200', 14.8, PC['luna']['real_200'])
    T12 = {'luna': (30.4, 14.5, -16.0, -24.7, -8.3), 'sol': (35.6, 12.4, -23.1, -34.3, -12.8), 'astra': (36.1, 11.4, -24.7, -33.0, -17.0),
           'haiku': (36.1, 16.5, -19.7, -29.3, -10.4), 'sonnet': (35.9, 10.9, -25.1, -37.2, -13.1), 'opus': (31.7, 11.6, -20.0, -31.2, -9.4)}
    for m, (pe, di, df, lo, hi) in T12.items():
        check('Table 12', f'post-cutoff, {m}, personas', pe, PC[m]['personas'][0])
        check('Table 12', f'post-cutoff, {m}, direct', di, PC[m]['direct'][0])
        ci('Table 12', f'post-cutoff, {m}, direct minus personas', (df, lo, hi), PC[m]['direct_minus_personas'])
    SP = J('postcutoff_regressions', 'spec.json')['surveys']
    for sv, n in (('hps2607', 5), ('nhis2025', 5), ('dach_ai2026', 5), ('hps2609', 11)):
        check('App. D', f'post-cutoff outcomes, {sv}', n, len(SP[sv]['outcomes']), 0)
    check('App. D', 'post-cutoff outcomes in all', 26, PC['luna']['outcomes'], 0)
    check('App. D', 'post-cutoff outcomes for Sonnet and Opus', 10, PC['sonnet']['outcomes'], 0)
    check('App. D', 'post-cutoff outcomes never asked before', 11, J('postcutoff_regressions', 'results.json')['never_asked']['luna']['outcomes'], 0)
    ids = lambda sv: [o['target_id'] for o in SP[sv]['outcomes'].values()]
    check('App. D', 'September outcomes that repeat the July outcomes', 5, len(set(ids('hps2609')) & set(ids('hps2607'))), 0)
    WN = J('postcutoff_regressions', 'results.json')['without_nhis2025']
    adv = [-WN[m]['direct_minus_personas'][0] for m in M6]
    check('App. D', 'post-cutoff without the health survey, smallest advantage of direct estimates', 16.3, min(adv))
    check('App. D', 'post-cutoff without the health survey, largest advantage of direct estimates', 27.8, max(adv))
    check('App. D', 'post-cutoff without the health survey, intervals excluding zero (count of six)', 6, sum(WN[m]['direct_minus_personas'][2] < 0 for m in M6), 0)

    # ---------------------------------------------------------------- relationships after the cutoff (postcutoff_relationships)
    PR = J('postcutoff_relationships', 'results.json')['per_survey']
    T13 = {'hps2607': {'luna': (.22, .56, .38, .24, .52), 'sol': (.40, .65, .22, .10, .34), 'astra': (.28, .65, .37, .26, .47),
                       'haiku': (.35, .43, .08, -.05, .21), 'opus': (.25, .67, .41, .25, .55), 'sonnet': (.49,)},
           'nhis2025': {'luna': (.30, .63, .38, .28, .47), 'sol': (.33, .68, .36, .26, .45), 'astra': (.27, .72, .47, .38, .56),
                        'haiku': (.42, .55, .14, .07, .23), 'opus': (.38, .72, .36, .27, .45), 'sonnet': (.43,)}}
    for sv, cells in T13.items():
        for m, v in cells.items():
            x = PR[sv]['models'][m]
            check('Table 13', f'{sv}, {m}, personas rank correlation', v[0], x['personas']['U3']['rho'], 2)
            if len(v) > 1:
                check('Table 13', f'{sv}, {m}, direct rank correlation', v[1], x['direct']['U3']['rho'], 2)
                check('Table 13', f'{sv}, {m}, difference on common pairs', v[2], x['common']['rho_diff_direct_minus_personas'], 2)
                check('Table 13', f'{sv}, {m}, difference, interval low', v[3], x['intervals']['rho_diff']['lo'], 2)
                check('Table 13', f'{sv}, {m}, difference, interval high', v[4], x['intervals']['rho_diff']['hi'], 2)

    # ---------------------------------------------------------------- survey fielded after training (new_student_survey)
    OO = J('new_student_survey', 'results.json')['primary']['models']
    for m, (tp, td) in {'luna': (.42, .16), 'sol': (.41, .14), 'astra': (.36, .16), 'haiku': (.37, .18)}.items():
        check('Table 14', f'{m}, answer shares, personas', tp, OO[m]['common']['tv_personas'], 2)
        check('Table 14', f'{m}, answer shares, direct', td, OO[m]['common']['tv_direct'], 2)

    # ---------------------------------------------------------------- new questions and new outcomes (postcutoff_new_questions)
    NM = J('postcutoff_new_questions', 'results.json')
    M4 = ('luna', 'sol', 'astra', 'haiku')
    check('App. D', 'September pulse survey, questions answered', 79, NM['n_candidates'] + len(NM['outcomes']), 0)
    check('App. D', 'September pulse survey, new questions answered', 30,
          NM['n_questions_by_class']['UNSEEN'] + sum(c in ('NEW', 'JULY_NEW') for c in NM['outcome_classes']), 0)
    check('App. D', 'September pulse survey, pairs of a new question and a new outcome', 144, NM['n_pairs_by_class']['UNSEENxUNSEEN'], 0)
    al = [NM['models'][m]['pairs']['ALL'] for m in M4]
    check('App. D', 'all pairs, direct minus personas, lowest', .27, min(a['rho_direct_minus_personas'] for a in al), 2)
    check('App. D', 'all pairs, direct minus personas, highest', .36, max(a['rho_direct_minus_personas'] for a in al), 2)
    check('App. D', 'all pairs, intervals above zero (count of four)', 4, sum(a['rho_direct_minus_personas_ci'][0] > 0 for a in al), 0)
    uu = {m: NM['models'][m]['pairs']['UNSEENxUNSEEN'] for m in M4}
    check('App. D', 'new pairs measurable for personas, lowest share (about a third)', .28, min(u['n_pairs_common'] for u in uu.values()) / 144, 2)
    check('App. D', 'new pairs measurable for personas, highest share (about a third)', .36, max(u['n_pairs_common'] for u in uu.values()) / 144, 2)
    check('App. D', 'new pairs, direct minus personas, Astra', .22, uu['astra']['rho_direct_minus_personas'], 2)
    check('App. D', 'new pairs, direct minus personas, Haiku', .41, uu['haiku']['rho_direct_minus_personas'], 2)
    check('App. D', 'new pairs, direct estimates, lowest rank correlation', .19, min(u['own_direct']['rho'] for u in uu.values()), 2)
    check('App. D', 'new pairs, direct estimates, highest rank correlation', .29, max(u['own_direct']['rho'] for u in uu.values()), 2)
    rr = [NM['models'][m]['pairs']['REPEATEDxREPEATED']['own_direct']['rho'] for m in M4]
    check('App. D', 'repeated pairs, direct estimates, lowest rank correlation', .37, min(rr), 2)
    check('App. D', 'repeated pairs, direct estimates, highest rank correlation', .69, max(rr), 2)

    # ---------------------------------------------------------------- training experiment (training_runs)
    EX = J('training_runs', 'results.json')['table']
    mean = lambda arm, k: (lambda v: sum(v) / len(v))([r[k] for r in EX if r['arm'] == arm])
    check('Sec. 4.1, Table 18', 'log score: share choosing the most common answer (percent)', 47, 100 * mean('CORRECT', 'M3_share_most_common_drawn_HA'), 0)
    check('Sec. 4.1, Table 18', 'reward: share choosing the most common answer (percent)', 80, 100 * mean('EXAMR', 'M3_share_most_common_drawn_HA'), 0)
    check('Table 18', 'log score: variety, assistant format', 1.19, mean('CORRECT', 'variety_human_assistant_M0c'), 2)
    check('Table 18', 'reward: variety, assistant format', .48, mean('EXAMR', 'variety_human_assistant_M0c'), 2)
    run = lambda arm, k: {r['seed']: r[k] for r in EX if r['arm'] == arm}
    for k, fmt, vals in (('variety_human_assistant_M0c', 'assistant format', (.85, .56, .70)), ('variety_plain_M0', 'plain text', (.30, .22, .28))):
        for seed, v in enumerate(vals):
            check('App. D', f'variety, log score minus reward, {fmt}, run {seed + 1}', v, run('CORRECT', k)[seed] - run('EXAMR', k)[seed], 2)
    wr = lambda arm: [r['exam_top_letter_probability_when_wrong'] for r in EX if r['arm'] == arm]
    check('App. D', 'reward: lowest probability on a wrong top answer', .97, min(wr('EXAMR')), 2)
    check('App. D', 'log score: lowest probability on a wrong top answer', .66, min(wr('CORRECT')), 2)
    check('App. D', 'log score: highest probability on a wrong top answer', .67, max(wr('CORRECT')), 2)
    check('Table 18', 'log score: fidelity loss', .32, mean('CORRECT', 'M6_fidelity_loss_HA'), 2)
    check('Table 18', 'reward: fidelity loss', .50, mean('EXAMR', 'M6_fidelity_loss_HA'), 2)
    check('Table 18', 'log score: accuracy', .29, mean('CORRECT', 'M5_accuracy_HA'), 2)
    check('Table 18', 'reward: accuracy', .35, mean('EXAMR', 'M5_accuracy_HA'), 2)

    # ---------------------------------------------------------------- consistency instruction removed (consistency_instruction)
    # ---------------------------------------------------------------- direct estimates after training (training_direct_estimates, training_direct_estimates_runs)
    DT = J('training_direct_estimates', 'results.json')['arms']
    DS = J('training_direct_estimates_runs', 'results.json')
    check('App. D', 'direct estimates, error before training', .29, DT['BASE']['ha']['state_tv_group']['est'], 2)
    check('App. D', 'direct estimates, error under logarithmic scoring (three runs)', .28, DS['objectives']['CORRECT']['state_three_run_mean']['est'], 2)
    check('App. D', 'direct estimates, error when rewarding the chosen answer (three runs)', .27, DS['objectives']['EXAMR']['state_three_run_mean']['est'], 2)
    check('App. D', 'direct estimates, error after instructions then preference pairs', .29, DT['SFTPREF']['ha']['state_tv_group']['est'], 2)
    check('App. D', 'error of equal shares', .33, DT['BASE']['ha']['uniform_group']['est'], 2)
    check('App. D', 'runs further than .01 from their three-run average (count)', 0,
          sum(abs(x - v['state_three_run_mean']['est']) > .01 for v in DS['objectives'].values() for x in v['state_runs']), 0)
    check('App. D', 'personas, fidelity loss before training', .41, DT['BASE']['ha']['persona_tv_group']['est'], 2)
    check('App. D', 'personas, fidelity loss under logarithmic scoring (three runs)', .32, DS['objectives']['CORRECT']['persona_three_run_mean']['est'], 2)
    check('App. D', 'personas, fidelity loss when rewarding the chosen answer (three runs)', .50, DS['objectives']['EXAMR']['persona_three_run_mean']['est'], 2)
    check('App. D', 'personas, fidelity loss after instructions then preference pairs', .61, DT['SFTPREF']['ha']['persona_tv_group']['est'], 2)
    check('App. D', 'seed 0 in the new results equals the stored first run, logarithmic scoring', DT['CORRECT']['ha']['state_tv_group']['est'], DS['runs']['CORRECT_s0']['state_tv_group'], 6)
    check('App. D', 'all checks of the three-run direct estimates passed', 1, float(DS['all_checks_pass']), 0)
    PCF = J('consistency_instruction', 'results.json')['models']
    for m, e0, e1 in (('luna', .039, .039), ('haiku', .049, .051)):
        check('App. D', f'{m}, excess (share of within-group entropy removed beyond shuffling), main experiment', e0, PCF[m]['STORED']['E']['est'], 3)
        check('App. D', f'{m}, excess, instruction removed', e1, PCF[m]['TREAT']['E']['est'], 3)
        d = PCF[m]['comparisons']['TREAT_minus_STORED']['E']
        check('App. D', f'{m}, interval for the change in the excess includes zero', 1, float(d['lo'] < 0 < d['hi']), 0)
    check('App. D', 'excess in real samples of 200', .025, PCF['luna']['STORED']['E_real']['est'], 3)
    for m, (s0, s1, e0, e1) in {'luna': (.88, .88, 25, 28), 'haiku': (.81, .82, 32, 32)}.items():
        check('App. D', f'{m}, share choosing the most common answer, main experiment', s0, PCF[m]['STORED']['S1']['est'], 2)
        check('App. D', f'{m}, share choosing the most common answer, instruction removed', s1, PCF[m]['TREAT']['S1']['est'], 2)
        check('App. D', f'{m}, equivalent sample size for ranking, main experiment', e0, PCF[m]['STORED']['R3']['equivalent'], 0)
        check('App. D', f'{m}, equivalent sample size for ranking, instruction removed', e1, PCF[m]['TREAT']['R3']['equivalent'], 0)

    # ---------------------------------------------------------------- closeness reward (closeness_reward)
    CL = {r['population']: r for r in C('closeness_reward', 'frontier_closeness.csv') if r['entries'] == 'ord3' and r['reward'] == 'close'}
    acc = [float(CL[f'200:{m}']['A']) for m in M6]
    check('App. D', 'closeness accuracy of personas, lowest', .75, min(acc), 2)
    check('App. D', 'closeness accuracy of personas, highest', .77, max(acc), 2)
    check('App. D', 'closeness accuracy, real sample of 200', .72, float(CL['200:luna']['A_real200']), 2)
    check('App. D', 'closeness accuracy, best-guess population', .80, float(CL['200:luna']['A_bestguess_T']), 2)
    clo = [100 * float(CL[f'200:{m}']['closure']) for m in M6]
    check('App. D', 'share of possible gain under closeness, lowest (percent)', 39, min(clo), 0)
    check('App. D', 'share of possible gain under closeness, highest (percent)', 65, max(clo), 0)

    # ---------------------------------------------------------------- further checks, one module per group of tables
    from . import checks
    for module in checks.modules():
        module.run(check, ci, J, C)

    # ---------------------------------------------------------------- report
    w = [max(len(str(r[i])) for r in rows) for i in range(5)]
    for r in rows:
        print('  '.join(str(x).ljust(w[i]) for i, x in enumerate(r)))
    print(f'\n{len(rows)} checks, {fails} mismatches')
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('| Where | Quantity | Paper | Recomputed | Result |\n|---|---|---|---|---|\n'
                                                   + '\n'.join('| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows) + '\n')
    return 1 if fails else 0
