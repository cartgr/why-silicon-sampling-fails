"""Direct estimates drawn as samples of 200 against 200 personas (Table 11 of the built paper)
and the paragraph around it."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')


def run(check, ci, J, C):
    d = J('direct_estimates_as_samples', 'results.json')
    draws, personas = d['draws_from_direct_estimates'], d['personas']
    for m, v in zip(M6, (33, 88, 117, 28, 96, 127)):
        check('Table 11', f'{m}, draws from the direct estimate, equivalent sample size', v, draws[m]['equivalent'], 0)
    for m, v in zip(M6, (25, 15, 16, 32, 34, 37)):
        check('Table 11', f'{m}, personas, equivalent sample size', v, personas[m]['equivalent'], 0)
    check('App. D', 'answer pairs drawn per question and outcome', 200, d['observations_per_pair'], 0)
    check('App. D', 'times the draw was repeated', 50, d['drawn_populations_per_model'], 0)
    ratio = [draws[m]['equivalent'] / personas[m]['equivalent'] for m in ('sol', 'astra', 'sonnet', 'opus')]
    check('App. D', 'other four models, smallest ratio of draws to personas (roughly three)', 3, min(ratio), 0)
    check('App. D', 'other four models, largest ratio of draws to personas (roughly seven)', 7, max(ratio), 0)
    close = [draws[m]['eq_lo'] <= personas[m]['equivalent'] <= draws[m]['eq_hi'] for m in ('luna', 'haiku')]
    check('App. D', 'Luna and Haiku, personas lie inside the interval of the draws (1 = yes)', 1, all(close), 0)
