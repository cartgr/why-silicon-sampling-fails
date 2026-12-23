"""The two tables of equivalent sample sizes for ranking relationship strengths in "Can We
Improve the Estimates from Personas?" (Tables 22 and 23 of the built paper) and the sentences beside them: more
personas per survey, real answers added to the profile, ten personas per request, one question per request,
temperature and reasoning."""
LABEL = {'luna': 'Luna', 'haiku': 'Haiku', 'qwen3b': 'Qwen 3B', 'qwen7b': 'Qwen 7B', 'qwen14b': 'Qwen 14B'}
SIZES = (25, 50, 100, 200, 500, 1000, 2000)
# Table 22. model: equivalent sample size at each number of personas, then of the direct estimate.
SCALING = {
    'luna': (12, 9.6, 18, 25, 25, 21, 24, 98),
    'haiku': (14, 11, 18, 32, 42, 44, 50, 64),
    'qwen3b': (8.6, 8.5, 11, 12, 12, 15, 18, 3.7),
    'qwen7b': (9.3, 10, 13, 13, 16, 26, 29, 2.1),
    'qwen14b': (7.6, 15, 16, 24, 36, 51, 56, 7.9),
}
# Table 23, first two panels. stored key: (row, Luna, Haiku). PA are the ten questions whose real answers were
# supplied, PN the other questions. Z0 are personas with profiles only, ZA the same with the real answers added.
SUPPLIED = {
    'Z0|PA': ('ten questions, personas with profiles only', 9, 9),
    'ZA|PA': ('ten questions, personas with the real answers added', 114, 50),
    'direct|PA': ('ten questions, direct estimate', 92, 52),
    'Z0|PN': ('other questions, personas with profiles only', 13, 32),
    'ZA|PN': ('other questions, personas with the real answers added', 67, 72),
    'direct|PN': ('other questions, direct estimate', 97, 66),
}
# Table 23, last panel. stored population: (row, Luna, Haiku).
PER_REQUEST = {
    'one persona per request': ('all questions, personas, one per request', 25, 32),
    'ten personas of one group per request': ('all questions, personas, ten of one group per request', 64, 48),
    'direct estimate': ('all questions, direct estimate', 98, 64),
}


def decimals(printed):
    """Sizes are printed with two significant digits below ten and as whole numbers from ten."""
    return 1 if printed < 10 else 0


def run(check, ci, J, C):
    variants = J('persona_variants', 'results.json')
    ranking = {(r['comparison'], r['model'], r['population']): r for r in variants['ranking']}
    differences = variants['differences']
    scaling = {(model, size): ranking['number_of_personas', model, f'personas, first {size}']
               for model in SCALING for size in SIZES}
    direct = {model: ranking['number_of_personas', model, 'direct estimate'] for model in SCALING}
    for model, cells in SCALING.items():
        for size, paper in zip(SIZES, cells):
            check('Table 22', f'{LABEL[model]}, {size:,} personas, equivalent sample size', paper,
                  scaling[model, size]['equivalent'], decimals(paper))
        check('Table 22', f'{LABEL[model]}, direct estimate, equivalent sample size', cells[-1],
              direct[model]['equivalent'], decimals(cells[-1]))

    # More personas (the paragraph beside Table 22).
    for model, (few, many, stated), gap in (('luna', (.18, .18, .33), (-.15, -.25, -.06)),
                                            ('haiku', (.21, .26, .28), (-.02, -.15, .10))):
        check('App. D', f'{LABEL[model]}, rank correlation with 200 personas', few, scaling[model, 200]['rho'], 2)
        check('App. D', f'{LABEL[model]}, rank correlation with 2,000 personas', many, scaling[model, 2000]['rho'], 2)
        check('App. D', f'{LABEL[model]}, rank correlation of the direct estimate', stated, direct[model]['rho'], 2)
        d = differences['personas_2000_minus_direct'][model]
        ci('App. D', f'{LABEL[model]}, 2,000 personas minus the direct estimate', gap, (d['est'], d['lo'], d['hi']), 2)
    ahead = [scaling[m, size]['rho'] > direct[m]['rho'] for m in ('qwen3b', 'qwen7b', 'qwen14b') for size in SIZES[1:]]
    check('App. D', 'small open models, sizes from 50 at which personas rank better than the direct estimate (of 18)',
          18, sum(ahead), 0)
    samples = J('direct_estimates_as_samples', 'results.json')['personas']
    for model, low, high in (('luna', 8, 68), ('haiku', 15, 65)):
        check('App. D', f'{LABEL[model]}, 200 personas, equivalent sample size, interval low', low,
              samples[model]['eq_lo'], 0)
        check('App. D', f'{LABEL[model]}, 200 personas, equivalent sample size, interval high', high,
              samples[model]['eq_hi'], 0)

    # Request format, temperature and reasoning.
    for model, whole, one in (('luna', 25, 28), ('haiku', 32, 38)):
        check('App. D', f'{LABEL[model]}, whole questionnaire in one request, equivalent sample size', whole,
              ranking['request_format', model, 'whole questionnaire in one request']['equivalent'], 0)
        check('App. D', f'{LABEL[model]}, one question per request, equivalent sample size', one,
              ranking['request_format', model, 'one question per request']['equivalent'], 0)
    check('App. D', 'Qwen2.5-7B, change in rank correlation at temperature 1.5 is below .02 (1 = yes)', 1,
          abs(differences['temperature_1.5_minus_1']['qwen7b']['est']) < .02, 0)
    check('App. D', 'Luna, reasoning off, equivalent sample size', 30,
          ranking['reasoning', 'luna', 'reasoning switched off']['equivalent'], 0)
    check('App. D', 'Luna, reasoning low, equivalent sample size', 25,
          ranking['reasoning', 'luna', 'reasoning effort low']['equivalent'], 0)

    # Real answers added to the profile.
    supplied = J('real_answers_supplied', 'results.json')['models']
    for key, (row, *cells) in SUPPLIED.items():
        for model, paper in zip(('luna', 'haiku'), cells):
            check('Table 23', f'{LABEL[model]}, {row}, equivalent sample size', paper,
                  supplied[model]['equivalents'][key]['n'], 0)
    stored = J('real_answers_supplied', 'stored_values.json')['models']
    interval = stored['luna']['equivalents']['Z0|PN']['interval']
    check('App. D', 'Luna, other questions, personas with profiles only, interval low', 3, interval['lo'], 0)
    check('App. D', 'Luna, other questions, personas with profiles only, interval high', 32, interval['hi'], 0)

    # Ten personas of one group per request.
    for population, (row, *cells) in PER_REQUEST.items():
        for model, paper in zip(('luna', 'haiku'), cells):
            check('Table 23', f'{LABEL[model]}, {row}, equivalent sample size', paper,
                  ranking['personas_per_request', model, population]['equivalent'], 0)
    entropy = variants['entropy']
    for model, one, ten in (('luna', .25, .47), ('haiku', .38, .61)):
        check('App. D', f'{LABEL[model]}, entropy within groups relative to real, one persona per request', one,
              entropy[f'personas_200|{model}']['est'], 2)
        check('App. D', f'{LABEL[model]}, entropy within groups relative to real, ten personas per request', ten,
              entropy[f'ten_per_request|{model}']['est'], 2)
    for model, paper in (('luna', (.10, .01, .18)), ('haiku', (.04, -.02, .10))):
        d = differences['ten_per_request_minus_one'][model]
        ci('App. D', f'{LABEL[model]}, rank correlation, ten per request minus one per request', paper,
           (d['est'], d['lo'], d['hi']), 2)
