"""The three tables of "Uniformity and Best Guessing" (Tables 15, 16 and 17 of the built
paper) and the sentences that restate their cells: how uniform each population of 200 is, how often two respondents
agree, and individual accuracy against fidelity loss under the match reward."""
M6 = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LABEL = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus',
         'qwen3b': 'Qwen 3B', 'qwen7b': 'Qwen 7B', 'qwen14b': 'Qwen 14B'}

# Table 15. Stored field and meaning of each column, in the order printed.
SIGNATURES = (('S1', 'share choosing the most common answer of the group'),
              ('S2', 'entropy within groups relative to held-out respondents'),
              ('S7', 'share of answers never chosen'),
              ('S3', 'group differences relative to held-out respondents'),
              ('S4', 'relationship strength relative to real samples of 200'))
# stored population: (label, the five cells of the row)
POPULATIONS = {
    'real200': ('real sample of 200', (.55, .95, .03, 1.17, 1.00)),
    'FORECAST-X': ('best guess from real data', (.89, .24, .54, .91, .89)),
    'persona|luna': ('Luna', (.88, .25, .53, .66, .96)),
    'persona|sol': ('Sol', (.88, .25, .53, 1.16, 1.40)),
    'persona|astra': ('Astra', (.86, .28, .48, 1.18, 1.60)),
    'persona|haiku': ('Haiku', (.81, .38, .40, 1.12, 1.32)),
    'persona|sonnet': ('Sonnet', (.86, .29, .49, 1.18, 1.52)),
    'persona|opus': ('Opus', (.83, .34, .46, 1.69, 1.82)),
    'persona|qwen3b': ('Qwen 3B', (.58, .90, .04, .85, .95)),
    'persona|qwen7b': ('Qwen 7B', (.62, .77, .14, .88, .94)),
    'persona|qwen14b': ('Qwen 14B', (.64, .73, .15, .75, .93)),
}

# Table 16. Stored field and meaning of each column, then per model (value, lower bound, upper bound) for each.
PAIRS = (('A_run', 'two personas with the same profile'), ('A_cellP', 'two personas of the same group'),
         ('A_cellR', 'two real people of the same group'))
AGREEMENT = {
    'luna': ((.85, .83, .88), (.82, .79, .86), (.39, .31, .48)),
    'haiku': ((.80, .77, .84), (.74, .70, .79), (.39, .31, .50)),
    'qwen3b': ((.43, .37, .50), (.43, .37, .49), (.39, .31, .48)),
    'qwen7b': ((.49, .41, .59), (.48, .40, .58), (.38, .31, .48)),
    'qwen14b': ((.50, .44, .57), (.50, .44, .57), (.39, .31, .48)),
}

# Table 17. Stored row: (label, accuracy, fidelity loss, share of the way to the best guess).
FRONTIER = {
    '200:luna': ('Luna personas', .442, .463, .93),
    '200:sol': ('Sol personas', .454, .449, .89),
    '200:astra': ('Astra personas', .454, .437, .85),
    '200:haiku': ('Haiku personas', .418, .444, .87),
    '200:sonnet': ('Sonnet personas', .447, .439, .86),
    '200:opus': ('Opus personas', .455, .410, .78),
    '200:qwen3b': ('Qwen 3B personas', .327, .371, .64),
    '200:qwen7b': ('Qwen 7B personas', .340, .389, .69),
    '200:qwen14b': ('Qwen 14B personas', .386, .344, .57),
    'stated:luna': ('Luna direct estimate', .392, .177, .09),
    'stated:haiku': ('Haiku direct estimate', .372, .209, .19),
}


def run(check, ci, J, C):
    signatures = J('best_guess', 'signatures.json')
    for population, (label, cells) in POPULATIONS.items():
        for (field, meaning), paper in zip(SIGNATURES, cells):
            check('Table 15', f'{label}, {meaning}', paper, signatures[population][field]['est'], 2)
    top = [100 * signatures[f'persona|{m}']['S1']['est'] for m in M6]
    for where in ('Sec. 4.1', 'App. D'):
        check(where, 'real sample of 200, share choosing the most common answer of the group (percent)', 55,
              100 * signatures['real200']['S1']['est'], 0)
        check(where, 'best-guess population, share choosing the most common answer (percent)', 89,
              100 * signatures['FORECAST-X']['S1']['est'], 0)
        check(where, 'personas of the six commercial models, lowest share (percent)', 81, min(top), 0)
        check(where, 'personas of the six commercial models, highest share (percent)', 88, max(top), 0)
    differences = [signatures[f'persona|{m}']['S3']['est'] for m in M6]
    check('App. D', 'group differences relative to real, six commercial models, smallest', .66, min(differences), 2)
    check('App. D', 'group differences relative to real, six commercial models, largest', 1.69, max(differences), 2)

    agreement = J('best_guess', 'agreement.json')
    for model, cells in AGREEMENT.items():
        pooled = agreement[f'{model}2000']['pooled']
        for (field, meaning), paper in zip(PAIRS, cells):
            v = pooled[field]
            ci('Table 16', f'{LABEL[model]}, {meaning}, share of questions on which they agree', paper,
               (v['est'], v['lo'], v['hi']), 2)
        check('Table 16, caption', f'{LABEL[model]}, surveys with repeated profiles', 8,
              len(agreement[f'{model}2000']['qualifying_surveys']), 0)

    rows = {r['population']: r for r in C('best_guess', 'accuracy_and_fidelity.csv')}
    # The two reference rows are scored on the questions of the commercial models, which Sol, Astra, Haiku, Sonnet and
    # Opus share. The row of Sol is read here.
    reference = rows['200:sol']
    check('Table 17', 'real sample of 200, accuracy', .425, reference['sampler_A'], 3)
    check('Table 17', 'real sample of 200, fidelity loss', .141, reference['sampler_D'], 3)
    check('Table 17', 'real sample of 200, share of the way to the best guess', 0,
          rows['real_draws_200 (own entries)']['position'], 2)
    check('Table 17', 'best-guess population, accuracy', .512, reference['forecast_A'], 3)
    check('Table 17', 'best-guess population, fidelity loss', .488, reference['forecast_D'], 3)
    for population, (label, accuracy, loss, position) in FRONTIER.items():
        r = rows[population]
        check('Table 17', f'{label}, accuracy', accuracy, r['mean_A'], 3)
        check('Table 17', f'{label}, fidelity loss', loss, r['mean_D'], 3)
        check('Table 17', f'{label}, share of the way to the best guess', position, r['position'], 2)
