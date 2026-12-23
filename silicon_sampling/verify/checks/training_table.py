"""The table "How training changed the answers of Qwen2.5-7B personas" (Table 18 of the built
paper): the cells that verify/numbers.py does not check. Those are the rows of the base model and of the vendor's
instruction-tuned model, the plain-text variety of the two exam rows, and the three rows of instruction tuning and
preference training. Variety in the assistant format is measured on the categorical questions, variety in plain text
on all questions."""
# Stored field and meaning of the three last columns (assistant format).
ASSISTANT = (('M3_share_most_common_drawn', 'share choosing the most common answer'), ('M5_accuracy', 'accuracy'),
             ('M6_fidelity_loss', 'fidelity loss'))
# Rows read from the three exam runs' file: stored population, label, the five cells.
REFERENCE_ROWS = (('BASE_lora', 'base model', (1.08, 1.22, .55, .27, .41)),
                  ('INST', "vendor's instruction-tuned model", (.43, .90, .81, .35, .51)))
# Rows of instruction tuning and preference training: stored arm, label, runs averaged, cells (blank cells left out).
TUNING_ROWS = (('SFT', 'instructions', 2, (.83, 1.16)),
               ('PREF', 'preference pairs', 2, (.74, 1.11)),
               ('SFT+PREF', 'instructions, then preference pairs', 1, (.23, .98, .90, .32, .61)))


def run(check, ci, J, C):
    runs = J('training_runs', 'results.json')
    for population, label, cells in REFERENCE_ROWS:
        plain, assistant = runs['pops'][population], runs['pops'][f'{population}__ha']
        check('Table 18', f'{label}: variety, assistant format', cells[0], assistant['M0c_exact_ratio']['est'], 2)
        check('Table 18', f'{label}: variety, plain text', cells[1], plain['M0_exact_ratio']['est'], 2)
        for (field, meaning), paper in zip(ASSISTANT, cells[2:]):
            check('Table 18', f'{label}: {meaning}', paper, assistant[field]['est'], 2)
    for arm, label, paper in (('CORRECT', 'log score', 1.22), ('EXAMR', 'reward', .96)):
        values = [r['variety_plain_M0'] for r in runs['table'] if r['arm'] == arm]
        check('Table 18', f'{label}: variety, plain text', paper, sum(values) / len(values), 2)
        check('App. D', f'{label}: runs averaged in the exam row', 3, len(values), 0)

    tuning = J('training_objectives', 'results.json')
    for arm, label, n_runs, cells in TUNING_ROWS:
        plain, assistant = tuning['arms'][f'{arm}_step2000'], tuning['arms'][f'{arm}_step2000__ha']
        check('Table 18', f'{label}: variety, assistant format', cells[0], assistant['M0c_exact_ratio']['est'], 2)
        check('Table 18', f'{label}: variety, plain text', cells[1], plain['M0_exact_ratio']['est'], 2)
        for (field, meaning), paper in zip(ASSISTANT, cells[2:]):
            check('Table 18', f'{label}: {meaning}', paper, assistant[field]['est'], 2)
        check('App. D', f'{label}: runs averaged in the row', n_runs, len(tuning['arm_seeds'][arm]), 0)
    both = tuning['arms']['SFT+PREF_step2000__ha']['M3_share_most_common_drawn']['est']
    for where in ('Sec. 4.1', 'App. D'):
        check(where, 'instructions, then preference pairs: share choosing the most common answer (percent)', 90,
              100 * both, 0)
    check('Sec. 4.1', 'base model: share choosing the most common answer (percent)', 55,
          100 * runs['pops']['BASE_lora__ha']['M3_share_most_common_drawn']['est'], 0)
    check('Table 18, caption', 'real respondents: share choosing the most common answer of the group', .55,
          J('best_guess', 'signatures.json')['real200']['S1']['est'], 2)
    # Equivalent sample sizes for ranking before and after training (three runs of each objective on exam questions).
    ranking = runs['M7']
    where = 'App. D, Limits of the experiment'
    check(where, 'equivalent sample size for ranking before fine-tuning', 18, ranking['BASE_lora']['equivalent'], 0)
    for label, arm, low, high in (('logarithmic scoring', 'CORRECT', 19, 21), ('reward for the chosen answer', 'EXAMR', 15, 32)):
        sizes = [ranking[f'{arm}_s{run}_step2000']['equivalent'] for run in range(3)]
        check(where, f'equivalent sample size for ranking under {label}, lowest of three runs', low, min(sizes), 0)
        check(where, f'equivalent sample size for ranking under {label}, highest of three runs', high, max(sizes), 0)
