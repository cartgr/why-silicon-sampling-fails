"""The three relationship columns of the table for the new student survey (Table 14 of the
built paper): the rank correlation with the real relationship strengths and, in brackets, the equivalent sample size
for ranking. The two answer-share columns of the table are checked in verify/numbers.py."""
# model: (rank correlation, equivalent sample size) for personas, the direct estimate, the direct estimate drawn as 200
TABLE = {
    'luna': ((.13, 11), (.55, 134), (.38, 59)),
    'sol': ((.21, 34), (.70, 337), (.49, 95)),
    'astra': ((.27, 32), (.72, 394), (.53, 116)),
    'haiku': ((.48, 91), (.44, 75), (.27, 34)),
}


def run(check, ci, J, C):
    models = J('new_student_survey', 'results.json')['primary']['models']
    for model, (personas, direct, drawn) in TABLE.items():
        m = models[model]
        stored = (('personas', personas, m['personas']['U3']['rho'], m['personas']['U3']['equivalent']),
                  ('direct', direct, m['direct']['U3']['rho'], m['direct']['U3']['equivalent']),
                  ('direct drawn as 200', drawn, m['drawn']['rho_mean'], m['drawn']['equivalent']))
        for label, (rho, size), stored_rho, stored_size in stored:
            check('Table 14', f'{model}, relationships, {label}, rank correlation', rho, stored_rho, 2)
            check('Table 14', f'{model}, relationships, {label}, equivalent sample size', size, stored_size, 0)
