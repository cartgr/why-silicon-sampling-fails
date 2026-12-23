"""The table of the ten surveys (Table 2 of the built paper) and the counts of questions and
outcomes in the paragraph before it.

Questions are counted in the questionnaire sent to the personas, outcomes excluded. The number of outcomes of a survey
is its number of question-outcome pairs divided by its number of coded questions. The respondent counts of the table
have a stored source for one survey only (see the coverage list)."""
# survey: name in the table, questions, outcomes
TABLE = {
    'ces2024': ('Cooperative Election Study', 95, 5), 'wong_irma2017': ('Hurricane Irma Evacuation Survey', 82, 5),
    'tornado_qrs': ('Tornado Quick Response Surveys', 210, 5), 'ds3095_dorian2019': ('Hurricane Dorian', 132, 5),
    'ou_wx22': ('Severe Weather and Society Survey', 145, 5), 'ou_tc22': ('Tropical Cyclone and Society Survey', 92, 5),
    'hajj2012': ('Hajj crowd survey', 68, 4), 'sussex_music2024': ('UK and US live music attendees', 136, 5),
    'covidistress2020': ('COVIDiSTRESS', 87, 4), 'nhis2023_adult': ('National Health Interview Survey', 191, 5),
}


def run(check, ci, J, C):
    counts = J('item_counts', 'item_counts.json')
    sent = J('item_counts', 'questionnaires.json')
    sent = dict(zip(sent['surveys'], sent['questions_sent']))
    pairs, coded = (dict(zip(counts['surveys'], v)) for v in (counts['pairs']['all'], counts['questions']['coded']))
    outcomes = {survey: pairs[survey] / coded[survey] for survey in TABLE}
    for survey, (name, questions, n_outcomes) in TABLE.items():
        check('Table 2', f'{name}, questions', questions, sent[survey], 0)
        check('Table 2', f'{name}, outcomes', n_outcomes, outcomes[survey], 0)
    # The worked example is drawn from the Hurricane Irma survey and uses every respondent outside the held-out 500.
    example = J('worked_example', 'example.json')
    check('Table 2', f"{TABLE[example['survey']][0]}, respondents outside the held-out 500", 718,
          example['choice']['n_T'], 0)

    where = 'App. C'
    check(where, 'outcomes in the ten surveys', 48, sum(outcomes.values()), 0)
    requests = {r['model']: r for r in C('requests_and_costs', 'table_part3.csv')}
    asked = int(requests['Luna']['shares_relationships_requests'])       # one direct request per question, none resent
    check(where, 'other questions in the ten surveys', 1238, asked, 0)
    check(where, 'other questions in the ten surveys, as the sum of the questionnaires', 1238,
          sum(sent[survey] for survey in TABLE), 0)
    check(where, 'questions that ask for a number', 55, asked - counts['questions']['coded_total'], 0)
