"""The paragraphs "Richer personas" and "Several personas per request" of the appendix, and the sentence on Luna's two
reasoning settings beside the table of sample sizes."""


def run(check, ci, J, C):
    stories = J('backstories', 'results.json')
    populations, differences = stories['populations'], stories['differences']
    where = 'App. D, Richer personas'
    for name, label, share, size in (('reasoning_off', 'original prompt', 89, 30), ('life_story', 'life story', 86, 28),
                                     ('specific_individual', 'specific individual', 88, 19)):
        check(where, f'{label}: share choosing the most common answer of the group (percent)', share,
              100 * populations[name]['signatures']['S1'], 0)
        check(where, f'{label}: equivalent sample size for ranking', size,
              populations[name]['relationships']['equivalent'], 0)
    change = differences['life_story - reasoning_off']['rho']
    ci(where, 'life story against original prompt: change in rank correlation', (-.01, -.08, .06),
       (change['est'], change['lo'], change['hi']), 2)
    check(where, 'direct estimates: equivalent sample size for ranking', 98,
          stories['direct']['relationships']['equivalent'], 0)
    for name, label in (('life_story', 'life story'), ('specific_individual', 'specific individual')):
        check(where, f'direct estimates against {label}: interval excludes zero (1 = yes)', 1,
              differences[f'direct - {name}']['rho']['lo'] > 0, 0)
    check('App. D, Does the Number of Personas Matter?', 'Luna, reasoning on: equivalent sample size for ranking', 25,
          populations['reasoning_low']['relationships']['equivalent'], 0)

    groups = J('group_requests', 'results.json')['models']
    entropy = J('group_requests', 'entropy_stored.json')
    where = 'App. D, Several personas per request'
    for model, label, paper, before, after in (('luna', 'Luna', (.10, .01, .18), .25, .47),
                                               ('haiku', 'Haiku', (.04, -.02, .10), .38, .61)):
        gain = groups[model]['ten_minus_one']
        ci(where, f'{label}: change in rank correlation', paper, (gain['est'], gain['lo'], gain['hi']), 2)
        check(where, f'{label}: entropy within groups relative to real respondents, one persona per request', before,
              entropy[model]['one_per_request']['est'], 2)
        check(where, f'{label}: entropy within groups relative to real respondents, ten personas per request', after,
              entropy[model]['ten_per_request']['est'], 2)
    check(where, 'Haiku: interval for the change includes zero (1 = yes)', 1,
          groups['haiku']['ten_minus_one']['lo'] < 0 < groups['haiku']['ten_minus_one']['hi'], 0)
    for model, label, one, ten, direct in (('luna', 'Luna', 25, 64, 98), ('haiku', 'Haiku', 32, 48, 64)):
        for row, paper in (('one_per_request', one), ('ten_per_request', ten), ('direct', direct)):
            check('Table 23', f"{label}, {row.replace('_', ' ')}: equivalent sample size for ranking, group requests",
                  paper, groups[model][row]['equivalent'], 0)
