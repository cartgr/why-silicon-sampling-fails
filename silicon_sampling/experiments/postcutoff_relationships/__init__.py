"""Answer shares and relationship strengths on two surveys released after the models were trained.

The surveys are the July 2026 round of the Household Pulse Survey and the 2025 National Health Interview Survey. For
each of the six commercial models, 200 personas answer every question of the survey. Five of the models (all but Sonnet)
also give direct estimates of the answer shares of each question and of its joint distribution with each outcome. Both
are scored against the 500 held-out respondents: the total variation distance of the answer shares, and the rank
correlation between estimated and real relationship strengths (Cramer's V) over the question-outcome pairs.

Paper: Table 13 and the paragraph "Relationship rankings on two surveys" of the appendix section on surveys released
after the models were trained (rank correlations of personas and direct estimates, their difference on the pairs both
methods cover with intervals over questions, answer-share errors, and 200 observations drawn from each direct
estimate)."""
