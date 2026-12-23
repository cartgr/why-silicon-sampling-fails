"""A survey with no earlier wave, fielded after the models were trained (Luna, Sol, Astra and Haiku).

1,681 students in Germany, Austria and Switzerland answered a new questionnaire about generative AI. Five outcomes
are fixed from the questionnaire alone. 200 personas, each given an age band, gender, study phase and field of study,
complete the questionnaire, and each model is also asked directly for the answer shares of 48 questions, overall and
by each answer to each outcome. Both are scored against 500 held-out respondents: answer shares by the mean total
variation distance, relationship strength by the rank correlation over the 240 pairs of a question and an outcome,
with the size of the real sample that ranks as well.

Paper: Table 14 and "A survey with no earlier wave". The numbers are in results/new_student_survey/results.json.

The summary is computed from the answers of single personas, so this experiment has no step that starts from
aggregates."""
