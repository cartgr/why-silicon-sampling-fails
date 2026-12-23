"""New questions and new outcomes: both methods on questions that no model can have seen results for.

The September 2026 round of the Household Pulse Survey was compared with every earlier questionnaire in the series.
Each question is classed from the questionnaires alone as new in September, new in July 2026 (one earlier round, also
fielded after training), changed, or repeated. Luna, Sol, Astra and Haiku gave direct estimates and answered as 200
personas for 79 questions: 11 outcomes and 68 other questions. Answer shares and relationship strength are compared
with 500 real respondents, separately for each class of question and each class of question-outcome pair, with
intervals from resampling the questions of the class.

Paper: the paragraphs "When both questions are new" in the appendix on surveys released after training (the counts of
questions and pairs, the gain in rank correlation over all pairs, the comparison on the 144 pairs of a new question and
a new outcome, and the rank correlations of direct estimates on new and on repeated pairs).

The summary in results/ was computed in one pass from the personas' answers and the direct estimates. It cannot be
recomputed from per-survey aggregates, so this experiment has no analyse step."""
