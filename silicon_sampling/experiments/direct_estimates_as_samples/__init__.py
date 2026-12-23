"""Direct estimates drawn as samples of 200 (Table 11).

A direct estimate describes a distribution and a persona estimate rests on 200 observations. To separate the two, 200
answer pairs are drawn from the joint distribution a model states for each question and outcome, 50 times. Each of
the 50 drawn populations is scored like 200 personas: bias-corrected Cramer's V of every pair, rank correlation with
the strengths among the 500 held-out respondents, and the number of real respondents whose samples rank the same pairs
as accurately. results.json gives, for each of the six commercial models, the rank correlation (mean over the drawn
populations and the ten surveys) and the equivalent sample size with 95 percent intervals from resampling the surveys,
for the draws and for the 200 personas of the main experiment.

Paper: Table 11 and the paragraph around it.

There is no step from per-survey aggregates. The draws are made from the stored direct estimates themselves, so the
reference summary can be recomputed only from those."""
