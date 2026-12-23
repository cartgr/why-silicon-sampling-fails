"""Supplying real answers: personas whose profiles also give the respondent's answers to ten questions (Luna, Haiku).

A new sample of 200 respondents was drawn in each of the ten main surveys and ten questions were chosen at random,
outcomes excluded. Each respondent's persona was generated twice, from the profile only (Z0) and from the profile with
the respondent's answers to the ten questions added (ZA). Both are scored on how well they rank the strength of the
relationships between questions and outcomes, separately for the pairs of the ten supplied questions (PA) and for the
pairs of all other questions (PN), against the model's direct estimate and a real sample of the same 200 respondents.
The score is the rank correlation with the 500 held-out respondents, restated as the number of real respondents with
the same accuracy.

Paper: Table 23, first two panels (equivalent sample sizes 9, 114, 92 and 9, 50, 52 on the supplied questions, 13, 67,
97 and 32, 72, 66 on the others), and the paragraph "Adding real answers to profiles" (the interval 3 to 32 of Luna's
13). The regression and answer-share errors of the same personas are results of the main comparison.

The analysis step recomputes results.json. Two files hold stored values it cannot recompute, because the experiment
kept no per-survey file for them: stored_values.json (the intervals of the equivalent sample sizes, which resample
per-survey real-sample curves; every row of the real sample of the same 200 respondents; the comparison on the pairs
all estimates define; counts of parsed replies) and table_stored.csv (the stored summary table, with those
intervals)."""
