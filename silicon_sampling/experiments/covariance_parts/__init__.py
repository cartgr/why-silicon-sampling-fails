"""Covariance within and between profiles, and the regression effects of each population.

The covariance between the answers to a question and an outcome is the sum of a part between profiles and a part
within profiles. This experiment measures how much of the covariance among real respondents lies within profiles, in
three ways (the eight demographic groups as profiles, ridge regression on the demographic facts of a profile, and
respondents whose profiles are identical), how much of the personas' own covariance lies between profiles, and how
much of the real within-profile covariance the personas of Luna and Haiku reproduce. From the main comparison it also
takes every regression effect of every population: the differences in error from the no-relationship baseline, the
share of effects that are zero and the size of the others relative to the real effects.

Paper: Table 5 (differences from the baseline), Table 19 (share of covariance between profiles, zero effects, size of
the other effects), Figure 3 (each estimated effect against the real effect, with correlations), the within-profile
shares in the abstract and in "Most of the covariance in real surveys lies within profiles", and the paragraphs "How
much real covariance lies within profiles?", "How much of the personas' own covariance lies between profiles?" and
"Zero and exaggerated effects" of the appendix on covariance and regression effects."""
