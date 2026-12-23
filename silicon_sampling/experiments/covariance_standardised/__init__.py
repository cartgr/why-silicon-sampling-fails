"""Covariance within demographic groups, with each population's covariance divided by its own standard deviations.

A population can reproduce little of the real covariance because its answers vary less, or because they vary but are
less related. To separate the two, the covariance of every (question, outcome) pair within the eight demographic
groups is divided by the product of the two answers' standard deviations in the same population, and regressed
through the origin on the standardised covariance among held-out respondents. Where an answer never varies in a
population, the standardised value counts as zero. The populations are the real samples of 200, the 200 personas of
each of the six commercial models, the corrected personas and the best-guess population. The standard deviations
come from running the main comparison again and keeping, for each population, the standard deviations of the rows
that enter its covariance.

Paper: Table 19, second column ("Within standardised"), the sentence on standardised covariance in "Personas
reproduce little of the covariance within profiles", and the paragraph on the standardised comparison in the appendix
on covariance and regression effects (ratio of standard deviations, differences from the real sample, pairs with an
answer that never varies, slopes without those pairs)."""
