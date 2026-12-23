"""Predictor selection check: does choosing the five predictors in the pool that also supplies the real samples matter?

The five predictors of each regression are the questions most strongly correlated with the outcome among the pool of
real respondents, and the real samples that the personas and direct estimates are compared with are drawn from the same
pool. Selection could therefore inflate the errors of those samples. Each pool is split in half at random ten times.
The predictors are chosen on one half (A), the real effects are the regression with these predictors on the 500
held-out respondents, and real samples of 1 to 325 respondents are drawn from each half separately. If selection
mattered, samples from half A would miss the real effects by more than samples from half B.

Paper: "Selecting predictors and drawing samples" in the experimental setup appendix (mean error of samples of 200 in
both halves, and the difference between the halves with its 95 percent interval at every size from 40 to 325)."""
