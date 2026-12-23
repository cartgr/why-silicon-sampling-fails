"""Regression effects when the six answers of a regression come from separate requests (Table 20, Section 4.2).

For Luna and Haiku and the same 200 profiles per survey, the answers of a regression are put together in three ways:
all six from the one request that completes the whole questionnaire, the outcome from a separate request and the five
predictors from the whole questionnaire, and every answer from its own request. Each separate request holds the
profile, one question and all the outcomes of the survey, which makes 247,600 requests per model for the 1,238
questions. The system message, the profile text and the reasoning settings are those of the request that completes
the whole questionnaire. The request that supplies the outcome is drawn at random among those whose question is not
one of the five predictors, 20 times. The regressions,
the coding of the outcome and the scoring are those of the main comparison. Table 20 reports the error, the share of
effects that are zero, the size of the other effects relative to the real ones and the share of outcomes whose
regression could not be fitted. Section 4.2 and Appendix D ("Regression effects from separate requests") report the
changes in error with their intervals."""
