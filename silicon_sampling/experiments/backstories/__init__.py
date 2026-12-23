"""Richer personas: a life story in the prompt, or an instruction to answer as a specific individual (Luna).

For the 200 profiles of each of the ten main surveys, Luna first wrote a life story of about 150 words from the profile
and the survey's title, population and context, and the story was added to the persona's prompt. In a second variant
the prompt asked Luna to answer as a specific individual, at temperature one. Both ran with reasoning switched off, so
they are compared with Luna's ordinary 200 personas with reasoning off, and with the personas of the main comparison
(low reasoning effort). Each population is scored on how well it ranks the strength of the relationships between
questions and outcomes (rank correlation with the 500 held-out respondents and the number of real respondents with the
same accuracy), on its answer shares, and on how uniform its answers are within demographic groups.

Paper, appendix "Richer personas" (after Table 23): the share choosing the group's most common answer (89, 86 and 88
percent), the equivalent sample sizes for ranking (30, 28 and 19, direct estimate 98), the change in rank correlation
from adding a life story with its interval, and the two differences from the direct estimate. The paragraph "Request
format, temperature and reasoning" takes the equivalent sample sizes of Luna's two reasoning settings (30 and 25) from
the same file."""
