"""Several personas per request: ten personas of one demographic group generated together (Luna and Haiku).

The 200 profiles of each of the ten main surveys were sent in requests of up to ten profiles from the same demographic
group, with a sentence saying that the people differ from one another. The answers are scored on how well they rank
the strength of the relationships between questions and outcomes (rank correlation with the 500 held-out respondents
and the number of real respondents with the same accuracy) and compared with the same model's 200 personas generated
one per request and with its direct estimate.

Paper: Table 23, last panel (equivalent sample sizes 25 and 32 one per request, 64 and 48 ten per request, 98 and 64
direct estimate), and the paragraph "Several personas per request": the gain in rank correlation with its interval
(results.json) and the entropy within groups relative to real respondents, .25 to .47 for Luna and .38 to .61 for
Haiku (entropy_stored.json).

entropy_stored.json holds stored values that the analysis step does not recompute: the entropies were pooled from
answer counts by demographic group, and no per-survey value of them was kept."""
