"""The worked example: perceived risk of flooding and evacuation during Hurricane Irma (Figure 1, Table 24).

The survey and the outcome (whether the household evacuated) were fixed first. Among the 14 questions of the survey
whose text concerns worry, risk or safety, the one with the strongest relationship to evacuation among the real
respondents outside the 500 held out was chosen, without reference to any model output. For that question and the
next three by the same rule, example.json gives three descriptions of the same relationship: the 500 held-out
respondents, each model's direct estimate, and each model's 200 personas. Each description holds the share giving
each answer, the share who evacuated among those giving it, the strength of the relationship (Cramer's V) and, within
the eight demographic groups, the share giving the group's most common answer and the number of distinct answers.

The file holds counts, shares and rates only. For real respondents, an answer given by fewer than 10 of them carries
no count and no evacuation rate, and a demographic group with fewer than 10 of them carries no statistic.

Paper: Figure 1 (real respondents, Astra asked directly, Astra's personas), the paragraph after it and Table 24 (all
six models)."""
