"""Best guess: how closely do personas resemble a population in which everyone gives the best guess for their profile?

Three comparisons on the ten surveys, each within the eight demographic groups.

Signatures. Populations of 200 per survey (a real sample, the best-guess population built from real data by ridge
regression on the profile, and the personas of nine models) are described by the share choosing the group's most
common answer, the entropy of answers within groups, the share of options nobody chose, the size of group differences
and relationship strength.

Agreement. On the eight surveys in which profiles repeat among 2,000 personas, how often two personas with the same
profile, two personas of the same group and two real respondents of the same group give the same answer.

Accuracy and fidelity loss under the match reward, for 200 personas of nine models, the direct estimates of Luna and
Haiku, real samples of 200 and the best-guess population that gives everyone the group's most common real answer.

Paper: the appendix on uniformity and best guessing. Table 15 (signatures), Table 16 (agreement between pairs) and
Table 17 (accuracy and fidelity loss), and the sentences that quote them: in the main text 55, 89 and 81 to 88 percent
choosing the most common answer, in the appendix on differences between groups .66 to 1.69 times the real magnitude."""
