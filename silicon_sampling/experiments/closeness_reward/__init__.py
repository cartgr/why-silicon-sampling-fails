"""Closeness reward: accuracy and fidelity loss when an answer is scored by how close it is to the real answer.

For every question and demographic group, accuracy is the expected reward of a simulated answer against a real
respondent of the group and fidelity loss is the total variation distance between the simulated and the real answer
shares. Under the match reward an answer scores one if it equals the real answer. Under the closeness reward it scores
one minus the distance between the two positions divided by the number of options minus one, so the best guess is a
median. Each population's gain in accuracy over sampling from the real answer shares is compared with the largest gain
possible at its fidelity loss. Populations: 200 personas of each of nine models, the direct estimates of Luna and
Haiku, real samples of 200 and the best-guess population built from the group's real answers.

Paper: "How close are the answers?" in the appendix on uniformity and best guessing (share of the possible gain under
the two rewards on ordered questions, closeness accuracy of personas, of a real sample of 200 and of the best-guess
population), and the last column of the table of accuracy and fidelity loss under the match reward for the personas."""
