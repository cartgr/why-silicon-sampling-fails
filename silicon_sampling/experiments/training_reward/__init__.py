"""Training the base model with a reward for the chosen answer instead of a score on its probabilities.

The open-weight base model (Qwen2.5-7B) is fine-tuned with low-rank adapters for 2,000 steps, one run each, with no
survey data in training. `EXAMR` uses the multiple-choice exam questions, batches and initial adapter weights of the
run trained with the logarithmic score (`CORRECT`, from `training_objectives`), but maximises the expected reward of
one point for a correct answer, which is the probability given to the correct answer. Three further runs use comments
labelled by several raters: the label of a single rater with the logarithmic score (`LABDRAW`), the raters' most common
label with the logarithmic score (`LABGOLD`) and the label of a single rater with the reward (`LABR`). The trained
models answer the ten surveys as 200 personas and are compared with the real respondents within the eight demographic
groups, and with the base model and the earlier runs.

Paper: this is the first of the three runs behind the row "Exam questions, reward for the chosen answer" of Table 18
and behind the comparisons of the two objectives by run in Appendix D (variety lower by .85 in the assistant format and
.30 in plain text, accuracy higher by .07, the answers to the 500 held-out exam questions, the equivalent sample sizes).
The paper quotes these numbers from `training_runs`, which reads this experiment's per-survey files and pools them
with its own resampling seed. The three runs on labelled comments are not reported in the paper."""
