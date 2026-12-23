"""Direct estimates of answer shares by the trained models, beside their personas.

Each model is asked what percentage of a group of respondents gave each answer, and the stated percentages are compared
with the real answer shares by total variation distance. The models are the open-weight base model (`BASE`), its first
training run under each objective on exam questions (`CORRECT`, logarithmic score, and `EXAMR`, reward for the chosen
answer), the model trained on instructions and then on preference pairs (`SFTPREF`), each of those two stages alone
(`SFT`, `PREF`) and the vendor's instruction-tuned model (`INST`). The same score is given to the model's 200 personas,
to its answer without a profile and to equal shares for all options.

Paper: Appendix D, the paragraph on direct estimates after training (the error before training, after instructions
followed by preference pairs and with equal shares, and the personas' fidelity loss in those models). The two values
for the exam objectives average three runs and come from `training_direct_estimates_runs`."""
