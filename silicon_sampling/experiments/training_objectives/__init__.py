"""Fine-tuning the base model on public data as in ordinary post-training, and what it does to the answers of personas.

The open-weight base model (Qwen2.5-7B) is fine-tuned with low-rank adapters, 2,000 steps per run, on public data with
no survey data in it: plain encyclopedia text (`TEXT`, a control), instructions with example responses (`SFT`, two
runs), pairs of responses of which annotators preferred one, trained by direct preference optimisation (`PREF`, two
runs), and multiple-choice exam questions with the logarithmic score of the correct answer (`CORRECT`). Two further
runs start from the first instruction run and continue with preference pairs (`SFT+PREF`) or exam questions
(`SFT+CORRECT`). Each trained model, the base model and the vendor's instruction-tuned model then answer the ten
surveys as 200 personas, and their answer probabilities are compared with the real respondents within the eight
demographic groups, in plain text and in the assistant format of the training data.

Paper: Table 18, the rows for the base model, for instructions, for preference pairs, for instructions followed by
preference pairs and for the vendor's instruction-tuned model. Section 4.1, the rise from 55 to 90 percent in the
share of personas giving their group's most common answer after both stages. Appendix D, the paragraph on instruction
tuning and the equivalent sample size of 18 before fine-tuning. The first run with the logarithmic score on exam
questions (`CORRECT_s0`) is also the first of the three runs behind the exam rows of Table 18 (`training_runs`)."""
