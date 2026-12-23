"""Three training runs of each objective on exam questions, and what they do to the answers of personas.

The open-weight base model (Qwen2.5-7B) is fine-tuned with low-rank adapters on multiple-choice exam questions under two
objectives: the logarithmic score of the correct answer (`CORRECT`) and the expected reward for the chosen answer, which
is the probability given to the correct answer (`EXAMR`). No survey data enter training. Each objective is trained three
times (runs 0, 1 and 2, which differ in the initial adapter weights and in the choice and order of the training
questions, and are shared by the two objectives). The trained models then answer the ten surveys as 200 personas each,
and their answer probabilities are compared with the real respondents within the eight demographic groups.

Paper: Table 18 (the two rows on exam questions, each the mean of three runs, and the rows for the base model and the
vendor's instruction-tuned model), the fine-tuning results in Section 4.1, and in Appendix D the paragraphs on the two
training objectives, on the effects on survey answers and on the accuracy of relationship rankings after training."""
