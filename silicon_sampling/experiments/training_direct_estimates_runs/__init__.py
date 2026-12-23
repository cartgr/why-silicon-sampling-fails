"""Direct estimates of answer shares by all three training runs of each objective on exam questions.

`training_direct_estimates` scores the first run of each objective. Here the direct estimates of the other two runs
are scored in the same way (assistant format, within the demographic groups), and the three runs are averaged survey
by survey. The personas of the same runs are scored beside them.

Paper: Appendix D, the paragraph on direct estimates after training (the error under logarithmic scoring and when
rewarding the chosen answer, each the mean of three runs, the statement that no run differs from its three-run mean by
more than .01, and the personas' fidelity loss under the two objectives)."""
