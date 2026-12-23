"""Luna personas at a higher sampling temperature (Appendix D, "Request format, temperature and reasoning").

The persona requests of the main experiment are sent to Luna again with reasoning switched off and an explicit
temperature: 1.0 and 1.5 at the provider's default top-p of .98, and 1.5 at top-p 1. Each run gives 200 personas per
survey on the ten main surveys, scored against the held-out respondents exactly as in the main comparison. Two stored
runs at the default temperature are scored beside them: an earlier run with reasoning switched off and the Luna
personas of the main experiment (low reasoning effort).

Paper: the share of personas choosing their demographic group's most common answer at temperature 1 and 1.5 (.90 and
.89) and the change in regression error from temperature 1 to 1.5 with its 95 percent interval, at the default top-p
and at top-p 1."""
