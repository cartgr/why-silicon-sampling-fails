"""Consistency instruction check: does asking personas to answer consistently make their answers go together too much?

The persona prompt asks for answers consistent with "who they are, their circumstances and their other answers". This
experiment removes "and their other answers" for Luna and Haiku and collects 200 personas per survey again, for the
same profiles as in the main experiment. As a control, the original prompt is sent again on the same day (200 profiles
per survey for Luna, 150 for Haiku). The populations are compared with each other and with the personas of the main
experiment on the excess (the share of an outcome's entropy within demographic groups that the answer to a question
removes, beyond the share removed after shuffling answers within groups), on the share choosing the group's most common
answer and on the equivalent sample size for ranking relationships by strength.

Paper: "Removing the consistency instruction" in the appendix on covariance and regression effects."""
