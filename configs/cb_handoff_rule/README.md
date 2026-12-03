# The fixed handoff rule (user decision 2026-12-03; docs/CONTEXTBENCH.md section 31)

Written by hand, not by an evolver; used by the two fixed groups that may hand off (`handoff_only`, `both`).
The wording is the user's to confirm before any run.

- `handoff.py`: the newest delivery the executor has already answered, when it is larger than 5% of the window, is
  given to one sub-agent (the model `cheap`, one call) together with the task description, word for word; what the
  sub-agent returns takes the place of that delivery in the context. A sub-agent that fails leaves the context as it was.
- `decide_handoff_only.py`: hand off when the step before added 5% of the window or more (and at the first steps).
- `decide_both.py`: e6 g01's `decide` (which is pi_0's) with the same condition in front of the compaction trigger.

`scripts/cb_build_constraint_groups.py` puts them into `configs/cb_skills_handoff_only` (pi_0's documents) and
`configs/cb_skills_both` (e6 g01's documents). Do not edit the generated directories.
