# The fixed handoff rule (user decision 2026-12-03; docs/CONTEXTBENCH.md section 31)

Written by hand, not by an evolver; used by the two fixed groups that may hand off (`handoff_only`, `both`).
The wording was confirmed by the user on 2026-12-04, with the check of the result added (below).

- `handoff.py`: the newest delivery the executor has already answered, when it is larger than 5% of the window, is
  given to one sub-agent (the model `cheap`, one call) together with the task description, word for word; what the
  sub-agent returns is checked line by line: only lines that are whole lines of the delivery are kept, in the delivery's
  order; the others are dropped and counted (`scratch["dropped_lines"]`). What is kept takes the place of that delivery in
  the context. A sub-agent that fails, or of whose reply nothing is kept without it having said, with the line the
  instruction gives it, that nothing has to be kept, leaves the context as it was (a failed handoff).
  When the rest of the context alone is already at the window, nothing is handed over (no sub-agent, nothing counted):
  the rewritten context would still be over the window.
  A delivery whose handoff failed is marked in the scratch (`failed_<tokens>_<characters>`) and is not handed over
  again; the next call takes the newest delivery that has not failed.
- `decide_handoff_only.py`: asks for a handoff before every model call while handoffs are left (user decision
  2026-12-04, second). Whether there is anything to hand over is `handoff`'s to decide: it returns the context as it
  is, without a sub-agent, when no answered delivery is large enough -- that is not counted and costs nothing.
  (Until 2026-12-04 the condition was "the step before added 5% of the window or more"; after a handoff the net
  growth is about 0, so it fired every other step at most and never again once the context was at the window.)
- `decide_both.py`: e6 g01's `decide` (which is pi_0's) with the same request in front of the compaction trigger.

`scripts/cb_build_constraint_groups.py` puts them into `configs/cb_skills_handoff_only` (pi_0's documents) and
`configs/cb_skills_both` (e6 g01's documents). Do not edit the generated directories.
