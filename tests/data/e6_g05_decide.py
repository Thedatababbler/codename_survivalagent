def decide(state):
    scratch = state["scratch"]
    done = state["step_actions"]
    context = state["context"]

    if len(done) == 0:
        previous = scratch.get("previous_context", context)
        rise = context - previous
        prior_rise = scratch.get("previous_rise", 0)
        scratch["steady_growth"] = (
            0.11 <= rise <= 0.15 and 0.11 <= prior_rise <= 0.15
        )
        scratch["previous_rise"] = rise

        was = scratch.get("reminder_on", 0)
        now = 0
        if context >= 0.9:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"

    if "compact" in done:
        scratch["previous_rise"] = 0

    if "compact" not in done:
        if context >= 0.75:
            return "compact"
        if (context >= 0.69 and scratch.get("steady_growth", False)
                and state["steps_since_compaction"] >= 3
                and not state["just_rolled_back"]):
            return "compact"

    scratch["previous_context"] = context
    return "none"
