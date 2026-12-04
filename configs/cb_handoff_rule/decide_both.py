def decide(state):
    scratch = state["scratch"]
    done = state["step_actions"]
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = 0
        if state["context"] >= 0.9:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if "handoff" not in done and "compact" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:
        return "handoff"
    if "compact" not in done and state["context"] >= 0.75:
        return "compact"
    return "none"
