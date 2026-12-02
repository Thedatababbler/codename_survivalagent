def decide(state):
    done = state["step_actions"]
    if state["context"] < 0.75 or "compact" in done or "handoff" in done:
        return "none"
    if state["handoffs_left"] > 0 and state["handoffs_this_question"] == 0 and state["budget_used_share"] <= 0.6:
        return "handoff"
    return "compact"
