def decide(state):
    done = state["step_actions"]
    growth = state["growth"]
    if "handoff" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:
        if len(growth) == 0 or growth[-1] >= 0.05:
            return "handoff"
    return "none"
