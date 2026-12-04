def decide(state):
    done = state["step_actions"]
    if "handoff" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:
        return "handoff"
    return "none"
