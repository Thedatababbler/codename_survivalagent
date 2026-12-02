def decide(state):
    if "handoff" not in state["step_actions"] and state["context"] >= 0.75:
        return "handoff"
    return "none"
