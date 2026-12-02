def decide(state):
    if "compact" not in state["step_actions"] and state["context"] >= 0.75:
        return "compact"
    return "none"
