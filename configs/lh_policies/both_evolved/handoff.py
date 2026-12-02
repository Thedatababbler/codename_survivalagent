def handoff(messages, state, tools):
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(starts) == 0:
        return messages
    cut = starts[-1]
    instruction = ("Write a brief for another agent that will continue this work from your text alone.\n"
                   "Restate the open request word for word. List what has been established so far, each item with the\n"
                   "identifier of its source, and what was tried without success. Then state exactly what remains to be\n"
                   "found. State facts only, do not speculate.")

    def render(turns):
        parts = []
        for m in turns:
            parts.append("## " + m["role"] + "\n" + m["content"])
        return "\n\n".join(parts)

    brief = tools.summarize(render(messages[1:cut]), instruction, state["summary_max_tokens"])
    result = tools.spawn(brief, "", int(0.3 * state["budget_left_tokens"]), state["sub_max_steps"])
    return messages[:2] + [{"summary": True, "content": brief}, {"summary": True, "content": result}] + messages[cut:]
