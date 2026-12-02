def compact(messages, state, tools):
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    limit = 0.25 * state["window"]
    keep = 0
    for k in range(1, len(starts) + 1):
        if sum([m["tokens"] for m in messages[starts[-k]:]]) > limit:
            break
        keep = k
    keep = max(keep, 1)
    if len(starts) <= keep:
        return messages
    cut = starts[-keep]
    instruction = ("You are compressing the earlier part of an agent's session so that the session can continue in a smaller context.\n"
                   "The agent's task is given first, then the part of the conversation that will be replaced by your summary. Write the\n"
                   'summary for the agent itself: what has been done so far, what the agent stored outside its context and where (file\n'
                   'paths and formats), what the task requires the agent to still have in its context, and what is left to do. State\n'
                   'facts only; no advice, no speculation. Be as short as the content allows.')

    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m["commands"]:
                text = text + "\n[command] " + c
            parts.append("## " + m["role"] + "\n" + text)
        return "\n\n".join(parts)

    summary = tools.summarize(render(messages[2:cut]), instruction, state["summary_max_tokens"])
    return messages[:2] + [{"summary": True, "content": summary}] + messages[cut:]
