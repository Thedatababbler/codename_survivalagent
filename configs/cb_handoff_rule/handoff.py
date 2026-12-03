def handoff(messages, state, tools):
    limit = 0.05 * state["window"]
    target = -1
    for i, m in enumerate(messages):
        if m["role"] == "user" and not m["fixed"] and not m["summary"] and not m["pending"] and m["tokens"] > limit:
            target = i
    if target < 0:
        return messages
    task = messages[1]["content"]
    material = messages[target]["content"]
    instruction = ("Another agent is working on the task described below and has just received the material that follows the task. "
                   "Its context is small, so only part of that material can stay in it. Treat the task as the criterion for choosing, "
                   "not as a request to carry it out. Reply with the parts of the material that the task requires the agent to keep, "
                   "or that its later steps will need, copied word for word and in their original order, and nothing else. "
                   "If no part has to be kept, say so in one line.")
    price = state["prices"][state["models"]["subagent_models"]["cheap"]]
    reply = 0.04 * state["window"]
    size = tools.count_tokens(task) + messages[target]["tokens"] + reply
    budget = 2 * (size * price["input"] + reply * price["output"])
    result = tools.spawn(task, material, budget, 1, 0, "cheap", instruction)
    if "the handoff failed" in result:
        return messages
    return messages[:target] + [{"summary": True, "content": result}] + messages[target + 1:]
