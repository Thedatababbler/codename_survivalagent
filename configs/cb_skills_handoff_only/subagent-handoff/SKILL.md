---
name: subagent-handoff
description: Baseline. No handoff is suggested; the executor may still call a worker on its own.
triggers: []
params:
  quota_share: 0.2
  mode: fixed
---
## Mechanism
A worker is a sub-agent that takes over part of a stage's implementation in a fresh context. The executor pauses
while it runs, the worker's quota is taken out of the stage first, and what it does not use comes back. A handoff
is only accepted when the memory file was updated after the last code change. This baseline never suggests one.

## What to do
If you hand work to a worker: update the memory file first, describe exactly which part of the stage the worker
should implement and what is already done, and give it a quota. After it returns, your context is replaced by the
memory file, so anything you need must be written there.

## Reading the readout
`subagents` counts all sub-agent calls of the round against their limit. A worker's quota is part of
`stage tokens` from the moment it starts.

## Checking it worked
After a handoff the memory file names what the worker finished and what is left, and the package still imports. A
worker that ends with nothing written back, or with most of its quota unused, was given the wrong piece of work.

## Functions

```python
def handoff(messages, state, tools):
    limit = 0.05 * state["window"]
    scratch = state["scratch"]
    target = -1
    for i, m in enumerate(messages):
        if m["role"] == "user" and not m["fixed"] and not m["summary"] and not m["pending"] and m["tokens"] > limit:
            if "failed_%d_%d" % (m["tokens"], len(m["content"])) not in scratch:
                target = i
    if target < 0:
        return messages
    reply = 0.04 * state["window"]
    others = 0
    for i, m in enumerate(messages):
        if i != target:
            others += m["tokens"]
    if others + reply > state["window"]:
        return messages
    task = messages[1]["content"]
    material = messages[target]["content"]
    nothing = "Nothing in this material has to be kept."
    instruction = ("Another agent is working on the task described below and has just received the material that follows the task. "
                   "Its context is small, so only part of that material can stay in it. Treat the task as the criterion for choosing, "
                   "not as a request to carry it out. Reply with the parts of the material that the task requires the agent to keep, "
                   "or that its later steps will need, copied word for word and in their original order, and nothing else. "
                   "If no part has to be kept, reply with this one line and nothing else: " + nothing)
    price = state["prices"][state["models"]["subagent_models"]["cheap"]]
    size = tools.count_tokens(task) + messages[target]["tokens"] + reply
    budget = 2 * (size * price["input"] + reply * price["output"])
    result = tools.spawn(task, material, budget, 1, 0, "cheap", instruction)
    if "the handoff failed" in result:
        scratch["failed_%d_%d" % (messages[target]["tokens"], len(material))] = 1
        return messages
    lines = result.split("\n")
    source = material.split("\n")
    wanted = {}
    dropped = 0
    said_nothing = ""
    for ln in lines[1:]:
        if not ln.strip():
            continue
        if ln in source:
            wanted[ln] = 1
        elif ln.strip() == nothing:
            said_nothing = ln
        else:
            dropped += 1
    scratch["dropped_lines"] = scratch.get("dropped_lines", 0) + dropped
    kept = [ln for ln in source if ln in wanted]
    if len(kept) == 0:
        if said_nothing == "" or dropped > 0:
            scratch["nothing_usable"] = scratch.get("nothing_usable", 0) + 1
            scratch["failed_%d_%d" % (messages[target]["tokens"], len(material))] = 1
            return messages
        kept = [said_nothing]
    text = lines[0] + "\n" + "\n".join(kept)
    if others + tools.count_tokens(text) + 0.01 * state["window"] > state["window"]:
        scratch["too_large"] = scratch.get("too_large", 0) + 1
        scratch["failed_%d_%d" % (messages[target]["tokens"], len(material))] = 1
        return messages
    return messages[:target] + [{"summary": True, "content": text}] + messages[target + 1:]
```
