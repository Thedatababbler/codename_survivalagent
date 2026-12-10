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
    def matches(line, mode, key):
        if mode == "start":
            return line.startswith(key)
        if mode == "end":
            return line.endswith(key)
        return key in line

    scratch = state["scratch"]
    left = state.get("cost_left")
    key = scratch.get("literal_prefix")
    if left is None or not key or scratch.get("live_state"):
        return messages
    scratch["audit_context"] = state["context"]
    scratch["audit_ok"] = 0
    scratch["audit_installed"] = 0

    start = 2
    while start < len(messages) and messages[start]["summary"] and not messages[start]["pending"]:
        start = start + 1
    cut = len(messages)
    last_assistant = -1
    for i in range(start, len(messages)):
        m = messages[i]
        if m["pending"]:
            cut = i
            if m["role"] != "user" and last_assistant >= start:
                cut = last_assistant
            break
        if m["role"] == "assistant":
            last_assistant = i
    if cut <= start:
        return messages

    window = state["window"]
    task = messages[1]["content"]
    brief_lines = task.splitlines()
    records = []
    fresh = messages[start:cut]
    for m in fresh:
        if m["fixed"] or m["pending"] or m["summary"]:
            return messages
        if m["role"] != scratch["literal_role"]:
            continue
        lines = m["content"].splitlines()
        chosen = [i for i, line in enumerate(lines) if matches(line, scratch["literal_mode"], key)]
        if m["tokens"] >= scratch["literal_large"]:
            if len(chosen) < max(1, 0.45 * scratch["literal_min"]) or len(chosen) > 2 * scratch["literal_max"]:
                return messages
        records.extend(lines[i] for i in chosen)
        if chosen:
            taken = set(chosen)
            other = [i for i, line in enumerate(lines) if i not in taken and line.strip() and len(line) < 0.018 * window]
            sample = [chosen[0], chosen[-1]]
            if other:
                sample.extend(other[j * (len(other) - 1) // 3] for j in range(4))
            brief_lines.extend(lines[i] for i in sorted(set(sample)) if len(lines[i]) < 0.018 * window)
    if not records:
        return messages

    brief = "\n".join(brief_lines)
    if tools.count_tokens(brief) > min(0.08 * window, 0.38 * state["sub_max_window"]):
        return messages
    older = [m["content"] for m in messages[2:start] if not m["content"].startswith("[Sub-agent result]\n")]
    content = "\n".join(older + records)
    size = tools.count_tokens(content)
    retained = sum(m["tokens"] for m in messages[:2] + messages[cut:])
    displaced = sum(m["tokens"] for m in fresh)
    new_size = tools.count_tokens("\n".join(records))
    if retained + size + 0.04 * window >= window or new_size >= 0.35 * displaced:
        return messages

    step = max(1, state["step_cost"])
    budget = min(left - 0.70 * step, max(0.07 * window, 0.85 * step))
    limit = state.get("sub_max_budget")
    if limit is not None:
        budget = min(budget, limit)
    if budget <= 0 or state["sub_max_steps"] < 1:
        return messages
    instruction = ("Conclude immediately without using the shell. The task description is followed by a small ordered "
                   "sample of source lines from recently completed work. Audit which details the task requires to "
                   "survive verbatim and whether the sample suggests any exception to retaining only the relevant "
                   "source lines. Report only a brief finding about that distinction, without quoting or reproducing "
                   "the records. Do not claim to have audited unsupplied material.")
    scratch["audit_before"] = left
    result = tools.spawn(brief, "", budget, 1, 0, "cheap", instruction)
    if not result or not result.startswith("[Sub-agent result]\n") or not result.partition("\n")[2].strip():
        return messages
    result_size = tools.count_tokens(result)
    if retained + size + result_size >= window or new_size + result_size >= 0.65 * displaced:
        return messages
    scratch["audit_ok"] = 1
    scratch["audit_installed"] = 1
    density = new_size / max(1, displaced)
    scratch["record_density"] = 0.6 * scratch.get("record_density", density) + 0.4 * density
    return messages[:2] + [{"summary": True, "content": content},
                           {"summary": True, "content": result}] + messages[cut:]
```
