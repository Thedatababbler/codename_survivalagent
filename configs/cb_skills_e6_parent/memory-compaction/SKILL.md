---
name: memory-compaction
description: Baseline. The framework summarises the older conversation whenever the context is three quarters full.
triggers: []
params: {}
---
## Mechanism
The executor's context has a fixed window and the input it is given is larger than the window. Before every call for as long as the
context is at or above the trigger, the framework replaces the older turns with a summary written by a separate model call and
keeps as they are the most recent turns that together take at most `keep_recent_share` of the window (at least the newest one). Each compaction takes one from the run's compaction pool; the summary
call's tokens are charged to the run. The memory file is not required first.

## What to do
Your earlier conversation was replaced by a summary. Whatever was only in the replaced turns is no longer in your
context; files you wrote are still on disk. Continue with the current operation.

## Reading the readout
`context` is the share of the window in use. `compressions` counts the compactions used out of the pool. A turn
that would overflow the window is undone and must be retried after compacting.

## Checking it worked
After a compaction `context` drops well below the trigger. Signs of a bad compaction: something a later operation
needs is neither in the summary, nor in the recent turns, nor on disk.

## Functions

```python
def decide(state):
    scratch = state["scratch"]
    done = state["step_actions"]
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = 0
        if state["context"] >= 0.9:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if "compact" not in done and state["context"] >= 0.75:
        return "compact"
    return "none"
```

```python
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
    material = messages[2:cut]
    instruction = ("You are compressing displaced parts of an agent's session so the session can continue in a smaller context.\n"
                   "Produce one consolidated, fact-dense record for the agent itself.\n"
                   "Preserve exact information needed to continue: requirements and restrictions, facts and data gathered, completed actions,\n"
                   "decisions and reasons, current state, unresolved questions, pending work, and precise values or wording that may matter.\n"
                   "Use both any existing record and the newer conversation material. Remove duplication while retaining distinctions and dependencies.\n"
                   "State facts only, do not speculate, and do not rely on information being saved outside the conversation.")
    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m.get("commands", []):
                text = text + "\n[command] " + c
            parts.append("## " + m["role"] + "\n" + text)
        return "\n\n".join(parts)
    summary = tools.summarize(render(material), instruction, state["summary_max_tokens"])
    result = messages[:2]
    result.append({"summary": True, "content": summary})
    result.extend(messages[cut:])
    return result
```

```python
def observe(output, state):
    return output
```
