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
    done = state["step_actions"]
    if "compact" not in done and state["context"] >= 0.45:
        return "compact"
    return "none"
```

```python
def compact(messages, state, tools):
    window = state["window"]
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    limit = 0.14 * window
    keep = 0
    for k in range(1, len(starts) + 1):
        if sum([m["tokens"] for m in messages[starts[-k]:]]) > limit:
            break
        keep = k
    keep = max(1, min(keep, len(starts) - 1))
    cut = starts[-keep]
    cap = min(state["summary_max_tokens"], int(0.06 * window))
    words = int(0.04 * window) * 7 // 10
    instruction = ("You are compressing the earlier part of an agent's session so that the session can continue in a smaller context.\n"
                   "The agent's task is given first, then the part of the conversation that will be replaced by your summary. Write the\n"
                   'summary for the agent itself: what has been done so far, what the agent stored outside its context and where (file\n'
                   'paths and formats), what the task requires the agent to still have in its context, and what is left to do. If the text\n'
                   'begins with an earlier summary, carry forward its facts that still matter and drop only what is finished and no longer\n'
                   'needed. Keep exact names, paths, identifiers and values. State facts only; no advice, no speculation. Be as short as\n'
                   f'the content allows, and aim for at most about {words} words.')

    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m["commands"]:
                text = text + "\n[command] " + c
            parts.append("## " + m["role"] + "\n" + text)
        return "\n\n".join(parts)

    summary = tools.summarize(render(messages[2:cut]), instruction, cap)
    return messages[:2] + [{"summary": True, "content": summary}] + messages[cut:]
```

```python
def observe(output, state):
    return output
```
