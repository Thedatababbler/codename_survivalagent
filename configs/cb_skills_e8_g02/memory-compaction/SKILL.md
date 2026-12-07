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
    context = state["context"]
    left = state.get("cost_left")
    threshold = 0.71
    if left is not None:
        folds = state["folds_left"]
        step = max(1, state["step_cost"])
        if folds > 0 and state["allow_fold"]:
            threshold = 0.70
            if left < step * folds * 5:
                threshold = 0.64
            if left < step * folds * 3:
                threshold = 0.55
            if folds <= 2 and left > step * folds * 8:
                threshold = 0.80
        else:
            threshold = 1.01
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = 0
        if context >= 0.9:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if "compact" not in done and context >= threshold:
        return "compact"
    return "none"
```

```python
def compact(messages, state, tools):
    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m["commands"]:
                text = text + "\n[command] " + c
            parts.append("## " + m["role"] + "\n" + text)
        return "\n\n".join(parts)

    window = state["window"]
    maximum = state["summary_max_tokens"]
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if state.get("cost_left") is None:
        keep = 0
        for k in range(1, len(starts) + 1):
            if sum(m["tokens"] for m in messages[starts[-k]:]) > 0.25 * window:
                break
            keep = k
        keep = max(keep, 1)
        if len(starts) <= keep:
            return messages
        cut = starts[-keep]
        instruction = ("You are compressing the earlier part of an agent's session so that the session can continue in a smaller context.\n"
                       "The agent's task is given first, then the part of the conversation that will be replaced by your summary. Write the\n"
                       "summary for the agent itself: what has been done so far, what the agent stored outside its context and where (file\n"
                       "paths and formats), what the task requires the agent to still have in its context, and what is left to do. State\n"
                       "facts only; no advice, no speculation. Be as short as the content allows.")
        summary = tools.summarize(render(messages[2:cut]), instruction, maximum)
        return messages[:2] + [{"summary": True, "content": summary}] + messages[cut:]

    cut = len(messages)
    for i, m in enumerate(messages):
        if m["pending"]:
            cut = i
            if m["role"] != "user":
                earlier = [j for j in starts if j < i]
                if earlier:
                    cut = earlier[-1]
            break
    if cut <= 2:
        return messages

    split = 2
    while split < cut and messages[split]["summary"]:
        split = split + 1
    if split == cut:
        return messages
    previous = "\n".join(m["content"] for m in messages[2:split])
    retained = sum(m["tokens"] for m in messages[:2] + messages[cut:])
    available = int(window * 0.95 - retained) - tools.count_tokens(previous)
    cap = min(maximum, int(0.09 * window), available)
    if cap < min(maximum, int(0.035 * window)):
        return messages

    instruction = ("The task description comes first. Use it to identify what information must survive from the following conversation. "
                   "Inspect all supplied turns. Preserve every item the task requires the agent to retain. "
                   "When the original wording matters, copy the source lines verbatim, including identifiers, punctuation, and spacing. "
                   "Do not replace required records with examples, ranges, counts, or a description of how to recover them. "
                   "Keep distinct required items in their original order. For changing state, preserve changes and their scope accurately. "
                   "Omit incidental conversation and commentary about the summary itself.")
    task_text = messages[1]["content"] + "\n\n"
    summary = tools.summarize(task_text + render(messages[split:cut]), instruction, cap)
    content = "\n".join(part for part in [previous, summary] if part)
    if not content or retained + tools.count_tokens(content) >= window:
        return messages
    return messages[:2] + [{"summary": True, "content": content}] + messages[cut:]
```

```python
def observe(output, state):
    return output
```
