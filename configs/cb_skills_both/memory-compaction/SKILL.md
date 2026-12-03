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
    growth = state["growth"]
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = 0
        if state["context"] >= 0.9:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if "handoff" not in done and "compact" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:
        if len(growth) == 0 or growth[-1] >= 0.05:
            return "handoff"
    if "compact" not in done and state["context"] >= 0.75:
        return "compact"
    return "none"
```

```python
def compact(messages, state, tools):
    window = state["window"]
    pending = len(messages)
    for i, m in enumerate(messages):
        if m["pending"]:
            pending = i
            break

    cut = 0
    suffix_tokens = 0
    for i in range(len(messages) - 1, 1, -1):
        m = messages[i]
        suffix_tokens = suffix_tokens + m["tokens"]
        if i <= pending and m["role"] == "assistant" and not m["summary"]:
            if cut == 0 or suffix_tokens <= 0.22 * window:
                cut = i
    if cut == 0:
        return messages

    archive = [m for m in messages[2:cut] if m["summary"]]
    fresh = [m for m in messages[2:cut] if not m["summary"]]
    if not fresh:
        return messages

    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for command in m.get("commands", []):
                text = text + "\n" + command
            parts.append(m["role"] + ":\n" + text)
        return "\n\n".join(parts)

    task = "Original task:\n" + messages[1]["content"] + "\n\n"
    instruction = (
        "Make a durable record of this portion of a continuing session. Read the original task as the "
        "criterion for selecting information, not as a request to perform the task now. Identify what "
        "the task explicitly requires the agent to retain and what later operations or final grading "
        "would need. Retain every qualifying item in this portion, not merely examples, totals, or a "
        "description of what appeared. Where wording or literal data matter, copy the complete relevant "
        "source text verbatim, preserving case, punctuation, and order. Preserve distinctions and "
        "repeated occurrences when they matter. Do not paraphrase exact evidence or replace it with an "
        "acknowledgment. For evolving work, preserve actions, their outcomes, exact changes to state, "
        "and unresolved dependencies; distinguish intended changes from completed ones. This record "
        "will follow earlier records, so do not infer missing history or assume an earlier value "
        "has been superseded without evidence. Omit unrelated bulk and routine acknowledgments. "
        "Do not spend space restating the original task unless a requirement was clarified or changed."
    )
    batches = []
    batch = []
    weight = 0
    for m in fresh:
        if (batch and len(batches) < 2 and m["role"] == "user"
                and weight + m["tokens"] > 0.43 * window):
            batches.append(batch)
            batch = []
            weight = 0
        batch.append(m)
        weight = weight + m["tokens"]
    batches.append(batch)

    cap = int(min(state["summary_max_tokens"], 0.25 * window))
    added = []
    for batch in batches:
        text = tools.summarize(task + "Session material in order:\n" + render(batch), instruction, cap)
        added.append({"summary": True, "content": text})

    base_size = sum([m["tokens"] for m in messages[:2] + messages[cut:]])
    added_size = sum([tools.count_tokens(m["content"]) + 8 for m in added])
    archive_size = sum([m["tokens"] for m in archive])
    archive_limit = min(0.46 * window, 0.73 * window - base_size) - added_size

    if archive_size > archive_limit and len(archive) >= 2:
        excess = archive_size - archive_limit
        count = 0
        selected_size = 0
        for m in archive:
            count = count + 1
            selected_size = selected_size + m["tokens"]
            if count >= 2 and selected_size >= max(0.14 * window, 2 * excess):
                break
        merge_cap = int(min(cap, max(0.03 * window, selected_size - max(excess, 0.15 * selected_size))))
        merge_instruction = (
            "Consolidate the oldest portion of a continuing record using the original task to judge "
            "relevance. Keep all evidence explicitly designated for retention. Copy exact evidence "
            "verbatim and leave distinct occurrences distinct when the task cares about them. "
            "Preserve chronological dependencies, precise state changes, and unresolved work. "
            "Remove redundant narration and obsolete tentative interpretations before removing any "
            "evidence. Do not drop a fact merely because it is old, or assume it is repeated elsewhere."
        )
        text = tools.summarize(
            task + "Earlier records in order:\n" + "\n\n".join([m["content"] for m in archive[:count]]),
            merge_instruction,
            merge_cap
        )
        archive = [{"summary": True, "content": text}] + archive[count:]
        archive_size = tools.count_tokens(text) + 8 + sum([m["tokens"] for m in archive[1:]])

    if base_size + archive_size + added_size > 0.99 * window:
        return messages
    return messages[:2] + archive + added + messages[cut:]
```

```python
def observe(output, state):
    return output
```
