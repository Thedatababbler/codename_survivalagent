---
name: memory-compaction
description: Preserve earlier summarized information while keeping the summary bounded and retaining enough recent context to continue safely.
triggers: []
params: {}
---
## Mechanism
The framework replaces older turns with a bounded summary whenever the context reaches the trigger. Earlier summary text is carried forward word for word until the summary cap would be exceeded; then only its older portion is rewritten while its newest portion remains protected. The newest turns are retained separately, using the configured share of the context window.

## What to do
Your earlier conversation was replaced by a summary. Treat the summary and the retained recent turns as the authoritative context for continuing the current operation. Recover the task's required facts, decisions, constraints, and unfinished work from them before proceeding. Continue with the current operation, and do not assume that omitted earlier details are still available.

## Reading the readout
`context` is the share of the window in use. `compressions` counts the compactions used out of the pool. A turn that would overflow the window is undone and must be retried after compacting. After compaction, verify that the summary still contains the facts and constraints needed for the next operation.

## Checking it worked
After a compaction, context should fall below the trigger and the summary should preserve the task's required information, important decisions, constraints, and next steps. A bad compaction is one in which information needed by a later operation is absent from both the summary and the retained recent turns, unless the task allows that information to be kept outside the context.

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
    if "compact" not in done and state["context"] >= 0.8:
        return "compact"
    return "none"
```

```python
def compact(messages, state, tools):
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    limit = 0.2 * state["window"]
    keep = 0
    for k in range(1, len(starts) + 1):
        if sum([m["tokens"] for m in messages[starts[-k]:]]) > limit:
            break
        keep = k
    keep = max(keep, 1)
    if len(starts) <= keep:
        return messages
    cut = starts[-keep]
    instruction = ('Write a concise, factual summary for the agent that will continue the task. Preserve everything the task instructions require to be kept, together with the facts, constraints, decisions, results, and unresolved work needed to complete the task. Preserve important relationships and exact values when they matter. Include relevant actions already taken and their outcomes. If information was kept outside the context where the task allows it, identify where it was kept and how it can be recovered. Remove repetition and incidental dialogue, but do not omit required content merely because it appeared in an earlier summary.')

    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m["commands"]:
                text = text + "\n[command] " + c
            parts.append("## " + m["role"] + "\n" + text)
        return "\n\n".join(parts)

    def tokens(x):
        return tools.count_tokens(x)

    def split_oldest(text, keep_tokens):
        lines = text.split("\n")
        k = len(lines)
        while k > 0 and tokens("\n".join(lines[k - 1:])) <= keep_tokens:
            k = k - 1
        return ["\n".join(lines[:k]), "\n".join(lines[k:])]

    def cut_to(text, room):
        lines = text.split("\n")
        k = len(lines)
        while k > 0 and tokens("\n".join(lines[:k])) > room:
            k = k - 1
        return "\n".join(lines[:k])

    cap = max(1, int(0.25 * state["window"]))
    turns = messages[2:cut]
    previous = None
    if len(turns) > 0 and turns[0]["summary"]:
        previous = turns[0]["content"].split("\n", 1)[-1]
        turns = turns[1:]
    new = tools.summarize(render(turns), instruction, state["summary_max_tokens"])
    text = new
    if previous is not None:
        carried = previous.rstrip("\n")
        if tokens(carried + "\n\n" + new) > cap:
            halves = split_oldest(carried, cap // 2)
            old = halves[0]
            tail = halves[1]
            pieces = [tail]
            if old.strip() != "":
                short = tools.summarize("## user\n[Context compacted: summary of your earlier work in this session]\n" + old,
                                        instruction, state["summary_max_tokens"])
                room = cap - tokens(tail + "\n\n" + new)
                fit = short
                if tokens(short) > room:
                    fit = cut_to(short, max(0, room))
                pieces = [fit, tail]
            carried = "\n\n".join([x for x in pieces if x.strip() != ""])
            if tokens(carried + "\n\n" + new) > cap:
                carried = split_oldest(carried, max(0, cap - tokens(new) - 2))[1]
        if carried.strip() != "":
            text = carried + "\n\n" + new
    return messages[:2] + [{"summary": True, "content": text}] + messages[cut:]
```
