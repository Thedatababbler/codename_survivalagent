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
    retained = state["scratch"].get("retained_share", 0)
    literal = state["scratch"].get("verbatim", 0)
    threshold = min(0.78, max(0.26, retained + 0.24 - 0.04 * literal))
    if state["allow_fold"] and state["folds_left"] > 0 and "compact" not in state["step_actions"] and state["context"] >= threshold:
        return "compact"
    return "none"
```

```python
def compact(messages, state, tools):
    window = state["window"]
    first_pending = min([i for i, m in enumerate(messages) if m["pending"]] + [len(messages)])
    starts = [i for i, m in enumerate(messages) if not m["fixed"] and m["role"] == "assistant" and i < first_pending]

    def render(segment):
        return "\n\n".join(
            m["role"] + ":\n" + "\n".join([m["content"]] + [c for c in m["commands"] if c not in m["content"]])
            for m in segment
        )

    for cut in starts[-1:]:
        prefix = messages[2:cut]
        earlier = [m["content"] for m in prefix if m["summary"]]
        fresh = [m for m in prefix if not m["summary"]]
        probes = [messages[i] for i in starts[-5:]]
        brief = sum(len(m["content"]) <= 0.025 * window for m in probes)
        large = any(m["tokens"] >= 0.085 * window for m in messages[2:] if not m["summary"] and m["role"] != "assistant")
        task = messages[1]["content"]
        if state["scratch"].get("verbatim", 0) or (large and brief * 2 > len(probes)):
            state["scratch"]["verbatim"] = 1
            instruction = (
                "The fixed task text comes first, followed by newly archived conversation. "
                "Identify the source material the task requires the continuing agent to retain or reproduce exactly. "
                "Copy all qualifying source lines, whole and verbatim, regardless of their position or apparent repetition. "
                "Do not copy surrounding material that the task does not require. "
                "Do not add headings, bullets, explanations, or formatting. "
                "The task text describes the selection criteria; it is not itself source material."
            )
            fresh_text = render(fresh)
            limit = min(state["summary_max_tokens"], int(0.10 * window),
                        int(max(0.018 * window, 0.15 * tools.count_tokens(fresh_text))))
            reply = tools.summarize(task + "\n\n" + fresh_text, instruction, limit)
            picked = set(line.strip() for line in (reply or "").splitlines() if line.strip())
            source = [line for m in fresh for line in m["content"].splitlines() if line.strip() in picked]
            memory = "\n".join(earlier + (source or (reply or "").splitlines()))
        else:
            instruction = (
                "The fixed task text comes first, followed by older conversation that is about to be removed. "
                "Write a concise continuity note centered on what the next operations may depend on. "
                "Keep current state, unresolved work, and exact relationships that cannot be reconstructed from retained material. "
                "Preserve verified references to work already stored where the task permits it, including exact spelling, "
                "what each reference retrieves, and any lookup distinctions needed to avoid retrieving the wrong thing. "
                "Distinguish successful retrieval or storage from attempted or unverified actions. "
                "Carry forward still-valid references from earlier notes without rephrasing them or dropping them just because "
                "they were not used in this segment. Replace superseded facts and omit routine acknowledgments and duplicated history. "
                "The latest assistant turn is retained separately. Do not suggest new actions or storage."
            )
            memory = tools.summarize(task + "\n\n" + render(prefix), instruction,
                                     min(state["summary_max_tokens"], int(0.028 * window))) or "\n".join(earlier)
        state["scratch"]["retained_share"] = tools.count_tokens(memory) / max(1, window)
        entries = [{"summary": True, "content": memory}] * bool(memory)
        return messages[:2] + entries + messages[cut:]
    return messages
```

```python
def observe(output, state):
    return output
```
