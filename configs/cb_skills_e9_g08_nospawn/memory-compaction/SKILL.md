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
    def plan(context, floor, growth, density, folds, passes, audit, budget, unit, reply):
        horizon = 60
        fresh = max(0, context - floor)
        best_n = 0
        best_cost = budget
        best_first = False
        layer = {}
        for n in range(horizon + 1):
            spent = n * (unit * context + reply) + unit * growth * n * (n - 1) * 0.5
            if spent > budget or (n and context + (n - 1) * growth >= 0.91):
                break
            best_n = n
            best_cost = spent
            if n < horizon and fresh + n * growth >= 0.78 * growth:
                layer[n] = (spent, n == 0)
        for used in range(folds + passes):
            next_layer = {}
            charge = audit if used >= folds else 0
            for start, (spent, first) in layer.items():
                low = floor + density * (fresh + start * growth)
                if spent + charge >= budget:
                    continue
                for length in range(1, horizon - start + 1):
                    if low + (length - 1) * growth >= 0.91:
                        break
                    total = spent + charge + length * (unit * low + reply) + unit * growth * length * (length - 1) * 0.5
                    if total > budget:
                        break
                    end = start + length
                    if end > best_n or (end == best_n and total < best_cost):
                        best_n = end
                        best_cost = total
                        best_first = first
                    if end < horizon:
                        old = next_layer.get(end)
                        if old is None or total < old[0]:
                            next_layer[end] = (total, first)
            if not next_layer:
                break
            layer = next_layer
        return best_first

    scratch = state["scratch"]
    done = state["step_actions"]
    context = state["context"]
    left = state.get("cost_left")
    threshold = 0.635
    if left is not None:
        folds = state["folds_left"] if state["allow_fold"] else 0
        step = max(1, state["step_cost"])
        unit = 0.2 * state["window"]
        threshold = 1.01
        if len(done) == 0:
            delta = context - scratch.get("call_context", context)
            if 0.018 <= delta <= 0.23:
                scratch["call_growth"] = 0.60 * scratch.get("call_growth", delta) + 0.40 * delta
            scratch["call_context"] = context
        if "compact" in done:
            scratch["fold_floor"] = context
            scratch["call_context"] = context
        if "handoff" in done and scratch.get("audit_installed"):
            scratch["fold_floor"] = context
            scratch["call_context"] = context
            actual = scratch.get("audit_before", left) - left
            if actual > 0:
                scratch["audit_price"] = 0.55 * actual + 0.45 * scratch.get("audit_price", actual)
            scratch["audit_installed"] = 0
        if folds > 0:
            threshold = 0.70
            if left < step * folds * 5:
                threshold = 0.64
            if left < step * folds * 3:
                threshold = 0.55
            if folds <= 2 and left > step * folds * 8:
                threshold = 0.80
            if scratch.get("live_state"):
                reply = max(0, step - unit * context)
                typical = reply + unit * 0.40
                threshold = 0.66
                if left < typical * (4 * folds + 2):
                    threshold = 0.59
                if folds <= 2 and left > typical * (5 * folds + 3):
                    threshold = 0.74
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = int(context >= 0.9)
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if left is not None and scratch.get("literal_prefix") and not scratch.get("live_state"):
        if "compact" in done or ("handoff" in done and context < scratch.get("audit_context", context) - 0.035):
            return "none"
        floor = scratch.get("fold_floor", 0.19)
        growth = scratch.get("call_growth", 0.10)
        density = min(0.30, max(0.01, scratch.get("record_density", 0.07)))
        reply = max(0, step - unit * context)
        audit = scratch.get("audit_price", 0.009 * state["window"])
        can_pass = (state["allow_handoff"] and state["handoffs_left"] > 0
                    and state["handoffs_failed"] < 2 and state["sub_max_steps"] > 0
                    and "handoff" not in done and left > audit + unit * floor + reply
                    and (scratch.get("audit_ok", 1) or context >= scratch.get("audit_context", 0) + 0.5 * growth))
        passes = state["handoffs_left"] if can_pass else 0
        viable = folds + passes > 0 and context - floor >= 0.78 * growth
        if viable:
            budget = max(0, left - max(0.20 * step, 0.012 * state["window"]))
            act = plan(context, floor, growth, density, folds, passes, audit, budget, unit, reply)
            if act or context >= 0.89 or left < 1.30 * step:
                if folds > 0:
                    return "compact"
                if can_pass:
                    return "handoff"
        return "none"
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

    def matches(line, mode, key):
        if mode == "start":
            return line.startswith(key)
        if mode == "end":
            return line.endswith(key)
        return key in line

    def normalized(line):
        line = line.strip().strip("`").strip()
        head, sep, tail = line.partition(" ")
        if sep and (head in ("-", "*", ">") or head.rstrip(".)").isdigit()):
            line = tail.strip().strip("`").strip()
        return " ".join(line.split())

    def learn(turns, reply, task):
        examples = [normalized(line) for line in reply.splitlines()]
        examples = [line for line in examples if line]
        exact = set(examples)
        if len(exact) < 4:
            return None
        task_words = set(word.strip("'\"`.,:;()") for word in task.split())
        best = None
        best_score = 0
        for role in sorted(set(m["role"] for m in turns if m["role"] != "assistant")):
            source = [(m["tokens"], m["content"].splitlines()) for m in turns if m["role"] == role]
            items = []
            accepted = {}
            seeds = []
            for i, (n, lines) in enumerate(source):
                for line in lines:
                    clean = normalized(line)
                    if not clean:
                        continue
                    hit = clean in exact
                    if hit:
                        accepted[clean] = True
                    elif len(clean) >= 18:
                        for e in examples:
                            if min(len(e), len(clean)) < 18 or min(len(e), len(clean)) < 0.63 * max(len(e), len(clean)):
                                continue
                            if e in clean or clean in e:
                                accepted[e] = True
                                hit = True
                                break
                    items.append((i, line, hit))
                    if hit:
                        seeds.append((i, line))
            if len(seeds) < 4 or len(set(i for i, line in seeds)) < 2:
                continue
            if sum(len(e) for e in examples if e in accepted) < 0.74 * sum(len(e) for e in examples):
                continue
            features = {}
            stride = max(1, len(seeds) // 18)
            for i, line in seeds[::stride][:20]:
                for k in range(3, min(30, len(line)) + 1):
                    a = line[:k]
                    b = line[-k:]
                    if len(a.strip()) >= 3:
                        features[("start", a)] = True
                    if len(b.strip()) >= 3:
                        features[("end", b)] = True
                for w in line.split()[:32]:
                    for key in (w, w.strip("'\"`.,:;()")):
                        if 3 <= len(key) <= 45:
                            features[("inside", key)] = True
                for key in task_words:
                    if 3 <= len(key) <= 45 and key in line:
                        features[("inside", key)] = True
            probes = seeds[::max(1, len(seeds) // 16)][:18]
            for mode, key in sorted(features):
                if sum(matches(line, mode, key) for i, line in probes) < 0.77 * len(probes):
                    continue
                support = key.strip() in task
                selected = [(i, line, hit) for i, line, hit in items if matches(line, mode, key)]
                found = sum(hit for i, line, hit in selected)
                if found < 4 or len(set(i for i, line, hit in selected if hit)) < 2:
                    continue
                recall = found / len(seeds)
                precision = found / len(selected)
                if recall < 0.88 or precision < 0.88:
                    continue
                if not support and (recall < 0.96 or precision < 0.96):
                    continue
                grouped = [0 for n, lines in source]
                for i, line, hit in selected:
                    grouped[i] = grouped[i] + 1
                large = int(0.65 * min(n for (n, lines), count in zip(source, grouped) if count))
                counts = [count for (n, lines), count in zip(source, grouped) if n >= large]
                if len(counts) < 2 or min(counts) == 0:
                    continue
                score = recall + precision + 0.06 * int(support) - 0.001 * len(key)
                if score > best_score:
                    best_score = score
                    best = (role, mode, key, large, min(counts), max(counts), "\n".join(line for i, line, hit in selected))
        return best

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

    scratch = state["scratch"]
    cut = len(messages)
    for i, m in enumerate(messages):
        if m["pending"]:
            cut = i
            if m["role"] != "user":
                earlier = [j for j in starts if j < i]
                if earlier:
                    cut = earlier[-1]
            break
    split = 2
    while split < cut and messages[split]["summary"]:
        split = split + 1
    if split >= cut:
        return messages

    fresh = messages[split:cut]
    fresh_size = sum(m["tokens"] for m in fresh)
    replies = [m["tokens"] for m in fresh if m["role"] == "assistant"]
    live = bool(scratch.get("live_state"))
    if len(replies) >= 2 and sum(n >= 0.02 * window for n in replies) * 2 >= len(replies):
        live = True
        scratch["live_state"] = 1
    previous = "\n".join(m["content"] for m in messages[2:split])
    task = messages[1]["content"]
    retained = sum(m["tokens"] for m in messages[:2] + messages[cut:])
    room = int(window * 0.95 - retained)
    previous_size = tools.count_tokens(previous)
    summary = ""
    key = scratch.get("literal_prefix")
    if key and not live:
        batches = []
        valid = True
        for m in fresh:
            if m["role"] != scratch["literal_role"]:
                continue
            batch = [line for line in m["content"].splitlines() if matches(line, scratch["literal_mode"], key)]
            if m["tokens"] >= scratch["literal_large"]:
                if len(batch) < max(1, 0.45 * scratch["literal_min"]) or len(batch) > 2 * scratch["literal_max"]:
                    valid = False
            batches.extend(batch)
        if valid and batches:
            candidate = "\n".join(batches)
            if tools.count_tokens(candidate) < room - previous_size:
                summary = candidate
        if not summary:
            scratch.pop("literal_prefix", None)

    if not summary:
        instruction = ("The task description comes first. Use it to identify what information must survive from the following conversation. "
                       "Inspect all supplied turns. Preserve every item the task requires the agent to retain. "
                       "When the original wording matters, copy the source lines verbatim, including identifiers, punctuation, and spacing. "
                       "Do not replace required records with examples, ranges, counts, or a description of how to recover them. "
                       "Keep distinct required items in their original order. For changing state, preserve changes and their scope accurately. "
                       "Omit incidental conversation and commentary about the summary itself.")
        if live:
            cap = min(maximum, int(0.13 * window), room)
            if cap < min(maximum, int(0.045 * window)):
                return messages
            instruction = instruction + (" Reconcile the earlier retained state with the completed turns to produce a self-contained continuation record. "
                                         "For state that the task treats as replaceable, keep one complete current representation, not multiple snapshots or an update log. "
                                         "Check unchanged values as well as changes. Do not infer missing values. "
                                         "Retain historical facts and exact records wherever the task still requires them. "
                                         "Use the most compact complete representation consistent with the task.")
            summary = tools.summarize(task + "\n\n" + render(messages[2:cut]), instruction, cap)
            if not summary.strip() or tools.count_tokens(summary) >= cap:
                return messages
        else:
            cap = min(maximum, int(0.09 * window), room - previous_size)
            if cap < min(maximum, int(0.035 * window)):
                return messages
            summary = tools.summarize(task + "\n\n" + render(fresh), instruction, cap)
            if not summary.strip():
                return messages
            rule = learn(fresh, summary, task)
            if rule is not None:
                role, mode, key, large, low, high, candidate = rule
                size = tools.count_tokens(candidate)
                if size < min(room - previous_size, 0.20 * fresh_size):
                    scratch["literal_prefix"] = key
                    scratch["literal_role"] = role
                    scratch["literal_mode"] = mode
                    scratch["literal_large"] = large
                    scratch["literal_min"] = low
                    scratch["literal_max"] = high
                    summary = candidate

    content = summary
    if previous and not live:
        content = previous + "\n" + summary
    size = tools.count_tokens(content)
    if not content.strip() or retained + size >= window:
        return messages
    if size >= sum(m["tokens"] for m in messages[2:cut]):
        return messages
    if not live and scratch.get("literal_prefix"):
        density = tools.count_tokens(summary) / max(1, fresh_size)
        scratch["record_density"] = 0.65 * density + 0.35 * scratch.get("record_density", density)
    return messages[:2] + [{"summary": True, "content": content}] + messages[cut:]
```

```python
def observe(output, state):
    return output
```
