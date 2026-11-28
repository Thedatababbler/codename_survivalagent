---
name: token-reminder
description: Baseline. One reminder when the context is nearly full.
triggers: []
params: {}
---
## Mechanism
The executor's context has a fixed window. A turn that would overflow it is undone. This skill sends the executor
one reminder shortly before that point. It changes nothing in the context by itself.

## What to do
Your context is nearly full. A turn that overflows the window is undone and its tokens are spent anyway. Make room
before taking in more: put what you must not lose where it survives, then run `compact`.

## Reading the readout
`context` is the share of the window in use. `round tokens` is the share of the run's token allowance already
used; the run ends when it is used up.

## Checking it worked
After the reminder `context` should fall before the window overflows. A turn undone right after the reminder means
the reminder came too late or was ignored.

## Functions

```python
def remind(state):
    if state["just_compacted"]:
        return ("Your earlier conversation was replaced by a summary. Treat the summary and the retained recent turns as the authoritative context for continuing the current operation. Recover the task's required facts, decisions, constraints, and unfinished work from them before proceeding. Continue with the current operation, and do not assume that omitted earlier details are still available.\n"
                   '\n'
                   "How to tell it worked: After a compaction, context should fall below the trigger and the summary should preserve the task's required information, important decisions, constraints, and next steps. A bad compaction is one in which information needed by a later operation is absent from both the summary and the retained recent turns, unless the task allows that information to be kept outside the context.")
    return ('Your context is nearly full. A turn that overflows the window is undone and its tokens are spent anyway. Make room\n'
                   'before taking in more: put what you must not lose where it survives, then run `compact`.\n'
                   '\n'
                   'How to tell it worked: After the reminder `context` should fall before the window overflows. A turn undone right after the reminder means\n'
                   'the reminder came too late or was ignored.')
```
