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
        return ('Your earlier conversation was replaced by a summary. Whatever was only in the replaced turns is no longer in your\n'
                   'context; files you wrote are still on disk. Continue with the current operation.\n'
                   '\n'
                   'How to tell it worked: After a compaction `context` drops well below the trigger. Signs of a bad compaction: something a later operation\n'
                   'needs is neither in the summary, nor in the recent turns, nor on disk.')
    return ('Your context is nearly full. A turn that overflows the window is undone and its tokens are spent anyway. Make room\n'
                   'before taking in more: put what you must not lose where it survives, then run `compact`.\n'
                   '\n'
                   'How to tell it worked: After the reminder `context` should fall before the window overflows. A turn undone right after the reminder means\n'
                   'the reminder came too late or was ignored.')
```
