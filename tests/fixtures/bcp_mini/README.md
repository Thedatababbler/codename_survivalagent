# Test fixture: a made-up mini corpus

**This is not BrowseComp-Plus and does not stand in for it.** `make_fixture.py` invents 40 short documents about
"observatories" of a "fixture valley" and 10 questions about their invented "code words" (5 answered by one
document, 5 needing two). It exists only so that the positive controls of the local stack
(`scripts/positive_control_local.py`) can run retrieval, answering and sealed scoring end to end with scripted
models. No result on it means anything about a model or a method.
