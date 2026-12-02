"""The program's own token counter (user decision 2026-12-02, item 6).

One counter per served model, built from its tokenizer's files, which are prepared at deployment under
``paths.tokenizers`` (``scripts/lh_prepare_tokenizer.py``); nothing is fetched at run time. The trigger of every
context decision, the window check and the accounting all use the same counter; what a server reports is never used.

    "tiktoken:<encoding>"   <paths.tokenizers>/tiktoken/ holds the encoding's cache file
    "hf:<name>"             <paths.tokenizers>/<name>/tokenizer.json (the ``tokenizers`` library)
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from orchestra import site as SITE

MESSAGE_OVERHEAD = 4            # per message: the role and the separators of a chat template, as a fixed allowance
_TIKTOKEN_URLS = {"o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
                  "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"}
_CACHE: dict[str, "Counter"] = {}


class TokenizerMissing(RuntimeError):
    """The tokenizer's files are not where the deployment should have put them."""


def tiktoken_cache_file(encoding: str, root: Path | None = None) -> Path:
    if encoding not in _TIKTOKEN_URLS:
        raise TokenizerMissing(f"tiktoken encoding {encoding!r} is not one this program knows ({', '.join(_TIKTOKEN_URLS)})")
    root = SITE.get_path("paths.tokenizers") if root is None else Path(root)
    return root / "tiktoken" / hashlib.sha1(_TIKTOKEN_URLS[encoding].encode()).hexdigest()


class Counter:
    """``text(s)``: tokens of a text. ``messages(ms)``: tokens of a request. ``cut(s, n)``: the longest prefix of
    ``s`` that is at most ``n`` tokens."""

    def __init__(self, spec: str, root: Path | None = None):
        self.spec = spec
        kind, _, name = spec.partition(":")
        if kind == "tiktoken":
            f = tiktoken_cache_file(name, root)
            if not f.is_file():
                raise TokenizerMissing(f"{f}: the cache file of tiktoken's {name} is missing; prepare it at deployment "
                                       "(scripts/lh_prepare_tokenizer.py); nothing is downloaded at run time")
            os.environ["TIKTOKEN_CACHE_DIR"] = str(f.parent)
            import tiktoken

            enc = tiktoken.get_encoding(name)
            self._encode = lambda s: enc.encode(s, disallowed_special=())
            self._decode = enc.decode
        elif kind == "hf":
            f = (SITE.get_path("paths.tokenizers") if root is None else Path(root)) / name / "tokenizer.json"
            if not f.is_file():
                raise TokenizerMissing(f"{f}: the tokenizer file is missing; prepare it at deployment")
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(f))
            self._encode = lambda s: tok.encode(s, add_special_tokens=False).ids
            self._decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
        else:
            raise TokenizerMissing(f"tokenizer {spec!r}: expected tiktoken:<encoding> or hf:<name>")

    def text(self, s: str) -> int:
        return len(self._encode(s)) if s else 0

    def message(self, m: dict[str, Any]) -> int:
        return self.text(str(m.get("content") or "")) + MESSAGE_OVERHEAD

    def messages(self, ms: list[dict[str, Any]]) -> int:
        return sum(self.message(m) for m in ms)

    def cut(self, s: str, n: int) -> str:
        if n <= 0:
            return ""
        ids = self._encode(s)
        if len(ids) <= n:
            return s
        out = self._decode(ids[:n])
        while out and self.text(out) > n:       # a cut inside a multi-byte piece can decode to something longer
            out = out[:-1]
        return out


def counter(spec: str, root: Path | None = None) -> Counter:
    key = f"{spec}@{root or ''}"
    if key not in _CACHE:
        _CACHE[key] = Counter(spec, root)
    return _CACHE[key]
