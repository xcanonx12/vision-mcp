from __future__ import annotations

import re

_CHATTER = re.compile(
    r"^\s*(sure|certainly|here(?:'s| is| are)|of course)[^\n]*:?\s*\n+",
    re.IGNORECASE,
)


def clean_markdown(text: str) -> str:
    s = text.strip()
    # remove a single outer ```/```markdown fence if it wraps everything
    fence = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n?```$", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    # drop a leading assistant-chatter line
    s = _CHATTER.sub("", s, count=1)
    return s.strip()


def enforce_markdown_only(text: str) -> str:
    return clean_markdown(text)


def normalize_tables(text: str) -> str:
    # leave content intact; collapse >2 blank lines for tidiness
    return re.sub(r"\n{3,}", "\n\n", text)
