"""考卷改寫品質登記簿原文時共用的幾支：登記簿有幾個用途、指名用途那一段、拿掉第一階段那幾段（#1984 起有兩個用途）。"""
from __future__ import annotations

import re
from typing import Final

_PURPOSE_HEADER: Final[str] = "\n[[purpose]]\n"
_STAGE_ONE_SECTION: Final[re.Pattern[str]] = re.compile(r"(?ms)^\[\[stage_one\]\]\n.*?(?=^\[\[(?:purpose|stage_one)\]\]\n|\Z)")


def purpose_count(text: str) -> int:
    """登記簿有幾個用途：指名某一格改寫時，命中數要剛好等於它，少一處或多一處都是寫法變了。"""
    count = text.count(_PURPOSE_HEADER)
    if count < 1:
        raise ValueError("登記簿找不到任何用途表頭，形狀變了")
    return count


def purpose_section(text: str, name: str) -> str:
    """指名用途那一段原文：從它的 ``[[purpose]]`` 表頭到下一個頂層表頭（或檔尾）。"""
    found = re.findall(rf'(?ms)^\[\[purpose\]\]\nname = "{re.escape(name)}"\n.*?(?=^\[\[(?:purpose|stage_one)\]\]\n|\Z)', text)
    if len(found) != 1:
        raise ValueError(f"登記簿用途 {name} 命中 {len(found)} 段")
    return str(found[0])


def without_stage_one(text: str) -> str:
    """每個用途的第一階段那一段都拿掉，其餘原文不動。"""
    bare, count = _STAGE_ONE_SECTION.subn("", text)
    if count != purpose_count(text):
        raise ValueError(f"第一階段有 {count} 段，用途有 {purpose_count(text)} 個")
    return bare
