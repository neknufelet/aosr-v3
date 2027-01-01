"""方案代號給人看的名字（#2263）：代號、檔名、清單歸屬與兩份比對都不動，這裡只決定印成什麼。

電腦自動存的代號長這樣，中間那 8 碼是亂數或指紋，人看不出是哪一份：

- 第三階段搜尋選出來存的 ``<名字>-search-<8 碼>``（``gradient_follow.adopted_name``）；同一份改過再自動另存，尾巴多 ``-3``
  （app.js 的 ``nextFreeName``）。
- 照選定結果重建再算的 ``<名字>-recalc-<8 碼>``（``gradient_follow.recomputed_name``）。
- 原牆基準 ``<名字>-orig-<8 碼>``（``zone_result.derive_baseline``），名字本身可能就是上面兩種。
- 擺位搜尋細算 ``<搜尋代號>-…-verification``（``search.store.refine_scheme_id``）。

使用者自己取的名字一律照原樣，包含自己打的 ``-2``。
"""
from __future__ import annotations

import re
from typing import Final

# 三個字的正本在各自產生代號的那一支（上面寫的出處）；這裡被結果頁匯入，回頭匯入它們會繞成一圈，所以抄一份，考卷逐一對。
ADOPTED_WORD: Final = "search"
RECOMPUTED_WORD: Final = "recalc"
SUFFIX: Final = "-orig-"

BASELINE: Final = re.compile(rf"(?P<name>.+){re.escape(SUFFIX)}[0-9a-f]{{8}}\Z")
ADOPTED: Final = re.compile(rf"(?P<name>.+)-{ADOPTED_WORD}-[0-9a-f]{{8}}\Z")
REFINED: Final = re.compile(r"[0-9a-f]{32}-(?:baseline|trial-(?P<trial>[0-9]+))-verification\Z")
# 最佳化過的那幾種，連同自動另存的尾碼。尾碼只收 2 起跳、不帶前導零：nextFreeName 只會產生這種。
_SAVED: Final = re.compile(rf"(?P<name>.+)-(?P<word>{ADOPTED_WORD}|{RECOMPUTED_WORD}|{SUFFIX.strip('-')})-[0-9a-f]{{8}}"
                           r"(?:-(?P<copy>[2-9]|[1-9][0-9]+))?\Z")


def _split(scheme_id: str) -> tuple[str, str]:
    """（使用者取的名字, 階段）；階段是空的就是使用者自己取的名字。"""
    found = _SAVED.fullmatch(scheme_id)
    if found is None:
        return scheme_id, ""
    root, before = _split(found["name"])
    copy = f"第 {found['copy']} 版" if found["copy"] else ""
    if found["word"] == SUFFIX.strip("-"):
        if copy:  # 打開原牆那一份改過再另存：已經不是原牆，不能照叫原牆
            return root, f"從原牆改的{copy}"
        version = re.search(r"第 [0-9]+ 版", before)
        return root, f"原牆（對照{version[0]}）" if version else "原牆"
    stage = "最佳化後（重新計算）" if found["word"] == RECOMPUTED_WORD else "再最佳化後" if "最佳化後" in before else "最佳化後"
    return root, "・".join(filter(None, (stage, copy)))


def display_name(scheme_id: str) -> str:
    """清單、結果頁、比較頁印的名字：``書房｜最佳化後・第 3 版``；使用者自己取的照原名。"""
    if found := REFINED.fullmatch(scheme_id):
        trial = found["trial"]
        return "擺位搜尋｜原本擺法" if trial is None else f"擺位搜尋｜第 {int(trial)} 號候選"
    name, stage = _split(scheme_id)
    return f"{name}｜{stage}" if stage else name
