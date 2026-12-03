"""換掉舊替身（``replace``）時格子旁邊那張 ``retired.json``：逐份記「舊的搬去哪、它的 manifest 摘要」，
舊搜尋接續與首次終點照開始時記的摘要找回那一份（Astra 補審第十二批 #1100）。

獨立成一檔是因為核對開跑輸入的那一支（``aosr.gradient.run``）要用它找替身：建替身那一檔只在換格子時才載入它，
量核對程式身分之前不先載入核對程式那一圈的任何一支（#1146 r1-1）。這一支不載入 JAX 與物理（網頁行程也會走到）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

RETIRED_FILE: Final = "retired.json"
RETIRED_VERSION: Final = "aosr.gradient.surrogate_retired.v1"


class RetiredCopy(BaseModel):
    """換下來的一份替身：整份資料夾搬去哪（絕對路徑），搬走前它的 manifest 記的整份摘要。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    folder: str = Field(min_length=1)


class RetiredCopies(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    format_version: Literal["aosr.gradient.surrogate_retired.v1"] = RETIRED_VERSION
    copies: tuple[RetiredCopy, ...] = ()


def read_retired(slot: Path) -> tuple[RetiredCopy, ...]:
    """格子旁邊那張「舊的搬去哪」的紀錄；沒有或讀不進來就當沒有（之後核摘要那一步照舊拒收，不會亂指）。"""
    try:
        return RetiredCopies.model_validate_json((slot / RETIRED_FILE).read_text(encoding="utf-8")).copies
    except (OSError, ValueError):
        return ()


def located_surrogate(recorded: Path, manifest_digest: str) -> Path:
    """開始時記的那一份替身現在在哪：格子裡的摘要對得上就是格子；換過（``replace``）就照格子旁邊那張紀錄找同摘要的
    那一份，而且重讀那一份自己的 manifest 確認摘要沒變。都找不到交回原路徑，由呼叫端照舊核摘要、拒收並講摘要變了。"""
    candidates = [recorded, *(Path(copy.folder) / recorded.name for copy in read_retired(recorded.parent)
                              if copy.manifest_sha256 == manifest_digest)]
    return next((candidate for candidate in candidates if _manifest_digest(candidate) == manifest_digest), recorded)


def _manifest_digest(npz: Path) -> str | None:
    """那一份替身 manifest 記的整份摘要；讀不到或讀不懂回 None（不算對得上）。"""
    from aosr.physics.fem_reduced_store import manifest_path

    try:
        document = json.loads(manifest_path(npz).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    found = document.get("manifest_sha256") if isinstance(document, dict) else None
    return found if isinstance(found, str) else None
