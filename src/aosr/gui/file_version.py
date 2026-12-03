"""存檔的版本（Astra 補審第十一批 #1109 r1-3、#1103 r1-2）：兩個分頁從同一版各改一處再存，後存的整份蓋掉先存的，兩邊都回成功。

網頁打開方案與設計設定時記下檔案現在的版本（檔案內容的雜湊；檔不在是 ``none``），存回同一份時帶回來（``If-Match``）；
檔已經不是那一版（別的分頁、別的動作先存過）就 409，不蓋，叫人重開再改。沒帶版本的呼叫（命令列、舊考卷、別的頁面）照舊。"""
from __future__ import annotations

import hashlib
from pathlib import Path

MISSING = "none"
STALE_WORDS = "在別的分頁（或別的動作）改過並存檔了，這一頁的是舊版；為了不蓋掉那邊的改動，這次沒有存。請重新打開這份方案再改"


def file_version(source: Path | bytes) -> str:
    """檔案現在的版本：內容的 SHA-256 前 32 個十六進位字；檔不在回 ``none``。給位元組就算那一份（跟內容同一次讀）。"""
    try:
        raw = source if isinstance(source, bytes) else source.read_bytes()
    except FileNotFoundError:
        return MISSING
    return hashlib.sha256(raw).hexdigest()[:32]


def stale(path: Path, wanted: str | None) -> bool:
    """帶了版本、檔已經不是那一版：不准蓋。沒帶版本不判（舊呼叫端）。"""
    return wanted is not None and wanted != file_version(path)
