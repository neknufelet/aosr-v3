"""搜尋跑的途中，網頁那幾格進度照兩本帳現讀（#1381）。

狀態檔（``status.json``）只在工作行程開跑與收尾各寫一次，跑的途中「累計求值、做完幾輪、目前合分」一直停在開跑那一刻
（2026-11-29 KKT 看了 45 分鐘的「求值 0 次」）。帳本每一段收好就寫，所以還在跑的那一跑改照帳本讀；
收尾之後狀態檔本來就是對的，不動。

只照原始文字數列（網頁行程不載入物理，同 ``gradient_follow.descent_steps``）；讀不懂的列與還沒寫完的最後一列跳過、
不拒收，帳本壞了由搜尋本體報錯。幾格的算法跟工作行程收尾寫狀態檔那一支（``worker._status``）一樣：
帳本在但只剩標頭是零、None（接續時帳本被截短，不留截掉那段的分數）；帳本還沒開就照狀態檔寫的；合分照庚二帳本最後一列（換樣板段也是）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, TEMPLATES_FILE
from aosr.gradient.matching_floor import refused_note


def _rows(path: Path) -> list[dict[str, object]]:
    """帳本第一列是標頭，其餘每列一筆；檔案不在回空。沒有換行結尾的那一列是還在寫的，跳過（帳本讀取那邊也不收它）。"""
    if not path.is_file():
        return []
    found: list[dict[str, object]] = []
    with path.open("rb") as stream:
        next(stream, None)
        for line in stream:
            if not line.endswith(b"\n"):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                found.append(row)
    return found


def _decided(rows: list[dict[str, object]]) -> tuple[int, int]:
    """累計求值次數（最後一筆決定記的總數）與做完幾輪（有決定的列數）。"""
    decisions = [decision for row in rows if isinstance(decision := row.get("decision"), dict)]
    total = decisions[-1].get("total_evaluations") if decisions else 0
    return (total if isinstance(total, int) and not isinstance(total, bool) else 0), len(decisions)


def _value(rows: list[dict[str, object]]) -> float | None:
    """最後一列的合分；不是有限的數（壞列裡的 NaN、無窮大）回 None，免得整份工作清單變成送不出的 JSON。"""
    value = rows[-1].get("value") if rows else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def final_score(folder: Path | None) -> tuple[bool, float | None]:
    """結果檔在不在、裡面的最終分數（讀不懂、沒有分數是 None）。兩份並排比高低只認這一個（#2081），不拿進度裡的分數頂替。"""
    if folder is None or not (folder / RESULT_FILE).exists():
        return False, None
    try:
        result = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, None
    return True, _value([result]) if isinstance(result, dict) else None


def search_score(folder: Path, status: Mapping[str, object] | None) -> float | None:
    """這一跑到目前為止交得出來的合分，跑的途中給人看的（比高低用 :func:`final_score`）。

    狀態檔與庚二帳本那一格停在換樣板之前，換樣板換到更好的就不是最後的分數。所以跑完照結果檔；還沒有結果檔照換樣板帳本
    最後一筆決定（那一列記的就是採用後的配置）；還沒換過樣板照庚二帳本最後一列；兩本帳都還沒有才照狀態檔。"""
    try:
        result = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
    if isinstance(result, dict):
        return _value([result])
    decided = [row for row in _rows(folder / TEMPLATES_FILE) if isinstance(row.get("decision"), dict)]
    if decided:
        return _value(decided)
    if (folder / LEDGER_FILE).is_file():
        return _value(_rows(folder / LEDGER_FILE))
    return None if status is None else _value([{"value": status.get("last_value")}])


def _later(written: object, times: list[float]) -> object:
    """狀態檔自己寫的時間與帳本檔案時間取較晚的那個；狀態檔的時間讀不懂就照帳本。"""
    if not times:
        return written
    newest = datetime.fromtimestamp(max(times), timezone.utc)
    try:
        if isinstance(written, str) and datetime.fromisoformat(written) >= newest:
            return written
    except (TypeError, ValueError):
        pass
    return newest.isoformat(timespec="seconds")


def _shown_stop(folder: Path, reason: object) -> object:
    """狀態檔存的停止原因照原句；有候選過了門檻、只因超線被擋下時後面多接一句，跟文字報告同一支。只解最後一列；
    那一列讀不懂、或記的停止原因不是狀態檔這一個，就不接。"""
    path = folder / LEDGER_FILE
    if not isinstance(reason, str) or not path.is_file():
        return reason
    try:
        row = json.loads(path.read_bytes().rstrip().rpartition(b"\n")[2])
    except ValueError:
        return reason
    decision = row.get("decision") if isinstance(row, dict) and row.get("stop_reason") == reason else None
    return reason + refused_note(decision) if isinstance(decision, dict) else reason


def live_progress(folder: Path, status: Mapping[str, object]) -> dict[str, object]:
    """``status`` 是狀態檔讀出來的那一份；還在跑（``running``）才拿帳本補那幾格；停止原因的字不管跑完沒有都照 :func:`_shown_stop`。

    最後更新時間取狀態檔自己寫的時間與兩本帳的檔案時間較晚的那個（還沒有帳本就照狀態檔，不拿狀態檔的檔案時間蓋掉它）。
    """
    progress = dict(status)
    if "stop_reason" in progress:
        progress["stop_reason"] = _shown_stop(folder, progress["stop_reason"])
    if progress.get("state") != "running":
        return progress
    if (folder / LEDGER_FILE).is_file():
        ledger = _rows(folder / LEDGER_FILE)
        progress["evaluations"], progress["rounds_done"] = _decided(ledger)
        progress["last_value"] = _value(ledger)
    if (folder / TEMPLATES_FILE).is_file():
        progress["template_evaluations"], progress["template_rounds_done"] = _decided(_rows(folder / TEMPLATES_FILE))
    times = [path.stat().st_mtime for path in (folder / LEDGER_FILE, folder / TEMPLATES_FILE) if path.is_file()]
    progress["updated_at"] = _later(progress.get("updated_at"), times)
    return progress
