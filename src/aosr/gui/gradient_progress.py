"""搜尋跑的途中，網頁那幾格進度照兩本帳現讀（#1381）。

狀態檔（``status.json``）只在工作行程開跑與收尾各寫一次，跑的途中「累計求值、做完幾輪、目前合分」一直停在開跑那一刻
（2026-11-29 KKT 看了 45 分鐘的「求值 0 次」）。帳本每一段收好就寫，所以還在跑的那一跑改照帳本讀；
收尾之後狀態檔本來就是對的，不動。

只照原始文字數列（網頁行程不載入物理，同 ``gradient_follow.descent_steps``）；讀不懂的列跳過、不拒收，
帳本壞了由搜尋本體報錯。
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from aosr.gradient.folder_files import LEDGER_FILE, STATUS_FILE, TEMPLATES_FILE


def _rows(path: Path) -> list[dict[str, object]]:
    """帳本第一列是標頭，其餘每列一筆；檔案不在回空。"""
    if not path.is_file():
        return []
    found: list[dict[str, object]] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        next(stream, None)
        for line in stream:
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


def live_progress(folder: Path, status: Mapping[str, object]) -> dict[str, object]:
    """``status`` 是狀態檔讀出來的那一份；還在跑（``running``）才拿帳本補那幾格，最後更新時間取三個檔最新的那個。"""
    progress = dict(status)
    if progress.get("state") != "running":
        return progress
    ledger, templates = _rows(folder / LEDGER_FILE), _rows(folder / TEMPLATES_FILE)
    if ledger:
        progress["evaluations"], progress["rounds_done"] = _decided(ledger)
        value = ledger[-1].get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            progress["last_value"] = float(value)
    if templates:
        progress["template_evaluations"], progress["template_rounds_done"] = _decided(templates)
    times = [path.stat().st_mtime for path in (folder / STATUS_FILE, folder / LEDGER_FILE, folder / TEMPLATES_FILE)
             if path.is_file()]
    if times:
        progress["updated_at"] = datetime.fromtimestamp(max(times), timezone.utc).isoformat(timespec="seconds")
    return progress
