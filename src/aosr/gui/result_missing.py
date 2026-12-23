"""結果檔不在、計算紀錄已經結束，或結果檔被拒收時，結果 API 回什麼（審查 4a 19 與它的兩次補）。

畫面與回覆只放白話，不放計算代號與離開碼；那兩樣只進伺服器日誌，要查時看日誌。
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from pydantic import ValidationError
from starlette.responses import JSONResponse

from aosr.gui.jobs import ResultStatus
from aosr.gui.labels import (RESULT_RUN_FAILED_TEXT, RESULT_RUN_GONE_TEXT, RESULT_RUN_STOPPED_TEXT,
                            RESULT_WAITING_TEXT)
from aosr.reporting.result import RESULT_SCHEMA_VERSION

_LOG = logging.getLogger(__name__)

# 結果檔的格式版本；拒收時比這個舊的才叫「舊格式」。
RESULT_VERSION = re.compile(r"aosr\.scheme_result\.v([0-9]+)\Z")
OLD_FORMAT_TEXT = "這份是舊格式的結果（程式更新前算的），要用現在的程式計算完整數據才看得到"
OLD_FORMAT_SIDE_TEXT = "{side} 那份是舊格式的結果（程式更新前算的），要用現在的程式計算完整數據才能比較"


def ended_without_result(run_id: str, status: ResultStatus) -> dict[str, object] | None:
    """結果檔沒寫出來的那一筆已經結束：回 404 要帶的內容；還在算、或沒有紀錄（照舊處理）回 None。

    失敗又收不到離開碼＝計算行程已經不在（伺服器判過）：狀態不明。失敗有離開碼：失敗了。使用者按了停止：被停掉了。
    """
    if status.status == "failed" and status.exit_code is None:
        _LOG.warning("計算 %s 的行程已經不在，結果檔沒有寫出來", run_id)
        return {"error": RESULT_RUN_GONE_TEXT, "run_unknown": True}
    if status.status == "failed":
        _LOG.warning("計算 %s 失敗（離開碼 %s），結果檔沒有寫出來", run_id, status.exit_code)
        return {"error": RESULT_RUN_FAILED_TEXT, "run_failed": True}
    if status.status == "stopped":
        _LOG.info("計算 %s 被停掉了，結果檔沒有寫出來", run_id)
        return {"error": RESULT_RUN_STOPPED_TEXT, "run_stopped": True}
    return None


def missing_result_response(run_id: str, status: ResultStatus, run_fields: dict[str, object],
                            exc: FileNotFoundError) -> JSONResponse:
    """結果檔不在時的 404：已經結束回白話；還在算回狀態與一句「還在算」；其餘照舊只回找不到。

    還在算的那一筆結果檔還沒寫出來：帶計算狀態與一句「還在算」，結果頁照這句等、不當成讀取失敗。
    停止或失敗的那幾句講的是「結果檔寫出來了、留著供診斷」，檔案不在時不帶，照舊只回找不到。
    已經結束（行程不在、失敗、被停掉）：白話、不帶代號，結果頁就不再等（判法在 ended_without_result）。
    """
    ended = ended_without_result(run_id, status)
    if ended is not None:
        return JSONResponse(ended, status_code=404)
    if run_fields.get("run_status") != "running":
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse({"error": str(exc), **run_fields, "waiting_text": RESULT_WAITING_TEXT}, status_code=404)


def _rejection_reason(exc: ValueError | ValidationError | json.JSONDecodeError | OSError) -> str:
    if not isinstance(exc, ValidationError):
        return str(exc)
    fields = [".".join(map(str, issue["loc"])) or "結果檔" for issue in exc.errors()]
    lead = "結果檔格式是舊版" if "schema_version" in fields else "結果檔欄位不符合現行格式"
    return f"{lead}（欄位 {'、'.join(fields)}）"


def _older_result_format(path: Path) -> bool:
    """結果檔頭的格式版本比現在舊才算舊格式；讀不出來、不是結果檔或版本不比現在舊的都不算，不多說。"""
    current = RESULT_VERSION.fullmatch(RESULT_SCHEMA_VERSION)
    try:
        with path.open(encoding="utf-8") as handle:
            document: object = json.load(handle)
    except (ValueError, OSError):
        return False
    version = document.get("schema_version") if isinstance(document, dict) else None
    found = RESULT_VERSION.fullmatch(version) if isinstance(version, str) else None
    return current is not None and found is not None and int(found[1]) < int(current[1])


def _rejected_response(exc: ValueError | ValidationError | json.JSONDecodeError | OSError,
                       rerun_url: str, *, side: str | None = None,
                       old_format: bool = False,
                       run_fields: dict[str, object] | None = None) -> JSONResponse:
    """結果被拒收：原因、重算網址；比較頁多帶哪一邊。舊格式另給機器看的種類與一句白話。"""
    body: dict[str, object] = {"rejected": True, "reason": _rejection_reason(exc),
                               "rerun_url": rerun_url}
    if side is not None:
        body["side"] = side
    if old_format:
        body["reason_kind"] = "old_format"
        body["reason_text"] = (OLD_FORMAT_TEXT if side is None
                               else OLD_FORMAT_SIDE_TEXT.format(side=side.upper()))
    if run_fields:
        body.update(run_fields)
    return JSONResponse(body, status_code=409)
