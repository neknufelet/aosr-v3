"""結果檔不在、計算紀錄已經結束時，結果 API 回什麼（審查 4a 19 與它的兩次補）。

畫面與回覆只放白話，不放計算代號與離開碼；那兩樣只進伺服器日誌，要查時看日誌。
"""
from __future__ import annotations

import logging

from aosr.gui.jobs import ResultStatus
from aosr.gui.labels import RESULT_RUN_FAILED_TEXT, RESULT_RUN_GONE_TEXT, RESULT_RUN_STOPPED_TEXT

_LOG = logging.getLogger(__name__)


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
