"""最佳化材料新頁看的那幾格（帶 ``X-AOSR-View: 1``，#2208）：從同一份工作檢視挑出來的白名單，與給人看的字怎麼拿掉內部代號。

這一頁只讀這一種格式。共用頁（沒帶標頭）的工作檢視有服務名、命令列、資料夾與裝置參數，一格都不能原樣送到新頁：要多一格就在
這裡點名，不整份轉送。
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Final

from aosr.gui.systemd_launcher import SEARCH_UNIT_PREFIX, UNIT_PREFIX

# 工作檢視裡名字與內容都照用的那幾格；沒有的不補。
_KEPT: Final = ("elapsed_s", "max_steps", "group", "start_from", "score", "search_now", "carry", "cannot_resume", "completion_unknown",
                "progress_note", "wall_names")
_PROGRESS: Final = ("state", "rounds_done", "evaluations", "template_rounds_done", "template_evaluations", "last_value", "stop_reason",
                    "message", "updated_at")
_STEP: Final = ("kind", "launched_at", "finished_at")

_UNIT: Final = re.compile(rf"(?:服務 )?(?:{re.escape(UNIT_PREFIX)}|{re.escape(SEARCH_UNIT_PREFIX)})[\w.-]*")
_FOLDERS: Final = re.compile(r"(?<![\w.…])/(?:[^\s/，。；：（）「」\"']+/)+")
# 引號裡的整個位置：資料夾名字可以有空格，收到檔名前面為止。
_QUOTED: Final = re.compile("|".join(rf"(?<={left})/(?:[^/{right}\n]*/)+(?=[^/{right}\n]*{right})" for left, right in ('""', "''", "「」")))
_CODE: Final = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{32,64}(?![0-9a-zA-Z])")
# 物理身分（``phys-v1:…``）不是工作代號：接不起來時兩邊差在哪，出錯紀錄裡要看得到整串（#2132）。
_CODE_IN_LOG: Final = re.compile(rf"(?<!phys-v1:){_CODE.pattern}")
_JOB: Final = re.compile(r"[0-9a-f]{32}")


def without_codes(text: str, code: re.Pattern[str] = _CODE) -> str:
    """給人看的一句話：服務名、資料夾位置（留檔名）與工作代號拿掉，其餘原文照留。完整的原文還在那一步自己的輸出檔裡。"""
    return code.sub("…", _FOLDERS.sub("…/", _QUOTED.sub("…/", _UNIT.sub("服務", text))))


def _said(value: object) -> str | None:
    return without_codes(value) if isinstance(value, str) else None


def page_run(view: Mapping[str, object]) -> dict[str, object]:
    """這一次怎麼跑、跑到哪：並排的兩份、進度、每一步的紀錄、每一區的深度上限要用的那幾格。

    ``card``：第幾張卡（0 起算；沒指定是 None）；``where``：用哪個算的叫法；``began``：搜尋本體開始了沒。"""
    plan = _part(view.get("plan"))
    request = _part(plan.get("request"))
    card, found = request.get("gpu_index"), {name: view[name] for name in _KEPT if name in view}
    found |= {"card": card, "where": "處理器" if request.get("device") == "cpu" else "顯卡" if card is None else f"卡 {int(str(card)) + 1}",
              "began": view.get("folder") is not None, "search": None, "steps": [_step(_part(step)) for step in _parts(view.get("steps"))],
              "depths": {"max_depths": plan.get("max_depths", {}), "depth_sources": plan.get("depth_sources", {}),
                         "depth_targets": {surface: [{"usable": _part(line).get("usable"), "text": _part(line).get("text")} for line in _parts(lines)]
                                           for surface, lines in _part(plan.get("depth_targets")).items()}}}
    if isinstance(progress := view.get("progress"), dict):
        found["search"] = {name: progress.get(name) for name in _PROGRESS} | {
            name: _said(progress.get(name)) for name in ("message", "stop_reason")}
    if isinstance(missing := view.get("not_opened"), dict):
        found["not_opened"] = {"card": missing.get("card"), "start_from": missing.get("start_from"), "detail": _said(missing.get("detail")),
                               "unsent": missing.get("job_id") is not None}
    return found


def _step(step: Mapping[str, object]) -> dict[str, object]:
    return {**{name: step.get(name) for name in _STEP}, "error": _said(step.get("error")),
            "log_tail": [without_codes(str(line), _CODE_IN_LOG) for line in _parts(step.get("log_tail"))]}


def _part(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _parts(value: object) -> list[object]:
    return list(value) if isinstance(value, (list, tuple)) else []


def busy_by(who: object, known: Collection[str]) -> dict[str, object] | None:
    """是誰在用機器：這一頁清單裡的就給它的工作代號（畫面拿去找那一筆，不印出來）；別處的只給一句話。沒人在用是 None。"""
    if not isinstance(who, str) or not who:
        return None
    job_id = next((code for code in _JOB.findall(who) if code in known), None)
    if job_id is not None:
        return {"job_id": job_id, "text": "有一次最佳化材料正在跑"}
    text = ("別處正在最佳化材料" if who.startswith(UNIT_PREFIX) or _JOB.fullmatch(who) else "喇叭座位搜尋正在跑" if who.startswith(SEARCH_UNIT_PREFIX)
            else "命令列的擺位搜尋正在跑" if who.startswith("搜尋 ") else "別處的計算正在跑")
    return {"job_id": None, "text": text}


def page_busy(listed: Mapping[str, object], known: Collection[str]) -> dict[str, object]:
    """清單另外那幾格：整台忙不忙、是誰、查不到的原因；``cards`` 是每張卡各被誰佔著，兩張卡以上才有。"""
    cards, problem = listed.get("gpu_cards"), listed.get("busy_problem")
    return {"busy": listed.get("busy") is not None, "busy_by": busy_by(listed.get("busy"), known), "busy_problem": _said(problem),
            "cards": [busy_by(who, known) for who in _parts(cards.get("busy"))] if isinstance(cards, Mapping) else None}
