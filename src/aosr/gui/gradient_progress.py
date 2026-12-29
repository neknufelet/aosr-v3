"""搜尋跑的途中，網頁那幾格進度照兩本帳現讀（#1381）。

狀態檔（``status.json``）只在工作行程開跑與收尾各寫一次，跑的途中「累計求值、做完幾輪、目前合分」一直停在開跑那一刻
（2026-11-29 KKT 看了 45 分鐘的「求值 0 次」）。帳本每一段收好就寫，所以還在跑的那一跑改照帳本讀；
收尾之後狀態檔本來就是對的，不動。

只照原始文字數列（網頁行程不載入物理，同 ``gradient_follow.descent_steps``）；讀不懂的列與還沒寫完的最後一列跳過、
不拒收，帳本壞了由搜尋本體報錯。幾格的算法跟工作行程收尾寫狀態檔那一支（``worker._status``）一樣：
帳本在但只剩標頭是零、None（接續時帳本被截短，不留截掉那段的分數）；帳本還沒開就照狀態檔寫的；合分照庚二帳本最後一列（換樣板段也是）。

帳本整段算完才寫一次，一段最久兩個多小時；這一段現在算了幾次、上一次什麼時候算完，照工作行程每算完一次就換寫的
``search-progress.json``（#2137，:func:`search_now`）。按停止會丟掉多久也從那一份算（:func:`ask_before_stop`）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, SEARCH_PROGRESS_FILE, TEMPLATES_FILE, SearchProgress
from aosr.gradient.matching_floor import refused_note
from aosr.gui.gradient_cards import ActionRefused

if TYPE_CHECKING:
    from aosr.gui.gradient_records import JobStep

# 比平常久多少才改講「上一次算完是多久前、平常多久一次」；只換講法、不判斷是不是卡住（工程暫定）。
_LATE_TIMES: Final = 3
_LATE_AT_LEAST_S: Final = 60.0
# 次數、輪數大過這個就是壞掉的檔（一般房間一次一分多鐘，一百萬次要兩年）；只決定進度給不給人看，不擋計算（工程暫定）。
_MOST_COUNTED: Final = 1_000_000
# 停止的確認對不上現在這一步時講的那一句。
_ENDED_TEXT: Final = "這一步已算完，沒有停"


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


# ---- 這一段現在算到哪（#2137） ----

class StopAsks(ActionRefused):
    """現在停會丟掉算到一半的那一段：先問人，還沒停。``stop_for`` 是問的時候算到哪一步的哪一段、哪一輪，人說停時原樣帶回來。"""

    def __init__(self, text: str, stop_for: str) -> None:
        super().__init__(text)
        self.stop_for = stop_for

    def extra(self) -> dict[str, object]:
        return {"stop_asks": str(self), "stop_for": self.stop_for}


class Ran(NamedTuple):
    """看進度的那一刻：工作行程寫的那一份、狀態檔記的開始時刻對得上。"""

    progress: SearchProgress
    now: float


def _seconds_since(text: str, now: float) -> float:
    return max(0.0, now - datetime.fromisoformat(text).timestamp())


def _span(seconds: float) -> str:
    """接在中文字後面的一段時間；數字開頭的前面帶一個空格。"""
    minutes = int(seconds // 60)
    if minutes < 1:
        return "不到 1 分鐘"
    hours, rest = divmod(minutes, 60)
    return f" {minutes} 分鐘" if not hours else f" {hours} 小時 {rest} 分" if rest else f" {hours} 小時"


def _took(seconds: float) -> str:
    return "不到 1 秒" if seconds < 1 else f" {round(seconds)} 秒" if seconds < 120 else _span(seconds)


def _ago(seconds: float) -> str:
    return f" {int(seconds)} 秒前" if seconds < 60 else f"{_span(seconds)}前"


def _possible(found: SearchProgress, launched_at: float, now: float) -> bool:
    """內容前後對得上才採信：時刻照「這一步開起來、行程開始、重算起點、這一段開始、現在」排，都帶時區、都不在未來；
    這一段算過的，最後一次在這一段裡算完、花的時間也不比這一段久；調厚度、換材料種類才有輪次，而且一輪一個重算起點。
    平常一次多久是跨段的中位數、剛換段還零次時留著上一段的最後一次，這兩個只跟行程比。"""
    started, phase, redo, last = (None if text is None else datetime.fromisoformat(text) for text in
                                  (found.started_at, found.phase_started_at, found.redo_from, found.last_finished_at))
    if started is None or phase is None or any(moment is not None and moment.tzinfo is None for moment in (started, phase, redo, last)):
        return False
    begun, entered = started.timestamp(), phase.timestamp()
    took = [seconds for seconds in (found.last_seconds, found.usual_seconds) if seconds is not None]
    if not int(launched_at) <= begun <= entered <= now or max(found.evaluations, found.round_number or 0) > _MOST_COUNTED:
        return False
    if found.phase == "prepare":
        return redo is None and last is None and not took and found.round_number is None and found.evaluations == 0
    if redo is None or not begun <= redo.timestamp() <= entered or (found.round_number is not None) != (found.phase in ("rounds", "templates")):
        return False
    if found.phase != "retune" and redo != phase:
        return False
    if last is None:
        return found.evaluations == 0 and not took
    done = last.timestamp()
    in_order = entered <= done <= now if found.evaluations else begun <= done <= entered
    if not in_order or found.last_seconds is None or found.usual_seconds is None:
        return False
    # 時刻只記到秒，差不到 1 秒
    return found.usual_seconds <= done - begun + 1 and found.last_seconds <= done - (entered if found.evaluations else begun) + 1


def _running_now(folder: Path | None, status: Mapping[str, object] | None, launched_at: float) -> Ran | None:
    """還在算、進度檔是現在這個工作行程寫的、內容又前後對得上（:func:`_possible`）才採信；沒有這個檔（舊程式開的、
    寫不進去）、讀不懂、上一個行程留下的都是 None，畫面照舊。開始時刻只記到秒，同一秒重開的靠檔案是不是這一步開起來之後寫的分。"""
    if folder is None or status is None or status.get("state") != "running":
        return None
    path = folder / SEARCH_PROGRESS_FILE
    try:
        fresh = path.stat().st_mtime >= launched_at
        found = SearchProgress.model_validate_json(path.read_text(encoding="utf-8"))
        now = time.time()
        fresh = fresh and found.started_at == status.get("started_at") and _possible(found, launched_at, now)
    except (OSError, ValueError, OverflowError):
        return None
    return Ran(found, now) if fresh else None


def _phase_words(progress: SearchProgress) -> str:
    number = progress.round_number
    return {"prepare": "開算前的載入與核對", "descent": "算第一段", "retune": "算第一段收尾", "rounds": f"調厚度第 {number} 輪",
            "templates": f"換材料種類第 {number} 輪"}[progress.phase]


def search_now(folder: Path | None, status: Mapping[str, object] | None, launched_at: float) -> dict[str, object]:
    """工作檢視裡「這一段現在算到哪」那一格：``phase``、整句的 ``lines``；沒有採信得過的進度就一格都不多。"""
    ran = _running_now(folder, status, launched_at)
    if ran is None:
        return {}
    progress, now = ran
    if progress.phase == "prepare":
        return {"search_now": {"phase": "prepare", "lines": ["正在載入和核對，還沒開始算"]}}
    piece = "這一輪" if progress.round_number is not None else "這一段"
    where = (f"正在{_phase_words(progress)}：{piece}算了 {progress.evaluations} 次，"
             f"已經{_span(_seconds_since(progress.phase_started_at, now))}")
    if progress.last_finished_at is None or progress.last_seconds is None or progress.usual_seconds is None:
        last = "第一次還沒算完"
    else:
        ago = _seconds_since(progress.last_finished_at, now)
        late = ago > max(_LATE_AT_LEAST_S, _LATE_TIMES * progress.usual_seconds)
        last = f"上一次算完是{_ago(ago)}" + (f"（平常一次約{_took(progress.usual_seconds)}）" if late else
                                       f"，花了{_took(progress.last_seconds)}")
    return {"search_now": {"phase": progress.phase, "lines": [where, last]}}


def ask_before_stop(step: JobStep | None, folder: Path | None, status: Mapping[str, object] | None, confirmed: str | None) -> None:
    """現在停會丟掉算到一半的那一段就丟 :class:`StopAsks`。不問的：計算完整數據、已經按過停止、還沒開始算、
    這一段一次都還沒算完也沒滿一分鐘。

    ``step`` 是現在在算的那一步，沒有在算（兩步之間）是 None。``confirmed`` 是人答應的那一格（``stop_for``）：跟現在算到的
    一樣才算同意，換了一段、換了一輪就照現在的再問；答應的那一步已經不在算了，一律不停（不准停到別的步驟）。"""
    asks = None if step is None else _would_lose(step, folder, status)
    if asks is not None and asks.stop_for != confirmed:
        raise asks
    if confirmed is not None and (step is None or confirmed.partition("/")[0] != _which(step)):
        raise ActionRefused(_ENDED_TEXT)


def _which(step: JobStep) -> str:
    """這一步的記號：``stop_for`` 會送到網頁再帶回來，不直接寫服務名。"""
    return hashlib.sha256(step.unit.encode("utf-8")).hexdigest()[:16]


def _would_lose(step: JobStep, folder: Path | None, status: Mapping[str, object] | None) -> StopAsks | None:
    if step.kind == "endpoint" or step.stop_requested:
        return None
    ran = _running_now(folder, status, step.launched_at)
    if ran is None or ran.progress.redo_from is None:
        return None
    progress, lost = ran.progress, _seconds_since(ran.progress.redo_from, ran.now)
    if progress.evaluations == 0 and progress.phase != "retune" and lost < _LATE_AT_LEAST_S:
        return None
    if progress.round_number is None:  # 往下走與收尾是同一個單位，同一句、同一格
        return StopAsks(f"第一段已經算了{_span(lost)}，還沒算完。現在停，下次要從頭算。", f"{_which(step)}/first")
    return StopAsks(f"{_phase_words(progress)}已經算了{_span(lost)}。現在停，下次會從這一輪開頭重算；前面做完的都還在。",
                    f"{_which(step)}/{progress.phase}/{progress.round_number}")


# ---- 開跑前的檢查：檢到第幾項、哪裡沒過（#2208） ----

CHECK_FILE: Final = "start-check.json"
CHECK_VERSION: Final = "aosr.gui.start_check.v1"


class CheckFailure(BaseModel):
    """沒過的一種原因，跟它落在哪幾區（面片代號；跟區無關的是空的）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    kind: str = Field(min_length=1)
    surfaces: tuple[str, ...] = ()


class CheckProgress(BaseModel):
    """計算行程寫在工作的 ``root`` 資料夾裡、名字是 :data:`CHECK_FILE`：正在檢第 ``done`` 項、共 ``total`` 項；沒過的列在 ``failures``。"""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    format_version: Literal["aosr.gui.start_check.v1"]
    done: int = Field(ge=1)
    total: int = Field(ge=1)
    failures: tuple[CheckFailure, ...] = ()

    @model_validator(mode="after")
    def _within(self) -> Self:
        if self.done > self.total:
            raise ValueError("檢到第幾項不會超過總共幾項")
        return self


def check_progress(directory: Path) -> CheckProgress | None:
    """這一份工作的檢查進度；還沒寫、讀不懂都是 None，畫面就只寫「檢查中」，不猜第幾項。"""
    try:
        return CheckProgress.model_validate_json((directory / "root" / CHECK_FILE).read_bytes())
    except (OSError, ValidationError):
        return None


# ---- 沒算成：哪裡不對、怎麼做（各一句） ----

class Trouble(NamedTuple):
    """``said`` 前面接上 ``surfaces`` 那幾區的名字才是一整句；沒有區的自己就是一句。"""

    surfaces: tuple[str, ...]
    said: str
    todo: str


_MEMORY_MARKS: Final = ("RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "MemoryError")
MEMORY_TROUBLE: Final = Trouble((), "記憶體不夠，沒算成。", "先停掉別的計算，再開一次。")
# 檢查沒過的原因 → 接在區名後面的那半句、沒有區名時的整句、怎麼做。沒列到的照 _UNPASSED。
_CHECK_WORDS: Final[Mapping[str, tuple[str, str, str]]] = {
    "too_deep": ("太厚，會碰到喇叭。", "材料太厚，會碰到喇叭。", "回 03 改薄，再重新開始。"),
    "material": ("的材料在這裡算不準。", "有一種材料在這裡算不準。", "回 03 換一種材料，再重新開始。"),
}
_UNPASSED: Final = ("開始前的檢查沒過。", "開始前的檢查沒過。", "回 03 核對分區，再重新開始。")
_BROKE_TEXT: Final = "計算途中出錯，沒算成。"
_BAD_FILES_TEXT: Final = "上次留下的檔案核對不過，沒算成。"
# 給人看的一句裡不該有的：四個字母以上的英文代號、檔名與程式符號。
_CODE_WORDS: Final = re.compile(r"[A-Za-z_]{4,}|[{}=@/\\<>]")
_CHINESE: Final = re.compile(r"[\u4e00-\u9fff]")


def _readable(line: str) -> str | None:
    """紀錄裡「…失敗：<例外名>：<原因>」的原因；裡面還有程式代號的不給人看。"""
    reason = re.sub(r"^.*?失敗：(?:[A-Za-z_][\w.]*：)?", "", line).strip().rstrip("。")
    return f"{reason}。" if reason != line.strip().rstrip("。") and _CHINESE.search(reason) and not _CODE_WORDS.search(reason) else None


def trouble_of(state: str, check: CheckProgress | None, log: Sequence[str], actions: Mapping[str, object]) -> list[Trouble]:
    """這一次為什麼沒算成；同一個原因的幾區併成一筆。``log`` 是最後一步的輸出，原文留在「每一步的紀錄」。"""
    if any(mark in line for line in log for mark in _MEMORY_MARKS):
        return [MEMORY_TROUBLE]
    if check is not None and check.failures:
        merged: dict[tuple[str, str, str], list[str]] = {}
        for failure in check.failures:
            merged.setdefault(_CHECK_WORDS.get(failure.kind, _UNPASSED), []).extend(failure.surfaces)
        return [Trouble(tuple(dict.fromkeys(surfaces)), after if surfaces else alone, todo)
                for (after, alone, todo), surfaces in merged.items()]
    again = ("按右下角再算一次。" if actions.get("endpoint") else "按右下角接著跑。" if actions.get("resume") else "重新開始一次。")
    if state == "endpoint_blocked":
        return [Trouble((), _BAD_FILES_TEXT, "重新開始一次。")]
    reason = next((said for line in reversed(log) if (said := _readable(line)) is not None), None)
    return [Trouble((), reason or _BROKE_TEXT, again if reason is None or actions.get("endpoint") else "回 03 改好，再重新開始。")]
