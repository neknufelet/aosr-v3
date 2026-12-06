"""搜尋進度的唯讀投影：不拿鎖、只查最佳結果版本、不重評、不寫搜尋資料夾。

判斷「有沒有計算行程在跑」讀核心公布的 /proc/locks（不呼叫 flock）。前提：網頁伺服器與搜尋行程在同一台機器、
同一個行程命名空間，搜尋資料夾在本機檔案系統（例如 ext4）上；任一邊改進容器、沙箱或網路檔案系統，鎖會看不到，
進行中的搜尋會被報成中斷——那時要換判斷方法（複查）。
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aosr.search import ledger
from aosr.reporting.display import FURNITURE_MODEL_NOTE
from aosr.search.labels import BASELINE_BLOCKED, BASELINE_BLOCKED_TEXT, speaker_setup_text, SEAT_LOCKED_NOTE
from aosr.search.labels import SEARCH_STATES, REFINE_STATES, REFINE_STOP_REASONS, counts_text
from aosr.search.outer_status import OUTER_MESSAGES, OuterStatus, conclusion_message
from aosr.search.refine import RefineHeader, RefineLedger, RefineRead
from aosr.search.run import RefineStatus, SearchStatus
from aosr.search.store import SearchStore
from aosr.search.timings import NO_TIMINGS, NOT_YET, PARTIAL, round_text, timings_of, total_text
from aosr.search.modal_record import RESULT_PAGE, STALE_NOTE, TITLE, is_stale, read_summary, role_inputs, summary_lines
from aosr.search.crossover_record import TITLE as CROSSOVER_TITLE
from aosr.search.report_stability import TITLE as STABILITY_TITLE, stability_report
from aosr.search.labels import PARAM_LABELS
from aosr.search.report_crossover import crossover_report
from aosr.scoring.stage_one_low_frequency_contract import IDEAL_SOURCE_ASSUMPTION_TEXT
from aosr.reporting.stage_one_result import wall_assumption_text
from aosr.search.labels import STAGE_ONE_REFINE_STATES
from aosr.search.stage_one_refine_record import StageOneRefineStatus, stale_conclusion_lines
from aosr.search.stage_one_report import DECAY_NOTICE
from aosr.search.stage_one_shortlist import (
    TITLE as SHORTLIST_TITLE, HEADINGS, STATE_TEXT, stage_one_shortlist, shortlist_cells, shortlist_notes,
)
from aosr.search.stage_one_post_check_report import (
    RESONANCE_HEADINGS, TITLE as POST_CHECK_TITLE, stage_one_post_check_summary,
)
from aosr.search.stage_one_post_check_record import summary_path

SEARCH_ID = re.compile(r"[0-9a-f]{32}\Z")
# 第一階段細算與入選後檢查各寫自己的檔；跑那一個多小時裡最後更新時間要跟著動，還沒開始就不該存在。
STAGE_ONE_LATER = ("stage_one_refine.json", summary_path(Path()).as_posix())
INTERRUPTED = "狀態檔說還在跑，但沒有計算行程拿著這個資料夾：上次中斷了，要接續請叫助理"
_T = TypeVar("_T")


@dataclass(frozen=True)
class Read(Generic[_T]):
    value: _T | None = None
    error: str = ""


@dataclass(frozen=True)
class Process:
    held: bool | None
    text: str


class Table(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    headings: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


class Block(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    key: str
    title: str
    lines: tuple[str, ...]
    warning: bool = False
    table: Table | None = Field(default=None, exclude_if=lambda value: value is None)
    # 行裡是固定說明或寫入端的原因原文時，畫面只照 warning 標紅，不照字面（「改善能力尚未確認」「跳過：讀不到…」不是出錯）。
    red: Literal["warning_only"] | None = Field(default=None, exclude_if=lambda value: value is None)


class SearchView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    search_id: str
    name: str
    fetched_text: str
    stage_text: str
    blocks: tuple[Block, ...]
    best_default: str
    best_versions: dict[str, BestVersion]
    scope_text: str | None = Field(default=None, exclude_if=lambda value: value is None)


class BestVersion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    which: Literal["search", "refine"]
    candidate: str = ""
    result_file: str = ""
    version: str = ""
    error: str = ""


def _best_version(path: Path, which: Literal["search", "refine"], candidate: str,
                  filename: str, purpose: str) -> BestVersion:
    try:
        target = path / filename
        if target.resolve() != path.resolve() / filename or not target.resolve().is_relative_to(path.resolve()):
            raise ValueError("結果檔不能是符號連結或指向搜尋資料夾外")
        stat = target.stat()
        # 檔案編號與狀態變更時間也算進版本：同大小、同修改時間的換檔，瀏覽器才會重抓（審查 4a 09）。
        version = f"{which}:{candidate}:{filename}:{stat.st_mtime_ns}:{stat.st_size}:{stat.st_ino}:{stat.st_ctime_ns}:{purpose}"
        return BestVersion(which=which, candidate=candidate, result_file=filename, version=version)
    except (OSError, ValueError) as error:
        reason = f"讀不到：{_reason(error)}"
        return BestVersion(which=which, candidate=candidate, result_file=filename, version=reason, error=reason)


def _versions(path: Path, store: Read[SearchStore], search: Read[SearchStatus], refine: Read[RefineStatus],
              book: Read[ledger.LedgerRead], refined: Read[RefineRead]) -> dict[str, BestVersion]:
    output: dict[str, BestVersion] = {}
    for which in ("search", "refine"):
        try:
            if store.value is None:
                raise ValueError(store.error.removeprefix("讀不到："))
            if which == "search":
                if search.value is None or book.value is None:
                    raise ValueError((search.error or book.error).removeprefix("讀不到："))
                status = search.value
                if status.best_trial is None:
                    raise ValueError("尚無搜尋第一名")
                row = next((item for item in book.value.rows if item.trial_number == status.best_trial), None)
                if row is None or row.outcome != "scored" or row.score != status.best_score or row.result_file is None:
                    raise ValueError("狀態的搜尋第一名與搜尋帳不一致，可能正在更新")
                candidate, filename = str(status.best_trial), row.result_file
            elif store.value.settings.stage == "stage_one_fem_only":
                candidate, filename = _stage_one_best_refined(path)
            else:
                # 先看狀態有沒有第一名：細算還沒開始時細算帳本來就不存在，不寫成讀不到帳（同 #652）。
                if refine.value is None:
                    raise ValueError(refine.error.removeprefix("讀不到："))
                status_r = refine.value
                if status_r.best is None:
                    raise ValueError("尚無細算第一名")
                if refined.value is None:
                    raise ValueError(refined.error.removeprefix("讀不到："))
                trial = None if status_r.best == "baseline" else status_r.best
                row_r = next((item for item in refined.value.rows if item.trial_number == trial), None)
                if row_r is None or row_r.outcome != "scored" or row_r.total_cost != status_r.best_total_cost:
                    raise ValueError("狀態的細算第一名與細算帳不一致，可能正在更新")
                candidate, filename = str(status_r.best), row_r.result_file
            output[which] = _best_version(path, which, candidate, filename, store.value.identity.purpose_settings.fingerprint)
        except ValueError as error:
            reason = f"讀不到：{error}"
            output[which] = BestVersion(which=which, version=reason, error=reason)
    return output


def _stage_one_best_refined(path: Path) -> tuple[str, str]:
    refined = _stage_one_refined(path)
    if refined.error:
        raise ValueError(refined.error.removeprefix("讀不到："))
    winner = next((seat for seat in refined.value.results if seat.state == "scored" and seat.refine_rank == 1), None) if refined.value else None
    if winner is None:
        raise ValueError("尚無細算第一名")
    return str(winner.trial_number), winner.result_file


def _stage_one_best_default(versions: dict[str, BestVersion]) -> str:
    """第一階段有細算第一名那一席就預設看它；結果檔讀不到時照樣預設，三張圖寫讀不到、可切回搜尋（同第二階段）。"""
    return "refine" if versions["refine"].candidate else "search"


def best_versions(path: Path) -> tuple[Read[SearchStore], dict[str, BestVersion], str]:
    store = _read(lambda: SearchStore.open(path))
    search, refine, _ = _status_parts(_read(lambda: _document(path / "status.json")))
    book = _read(lambda: ledger.read_for(store.value) if store.value else ledger.Ledger.read_status(path / "ledger.jsonl"))
    refined = _read(lambda: _refine_book(path, store.value))
    default = "refine" if refine.value and refine.value.best is not None else "search"
    versions = _versions(path, store, search, refine, book, refined)
    if store.value is not None and store.value.settings.stage == "stage_one_fem_only":
        default = _stage_one_best_default(versions)
    return store, versions, default


def read_proc_locks() -> str:
    """讀核心公布的鎖清單；從不呼叫 flock（資料夾排他鎖）。"""
    return Path("/proc/locks").read_text(encoding="ascii")


def folder_process(folder: Path, locks: str | None = None) -> Process:
    """有沒有行程拿著這個資料夾的鎖；locks 給了就用那一份鎖清單（清單頁整頁只讀一次）。"""
    try:
        stat = folder.stat()
        for line in (read_proc_locks() if locks is None else locks).splitlines():
            fields = line.split()
            # 等待鎖的列多一個 ->；那不是已拿到的鎖。
            if len(fields) < 6 or fields[1] != "FLOCK":
                continue
            major, minor, inode = fields[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino):
                return Process(True, "有計算行程拿著這個資料夾")
        return Process(False, "沒有計算行程拿著這個資料夾")
    except (OSError, ValueError, UnicodeError) as error:
        return Process(None, f"判不出有沒有行程在跑：{_reason(error)}")


def held_search(root: Path) -> str | None:
    """``root`` 底下正被計算行程拿著的搜尋資料夾（命令列開的也算）：整台一次一件時，網頁開任何重計算前都看這一支（#700）。

    判不出來（鎖清單讀不到、某個資料夾查不了）丟 ValueError，不准當成沒有——當成沒有就會放行第二件。
    只看這一個根目錄：開在別的資料夾的命令列搜尋看不到。
    """
    if not root.is_dir():
        return None
    try:
        locks = read_proc_locks()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"讀不到鎖清單（/proc/locks），判不出有沒有搜尋在跑：{error}") from error
    for path in sorted(root.iterdir()):
        if SEARCH_ID.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
            held = folder_process(path, locks)
            if held.held is None:
                raise ValueError(f"判不出搜尋 {path.name} 有沒有在跑：{held.text}")
            if held.held:
                return f"搜尋 {path.name}"
    return None


def search_path(root: Path, search_id: str) -> Path:
    """只從合法代號組路徑；拒絕連到外面的資料夾。"""
    if not SEARCH_ID.fullmatch(search_id):
        raise ValueError("搜尋代號必須是 32 位小寫十六進位")
    path = root / search_id
    if path.is_symlink():
        raise ValueError("搜尋資料夾不能是符號連結")
    if not path.is_dir():
        raise FileNotFoundError("沒有這場搜尋")
    return path


def _reason(error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return f"檔案不存在（{Path(error.filename).name if error.filename else '搜尋資料'}）"
    if isinstance(error, ValidationError):
        fields = "、".join(".".join(map(str, issue["loc"])) or "資料" for issue in error.errors())
        return f"欄位不符合伺服器認得的格式（{fields}）"
    if isinstance(error, json.JSONDecodeError):
        return "JSON 資料損壞或尚未寫完"
    return str(error)


def _read(read: Callable[[], _T]) -> Read[_T]:
    try:
        return Read(value=read())
    except (OSError, ValueError, UnicodeError) as error:
        return Read(error=f"讀不到：{_reason(error)}")


def _document(path: Path) -> dict[str, object]:
    value: object = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 必須是資料物件")
    return value


def _status_parts(document: Read[dict[str, object]]) -> tuple[Read[SearchStatus], Read[RefineStatus], Read[OuterStatus]]:
    if document.value is None:
        return Read(error=document.error), Read(error=document.error), Read(error=document.error)
    value = document.value
    # 三格各自驗：細算或外圈新欄位不會遮掉能讀的搜尋資料。搜尋頂層仍 extra=forbid。
    search = _read(lambda: SearchStatus.model_validate({key: item for key, item in value.items() if key not in {"refine", "outer"}}))
    refine = _read(lambda: RefineStatus.model_validate(value.get("refine", {})))
    outer = _read(lambda: OuterStatus.model_validate(value.get("outer", {})))
    return search, refine, outer


def _refine_book(path: Path, store: SearchStore | None) -> RefineRead:
    book = RefineLedger.read_status(path / "refine.jsonl")
    if store is not None:
        snapshot = ledger.header_for(store)
        expected = RefineHeader.model_validate({name: getattr(snapshot, name) for name in RefineHeader.model_fields if name != "ledger_version"}
                                              | {"ledger_version": book.header.ledger_version})
        if book.header != expected:
            raise ValueError("細算帳表頭跟搜尋資料夾的快照對不上")
    return book


def _phase(state: str, labels: dict[str, str], process: Process, phase: str) -> str:
    if state == "running" and process.held is not True:
        return f"{phase}中斷：{INTERRUPTED}" if process.held is False else process.text
    text = labels[state]
    return text + "（暫行）" if state == "converged" else text


def _stage(search: Read[SearchStatus], refine: Read[RefineStatus], outer: Read[OuterStatus], process: Process) -> Block:
    lines = [process.text]
    if search.value is None:
        lines.append(f"搜尋：{search.error}")
    else:
        status = search.value
        lines.append(f"搜尋：{_phase(status.state, SEARCH_STATES, process, '搜尋')}；第 {status.round} 輪")
    if refine.value is None:
        lines.append(f"細算：{refine.error}")
    else:
        status_r = refine.value
        round_text_r = "" if status_r.state == "not_started" else f"；第 {status_r.round} 輪"
        lines.append(f"細算：{_phase(status_r.state, REFINE_STATES, process, '細算')}{round_text_r}")
        if status_r.stop_reason is not None:
            lines.append(f"細算停止原因：{REFINE_STOP_REASONS[status_r.stop_reason]}")
    if search.value is None or refine.value is None or outer.value is None:
        lines.append(f"外圈結論：未判定；{outer.error or search.error or refine.error}")
    else:
        combined = search.value.model_copy(update={"refine": refine.value, "outer": outer.value})
        conclusion = conclusion_message(combined)
        # 狀態說仍在跑時，舊的完成結論不能凌駕行程查核。
        if (combined.state == "running" or combined.refine.state == "running") and process.held is not True:
            conclusion = "未判定（計算行程未確認）"
        lines.append(f"外圈結論：{conclusion}")
        if outer.value.conclusion is not None and conclusion.startswith("未判定"):
            lines.append(f"先前結論（已過期）：{OUTER_MESSAGES[outer.value.conclusion]}")
    lines.append("品質合格：本頁未判定；停止或細算完成不代表品質合格，也不是最終推薦")
    # 第一階段那句理想聲源標示（字串只住第一階段契約）：搜尋與細算的名次也只適用於理想聲源基準（票 #668）。
    lines.append(IDEAL_SOURCE_ASSUMPTION_TEXT)
    if search.value is not None and search.value.baseline_outcome == BASELINE_BLOCKED:
        lines.append(BASELINE_BLOCKED_TEXT)
    warning = bool(search.error or refine.error or outer.error or process.held is None)
    return Block(key="stage", title="目前階段", lines=tuple(lines), warning=warning)


def _counts(search: Read[SearchStatus], book: Read[ledger.LedgerRead], refined: Read[RefineRead],
            refine_not_yet: bool = False) -> Block:
    lines = [f"問過 {search.value.asked} 題（到狀態最後存檔為止）" if search.value is not None else f"問過：{search.error}"]
    if book.value is None:
        lines.append(f"搜尋帳：{book.error}")
    else:
        rows = book.value.rows
        illegal = [row for row in rows if row.outcome == "illegal"]
        reasons = Counter(reason for row in illegal for reason in (row.reason or "").split("+"))
        excluded = Counter(row.reason or "未辨識" for row in rows if row.outcome == "excluded")
        timed_out = [row.trial_number for row in rows if row.outcome == "timed_out"]
        lines.extend((f"算完 {sum(row.outcome not in ('illegal', 'timed_out') for row in rows)} 個；不合法 {len(illegal)} 個"
                      + (f"；超時跳過 {len(timed_out)} 個（{'、'.join(map(str, timed_out))} 號）" if timed_out else ""),
                      f"不合法各原因數：{counts_text(dict(reasons))}",
                      f"被淘汰或排除 {sum(excluded.values())} 個；各區數：{counts_text(dict(excluded))}"))
        if book.value.dropped_last_line:
            lines.append("搜尋帳末列尚未寫完，只顯示完整列")
    if refine_not_yet:
        # 細算還沒開始時細算帳本來就還不存在：照實寫「還沒有」，不當成讀不到標紅（老闆看實跑前主對話截圖抓到）。
        lines.append("細算帳：還沒有（細算還沒開始）")
    else:
        lines.append(f"細算做了 {len(refined.value.rows)} 個（細算帳完整列）" if refined.value is not None
                     else f"細算帳：{refined.error}")
    if refined.value is not None and refined.value.dropped_last_line:
        lines.append("細算帳末列尚未寫完，只顯示完整列")
    refine_problem = "" if refine_not_yet else refined.error
    return Block(key="counts", title="候選處理數量", lines=tuple(lines), warning=bool(book.error or refine_problem or search.error))


def _timings(search: Read[SearchStatus], refine: Read[RefineStatus]) -> Block:
    lines = ["到最後一次存檔為止；不是目前行程的即時計時"]
    if search.value is None:
        lines.append(f"搜尋時間：{search.error}")
        lines.append(round_text(refine.value.seconds, "細算", from_start=False) if refine.value else f"細算時間：{refine.error}")
        lines.append("合計讀不到：搜尋時間讀不到")
    else:
        status = search.value
        timings = timings_of(status.model_copy(update={"refine": refine.value or RefineStatus()}))
        if not (timings.search or timings.refine):
            lines.append(NOT_YET if timings.from_start else NO_TIMINGS)
        lines.append(round_text(timings.search, "搜尋", from_start=timings.from_start))
        if refine.value is None:
            lines.extend((f"細算時間：{refine.error}", "合計讀不到：細算時間讀不到"))
        else:
            lines.extend((round_text(timings.refine, "細算", from_start=timings.from_start), total_text(timings)))
        if not timings.from_start and (timings.search or timings.refine):
            lines.append(PARTIAL)
    return Block(key="timings", title="已用時間", lines=tuple(lines), warning=bool(search.error or refine.error))


def _updated(path: Path, now: float, not_yet: tuple[str, ...] = (),
             names: tuple[str, ...] = ("status.json", "ledger.jsonl", "refine.jsonl")) -> Block:
    """not_yet 列的是本來就還不該存在的檔（細算還沒開始時的細算帳）：不存在就略過，不寫讀不到。"""
    times: list[float] = []
    lines: list[str] = []
    for name in names:
        if name in not_yet and _read(lambda: (path / name).exists()).value is False:
            continue
        timestamp = _read(lambda: (path / name).stat().st_mtime)
        if timestamp.value is None:
            lines.append(f"{name}：{timestamp.error}")
        else:
            times.append(timestamp.value)
    if times:
        latest = max(times)
        age = max(0, int(now - latest))
        lines.insert(0, f"最後更新：{datetime.fromtimestamp(latest).astimezone():%Y-%m-%d %H:%M:%S %Z}；距今 {age // 60} 分 {age % 60} 秒")
        if latest > now:
            lines.append("存檔時間在伺服器現在時間之後，請核對時鐘")
    return Block(key="updated", title="最後更新時間", lines=tuple(lines), warning=bool(lines and not times))


def _best(search: Read[SearchStatus], book: Read[ledger.LedgerRead], *, furniture: bool = False) -> Block:
    lines: tuple[str, ...]
    if search.value is None:
        lines = (search.error,)
    else:
        status = search.value
        label = "本次預算內最佳" if status.state == "budget_exhausted" else "帳上搜尋第一名"
        lines = (f"{label}：沒有取得篩選分數的候選",)
        if status.best_trial is not None:
            score = "讀不到：狀態缺篩選分數" if status.best_score is None else f"{status.best_score:.4f}"
            lines = (f"{label}：試算 {status.best_trial}；篩選分數：{score}",)
            row = next((item for item in book.value.rows if item.trial_number == status.best_trial), None) if book.value else None
            if row is None:
                lines += (f"擺位參數：{book.error or '讀不到：搜尋帳沒有這個編號的完整列'}",)
            elif row.outcome != "scored" or row.score != status.best_score:
                lines += ("讀不到：狀態的第一名與搜尋帳不一致，可能正在更新",)
            else:
                lines += tuple(f"{PARAM_LABELS.get(name, name)}"
                    f"{'（由座位推出）' if name == 'listening_distance' and book.value is not None and name not in book.value.header.search_space else ''}"
                    + (f"：{value:.1f} 度" if name == "cloud_tilt" else f"：{value:.3f} 公尺")
                    for name, value in row.params_m.items())
    if furniture and search.value is not None and search.value.best_trial is not None:
        lines += (FURNITURE_MODEL_NOTE,)
    return Block(key="search-best", title="搜尋最佳", lines=lines, warning=any("讀不到" in line for line in lines))


def _refine_best(refine: Read[RefineStatus], *, furniture: bool = False) -> Block:
    lines: tuple[str, ...]
    if refine.value is None:
        lines = (refine.error,)
    else:
        status = refine.value
        name = "原方案" if status.best == "baseline" else f"試算 {status.best}"
        cost = "讀不到：狀態缺總代價" if status.best_total_cost is None else f"{status.best_total_cost:.4f}"
        lines = ("尚無可排名的細算第一名",) if status.best is None else (f"帳上細算第一名：{name}；總代價：{cost}",)
    if furniture and refine.value is not None and refine.value.best is not None:
        lines += (FURNITURE_MODEL_NOTE,)
    return Block(key="refine-best", title="細算最佳", lines=lines, warning=bool(refine.error))


def _crossover(store: Read[SearchStore], document: Read[dict[str, object]]) -> Block:
    try:
        if store.value is None or document.value is None:
            raise ValueError(store.error or document.error)
        report = crossover_report(store.value, SearchStatus.model_validate(document.value))
        approximate = (FURNITURE_MODEL_NOTE,) if store.value.project.furniture and report.has_results else ()
        return Block(key="crossover", title=CROSSOVER_TITLE, lines=(*report.lines, *approximate), warning=report.warning)
    except (OSError, ValueError) as error:
        return Block(key="crossover", title=CROSSOVER_TITLE, lines=(f"交接敏感度摘要讀不到：{error}",), warning=True)


def _stability(store: Read[SearchStore], document: Read[dict[str, object]]) -> Block:
    try:
        if store.value is None or document.value is None:
            raise ValueError(store.error or document.error)
        report = stability_report(store.value, SearchStatus.model_validate(document.value))
        approximate = (FURNITURE_MODEL_NOTE,) if store.value.project.furniture and report.has_results else ()
        return Block(key="stability", title=STABILITY_TITLE, lines=(*report.lines, *approximate), warning=report.warning)
    except (OSError, ValueError) as error:
        reason = str(error).replace("\r", " ").replace("\n", "；")
        return Block(key="stability", title=STABILITY_TITLE, lines=(f"擺位穩定性摘要讀不到：{reason}",), warning=True)


def _reasons(search: Read[SearchStatus], refine: Read[RefineStatus], process: Process) -> Block:
    lines = [f"搜尋訊息原文：{search.value.message}" if search.value else f"搜尋訊息：{search.error}",
             f"細算訊息原文：{refine.value.message}" if refine.value else f"細算訊息：{refine.error}"]
    phases: tuple[tuple[str, SearchStatus | RefineStatus | None], ...] = (("搜尋", search.value), ("細算", refine.value))
    for phase, status in phases:
        if status is not None and status.state in {"failed", "interrupted", "paused_time_limit"}:
            lines.append(f"停止段落：{phase}{SEARCH_STATES[status.state]}")
        if status is not None and status.state == "running" and process.held is not True:
            lines.append(f"停止段落：{phase}；{INTERRUPTED if process.held is False else process.text}")
    if refine.value and refine.value.stop_reason is not None:
        lines.append(f"細算停止原因：{REFINE_STOP_REASONS[refine.value.stop_reason]}")
    return Block(key="reasons", title="停止或失敗原因", lines=tuple(lines))


def _identity(store: Read[SearchStore], physics: str, program: str) -> Block:
    lines = [f"伺服器現在的物理身分：{physics}", f"伺服器程式指紋：{program}"]
    if store.value is None:
        lines.append(f"搜尋身分與快照：{store.error}")
    else:
        identity = store.value.identity
        lines.extend((f"資料夾物理身分：{identity.physics_identity}", f"資料夾程式指紋：{identity.program_fingerprint}"))
        if identity.program_fingerprint != program:
            lines.append("這場搜尋用的是較舊的程式（指紋與伺服器不同；這是備查資訊）")
        if identity.physics_identity != physics:
            lines.append("這場搜尋的物理身分與伺服器不同（備查資訊）")
    return Block(key="identity", title="身分", lines=tuple(lines), warning=bool(store.error))


def _modal(path: Path, process: Process, store: Read[SearchStore], document: Read[dict[str, object]]) -> Block:
    """附件壞掉只標這一塊；不查快取、不求解，也不動搜尋或細算狀態。"""
    summary = _read(lambda: read_summary(path))
    current = _read(lambda: SearchStatus.model_validate(document.value))
    opened, status = store.value, current.value
    lines = (summary.error,) if summary.error else summary_lines(summary.value, running=process.held is True, status=status)
    if summary.value is not None and opened is not None and status is not None:
        inputs = _read(lambda: role_inputs(opened, status, read_scope=False))
        if inputs.value is not None and is_stale(summary.value, inputs.value, status):
            lines = (*lines, STALE_NOTE)
    return Block(key="modal", title=TITLE, lines=(*lines, RESULT_PAGE), warning=bool(summary.error))


def _shortlist(store: SearchStore) -> Block:
    top_n = store.settings.stage_one_refine.top_n if store.settings.stage_one_refine is not None else 0
    title = SHORTLIST_TITLE.format(top_n=top_n)
    try:
        shortlist = stage_one_shortlist(store)
        if shortlist is None:
            return Block(key="shortlist", title=title, lines=("還沒細算",), red="warning_only")
        has_winner = any(row.refine_rank == 1 for row in shortlist.rows)
        table = Table(headings=HEADINGS, rows=tuple(shortlist_cells(row, has_winner=has_winner) for row in shortlist.rows))
        return Block(key="shortlist", title=title, lines=(*shortlist_notes(shortlist), *shortlist.missing), table=table, red="warning_only")
    except (OSError, ValueError, KeyError) as error:
        return Block(key="shortlist", title=title,
            lines=("入選清單讀不回：" + "；".join(str(error).splitlines()),), warning=True, red="warning_only")


def _stage_one_refined(path: Path) -> Read[StageOneRefineStatus]:
    file = path / "stage_one_refine.json"
    present = _read(file.exists)
    if present.value is None:
        return Read(error=present.error)
    return _read(lambda: StageOneRefineStatus.model_validate_json(file.read_bytes())) if present.value else Read()


def _stage_one_refine_lines(lines: tuple[str, ...], refined: Read[StageOneRefineStatus], process: Process) -> list[str]:
    """第二階段的「細算：」行換成第一階段細算的狀態；搜尋清單頁與搜尋頁共用。"""
    state = refined.value.state if refined.value else "not_started"
    # selected 是第一階段的在跑狀態；沿用第二階段的核心行程查核。
    text = (_phase("running", {"running": STAGE_ONE_REFINE_STATES[state]}, process, "細算") if state == "selected"
            else STAGE_ONE_REFINE_STATES[state])
    return [f"細算：{refined.error or text}" if line.startswith("細算：") else line for line in lines
            if not line.startswith("細算停止原因：")]


def _stage_one_stage(stage: Block, store: SearchStore, refined: Read[StageOneRefineStatus], process: Process,
                     outer: Read[OuterStatus]) -> Block:
    state = refined.value.state if refined.value else "not_started"
    lines = _stage_one_refine_lines(stage.lines, refined, process)
    conclusion = outer.value.conclusion if outer.value is not None else None
    index = next(number for number, line in enumerate(lines) if line.startswith("外圈結論："))
    # 細算收尾推出來的結論，細算之後重跑、失敗或讀不回就不再成立（快照不記第一階段細算）；命令列報告共用同一道核對。
    stale = stale_conclusion_lines(conclusion, refined.value.state if refined.value else None)
    if stale is not None and not lines[index].startswith("外圈結論：未判定"):
        lines[index:index + 1] = list(stale)
    if state == "selected" and process.held is not True:
        lines = ["外圈結論：未判定（計算行程未確認）" if line.startswith("外圈結論：") else line for line in lines]
    wall = _read(lambda: wall_assumption_text(store.project))
    index = lines.index(IDEAL_SOURCE_ASSUMPTION_TEXT) + 1
    lines[index:index] = [wall.value if wall.value is not None else f"牆面假設{wall.error}", DECAY_NOTICE]
    return stage.model_copy(update={"lines": tuple(lines), "warning": bool(stage.warning or refined.error or wall.error)})


def _stage_one_counts(block: Block, refined: Read[StageOneRefineStatus]) -> Block:
    lines = [line for line in block.lines if not line.startswith("細算")]
    if refined.error:
        lines.append(f"第一階段細算：{refined.error}")
    elif refined.value is None:
        lines.append("細算：未開始")
    else:
        status = refined.value
        counts: Counter[str] = Counter(seat.state for seat in status.results)
        counts["pending"] += len(status.selection.candidates) - len(status.results)
        lines.extend((f"第一階段細算：前 {status.selection.top_n} 席設定；共 {len(status.selection.candidates)} 席（含對照）",
                      "；".join(f"{label} {counts[state]} 席" for state, label in STATE_TEXT.items())))
    return block.model_copy(update={"lines": tuple(lines), "warning": bool(block.warning or refined.error)})


def _stage_one_reasons(search: Read[SearchStatus], refined: Read[StageOneRefineStatus], process: Process) -> Block:
    block = _reasons(search, Read(value=RefineStatus()), process)
    text = refined.error or (refined.value.message if refined.value else "未開始")
    lines = [f"細算訊息原文：{text}" if line.startswith("細算訊息原文：") else line for line in block.lines]
    if refined.value is not None:
        state = refined.value.state
        if state in ("failed", "interrupted"):
            lines.append(f"停止段落：細算{STAGE_ONE_REFINE_STATES[state]}")
        if state == "selected" and process.held is not True:
            lines.append(f"停止段落：細算；{INTERRUPTED if process.held is False else process.text}")
    return block.model_copy(update={"lines": tuple(lines), "warning": bool(refined.error)})


def _stage_one_view(view: SearchView, store: SearchStore, search: Read[SearchStatus], process: Process, now: float,
                    outer: Read[OuterStatus]) -> SearchView:
    refined = _stage_one_refined(store.path)
    existing = {block.key: block for block in view.blocks}
    stage = _stage_one_stage(existing["stage"], store, refined, process, outer)
    counts = _stage_one_counts(existing["counts"], refined)
    timings = _timings(search, Read(value=RefineStatus()))
    refine_time = "細算時間：未開始" if refined.value is None and not refined.error else "第一階段細算的時間還沒上網頁"
    timings = timings.model_copy(update={"lines": tuple(line for line in timings.lines if "細算" not in line)
        + (refine_time,)})
    post_check = stage_one_post_check_summary(store)
    modal = Block(key="modal", title=POST_CHECK_TITLE, lines=post_check.lines, warning=post_check.warning, red="warning_only",
                  table=Table(headings=RESONANCE_HEADINGS, rows=post_check.rows) if post_check.rows else None)
    replacements = {"stage": stage, "counts": counts, "timings": timings, "refine-best": _shortlist(store),
        "reasons": _stage_one_reasons(search, refined, process), "modal": modal,
        "updated": _updated(store.path, now, STAGE_ONE_LATER, ("status.json", "ledger.jsonl", *STAGE_ONE_LATER))}
    scope = "第一階段：" + ("房間尺寸與" if store.settings.layout.room_range is not None else "")
    return view.model_copy(update={"blocks": tuple(replacements.get(block.key, block) for block in view.blocks),
        "best_default": _stage_one_best_default(view.best_versions), "stage_text": "；".join(stage.lines[1:3]),
        "scope_text": scope + "喇叭、座位擺位一起搜尋，只算 20～300 Hz 有限元素"})


def build_search_view(path: Path, *, server_physics: str, server_program: str) -> SearchView:
    """只開快照、狀態與兩本帳；每塊讀不到都留原因，其餘照常。"""
    now = time.time()
    # 先查鎖再讀狀態：反過來的話，搜尋剛好在中間寫完狀態、放掉鎖，那一次會閃一下「中斷」（複查）。
    process = folder_process(path)
    store = _read(lambda: SearchStore.open(path))
    document = _read(lambda: _document(path / "status.json"))
    search, refine, outer = _status_parts(document)
    stage_one = store.value is not None and store.value.settings.stage == "stage_one_fem_only"
    if stage_one:
        refine = Read(value=RefineStatus())
    book = _read(lambda: ledger.read_for(store.value) if store.value is not None else ledger.Ledger.read_status(path / "ledger.jsonl"))
    refined = Read[RefineRead]() if stage_one else _read(lambda: _refine_book(path, store.value))
    stage = _stage(search, refine, outer, process)
    if store.value is not None and store.value.project.speaker_setup is not None:
        stage = stage.model_copy(update={"lines": (*stage.lines, speaker_setup_text(store.value.project.speaker_setup))})
    if store.value is not None and store.value.settings.layout.seat_locked:
        stage = stage.model_copy(update={"lines": (*stage.lines, SEAT_LOCKED_NOTE)})
    furniture = store.value is not None and store.value.project.furniture is not None
    refine_not_yet = stage_one or (refine.value is not None and refine.value.state == "not_started"
                                  and not (path / "refine.jsonl").exists())
    view = SearchView(search_id=path.name, name=store.value.project.scheme_id if store.value else path.name,
                      best_default="refine" if refine.value and refine.value.best is not None else "search",
                      best_versions=_versions(path, store, search, refine, book, refined),
                      fetched_text=datetime.fromtimestamp(now).astimezone().strftime("%H:%M:%S"),
                      stage_text="；".join(stage.lines[1:3]),
                      blocks=(stage, _counts(search, book, refined, refine_not_yet), _timings(search, refine),
                              _updated(path, now, ("refine.jsonl",) if refine_not_yet else ()),
                              _best(search, book, furniture=furniture), _refine_best(refine, furniture=furniture),
                              _crossover(store, document), _stability(store, document), _reasons(search, refine, process),
                              _modal(path, process, store, document),
                              _identity(store, server_physics, server_program)))
    if store.value is not None and store.value.settings.stage == "stage_one_fem_only":
        return _stage_one_view(view, store.value, search, process, now, outer)
    return view


def _list_lines(path: Path, locks: Read[str]) -> tuple[Read[SearchStore], tuple[str, ...]]:
    process = (Process(None, f"判不出有沒有行程在跑：{locks.error.removeprefix('讀不到：')}") if locks.value is None
               else folder_process(path, locks.value))
    store = _read(lambda: SearchStore.open(path))
    search, refine, outer = _status_parts(_read(lambda: _document(path / "status.json")))
    lines = _stage(search, refine, outer, process).lines
    if store.value is not None and store.value.settings.stage == "stage_one_fem_only":
        lines = tuple(_stage_one_refine_lines(lines, _stage_one_refined(path), process))
    return store, lines


def _list_item(path: Path, locks: Read[str]) -> dict[str, str]:
    """清單頁一場一列：只讀快照名字與狀態檔（第一階段另讀細算狀態小檔），不讀兩本帳（清單每 5 秒問一次，場數多也不能拖）。"""
    store, lines = _list_lines(path, locks)
    return {"search_id": path.name, "name": store.value.project.scheme_id if store.value else path.name,
            "stage_text": "；".join(lines[:3]), "url": f"/searches/{path.name}"}


def search_line(path: Path) -> str:
    """一場一句（清單頁同一支，扣掉第一句「有沒有行程拿著資料夾」——那一頁自己看服務在不在）：
    網頁開搜尋那一頁講這場的搜尋與細算走到哪（#700）。"""
    return "；".join(_list_lines(path, _read(read_proc_locks))[1][1:3])


def list_searches(root: Path) -> dict[str, object]:
    """只列指定根目錄的合法資料夾；不往外遞迴。"""
    items: list[dict[str, str]] = []
    error = ""
    try:
        locks = _read(read_proc_locks)
        for path in sorted(root.iterdir(), key=lambda item: item.name):
            if SEARCH_ID.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                items.append(_list_item(path, locks))
    except OSError as exc:
        error = f"讀不到：{_reason(exc)}"
    return {"searches": items, "error": error, "fetched_text": datetime.now().astimezone().strftime("%H:%M:%S")}
