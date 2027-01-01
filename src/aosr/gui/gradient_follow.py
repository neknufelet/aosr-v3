"""網頁第三階段搜尋那一頁（#1106，#1082 段 1-6b）：頁面、進度細節、把終點匯出的方案存成新方案並開一般計算。

開跑、停止、接續、終點的後端在 ``gradient_jobs``（#1093）；這一支只補畫面要的三件：

- 進度細節：往下走那一段走了幾步（帳本 ``ledger.jsonl`` 裡 ``descent`` 的列數減掉起點那一列；照原始文字數，不載入物理）、
  每一步輸出裡「注意：」開頭的行（例如使用者材料空腔不調；命令列只印在輸出，不寫進狀態檔）、最後一步失敗時含「失敗：」
  的原文（背景開跑被拒的原因，例如物理拒算、材料庫讀不進來），不只最後幾行；
- 接結果頁：終點做完後，把匯出的方案（``scheme-endpoint.json``）照網頁存方案的同一套檢查存成新方案
  ``<原方案>-search-<這一跑代號前 8 碼>``，開跑那一刻的設計設定跟著帶過去（區代號不變；有指原方案就照指），再開一般計算；
  結果頁（#1092）的逐區表與「改善多少」照它自己的規則算，這裡不算改善；
- 查開過沒有：同一跑只開一次，記在這一跑資料夾的 ``adopted.json``，再按就回同一筆；開了計算、紀錄還沒落盤就中斷的，
  重按時找這份新方案已經開過的那一筆接回來。手動按的在網頁行程、自動接著做的在上一步的服務裡（#2114），兩邊同時來時鎖
  這一跑的資料夾本身排隊（不另建鎖檔），後到的拿到同一筆；
- 舊流程的工作另外算 04（#2208，:meth:`GradientFollow.recompute`）：舊工作不准採用，也不准在它的資料夾多寫任何東西。有終點的用
  當時匯出的方案，沒有終點的照選定結果重建一份，存成新方案 ``<原方案>-recalc-<來源識別前 8 碼>`` 再開一般計算；鎖與收據都在
  新位置（``gradient-04/<來源識別>/``），同一份來源按幾次都是同一筆。資料不全只列缺哪幾樣，不回填舊終點。

放進 04 時新方案要指哪一份當原牆（#2260）：人指過的照指、照那一份現在的檔；沒指的由程式定，另外記在
``gradient-originals/<新方案>.json``（:class:`aosr.gui.gradient_jobs.AutoOriginal`），連開跑那一刻的房間全文一起，下一輪直接用，不回頭追更早幾輪。

結果頁沒指原方案時是拆「貼在原牆上」的加貼層找回原牆（``zone_result.derive_baseline``）；選了「貼在硬底上」的那一跑
交給搜尋的區拆不回去、固定區整個換成材料庫材料的也拆不回去，都會被當成沒動，細節裡照實點名（``baseline_warning``，
#1128；預覽同一句），不替使用者猜原牆：存成方案照舊只帶設計設定的原方案，不退回指搜尋起點那一份（那一份已經放了
固定的材料，指它一樣當成沒動，還會把貼牆層拆得回的區也變成沒動）。

- 換樣板試過什麼（#1128）：每一輪每個（區, 換成什麼）的快篩合分、現狀、換上了哪一個（``template_tries``），
  整塊試過、沒選的固定材料候選看得到差多少。材料名照那一跑開跑時的材料庫（工作資料夾裡的快照，#1188），不照現在的：
  同一個代號之後改了名，舊那一跑的分數還是配當時的名字；快照查不到的代號才照現在的材料庫，並明講（``template_names_note``）。
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.config.material_gradient import MOUNT_RIGID
from aosr.config.material_gradient import FIXED_TARGET_PREFIX, NONE_TARGET
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient import folder_files, job_actions
from aosr.gradient.folder_files import LEDGER_FILE, PROJECT_FILE, TEMPLATES_FILE
from aosr.gradient.matching_floor import refused_note
from aosr.gui.gradient_carry import ADOPTED_FILE as ADOPTED_FILE
from aosr.gui.gradient_completion import rebuilt_scheme
from aosr.gui.gradient_jobs import (
    JOB_ID, ActionRefused, AutoOriginal, GradientJobs, picked_by_hand, public_coverage_failure, read_auto_original,
)
from aosr.gui.gradient_plan import PlanRefused
from aosr.gui.gradient_records import ReadOnlyJob, refuse_read_only
from aosr.gui.jobs import JobManager
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.gui.zone_design import (
    WHOLE_WALL_KEY, DesignSettings, UnfinishedSwapRefused, auto_original_relative, corner_zone_cells, design_relative, file_words,
    read_design, unfinished_words, write_design,
)
from aosr.gui.own_files import own_files, scheme_files
from aosr.gui import reference_only
from aosr.gui.zone_result import RIGID_BASELINE_WARNING as RIGID_BASELINE_WARNING, baseline_warning
from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT
from aosr.materials.library import LibraryEntry, builtin_entries, full_library, load_library_snapshot
from aosr.materials.search_library import SNAPSHOT_FILE, read_snapshot_entries
from aosr.materials.construction_models import MountedOnWall
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.reporting.scheme import Scheme
from aosr.scoring.gradient_objective_settings import gradient_objective_settings

PAGE: Final = Path(__file__).resolve().parent / "static" / "gradient.html"
ADOPTED_FROM: Final = "adopted_from_gradient_job"
"""一般計算狀態檔裡記「由第三階段哪一跑的採用開的」那一格：重按採用只接回這種計算。"""
DESCENT_PHASE: Final = "descent"
NOTE_PREFIX: Final = "注意："
FAILURE_MARK: Final = "失敗："
LINE_LIMIT: Final = 6
# 換樣板候選「面->目標」的分隔；同 ``template_rounds.CANDIDATE_SEPARATOR``（那一支載入 JAX，網頁行程不載，考卷核兩邊相等）。
CANDIDATE_SEPARATOR: Final = "->"
NONE_WORDS: Final = "不貼（保留原牆）"
FIXED_WORDS: Final = "（固定，整塊選或不選）"
TUNABLE_WORDS: Final = "（可調）"
TUNABLE_MARK: Final = "可調"
NAME_ROOM: Final = 180  # 方案代號上限 200 字，留給「-search-」「-base-」與 8 碼
ADOPTED_WORD: Final = "search"
RECOMPUTED_WORD: Final = "recalc"
BARE_WORD: Final = "base"
MAX_ROOMS: Final = 99  # 另存原牆時撞名最多往後找幾個（「-base-」加 8 碼再加「-99」還在 200 字裡）
SNAPSHOT_ABSENT: Final = "沒有存下來"
SNAPSHOT_UNREADABLE: Final = "存了但讀不進來"


def _planned_targets(allowed: object) -> dict[str, tuple[str, ...]] | None:
    """步驟紀錄裡開跑計畫的准用目標（面片代號 → 目標）；舊計畫沒有這一格就是 None（照設計設定的清單）。"""
    if not isinstance(allowed, dict):
        return None
    return {str(surface): tuple(str(target) for target in targets) for surface, targets in allowed.items()
            if isinstance(targets, list)}


class Adoption(BaseModel):
    """這一跑的終點方案存成哪一份方案、開了哪一筆一般計算。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: float


def adopted_name(scheme_id: str, job_id: str) -> str:
    return f"{scheme_id[:NAME_ROOM]}-{ADOPTED_WORD}-{job_id[:8]}"


def recomputed_name(scheme_id: str, digest: str) -> str:
    return f"{scheme_id[:NAME_ROOM]}-{RECOMPUTED_WORD}-{digest[:8]}"


def descent_steps(folder: Path) -> int | None:
    """往下走那一段已走幾步：帳本裡 ``descent`` 列數減起點那一列（60 步走滿是 61 列）。沒有帳本回 None。

    只照原始文字數列（網頁行程不載入物理）；讀不懂的列不算、也不拒收——帳本壞了由搜尋本體報錯。"""
    path = folder / LEDGER_FILE
    if not path.is_file():
        return None
    rows = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        next(stream, None)  # 第一列是標頭
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("phase") == DESCENT_PHASE:
                rows += 1
    return max(0, rows - 1)


def _target_label(target: str, labels: Mapping[str, str]) -> str:
    if target == NONE_TARGET:
        return NONE_WORDS
    if target.startswith(FIXED_TARGET_PREFIX):
        name = target[len(FIXED_TARGET_PREFIX):]
        return f"{labels.get(name, name)}{FIXED_WORDS}"
    label = labels.get(target, target)
    return label if TUNABLE_MARK in label else f"{label}{TUNABLE_WORDS}"


def template_tries(folder: Path, labels: Mapping[str, str]) -> list[dict[str, object]]:
    """換樣板每一輪試過什麼（#1128）：每個（區, 換成什麼）的快篩合分、進了重調的重調後合分、那一輪現狀、哪一個換上了、
    這一輪的停止原因（沒開的輪只有決定列：沒有候選、照停止原因講）。

    照 ``templates.jsonl`` 的原始文字讀（網頁行程不載入物理，同 :func:`descent_steps`）：``quick_score`` 列的 ``value``
    是搜尋的合分（越小越好、沒重調的粗篩）：#2142 起跟結果頁的總分同一把尺、只差聲壓是替身算的，更舊的帳本是舊低頻尺；現狀是決定列的 ``baseline_value``
    （起點配置重調後），換不換照重調後（決定列 ``outcomes`` 的 ``value``）跟它比。停止原因照原句，
    有候選過了門檻、只因超線被擋下時後面多接一句（``refused_note``，文字報告同一支）。讀不懂的列不算；還沒有決定列的那一輪
    不列（接續時那半輪會丟掉重跑）。沒有帳本回空的。"""
    path = folder / TEMPLATES_FILE
    if not path.is_file():
        return []
    rounds: dict[int, list[dict[str, object]]] = {}
    found: list[dict[str, object]] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        next(stream, None)  # 第一列是標頭
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or not isinstance(row.get("round"), int):
                continue
            index = int(row["round"])
            candidate, value = row.get("candidate"), row.get("value")
            if row.get("phase") == "quick_score" and isinstance(candidate, str) and CANDIDATE_SEPARATOR in candidate \
                    and isinstance(value, (int, float)):
                surface, target = candidate.split(CANDIDATE_SEPARATOR, 1)
                rounds.setdefault(index, []).append({"surface": surface, "target": target, "label": _target_label(target, labels),
                                                     "fixed": target.startswith(FIXED_TARGET_PREFIX), "value": float(value)})
            decision = row.get("decision")
            if row.get("phase") == "template_decision" and isinstance(decision, dict):
                accepted, baseline, reason = decision.get("accepted"), decision.get("baseline_value"), row.get("stop_reason")
                retuned = {item["candidate"]: float(item["value"]) for item in decision.get("outcomes") or ()
                           if isinstance(item, dict) and isinstance(item.get("candidate"), str)
                           and isinstance(item.get("value"), (int, float))}
                tries = []
                for item in rounds.pop(index, []):
                    name = f"{item['surface']}{CANDIDATE_SEPARATOR}{item['target']}"
                    tries.append({**item, "retuned": retuned.get(name), "chosen": name == accepted})
                found.append({"round": index + 1, "baseline": float(baseline) if isinstance(baseline, (int, float)) else None,
                              "accepted": accepted if isinstance(accepted, str) else None,
                              "stop_reason": reason + refused_note(decision) if isinstance(reason, str) else None,
                              "tries": tries})
    return found


# 帳本版本 → 那一次搜尋用哪把低頻尺：（主帳本, 換樣板帳本）成對（#2142；v8 與 v5 是直解，#2208）。網頁行程不載入帳本模組，
# 版本字寫在這裡，考卷跟正本對過。
_RULER_VERSIONS: Final[tuple[tuple[reference_only.SearchRuler, tuple[str, str]], ...]] = (
    ("current", ("aosr.material_gradient_ledger.v8", "aosr.material_gradient_templates.v5")),
    ("current", ("aosr.material_gradient_ledger.v7", "aosr.material_gradient_templates.v4")),
    ("old", ("aosr.material_gradient_ledger.v6", "aosr.material_gradient_templates.v3")))


def _ledger_header(path: Path) -> Mapping[str, object]:
    """帳本第一列（標頭）；沒有檔或讀不懂回空的。"""
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            header = json.loads(stream.readline())
    except (OSError, ValueError):
        return {}
    return header if isinstance(header, dict) else {}


def _project_document(folder: Path) -> Mapping[str, object]:
    """``project.json`` 原樣（網頁行程不載入物理）；沒有檔或讀不懂回空的。"""
    try:
        project = json.loads((folder / PROJECT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return project if isinstance(project, dict) else {}


def _one_search(project: Mapping[str, object], main: Mapping[str, object], templates: Mapping[str, object]) -> bool:
    """``project.json`` 跟兩本帳的標頭是不是同一場（#2161 審查第二輪：新專案不准替別場的帳背書）。

    欄位關係照開跑（``gradient.cli``）與寫標頭（``run.template_header_for``）：程式指紋三份相同；主帳與換樣板帳各記自己那份
    設定指紋；兩本帳的評分常數相同。沒記就當不是。只比這一場自己一不一致，不跟網頁現在的程式比。換樣板帳還沒開就不核它。"""
    def agree(name: str, recorded: str, header: Mapping[str, object], source: Mapping[str, object]) -> bool:
        value = source.get(recorded)
        return value is not None and header.get(name) == value

    books = [(main, "settings_fingerprint")] + ([(templates, "template_settings_fingerprint")] if templates else [])
    return (all(agree("program_fingerprint", "program_fingerprint", header, project)
                and agree("settings_fingerprint", recipe, header, project) for header, recipe in books)
            and (not templates or all(agree(name, name, templates, main) for name in ("objective_fingerprint", "score_constants"))))


def _scored_as_now(project: Mapping[str, object]) -> bool:
    """這一場搜尋記的評分身分是不是現在開跑會記的那一個；沒記、讀不出都是否。"""
    purpose = project.get("purpose")
    if not isinstance(purpose, str):
        return False
    try:
        present = gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return project.get("objective_settings_fingerprint") == present


def search_rulers(folder: Path) -> tuple[reference_only.SearchRuler | None, reference_only.SearchRuler | None]:
    """這一次搜尋用哪把低頻尺：照主帳本認的、照換樣板那張表認的（兩本成對才算）；認不出是 None，畫面就不寫頻段、不講能不能比。

    帳本版本是現在的還不夠：左右差改成先平滑（#2161）沒有換帳本版本。``project.json`` 記的評分身分跟現在不同、沒記或讀不出，
    或兩本帳跟它對不起來，就不說是現在的尺：頻段不寫（舊尺那一段的頻段是更早那一把），換樣板那張表講不能跟總分比。"""
    headers = _ledger_header(folder / LEDGER_FILE), _ledger_header(folder / TEMPLATES_FILE)
    found = headers[0].get("ledger_version"), headers[1].get("ledger_version")
    main = next((ruler for ruler, versions in _RULER_VERSIONS if versions[0] == found[0]), None)
    templates = next((ruler for ruler, versions in _RULER_VERSIONS if versions == found), None)
    if main != "current":
        return main, templates
    project = _project_document(folder)
    if _scored_as_now(project) and _one_search(project, *headers):
        return main, templates
    return None, "old" if templates == "current" else templates


def _tried_ids(rounds: Sequence[Mapping[str, object]]) -> list[str]:
    """:func:`template_tries` 那幾輪試過的材料代號，照表上出現的先後、不重複（「不貼」不算、固定候選去掉前綴）。"""
    found: dict[str, None] = {}
    for item in rounds:
        tries = item.get("tries")
        for tried in tries if isinstance(tries, list) else ():
            target = str(tried["target"])
            if target != NONE_TARGET:
                found.setdefault(target.removeprefix(FIXED_TARGET_PREFIX))
    return list(found)


def names_note(reason: str, todays: Sequence[str], unknown: Sequence[str], *, current_readable: bool = True) -> str:
    """快照查不到名字時表上要講的那一句（#1188）：哪幾筆照現在的材料庫、哪幾筆連現在也查不到。現在的材料庫讀不進來
    （``current_readable`` 是 False）就照實講讀不進來，不說成查不到（#1201-d）。"""
    parts = [f"這一場開跑時的材料庫{reason}："]
    if todays:
        parts.append("".join(f"「{label}」" for label in todays) + "的名字照現在的材料庫，不一定是開跑當時的名字"
                     "（分數是照當時那一份材料算的）。")
    if unknown and not current_readable:
        parts.append(f"現在的材料庫也讀不進來，代號 {'、'.join(unknown)} 查不了名字，照印代號。")
    elif unknown:
        parts.append(f"代號 {'、'.join(unknown)} 現在的材料庫也查不到，照印代號。")
    return "".join(parts)


def _lines(path: Path, keep: Callable[[str], bool]) -> list[str]:
    if not path.is_file():
        return []
    found = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if keep(line)]
    return list(dict.fromkeys(found))[-LINE_LIMIT:]


@dataclass(frozen=True)
class GradientFollow:
    """``problems``：網頁存方案用的同一套檢查（回空的就是過了），由網頁伺服器交進來。"""

    gradient: GradientJobs
    jobs: JobManager
    problems: Callable[[object], Sequence[str]]
    # 開了設計那一跑之後同時開原牆基準（網頁伺服器交 ``zone_result_routes.start_baseline_alongside``）；考卷不給就不開。
    after_adopt: Callable[[Scheme, str], object] | None = None

    def _job_dir(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise FileNotFoundError(f"沒有這一跑：{job_id}")
        return self.gradient.root / job_id

    def _adoption(self, job_id: str) -> Adoption | None:
        path = self._job_dir(job_id) / ADOPTED_FILE
        return Adoption.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _adoption_view(self, adoption: Adoption | None) -> dict[str, object] | None:
        if adoption is None:
            return None
        try:
            run = self.jobs.get(adoption.run_id)
            status, error = run.get("status"), run.get("error")
        except (OSError, ValueError, KeyError) as exc:
            status, error = "unknown", f"讀不到這一筆計算的狀態：{exc}"
        return {"scheme_id": adoption.scheme_id, "run_id": adoption.run_id, "created_at": adoption.created_at,
                "run_status": status, "run_error": error, "result_url": f"/results/{adoption.run_id}"}

    def _library(self) -> tuple[tuple[LibraryEntry, ...], bool]:
        """取材料名字用（只讀）：現在的材料庫與讀不讀得進來；使用者材料庫讀不進來就只比內建材料（回 False，#1201-d）。"""
        try:
            return full_library(user_library_path(self.gradient.data_dir)), True
        except (OSError, ValueError, ValidationError):
            return builtin_entries(), False

    def _started_library(self, job_id: str) -> tuple[tuple[LibraryEntry, ...], str | None]:
        """這一跑開跑時的材料庫（#1188）：內建＋工作資料夾裡的使用者材料庫快照（開跑時寫的那一份，``gradient_jobs.start``），
        與快照缺了什麼的一句（齊全是 None）。沒有快照就只有內建：開跑時使用者材料庫是空的，或是搜尋還不讀使用者材料庫
        的舊場次（#1099 之前），兩種都沒有使用者材料參與。內建材料的名字來自現在的程式，快照只管使用者材料。"""
        path = self._job_dir(job_id) / USER_LIBRARY_NAME
        if not path.is_file():
            return builtin_entries(), SNAPSHOT_ABSENT
        try:
            return load_library_snapshot(path), None
        except (OSError, ValueError):
            return builtin_entries(), SNAPSHOT_UNREADABLE

    def _searched_labels(self, folder: Path) -> dict[str, str]:
        """搜尋資料夾內層那一份材料快照的名字（#1201-b）：整份 SHA-256 等於 ``project.json`` 記的才採信（那就是搜尋真的
        用過的那一份），只收接成家族的可最佳化材料與准用清單點名的固定材料。沒有、讀不進來、對不上都是空的。
        ``project.json`` 照原始 JSON 讀（網頁行程不載入物理）。"""
        try:
            project = json.loads((folder / PROJECT_FILE).read_text(encoding="utf-8"))
            sha = project.get("materials_sha256") if isinstance(project, dict) else None
            if not isinstance(sha, str):
                return {}
            snapshot = read_snapshot_entries(folder / SNAPSHOT_FILE, sha)
        except (OSError, ValueError):
            return {}
        return {entry.id: entry.label for entry in (*snapshot.materials, *snapshot.fixed)}

    def _tries(self, job_id: str, folder: Path) -> tuple[list[dict[str, object]], str | None]:
        """換樣板試過什麼，名字先照搜尋資料夾內層驗得過的快照（:meth:`_searched_labels`），再照開跑時的材料庫；兩份都查不到的
        代號（快照沒存、讀不進來、或裡面沒有這一筆）才照現在的材料庫補，並回一句明講（:func:`names_note`）——不默默換成現在的名字。"""
        started, problem = self._started_library(job_id)
        labels = {**{entry.id: entry.label for entry in started}, **self._searched_labels(folder)}
        rounds = template_tries(folder, labels)
        missing = [name for name in _tried_ids(rounds) if name not in labels]
        if not missing:
            return rounds, None
        entries, readable = self._library()
        current = {entry.id: entry.label for entry in entries}
        todays = {name: current[name] for name in missing if name in current}
        note = names_note(problem or "裡沒有這幾筆", list(todays.values()), [name for name in missing if name not in todays],
                          current_readable=readable)
        # 帳本只解析一次（#1201-c）：在同一批列上補名字，表跟那一句出自同一批，搜尋在兩讀之間追加的下一輪不會只出現在表上。
        merged = {**todays, **labels}
        for found in rounds:
            for tried in found["tries"] if isinstance(found["tries"], list) else ():
                tried["label"] = _target_label(str(tried["target"]), merged)
        return rounds, note

    def _scheme_path(self, job_id: str, adoption: Adoption | None) -> Path:
        """這一跑要看的方案：開跑時存的快照；存成方案之後照存成的那一份（搜尋整塊換上固定材料的區只在那一份裡）。"""
        return (self._job_dir(job_id) / "scheme.json" if adoption is None
                else self.gradient.data_dir / "schemes" / f"{adoption.scheme_id}.json")

    def _reference_only(self, job_id: str, adoption: Adoption | None,
                        ruler: reference_only.SearchRuler | None) -> dict[str, object] | None:
        """這一跑的方案裡有「鋼板直接貼在棉上」的構造時「注意」多的那一條（#1208 第 3 支）：每次現算、不寫進步驟紀錄，
        舊的跑也看得到。方案檔讀不到就沒有這一條。"""
        try:
            scheme = Scheme.model_validate_json(self._scheme_path(job_id, adoption).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        try:
            return reference_only.scheme_stage_three_block(scheme, ruler)
        except reference_only.PurposeNotRegistered as refused:
            # 用途沒登記（#1223-a）：明細照回進度與紀錄，「注意」改講判斷不了，不整頁回 500、也不默默拿掉。
            return refused.block

    def _baseline_warning(self, job_id: str, view: dict[str, object], adoption: Adoption | None) -> str | None:
        """結果頁會把哪些區當成沒動（:func:`aosr.gui.zone_result.baseline_warning`）：照這一跑開跑時的方案與設計設定；
        存成方案之後照那份方案現在的設計設定（使用者事後替它指了原方案，這一句就不再出）。

        材料庫跟著方案走（#1188）：還沒存成方案比的是開跑時的方案快照，用開跑時的材料庫（同代號之後改了，逐位就比不到、
        那一句會默默不見），快照讀不進來才退回現在的材料庫（只比內建會少點名）；存成方案之後用現在的材料庫，跟結果頁同一份
        （``zone_result_routes._names``），兩頁講同一句。"""
        plan = view["plan"]
        request = plan.get("request") if isinstance(plan, dict) else None
        rigid = isinstance(request, dict) and request.get("mount") == MOUNT_RIGID
        folder = self._job_dir(job_id)
        design: DesignSettings | None = None
        scheme_path = self._scheme_path(job_id, adoption)
        try:
            if adoption is not None:
                design = read_design(self.gradient.data_dir, adoption.scheme_id)
            elif (folder / "design.json").is_file():
                design = DesignSettings.model_validate_json((folder / "design.json").read_text(encoding="utf-8"))
            scheme = Scheme.model_validate_json(scheme_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return RIGID_BASELINE_WARNING if rigid and (design is None or design.original_scheme_id is None) else None
        started, problem = self._started_library(job_id)
        # 開跑時帶了使用者材料庫、快照卻不見了（#1201-a）：跟讀不進來一樣退回現在的材料庫，不當成開跑時材料庫是空的。
        lost = problem == SNAPSHOT_UNREADABLE or (problem == SNAPSHOT_ABSENT and self.gradient.started_with_materials(job_id))
        library = started if adoption is None and not lost else self._library()[0]
        # 准用清單的固定材料只在還沒存成方案時要講（照這一跑計畫實際跑的那幾個）；存成之後選上固定材料的區由
        # ``replaced_unseen`` 點名，選上家族的區拆得回原牆，不再講「可能被整塊換掉」（審查）。
        allowed = plan.get("allowed") if isinstance(plan, dict) else None
        planned = {} if adoption is not None else _planned_targets(allowed)
        return baseline_warning(scheme, design, rigid=rigid, library=library, planned=planned)

    def detail(self, job_id: str) -> dict[str, object]:
        view = self.gradient.get(job_id)
        folder = view["folder"]
        steps = view["steps"]
        assert isinstance(steps, list)
        logs = [self._job_dir(job_id) / "steps" / f"{index}.log" for index in range(len(steps))]
        notes: list[str] = []
        for log in logs:
            notes.extend(_lines(log, lambda line: line.lstrip().startswith(NOTE_PREFIX)))
        failures: list[str] = []
        adoption = self._adoption(job_id)
        if steps and isinstance(steps[-1], dict) and steps[-1].get("state") == "finished" and steps[-1].get("exit_code") != 0:
            failures = [public_coverage_failure(line) for line in _lines(logs[-1], lambda line: FAILURE_MARK in line)]
        tries, names = ([], None) if folder is None else self._tries(job_id, Path(str(folder)))
        ruler, template_ruler = (None, None) if folder is None else search_rulers(Path(str(folder)))
        if view["state"] in ("checking", "searching") and (folder is None or not (Path(str(folder)) / LEDGER_FILE).exists()):
            ruler = "current"  # 正在跑、帳本還沒寫出來：開跑的就是這一版，不先寫含糊的、等帳本出來又換字
        reference = self._reference_only(job_id, adoption, ruler)
        return {**({} if reference is None else {"reference_only": reference}),
                "job_id": job_id, "state": view["state"], "max_steps": view["max_steps"],
                "descent_steps": None if folder is None else descent_steps(Path(str(folder))),
                "notes": list(dict.fromkeys(notes)), "failures": failures,
                "baseline_warning": self._baseline_warning(job_id, view, adoption),
                "template_tries": tries, "template_names_note": names, "template_ruler": template_ruler,
                "adopted": self._adoption_view(adoption)}

    def _started_run(self, name: str, job_id: str) -> str | None:
        """這一跑的採用已經開過的一般計算（最晚開的那一筆）；沒有回 None。

        開了計算、``adopted.json`` 還沒落盤就中斷，重按時接回這一筆，不再開第二筆。只認狀態檔記著「由這一跑採用開的」
        那幾筆（Astra 補審第十一批 #1108 r1-1）：使用者中斷之後從首頁把同名方案改了數字再算，那一筆算的是另一份內容，
        照方案名挑最晚的就會把它永久記成這一跑的終點結果。"""
        latest: tuple[float, str] | None = None
        for state_path in (self.jobs.data_dir / "runs").glob("*.json"):
            try:
                state = self.jobs.read_state(state_path.stem)
                started = float(str(state.get("started_at")))
            except (OSError, ValueError, TypeError):
                continue
            run_id = state.get("run_id")
            if (state.get("scheme_id") == name and state.get(ADOPTED_FROM) == job_id and isinstance(run_id, str)
                    and (latest is None or started > latest[0])):
                latest = (started, run_id)
        return None if latest is None else latest[1]

    def _start_baseline(self, scheme: Scheme, run_id: str) -> None:
        """原牆基準沒開成不擋設計那一跑：結果頁照舊看得到狀態，打開時會自己再開。同一份內容開過的不會再開第二份。"""
        if self.after_adopt is None:
            return
        try:
            self.after_adopt(scheme, run_id)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError):
            return

    def _auto_original(self, job_id: str, scheme_id: str, name: str, design: DesignSettings,
                       started_path: Path) -> tuple[AutoOriginal | None, dict[Path, str]]:
        """這一跑的原牆是程式定的嗎；是就回新方案 ``name`` 要指哪一份、封存哪個房間，人指的回 None（照指的那一份現在的檔，#2260）。
        另回還沒存、要跟新方案一起存的房間（檔與全文）。這裡只讀不寫；該有的紀錄不見了、讀不懂都在這裡停下。

        只看開跑那一刻記在自己工作資料夾裡的，不拿來源現在的檔、也不追更早幾輪的紀錄：那些之後改了、封存了都不影響這一跑。

        - 來源貼著一層、拆掉才開跑：來源不是原牆，把開跑那一刻的房間另存成一份方案、指它。
        - 來源的原方案本來就是程式指的：照抄那一份的名字與當時的房間，之後改過的不算。
        - 沒指原方案、也沒有拆：指來源，封存開跑快照（#1742）。

        ``name`` 已經有這一份（上次採用做到一半）就照它，不會另挑名字。"""
        kept = self.gradient.data_dir / auto_original_relative(name)
        if kept.exists():
            found = read_auto_original(kept, name)
            if found.original_scheme_id is None:
                raise ActionRefused(f"程式替「{name}」記下的原牆沒寫是哪一份方案；重跑一次再拿去算結果頁")
            return found, {}
        rooms: dict[Path, str] = {}
        if (started := self.gradient.started_original(job_id)) is not None:
            link, room = started.original_scheme_id, started.room
            if link is None:
                path, room = self._room_to_save(scheme_id, room)
                link, rooms = path.stem, {} if path.exists() else {path: room}
        elif design.original_scheme_id is None and started_path.is_file():
            link, room = scheme_id, started_path.read_bytes().decode("utf-8")
        else:
            return None, {}
        return AutoOriginal(scheme_id=name, original_scheme_id=link, room=room), rooms

    def _room_to_save(self, scheme_id: str, started: str) -> tuple[Path, str]:
        """拆掉貼層那一刻的房間要存成哪一個檔、全文是什麼（還沒寫）。名字已經有人用：內容一樣才沿用；不一樣（改過的、別人的、
        讀不懂的）就往後找下一個名字，不動那一份、也不指它。"""
        room = Scheme.model_validate_json(started)
        first = f"{scheme_id[:NAME_ROOM]}-{BARE_WORD}-{hashlib.sha256(started.encode('utf-8')).hexdigest()[:8]}"
        for number in range(1, MAX_ROOMS + 1):
            named = room.model_copy(update={"scheme_id": first if number == 1 else f"{first}-{number}"})
            path = self.gradient.data_dir / "schemes" / f"{named.scheme_id}.json"
            if not os.path.lexists(path) or _holds(path, named):
                return path, named.model_dump_json()
        raise ActionRefused(f"原本的牆要另存成一份方案，「{first}」開頭的名字都被內容不同的方案用掉了；先把它們改名或刪掉再按一次")

    def _store(self, scheme: Scheme, design: DesignSettings | None, original: AutoOriginal | None, rooms: dict[Path, str], picked: bool) -> None:
        """新方案、另存的房間、設計設定、程式定的原牆一起存：有一份存不進去就一份都不留，中途停掉的重開網頁時也照「換到一半」
        紀錄拿掉。已經在的同名方案內容一樣才接著用。``design`` 是 None：新方案已經有設計設定（人中間存的），不動它。
        ``picked``：這一跑照人指的原方案開的，新方案也記成人指的。"""
        data_dir = self.gradient.data_dir
        kept = data_dir / auto_original_relative(scheme.scheme_id)
        own_files(data_dir, [*scheme_files(data_dir, scheme.scheme_id), kept, *rooms])
        recording = design is None and original is not None and not kept.exists() and self._still_automatic(original)
        new = {data_dir / "schemes" / f"{scheme.scheme_id}.json": scheme.model_dump_json(), **(rooms if design is not None or recording else {})}

        def create() -> None:
            made = list[Path]()
            try:
                for path, text in new.items():
                    if _create_new(path, text):
                        made.append(path)
                    elif not _holds(path, Scheme.model_validate_json(text)):
                        raise ActionRefused(f"已經有一份叫「{path.stem}」的方案、內容不同；先把它改名或刪掉")
            except BaseException:
                for path in made:
                    path.unlink(missing_ok=True)
                raise

        if design is not None:
            write_design(data_dir, design, scheme, record=None if original is None else original.model_dump_json(),
                         chosen=picked and original is None, after_journal=create, beside=tuple(new))
            return
        create()
        if recording and original is not None:
            kept.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(kept, original.model_dump_json())

    def _still_automatic(self, original: AutoOriginal) -> bool:
        """新方案的設計設定現在還照程式指的那一份嗎；指了別份、或人指過同一份（都是人改的）、讀不進來都不算。"""
        try:
            saved = read_design(self.gradient.data_dir, original.scheme_id)
        except (OSError, ValueError):
            return False
        link = original.original_scheme_id
        return (link is not None and saved is not None and saved.original_scheme_id == link
                and not picked_by_hand(self.gradient.data_dir, original.scheme_id, link))

    def _freeze_original(self, run_id: str, original: AutoOriginal) -> None:
        """把程式定的原牆房間放進這一跑的 ORIGINAL_SNAPSHOT，之後原方案改動或刪掉時結果頁原牆仍對回那一份。
        新方案的設計設定已經不照它（:meth:`_still_automatic`）就不放，照那一份現在的檔。只寫一次、DESIGN_SNAPSHOT 最後落盤。"""
        run_folder = self.gradient.data_dir / "runs" / run_id
        if (run_folder / DESIGN_SNAPSHOT).exists() or not self._still_automatic(original):
            return
        design_bytes = (self.gradient.data_dir / design_relative(original.scheme_id)).read_bytes()
        run_folder.mkdir(parents=True, exist_ok=True)
        _write_bytes_atomic(run_folder / ORIGINAL_SNAPSHOT, original.room.encode("utf-8"))
        _write_bytes_atomic(run_folder / DESIGN_SNAPSHOT, design_bytes)

    def _adopt_design(self, job_id: str, name: str) -> DesignSettings:
        """採用要用的開跑設計快照；寫任何檔之前先擋掉不能採用的兩種情況。"""
        snapshot = self._job_dir(job_id) / "design.json"
        if not snapshot.is_file():
            # 網頁開的每一跑至少有一區交給搜尋，開跑時一定寫了設計快照（Astra 補審第十一批 #1108 r2-N3）：缺了就不知道
            # 原方案指哪一份、哪幾區動過，結果頁會拿終點的牆當原牆、判成沒東西可比。資料不完整，不存也不開計算。
            raise ActionRefused("這一跑的設計設定快照（design.json）不見了：結果頁比不出原牆，重跑一次再拿去算結果頁")
        job_design = DesignSettings.model_validate_json(snapshot.read_text(encoding="utf-8"))
        # 這個新名字還留著「換到一半」紀錄（還沒放回原本的）：在寫任何檔之前就拒絕。修前方案檔先建好才輪到做法那一支被擋，
        # 留下沒有做法的半套方案；做法檔已經在時整段不經 write_design，照樣開算、記採用（新乙第四輪第 1 條）。
        words = unfinished_words(self.gradient.data_dir, name)
        if words is not None:
            raise UnfinishedSwapRefused(words)
        return job_design

    @contextmanager
    def _adopting(self, job_id: str) -> Iterator[None]:
        """一次只有一個行程在放這一跑；先拿這把再拿存方案的鎖，等別的行程時不卡住整個網頁。
        只准看的工作在拿鎖之前就拒絕，拿到之後再核一次；鎖的是資料夾本身，不留鎖檔。"""
        folder = self._job_dir(job_id)
        if not folder.is_dir():
            raise FileNotFoundError(f"沒有這一跑：{job_id}")
        refuse_read_only(folder)
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            refuse_read_only(folder)
            yield
        finally:
            os.close(handle)

    def adopt(self, job_id: str) -> dict[str, object]:
        """終點做完的這一跑：匯出的方案存成新方案、帶設計設定、開一般計算；開過就回同一筆。"""
        with self._adopting(job_id), self.gradient.scheme_lock:
            done = self._adoption(job_id)
            if done is not None:
                return self.detail(job_id)
            view = self.gradient.get(job_id)
            endpoint = view["endpoint"]
            if view["state"] != "done" or not isinstance(endpoint, dict):
                raise ActionRefused(f"現在是「{view['state_text']}」：終點做完、方案匯出之後才能拿去算結果頁")
            scheme_id = str(view["scheme_id"])
            name = adopted_name(scheme_id, job_id)
            run_id = self._calculate(job_id, scheme_id, name, _exported_bytes(endpoint))
            adoption = Adoption(job_id=job_id, scheme_id=name, run_id=run_id, created_at=time.time())
            _write_atomic(self._job_dir(job_id) / ADOPTED_FILE, adoption.model_dump_json())
            return self.detail(job_id)

    def _calculate(self, job_id: str, scheme_id: str, name: str, exported: bytes) -> str:
        """把選定的方案存成 ``name``、帶上開跑時的設計設定、開一般計算（連原牆那一筆），回計算代號；開了一半的接回同一筆。
        呼叫端拿著存方案的鎖。這一跑自己的資料夾只讀，記在哪裡由呼叫端寫。"""
        document = json.loads(exported)
        if not isinstance(document, dict):
            raise PlanRefused("終點匯出的方案不是一份方案文件")
        document["scheme_id"] = name
        problems = self.problems(document)
        if problems:
            raise PlanRefused("終點匯出的方案過不了網頁的方案檢查：" + "；".join(problems))
        scheme = Scheme.model_validate(document)
        job_design = self._adopt_design(job_id, name)
        started_scheme_path = self._job_dir(job_id) / "scheme.json"
        path = self.gradient.data_dir / "schemes" / f"{name}.json"
        # 該讀的先全部讀完、核完才寫第一個檔（#2260）：紀錄不見了、讀不懂、位置是連結的，都不留下存到一半的方案。
        auto, rooms = self._auto_original(job_id, scheme_id, name, job_design, started_scheme_path)
        # 設計設定只在這份新方案還沒有設計設定檔時帶過去（Astra 補審第十一批 #1108 r1-3、r2-N1；#1471 r2-N1）：重按採用時，
        # 中斷之後（或別的分頁）替它存好的設計設定不准被開跑那一刻的快照蓋回去。只看檔在不在、不讀它：讀不進來的那份也不蓋。
        design = None
        if not (self.gradient.data_dir / design_relative(name)).exists():
            design = _own_scattering(job_design, scheme, started_scheme_path).model_copy(
                update={"scheme_id": name, "original_scheme_id": (job_design.original_scheme_id or scheme_id) if auto is None else auto.original_scheme_id})
        self._store(scheme, design, auto, rooms, job_design.original_scheme_id is not None)
        run_id = self._started_run(name, job_id)
        if run_id is None:
            planned_run_id = uuid.uuid4().hex
            if auto is not None:
                # 一般計算啟動前就先把原牆的房間落盤（#1742 審查 A11），避免起算後立刻中斷讓 04 退回現行原方案。
                self._freeze_original(planned_run_id, auto)
            try:
                run_id = str(self.jobs.start(
                    path, reference_scheme=scheme_id, job_fields={ADOPTED_FROM: job_id}, run_id=planned_run_id,
                )["run_id"])
            except BaseException:
                if auto is not None and not (self.gradient.data_dir / "runs" / f"{planned_run_id}.json").exists():
                    for snap in (DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT):
                        (self.gradient.data_dir / "runs" / planned_run_id / snap).unlink(missing_ok=True)
                raise
        elif auto is not None:
            self._freeze_original(run_id, auto)
        self._start_baseline(scheme, run_id)
        return run_id

    def recompute(self, job_id: str) -> dict[str, object]:
        """舊流程的這一跑另外算 04：讀它、寫在新位置。直解的工作照一般的採用；資料不全只回缺哪幾樣。"""
        directory = self._job_dir(job_id)
        if not directory.is_dir():
            raise FileNotFoundError(f"沒有這一跑：{job_id}")
        scheme_id = self.gradient._job(job_id).scheme_id

        def launch(source: folder_files.RecomputeSource, place: Path) -> tuple[str, str]:
            exported = (_exported_bytes({"exported_scheme": source.folder / folder_files.EXPORTED_SCHEME_FILE,
                                         "file": source.folder / folder_files.ENDPOINT_FILE})
                        if source.kind == "endpoint" else rebuilt_scheme(source.folder))
            name = recomputed_name(scheme_id, source.digest)
            with self.gradient.scheme_lock:
                return name, self._calculate(job_id, scheme_id, name, exported)

        try:
            receipt = job_actions.recompute_stage_four(directory, self.gradient.recompute_store, launch)
        except folder_files.ReadOnlyFolder as refused:
            raise ReadOnlyJob(str(refused)) from refused
        except folder_files.MissingParts as short:
            raise ActionRefused(str(short)) from short
        return {"version": 1, "job_id": job_id, "source": receipt.source, "scheme_id": receipt.scheme_id, "run_id": receipt.run_id,
                "created_at": receipt.created_at, "result_url": f"/results/{receipt.run_id}"}


def _zones_by_key(scheme: Scheme) -> dict[tuple[str, str], SurfaceZone]:
    """（牆, 區代號）→ 那一區；切了分區的斜牆也算，鍵是（角名, 區代號）。"""
    walls: dict[str, tuple[SurfaceZone, ...]] = {**(scheme.scene.surface_zones_by_wall or {}), **dict(corner_zone_cells(scheme))}
    return {(wall, zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY): zone
            for wall, zones in walls.items() for zone in zones}


def _own_scattering(design: DesignSettings, adopted: Scheme, started_path: Path) -> DesignSettings:
    """終點在搜尋區貼了一層：那一區朝房間的散射換成貼上去那一層的，原牆自己帶的散射記進 ``mounted_wall_scattering``
    （沒指原方案時拆掉貼層的原牆基準照它放回；修前沒記，掉回整面或預設值。Fable 第三批 L4）。
    從這份方案再搜尋一次時也照它放回（#2260），所以背後換過的區也記：記的是背後那一筆自己的散射，原牆的在 ``backing_scattering``。
    開跑那一刻那一區本來就是貼層、或設計設定已記了原牆散射的，照原樣。"""
    try:
        started = _zones_by_key(Scheme.model_validate_json(started_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return design  # 快照讀不出（同 gradient_jobs 讀牆名那一處）：照原樣帶，不擋採用
    adopted_zones = _zones_by_key(adopted)
    zones = {wall: dict(cells) for wall, cells in design.zones.items()}
    for wall, cells in zones.items():
        for zone_id, cell in cells.items():
            now, was = adopted_zones.get((wall, zone_id)), started.get((wall, zone_id))
            if (cell.mounted_wall_scattering is None and now is not None and was is not None
                    and isinstance(now.material, MountedOnWall) and not isinstance(was.material, MountedOnWall)
                    and was.scattering is not None):
                cells[zone_id] = cell.model_copy(update={"mounted_wall_scattering": was.scattering})
    return design.model_copy(update={"zones": zones})


def _exported_bytes(endpoint: Mapping[str, object]) -> bytes:
    """終點匯出的方案檔，逐位等於終點檔記的 SHA-256 才收（Astra 補審第十一批 #1108 r2-N2）：匯出檔事後被換掉，
    存成方案、開一般計算的就是另一份，結果頁卻掛在這一跑底下。只讀一次，核過的那幾個位元組就是拿去存的那幾個。"""
    content = Path(str(endpoint["exported_scheme"])).read_bytes()
    record = json.loads(Path(str(endpoint["file"])).read_bytes())
    chosen = record.get("chosen") if isinstance(record, dict) else None  # 直解的終點記在選定規格那一格（#2208）
    wanted = chosen.get("scheme_sha256") if isinstance(chosen, dict) else record.get("exported_scheme_sha256") if isinstance(record, dict) else None
    if not isinstance(wanted, str):
        raise ActionRefused("終點檔沒記匯出方案的 SHA-256（舊版或壞掉的終點檔）：重跑終點再拿去算結果頁")
    if hashlib.sha256(content).hexdigest() != wanted:
        raise ActionRefused("終點匯出的方案檔跟終點檔記的 SHA-256 對不上（匯出之後被換過）：重跑終點再拿去算結果頁")
    return content


def _create_new(path: Path, text: str) -> bool:
    """寫一份新檔，目的檔已經在就不動它、回 False（Astra 補審第十一批 #1108 r2-N1）：先看「不存在」再整份換上，
    中間別的分頁另存同名方案（一般存檔走「目的檔必須不存在」的硬連結）剛成功，就會被蓋掉。改成同一招：硬連結建不起來
    就是已經有人先建了。"""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        try:
            path.hardlink_to(temporary)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _holds(path: Path, scheme: Scheme) -> bool:
    """已經在那裡的那一份內容就是這一份嗎；讀不懂、不見了都算不是。"""
    try:
        return Scheme.model_validate_json(path.read_bytes()) == scheme
    except (OSError, ValueError):
        return False


def _write_atomic(path: Path, text: str) -> None:
    _write_bytes_atomic(path, text.encode("utf-8"))


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _answer(call: Callable[[], dict[str, object]]) -> dict[str, object] | JSONResponse:
    try:
        return call()
    except FileNotFoundError as error:
        return JSONResponse({"error": str(error)}, status_code=404)
    except ActionRefused as error:
        return JSONResponse({"error": str(error)}, status_code=409)
    except (PlanRefused, ValidationError, ValueError) as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    except OSError as error:
        return JSONResponse({"error": file_words(error)}, status_code=409)


def gradient_follow_routes(follow: GradientFollow) -> list[Route]:
    async def page(request: Request) -> Response:
        return FileResponse(PAGE, media_type="text/html")

    async def respond(call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer, headers={"Cache-Control": "no-store"})

    async def detail(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await respond(lambda: follow.detail(job_id))

    async def adopt(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await respond(lambda: follow.adopt(job_id))

    async def recompute(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await respond(lambda: follow.recompute(job_id))

    return [Route("/gradient", page), Route("/api/gradient/runs/{job_id}/detail", detail),
            Route("/api/gradient/runs/{job_id}/adopt", adopt, methods=["POST"]),
            Route("/api/gradient/runs/{job_id}/recompute", recompute, methods=["POST"])]
