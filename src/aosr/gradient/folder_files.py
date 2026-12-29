"""梯度搜尋資料夾裡各檔的名字與 ``status.json`` 的格式（#1093 從 ``run`` 搬出來）。

這一份不拉 JAX：網頁讀進度、放停止記號都從這裡取，網頁行程不 import 搜尋本體（拉了 JAX，哪天誤叫一個陣列運算就會在
網頁行程裡佔走顯卡記憶體）。``run`` 與 ``endpoint_run`` 照舊從這裡取同一組名字，舊的 ``run.STATUS_FILE`` 等寫法不變。

後半是六種紀錄的版本表與判權（#2208）：舊替身流程留下的工作唯讀，只有直解寫的准動。這一份只靠標準函式庫與 pydantic，
不准匯入方案、報表、物理或任何舊替身的東西：舊入口與直解的新檔都要從這裡拿同一份判定。
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

PROJECT_FILE: Final = "project.json"
LEDGER_FILE: Final = "ledger.jsonl"
TEMPLATES_FILE: Final = "templates.jsonl"
STATUS_FILE: Final = "status.json"
RESULT_FILE: Final = "result.json"
STOP_FILE: Final = "stop"
ENDPOINT_FILE: Final = "endpoint.json"
EXPORTED_SCHEME_FILE: Final = "scheme-endpoint.json"
ENDPOINT_PHASE_FILE: Final = "endpoint-phase.json"
SEARCH_PROGRESS_FILE: Final = "search-progress.json"
# 直接求解：開跑那一刻的輸入、六項前檢的完整證據（#2208）。
REQUEST_FILE: Final = "start-request.json"
PREFLIGHT_FILE: Final = "preflight.json"
# 下面兩個放在搜尋資料夾的上一層（那時資料夾還沒定名）：六項前檢檢到第幾項、沒過時的證據。
START_CHECK_FILE: Final = "start-check.json"
START_REFUSED_FILE: Final = "start-refused.json"

# 終點跑到哪一段（#1384：重算之後那段六類評分對照沒進度、沒計時，2026-11-29 看起來卡了 39 分鐘）。
# 終點每進一段就整檔換寫一次；網頁在「終點計算中」時讀它、把這一段的字接在後面。
EndpointPhaseName = Literal["export", "endpoint", "baseline", "six_category"]
ENDPOINT_PHASE_TEXTS: Final[Mapping[EndpointPhaseName, str]] = {
    "export": "核對結果、寫出方案",
    "endpoint": "完整模型重算：改後",
    "baseline": "完整模型重算：原牆",
    "six_category": "六類評分對照：改後、原牆各算一次高頻報告",
}

# 搜尋跑到哪一段（#2137）：開算前的載入與核對、往下走、收尾重調、調厚度第幾輪、換材料種類第幾輪。
SearchPhase = Literal["prepare", "descent", "retune", "rounds", "templates"]

State = Literal["running", "finished", "stopped", "failed", "interrupted"]


class GradientStatus(BaseModel):
    """``status.json``：狀態、這一次子行程開始與最後寫的時間、庚二帳本記的累計求值次數、做完幾輪、帳本最後一列的值、
    迴圈收尾的停止原因（收尾才有）、換樣板帳本記的累計求值次數與做完幾輪（另兩欄，沒有換樣板帳本是 0）、
    子行程編號、失敗時的錯誤原文。庚三之前寫的狀態檔沒有那兩欄，讀成 0（報告照印；下一次子行程寫的時候補上）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    state: State
    started_at: str
    updated_at: str
    evaluations: int = Field(ge=0, strict=True)
    rounds_done: int = Field(ge=0, strict=True)
    last_value: float | None
    stop_reason: str | None
    template_evaluations: int = Field(default=0, ge=0, strict=True)
    template_rounds_done: int = Field(default=0, ge=0, strict=True)
    pid: int = Field(ge=1, strict=True)
    message: str | None = None


class StartCheckFailure(BaseModel):
    """沒過的一種原因，跟它落在哪幾片（面片代號；跟區無關的是空的）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["too_deep", "material", "other"]
    surfaces: tuple[str, ...] = ()


class StartCheckProgress(BaseModel):
    """``start-check.json``：正在檢第 ``done`` 項、共 ``total`` 項；沒過的列在 ``failures``。網頁「檢查中」那一格讀它。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal["aosr.gui.start_check.v1"] = "aosr.gui.start_check.v1"
    done: int = Field(ge=1, strict=True)
    total: int = Field(ge=1, strict=True)
    failures: tuple[StartCheckFailure, ...] = ()


class EndpointPhase(BaseModel):
    """``endpoint-phase.json``：終點現在跑哪一段、這一段幾點開始（ISO 8601）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    phase: EndpointPhaseName
    started_at: str


class SearchProgress(BaseModel):
    """``search-progress.json``：搜尋現在在哪一段、這一段算了幾次、最近一次的時間（#2137）；每算完一次就整檔換寫。

    另開一個小檔、不加進 ``status.json``：狀態檔不收多的格子（還開著的舊網頁會整份讀不懂），而且每寫一次要重讀兩本帳。
    這一份只給人看，寫壞或不在都不影響計算；帳本仍是唯一的接續來源。

    ``started_at`` 照抄同一個行程寫進狀態檔的那一格，對不上就是上一個行程留下的，不採信。
    ``redo_from``：現在停下來、接續時要從哪一刻起的計算重做（往下走與收尾重調是同一個單位，之後一輪一個單位）；
    開算前沒有東西會重做，是 None。``usual_seconds`` 是最近幾次的中位數。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    started_at: str
    phase: SearchPhase
    round_number: int | None = Field(default=None, ge=1, strict=True)
    phase_started_at: str
    redo_from: str | None = None
    evaluations: int = Field(ge=0, strict=True)
    last_finished_at: str | None = None
    last_seconds: float | None = Field(default=None, ge=0)
    usual_seconds: float | None = Field(default=None, ge=0)


# ---- 版本表與判權（#2208 K3） ----
#
# 直解上線之後，舊替身流程留下的工作一律唯讀：看得到、出得了報告，但不准接續、覆寫、清掉或補修。
# 這一段是「哪一版是舊的、哪一版才准動」的唯一正本，只讀檔、不建檔、不啟動任何工作；``legacy_documents`` 與
# ``job_actions`` 從這裡取，還沒切淨舊替身的入口（命令列、工人、網頁）也直接用這一份。

DocumentKind = Literal["project", "ledger", "templates", "result", "endpoint", "job"]
# missing：沒有任何認得的紀錄；legacy：舊流程；direct：直解；mixed：新舊混在一起；unknown：認不出版本或讀不懂。
Standing = Literal["missing", "legacy", "direct", "mixed", "unknown"]

JOB_FILE: Final = "job.json"
DIRECT_SOLVER: Final = "direct"

LEGACY_TEXT: Final = "舊流程停下，請重新開始"
MIXED_TEXT: Final = "這一次的紀錄新舊版本混在一起，先不動它，請重新開始"
UNKNOWN_TEXT: Final = "認不出這一次的紀錄是哪一版，先不動它，請重新開始"
MISSING_TEXT: Final = "找不到這一次的紀錄，沒有東西可以動"
# 舊帳本、舊結果讀得到但不能接續時講的那一句（帳本與結果檔共用）。
OLD_RULER_RERUN_TEXT: Final = "這一次是用舊的低頻分數搜的；現在搜尋改用跟 02、04 同一把低頻分數，兩把的分數不能接著比，要重新開始搜尋"
PROXY_RERUN_TEXT: Final = "評分常數指紋不同：梯度目標換成六類（舊版曾加大峰代理項），要重跑"
OLD_WRITER_TEXT: Final = "舊的搜尋流程已經停用，不再寫新的舊版紀錄"
_REFUSALS: Final[Mapping[Standing, str]] = {"legacy": LEGACY_TEXT, "mixed": MIXED_TEXT, "unknown": UNKNOWN_TEXT, "missing": MISSING_TEXT}


class DocumentRule(NamedTuple):
    """一種紀錄的檔名、版本寫在哪一格、舊版有哪幾個、直解寫哪幾個；``lines`` 是一列一筆、版本在第一列。"""

    file: str
    key: str
    legacy: tuple[str, ...]
    direct: tuple[str, ...]
    lines: bool = False


def _versions(prefix: str, *numbers: int) -> tuple[str, ...]:
    return tuple(f"{prefix}.v{number}" for number in numbers)


DOCUMENTS: Final[Mapping[DocumentKind, DocumentRule]] = {
    "project": DocumentRule(PROJECT_FILE, "format_version", _versions("aosr.material_gradient_project", 1),
                            _versions("aosr.material_gradient_project", 2)),
    "ledger": DocumentRule(LEDGER_FILE, "ledger_version", _versions("aosr.material_gradient_ledger", 4, 5, 6, 7),
                           _versions("aosr.material_gradient_ledger", 8), lines=True),
    "templates": DocumentRule(TEMPLATES_FILE, "ledger_version", _versions("aosr.material_gradient_templates", 1, 2, 3, 4),
                              _versions("aosr.material_gradient_templates", 5), lines=True),
    "result": DocumentRule(RESULT_FILE, "format_version", _versions("aosr.material_gradient_result", 3, 4, 5, 6, 7, 8, 9),
                           _versions("aosr.material_gradient_result", 10, 11)),
    "endpoint": DocumentRule(ENDPOINT_FILE, "format_version", _versions("aosr.material_gradient_endpoint", 2, 3, 4, 5, 6),
                             _versions("aosr.material_gradient_endpoint", 7)),
    "job": DocumentRule(JOB_FILE, "schema_version", _versions("aosr.gui.gradient_job", 1), _versions("aosr.gui.gradient_job", 2)),
}
# 搜尋資料夾裡的那五種；``job`` 住在網頁的工作資料夾。
FOLDER_DOCUMENTS: Final[tuple[DocumentKind, ...]] = ("project", "ledger", "templates", "result", "endpoint")


class ReadOnlyFolder(ValueError):
    """這一份不准動：``standing`` 是判到的身分，訊息是給人看的白話。丟出來之前沒有寫任何檔。"""

    def __init__(self, standing: Standing, text: str | None = None) -> None:
        super().__init__(text or _REFUSALS.get(standing, UNKNOWN_TEXT))
        self.standing = standing


def version_standing(kind: DocumentKind, version: object) -> Standing:
    """只看版本字：舊的、直解的、或認不出。"""
    rule = DOCUMENTS[kind]
    return "legacy" if version in rule.legacy else "direct" if version in rule.direct else "unknown"


def document_standing(kind: DocumentKind, content: bytes) -> Standing:
    """一份紀錄的身分；只取版本那一格，不把整份交給任何一版的格式去讀。

    專案另看 ``solver``：連版本那一格都沒有、也沒有 ``solver`` 的照舊專案看；舊版卻寫了 ``solver``、
    新版卻沒寫直解，都是混版。"""
    rule = DOCUMENTS[kind]
    try:
        found = json.loads(content.split(b"\n", 1)[0] if rule.lines else content)
    except (ValueError, RecursionError):
        return "unknown"
    if not isinstance(found, dict):
        return "unknown"
    version = found.get(rule.key)
    standing = version_standing(kind, version) if isinstance(version, str) else "unknown"
    if kind != "project":
        return standing
    if rule.key not in found and "solver" not in found:
        return "legacy"
    if standing == "legacy" and "solver" in found or standing == "direct" and found.get("solver") != DIRECT_SOLVER:
        return "mixed"
    return standing


def read_standing(kind: DocumentKind, path: Path) -> Standing:
    """磁碟上那一份；不在是 ``missing``，讀不開是 ``unknown``。一列一筆的只讀第一列。"""
    try:
        with path.open("rb") as stream:
            content = stream.readline() if DOCUMENTS[kind].lines else stream.read()
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except OSError:
        return "unknown"
    # 帳本剛建好、標頭還沒寫下去的那一瞬間是空的：還沒有紀錄，不是壞檔。
    return "missing" if DOCUMENTS[kind].lines and not content else document_standing(kind, content)


def combined_standing(found: Iterable[Standing]) -> Standing:
    """好幾份合起來看。舊的那一堆裡有壞檔仍是舊的（辨識出舊的，檔案不全也不准清）；直解的有壞檔就認不出。"""
    kinds = set(found) - {"missing"}
    if not kinds:
        return "missing"
    if "mixed" in kinds or {"legacy", "direct"} <= kinds:
        return "mixed"
    if "legacy" in kinds:
        return "legacy"
    return "unknown" if "unknown" in kinds else "direct"


def folder_standing(folder: Path) -> Standing:
    """搜尋資料夾的身分：五種紀錄一起看。有別的紀錄卻沒有專案檔，只認得出是不是舊的。"""
    found = {kind: read_standing(kind, folder / DOCUMENTS[kind].file) for kind in FOLDER_DOCUMENTS}
    standing = combined_standing(found.values())
    return "unknown" if standing == "direct" and found["project"] == "missing" else standing


def job_standing(directory: Path) -> Standing:
    """網頁一份工作的身分：``job.json`` 與底下每一個搜尋資料夾（含還沒換成正式名的）一起看。
    還沒開出搜尋資料夾的只看 ``job.json``。"""
    root = directory / "root"
    try:
        folders = [path for path in root.iterdir() if path.is_dir()] if root.is_dir() else []
    except OSError:
        return "unknown"
    return combined_standing((read_standing("job", directory / JOB_FILE), *(folder_standing(folder) for folder in folders)))


def admits(standing: Standing) -> bool:
    """准不准動：只有直解的准。每一個會寫檔的入口都經過這一支，沒有開關可以放行。"""
    return standing == "direct"


def require_direct(folder: Path) -> None:
    """搜尋資料夾要能動才往下走，否則丟 :class:`ReadOnlyFolder`。拿鎖之前叫一次，拿到之後再叫一次。"""
    if not admits(standing := folder_standing(folder)):
        raise ReadOnlyFolder(standing)


def require_direct_job(directory: Path) -> None:
    """網頁的一份工作要能動才往下走；用法同 :func:`require_direct`。"""
    if not admits(standing := job_standing(directory)):
        raise ReadOnlyFolder(standing)


def require_writable_version(kind: DocumentKind, version: object) -> None:
    """要寫出去的那一份必須是直解的版本；舊版不准再寫，不管寫到哪裡。"""
    if not admits(version_standing(kind, version)):
        raise ReadOnlyFolder("legacy" if version_standing(kind, version) == "legacy" else "unknown", OLD_WRITER_TEXT)


def refuse_write_into(folder: Path) -> None:
    """要在這個位置建、清或寫任何東西之前（位置可以還不存在）：它落在舊的、混的或認不出的紀錄裡就不准，還沒有紀錄的新位置准。

    先解開符號連結，再從它自己一層一層往上看到底，每一層認兩種紀錄（#2208 R4-1）：

    - 搜尋資料夾：這一層有五種紀錄的任何一種。
    - 網頁的一份工作：這一層有 ``job.json``、這一層就是要寫的位置、或位置在這一層的 ``root/`` 底下。三樣都不是就不當成一份工作看：
      旁邊剛好有一個叫 ``root`` 的資料夾跟它無關（檔案系統最上層就有 ``/root``），所以跟舊工作並列的新位置照樣能用。

    位置本身已經是直解的搜尋：只看有 ``job.json`` 的工作，命令列同一個根裡別場搜尋寫壞了不連累它。
    已經在一份直解工作裡：再往上遇到認不出的同名檔是別人的，不算；認得出是舊的照擋。"""
    here = folder.resolve()
    searching, working = admits(folder_standing(here)), False
    for level in (here, *here.parents):
        named = read_standing("job", level / JOB_FILE) != "missing"
        job = job_standing(level) if named or level == here or not searching and here.is_relative_to(level / "root") else "missing"
        working = working or named and admits(job)
        for standing in (folder_standing(level), job):
            if standing in ("legacy", "mixed") or standing == "unknown" and not working:
                raise ReadOnlyFolder(standing)


def require_direct_in_place(folder: Path) -> None:
    """要動一個既有的搜尋資料夾之前：它自己要是直解的，也不能落在舊的、混的或認不出的工作裡。拿到鎖之後叫；
    拿鎖本身就會寫檔的，拿之前也要先叫一次。"""
    require_direct(folder)
    refuse_write_into(folder)


@contextmanager
def holding(folder: Path, require: Callable[[Path], None] = require_direct) -> Iterator[int]:
    """先判權、再對資料夾本身的描述子拿不等待的獨佔鎖、拿到後重驗一次；交出描述子。
    鎖的是既有目錄，不另外建鎖檔，所以被拒、搶不到、中途失敗都不在資料夾留任何東西。"""
    require(folder)
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(folder)
        yield descriptor
    finally:
        os.close(descriptor)


# ---- 舊工作另算 04（#2208 K3） ----
#
# 舊工作自己的資料夾一個檔都不准多，所以另算的鎖、收據與方案全部放在另一個位置：``<另算總夾>/<來源識別>/``。
# 來源識別由原工作代號與來源各檔的 SHA-256 算出來，同一份舊結果按幾次都落在同一格、只開一次計算。

RECOMPUTE_DIR: Final = "gradient-04"
RECEIPT_FILE: Final = "receipt.json"
RECEIPT_VERSION: Final = "aosr.gradient.recompute.v1"
RECOMPUTE_BUSY_TEXT: Final = "這一份正在另外算 04，等它開好再看"
SOURCE_CHANGED_TEXT: Final = "另算途中舊紀錄被改過，這一次不算數，請再按一次"
# 網頁工作資料夾裡，另算要用到的兩份快照：開跑那一刻的房間與做法。
SCHEME_SNAPSHOT: Final = "scheme.json"
DESIGN_SNAPSHOT: Final = "design.json"
_PART_WORDS: Final[Mapping[str, str]] = {
    SCHEME_SNAPSHOT: "開跑時的房間方案", DESIGN_SNAPSHOT: "開跑時每一區的做法", PROJECT_FILE: "搜尋的輸入紀錄",
    LEDGER_FILE: "搜尋的步驟帳本", TEMPLATES_FILE: "換材料種類的帳本", RESULT_FILE: "搜尋選定的結果"}


class MissingParts(ValueError):
    """舊紀錄不全，另算不了 04；``missing`` 是缺的那幾樣（白話）。"""

    def __init__(self, missing: tuple[str, ...]) -> None:
        super().__init__(f"舊紀錄不全，另算不了 04，缺：{'、'.join(missing)}")
        self.missing = missing


class RecomputeSource(NamedTuple):
    """另算 04 要讀的那一份舊結果：搜尋資料夾、照哪一種來源（終點匯出的方案，或照選定結果重建）、來源識別、各檔的 SHA-256。"""

    folder: Path
    kind: Literal["endpoint", "result"]
    digest: str
    files: dict[str, str]


class RecomputeReceipt(BaseModel):
    """另算 04 的收據：出自哪一份舊工作、讀了哪些檔、存成哪一份方案、開了哪一筆計算。住在新位置，不寫回舊工作。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    format_version: Literal["aosr.gradient.recompute.v1"] = RECEIPT_VERSION
    job_id: str = Field(min_length=1)
    source: Literal["endpoint", "result"]
    source_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    files: dict[str, str]
    scheme_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    created_at: float


def search_folders(directory: Path) -> tuple[Path, ...]:
    """網頁一份工作底下已經開出來的搜尋資料夾（有專案檔的，不含還沒換成正式名的）。"""
    root = directory / "root"
    if not root.is_dir():
        return ()
    return tuple(sorted(path for path in root.iterdir() if not path.name.startswith(".") and (path / PROJECT_FILE).is_file()))


def _recompute_parts(directory: Path) -> tuple[Path | None, bool, tuple[str, ...]]:
    """（搜尋資料夾, 有沒有終點匯出的方案, 缺哪幾樣）；只看檔在不在，不讀內容。"""
    folders = search_folders(directory)
    if len(folders) > 1:
        return None, False, ("唯一的搜尋資料夾（現在有好幾個，分不出是哪一個）",)
    folder = folders[0] if folders else None
    exported = folder is not None and (folder / ENDPOINT_FILE).is_file() and (folder / EXPORTED_SCHEME_FILE).is_file()
    needed = () if exported else (LEDGER_FILE, TEMPLATES_FILE, RESULT_FILE)
    missing = [name for name in (SCHEME_SNAPSHOT, DESIGN_SNAPSHOT) if not (directory / name).is_file()]
    missing += [name for name in (PROJECT_FILE, *needed) if folder is None or not (folder / name).is_file()]
    return folder, exported, tuple(_PART_WORDS[name] for name in missing)


def missing_parts(directory: Path) -> tuple[str, ...]:
    """這一份舊工作要另算 04 還缺哪幾樣（白話）；空的就是齊了。只看檔在不在，清單輪詢每次叫得起。"""
    return _recompute_parts(directory)[2]


def recompute_source(directory: Path) -> RecomputeSource:
    """這一份舊工作能不能另算 04、照哪一種來源；只讀。混版與認不出的拒絕；舊的但資料不全只列缺哪幾樣。"""
    standing = job_standing(directory)
    if standing != "legacy":
        raise ReadOnlyFolder(standing, "這一份不是舊流程的紀錄，照一般的按鈕做" if standing == "direct" else None)
    folder, exported, missing = _recompute_parts(directory)
    if missing or folder is None:
        raise MissingParts(missing)
    # 檔名不逐一點名：這兩層的每一份 JSON（方案、做法、材料快照、帳本、結果、終點）都算進識別，換了一個位元就是另一份來源。
    files = {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
             for place in (directory, folder) for path in sorted(place.iterdir())
             if path.is_file() and path.suffix in (".json", ".jsonl") and not path.name.startswith(".")}
    content = json.dumps({"job": directory.name, "files": files}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return RecomputeSource(folder, "endpoint" if exported else "result", hashlib.sha256(content.encode("utf-8")).hexdigest(), files)


def read_receipt(place: Path) -> RecomputeReceipt | None:
    """這一格另算過沒有；沒有收據是 None。收據壞了照丟錯，不當成沒算過再開一次。"""
    path = place / RECEIPT_FILE
    return RecomputeReceipt.model_validate_json(path.read_bytes()) if path.is_file() else None


def read_receipts(store: Path) -> dict[str, RecomputeReceipt]:
    """每一份舊工作最近一次另算的收據（原工作代號 → 收據）；讀不懂的略過，只給畫面看。"""
    found: dict[str, RecomputeReceipt] = {}
    for place in store.iterdir() if store.is_dir() else ():
        try:
            receipt = read_receipt(place)
        except (OSError, ValueError):
            continue
        if receipt is not None and (receipt.job_id not in found or found[receipt.job_id].created_at < receipt.created_at):
            found[receipt.job_id] = receipt
    return found


def recompute(directory: Path, store: Path, launch: Callable[[RecomputeSource, Path], tuple[str, str]]) -> RecomputeReceipt:
    """把一份舊工作另算 04：``launch`` 收來源與新位置，開好計算後回（方案代號, 計算代號）。舊工作的資料夾只讀。

    同一份來源開過就回原收據。鎖的是新位置那一個資料夾；拿到鎖之後再看一次收據、再核一次來源沒變才開；開好、寫收據之前
    再核一次，開的途中被換過就不留收據。
    ``launch`` 失敗不留收據，下次重按再開；它自己要認得上次開了一半的那一筆。"""
    source = recompute_source(directory)
    place = store / source.digest[:32]
    if (done := read_receipt(place)) is not None:
        return done
    place.mkdir(parents=True, exist_ok=True)
    handle = os.open(place, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ReadOnlyFolder("legacy", RECOMPUTE_BUSY_TEXT) from error
        if (done := read_receipt(place)) is not None:
            return done
        if recompute_source(directory) != source:
            raise ReadOnlyFolder("legacy", SOURCE_CHANGED_TEXT)
        scheme_id, run_id = launch(source, place)
        if recompute_source(directory) != source:
            raise ReadOnlyFolder("legacy", SOURCE_CHANGED_TEXT)
        receipt = RecomputeReceipt(job_id=directory.name, source=source.kind, source_digest=source.digest, files=source.files,
                                   scheme_id=scheme_id, run_id=run_id, created_at=time.time())
        _write_new(place / RECEIPT_FILE, receipt.model_dump_json())
        return receipt
    finally:
        os.close(handle)


def _write_new(path: Path, text: str) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
