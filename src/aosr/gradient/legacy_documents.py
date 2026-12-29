"""舊替身流程留下的六種紀錄：先認版本、再用自己的一套型別唯讀解析（#2208 K3）。

- 認版本的正本是 :mod:`aosr.gradient.folder_files` 的版本表（這裡原名轉出）；讀內容之前先看版本，直解的、混的、
  認不出的都不交給舊格式去讀。
- 解析用的型別只寫在這一支，不拿現行的專案、帳本、網頁請求型別：那幾份之後會只剩直解的樣子，舊檔不能跟著讀不進來。
  多出來的格子不擋（版本不升、陸續加過很多格）；只有網頁的舊開跑請求照當年的嚴格清單，多一格就是別版的東西。
- :func:`read_history` 把一份舊工作講清楚：開到哪、缺什麼、替身還在不在、有沒有可讀的結果。舊替身不見了照樣讀得到結果，
  也照樣是舊紀錄，不准清。

只讀檔，不建檔、不啟動任何工作，也不載入求解、替身或 JAX。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from aosr.gradient.folder_files import (
    DOCUMENTS as DOCUMENTS, ENDPOINT_FILE, EXPORTED_SCHEME_FILE, FOLDER_DOCUMENTS as FOLDER_DOCUMENTS, JOB_FILE,
    LEDGER_FILE, LEGACY_TEXT as LEGACY_TEXT, MIXED_TEXT as MIXED_TEXT, PROJECT_FILE, RESULT_FILE, SCHEME_SNAPSHOT, TEMPLATES_FILE,
    UNKNOWN_TEXT as UNKNOWN_TEXT, DocumentKind as DocumentKind, MissingParts as MissingParts, ReadOnlyFolder, RecomputeSource,
    Standing as Standing, combined_standing as combined_standing, document_standing as document_standing,
    folder_standing as folder_standing, job_standing as job_standing, read_standing as read_standing, recompute_source as recompute_source,
    search_folders, version_standing as version_standing,
)
from aosr.reporting.scheme import Scheme, scheme_from_document

_SHA256: Final = r"^[0-9a-f]{64}$"
_JOB_ID: Final = r"^[0-9a-f]{32}$"
_READ: Final = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)
_STRICT: Final = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
# #2176：單步改善早停的兩格。版本沒升，所以同一版的帳本有的有、有的沒有。
_RULE_KEYS: Final = ("retune_improvement_stop", "retune_max_steps")
_SMALL_GAIN: Final = "單步改善早停"
_STEP_LIMIT: Final = "步數到上限"
_RETUNES: Final = frozenset(("retune", "baseline_retune", "candidate_retune"))


# ---- 舊的六種紀錄各自的樣子 ----

class LegacyFixedCheck(BaseModel):
    """開跑時一個固定材料候選做過的留出驗證，只取「哪一個、當時那份材料的摘要」。"""

    model_config = _READ
    target: str = Field(min_length=1)
    material_digest: str = Field(min_length=1)


class LegacyProject(BaseModel):
    """``project.json`` v1；連版本那一格都沒有的也照這一版讀。舊替身的幾格只當字看，不去開那些檔。"""

    model_config = _READ
    format_version: Literal["aosr.material_gradient_project.v1"] = "aosr.material_gradient_project.v1"
    gradient_id: str = Field(pattern=_JOB_ID)
    scheme_path: str
    scheme_sha256: str = Field(pattern=_SHA256)
    surrogate_path: str
    surrogate_manifest_sha256: str = Field(pattern=_SHA256)
    receipt_path: str
    receipt_sha256: str = Field(pattern=_SHA256)
    presets: tuple[str | None, ...]
    purpose: str = Field(min_length=1)
    physics_identity: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    started_at: str
    mount: Literal["rigid", "on_wall"] = "rigid"
    materials_path: str | None = None
    materials_sha256: str | None = Field(default=None, pattern=_SHA256)
    # 照選定結果重建方案才要看的那幾格；沒寫就是當時沒有。
    settings_path: str | None = None
    capabilities_path: str | None = None
    max_steps: int | None = Field(default=None, gt=0, strict=True)
    fixed_surfaces: dict[str, str] = Field(default_factory=dict)
    max_depths: dict[str, float] = Field(default_factory=dict)
    ranges: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)
    allowed_targets: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    fixed_candidate_checks: tuple[LegacyFixedCheck, ...] = ()

    @property
    def surrogate_present(self) -> bool:
        """當時那一份替身還在不在；不在也照樣讀得到結果。"""
        return Path(self.surrogate_path).is_file()


class LegacyLedgerHeader(BaseModel):
    """兩本舊帳的標頭（``ledger.jsonl`` v4～v7、``templates.jsonl`` v1～v4）共有的幾格。"""

    model_config = _READ
    ledger_version: str
    input_hash: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    physics_identity: str = Field(min_length=1)
    settings_fingerprint: str = Field(min_length=1)
    objective_fingerprint: str = Field(pattern=_SHA256)
    base_ledger_sha256: str | None = Field(default=None, pattern=_SHA256)
    retune_improvement_stop: float | None = Field(default=None, strict=True, gt=0.0)
    retune_max_steps: int | None = Field(default=None, strict=True, ge=1)

    @model_validator(mode="after")
    def _rule_together(self) -> Self:
        written = [name for name in _RULE_KEYS if name in self.model_fields_set]
        if any(getattr(self, name) is None for name in written):
            raise ValueError("單步改善早停的兩格明寫 null：沒有這條規則的舊帳本不會有這兩個鍵")
        if len(written) == 1:
            raise ValueError(f"單步改善早停的門檻與步數上限要一起記，只記了 {written[0]}")
        return self

    @property
    def rule(self) -> tuple[float | None, int | None]:
        return self.retune_improvement_stop, self.retune_max_steps


class LegacyRow(BaseModel):
    """舊帳本的一列，只取核停止理由要看的幾格。"""

    model_config = _READ
    step: int = Field(ge=0, strict=True)
    phase: str = Field(min_length=1)
    round: int | None = None
    candidate: str | None = None
    value: float
    stop_reason: str | None = None


class LegacySurface(BaseModel):
    model_config = _READ
    surface_id: str
    preset_id: str | None
    thickness_m: float | None = None
    cavity_m: float | None = None
    material_digest: str | None = None


class LegacyResult(BaseModel):
    """``result.json`` v3～v9：選了什麼、分數多少、出自哪兩本帳。"""

    model_config = _READ
    format_version: str
    gradient_id: str
    surfaces: tuple[LegacySurface, ...] = Field(min_length=1)
    variable_names: tuple[str, ...]
    theta_hex: tuple[str, ...]
    value: float
    stop_reason: str
    ledger_sha256: str = Field(pattern=_SHA256)
    template_ledger_sha256: str = Field(pattern=_SHA256)


class LegacyEndpoint(BaseModel):
    """``endpoint.json`` v2～v6：匯出的方案是哪一份、當時核的是哪一份結果。"""

    model_config = _READ
    format_version: str
    gradient_id: str = Field(pattern=_JOB_ID)
    result_sha256: str = Field(pattern=_SHA256)
    exported_scheme: str = Field(min_length=1)
    exported_scheme_sha256: str = Field(pattern=_SHA256)
    finished_at: str


class LegacyRequest(BaseModel):
    """舊的網頁開跑請求，照當年的嚴格清單。新請求沒有的格子（每批頻點）只在這裡認得，不轉成新的請求。"""

    model_config = _STRICT
    family: str | None = None
    mount: Literal["rigid", "on_wall"]
    device: Literal["cpu", "gpu"]
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    frequency_batch: int | None = Field(default=None, ge=1, strict=True)
    max_depths: dict[str, dict[str, float]] = Field(default_factory=dict)
    gpu_index: int | None = Field(default=None, ge=0, strict=True)


class LegacyPlan(BaseModel):
    """舊工作記的搜尋參數；後來陸續加的格子缺了就是當時沒有。"""

    model_config = _STRICT
    surfaces: tuple[str, ...]
    modes: tuple[str, ...]
    presets: tuple[str | None, ...]
    fixed_surfaces: dict[str, str]
    max_depths: dict[str, float]
    family: str
    max_steps: int
    request: LegacyRequest
    allowed: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    depth_sources: dict[str, str] = Field(default_factory=dict)
    depth_targets: dict[str, tuple[JsonValue, ...]] = Field(default_factory=dict)
    ties: tuple[tuple[str, str], ...] = ()
    ranges: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)


class LegacyStep(BaseModel):
    model_config = _READ
    kind: Literal["start", "resume", "endpoint"]
    unit: str = Field(min_length=1)
    launched_at: float
    stop_requested: bool = False


class LegacyJob(BaseModel):
    """網頁的 ``job.json`` v1；替身位置必填（當年每一份都有）。"""

    model_config = _READ
    schema_version: Literal["aosr.gui.gradient_job.v1"]
    job_id: str = Field(pattern=_JOB_ID)
    scheme_id: str
    created_at: float
    plan: LegacyPlan
    surrogate: str = Field(min_length=1)
    steps: tuple[LegacyStep, ...] = ()
    batch: str | None = Field(default=None, pattern=_JOB_ID)
    not_opened: dict[str, JsonValue] | None = None


# ---- 讀 ----

def _content(kind: DocumentKind, path: Path) -> bytes:
    """先認版本再交出內容；不是舊版就在解析之前拒絕。"""
    content = path.read_bytes()
    standing = document_standing(kind, content)
    if standing != "legacy":
        raise ReadOnlyFolder(standing, f"{path.name} 不是舊流程的紀錄" if standing == "direct" else None)
    return content


def read_legacy_project(folder: Path) -> LegacyProject:
    return LegacyProject.model_validate_json(_content("project", folder / PROJECT_FILE))


def read_legacy_result(folder: Path) -> LegacyResult:
    return LegacyResult.model_validate_json(_content("result", folder / RESULT_FILE))


def read_legacy_endpoint(folder: Path) -> LegacyEndpoint:
    return LegacyEndpoint.model_validate_json(_content("endpoint", folder / ENDPOINT_FILE))


def read_legacy_job(directory: Path) -> LegacyJob:
    return LegacyJob.model_validate_json(_content("job", directory / JOB_FILE))


def read_legacy_ledger(folder: Path, kind: Literal["ledger", "templates"]) -> tuple[LegacyLedgerHeader, tuple[LegacyRow, ...]]:
    """讀一本舊帳並核停止理由。最後一列沒寫完（斷電）就照完整的那幾列讀，不補不截。"""
    path = folder / DOCUMENTS[kind].file
    lines = _content(kind, path).split(b"\n")
    if len(lines) < 2:
        raise ValueError(f"{path.name} 連標頭那一列都沒寫完")
    header = LegacyLedgerHeader.model_validate_json(lines[0])
    rows = tuple(LegacyRow.model_validate_json(line) for line in lines[1:-1])
    check_stop_reasons(header, rows, path.name)
    return header, rows


def check_stop_reasons(header: LegacyLedgerHeader, rows: Sequence[LegacyRow], where: str) -> None:
    """重調段停在哪裡要跟標頭記的規則對得上（#2176）：沒有這條規則就不准出現早停；有的話，走滿步數上限的那一步記「步數到上限」，
    沒走滿而改善不超過門檻的那一步記「單步改善早停」，其他步不准記這兩種。"""
    limit, steps = header.rule
    previous: LegacyRow | None = None
    taken = 0
    for row in rows:
        same = previous is not None and (previous.phase, previous.round, previous.candidate) == (row.phase, row.round, row.candidate)
        taken = taken + 1 if same else 0
        if limit is None or steps is None or row.phase not in _RETUNES:
            if row.stop_reason == _SMALL_GAIN:
                raise ValueError(f"{where} 第 {row.step} 列記了「{_SMALL_GAIN}」，這一段卻沒有這條規則")
        else:
            gain = None if not same or previous is None else previous.value - row.value
            wanted = _STEP_LIMIT if taken >= steps else _SMALL_GAIN if gain is not None and gain <= limit else None
            if (wanted or row.stop_reason in (_STEP_LIMIT, _SMALL_GAIN)) and row.stop_reason != wanted:
                raise ValueError(f"{where} 第 {row.step} 列的停止理由應是「{wanted}」，記的是「{row.stop_reason}」")
        previous = row


def ledger_conflict(ledger: LegacyLedgerHeader, templates: LegacyLedgerHeader) -> str | None:
    """同一次的兩本帳講的是不是同一件事；不同就回講明差在哪的一句。"""
    if ledger.rule != templates.rule:
        return f"兩本帳記的重調停止規則不同（早停門檻、步數上限）：主帳本 {ledger.rule}，換材料種類那一本 {templates.rule}"
    differing = [name for name in ("input_hash", "mesh_hash", "physics_identity", "objective_fingerprint")
                 if getattr(ledger, name) != getattr(templates, name)]
    return f"兩本帳不是同一次搜尋寫的（{'、'.join(differing)} 不同）" if differing else None


# ---- 一份舊工作的全貌 ----

@dataclass(frozen=True)
class LegacyHistory:
    """一份工作現在看得出什麼。``standing`` 不是 ``legacy`` 的只有這一格與 ``problems``，內容一概不讀。

    ``not_started``：網頁先建了工作、搜尋的專案檔還沒寫出來。``partner_missing``：同一次的另一份找不到、也沒記原因。
    ``surrogate_missing``：當時的替身不在了。``readable_result``：選定結果或終點讀得懂、跟帳本對得上。
    ``missing``：另算 04 缺哪幾樣（空的就是能另算）。``problems``：哪幾份讀不懂或互相矛盾。"""

    standing: Standing
    job: LegacyJob | None = None
    folder: Path | None = None
    project: LegacyProject | None = None
    result: LegacyResult | None = None
    endpoint: LegacyEndpoint | None = None
    not_started: bool = False
    partner_missing: bool = False
    surrogate_missing: bool = False
    missing: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def readable_result(self) -> bool:
        return self.result is not None or self.endpoint is not None

    @property
    def recomputable(self) -> bool:
        return self.standing == "legacy" and not self.missing and not self.problems


def _partner_missing(directory: Path, job: LegacyJob) -> bool:
    """這一份記著屬於同一次的兩份，旁邊卻找不到另一份，自己也沒記另一份為什麼沒開。"""
    if job.batch is None or job.not_opened is not None:
        return False
    for path in directory.parent.iterdir():
        if path.name == directory.name or read_standing("job", path / JOB_FILE) != "legacy":
            continue
        try:
            if read_legacy_job(path).batch == job.batch:
                return False
        except (OSError, ValueError):
            continue
    return True


def check_ledgers(folder: Path, result: LegacyResult | None) -> None:
    """兩本舊帳讀得懂、講同一件事，而且就是 ``result`` 記的那兩本；不是就丟原因。"""
    ledger, _ = read_legacy_ledger(folder, "ledger")
    if (folder / TEMPLATES_FILE).is_file():
        templates, _ = read_legacy_ledger(folder, "templates")
        if (conflict := ledger_conflict(ledger, templates)) is not None:
            raise ValueError(conflict)
    if result is not None and any(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest
            for name, digest in ((LEDGER_FILE, result.ledger_sha256), (TEMPLATES_FILE, result.template_ledger_sha256))):
        raise ValueError("選定結果跟帳本對不上")


def _said(name: str, error: Exception) -> str:
    """哪一份讀不進來；格式錯誤只講有幾處，不把原文整段印出來。"""
    if isinstance(error, ValidationError):
        return f"{name} 有 {error.error_count()} 處讀不懂"
    return f"{name} 讀不到" if isinstance(error, OSError) else f"{name}：{error}"


def _read_folder(folder: Path, problems: list[str]) -> tuple[LegacyProject | None, LegacyResult | None, LegacyEndpoint | None]:
    """一個舊搜尋資料夾：讀得懂的都交出來，讀不懂的記進 ``problems``；結果跟帳本對不上時不把結果當可讀。"""
    project: LegacyProject | None = None
    result: LegacyResult | None = None
    endpoint: LegacyEndpoint | None = None
    try:
        project = read_legacy_project(folder)
    except (OSError, ValueError) as error:
        problems.append(_said(PROJECT_FILE, error))
    if (folder / RESULT_FILE).is_file():
        try:
            result = read_legacy_result(folder)
        except (OSError, ValueError) as error:
            problems.append(_said(RESULT_FILE, error))
    if (folder / LEDGER_FILE).is_file():
        try:
            check_ledgers(folder, result)
        except (OSError, ValueError) as error:
            problems.append(_said(LEDGER_FILE, error))
            result = None
    if (folder / ENDPOINT_FILE).is_file():
        try:
            endpoint = read_legacy_endpoint(folder)
        except (OSError, ValueError) as error:
            problems.append(_said(ENDPOINT_FILE, error))
    if project is not None and any(found is not None and found.gradient_id != project.gradient_id for found in (result, endpoint)):
        problems.append("結果或終點跟搜尋的輸入紀錄不是同一次")
        result = endpoint = None
    return project, result, endpoint


def finished(folder: Path, *, endpoint: bool) -> bool:
    """這一份舊搜尋（或它的終點）真的做完了：結果檔、兩本帳與終點記的摘要全對得上。讀不懂、對不上都是沒做完。"""
    try:
        project, result = read_legacy_project(folder), read_legacy_result(folder)
        check_ledgers(folder, result)
        if result.gradient_id != project.gradient_id or not (folder / TEMPLATES_FILE).is_file():
            return False
        if not endpoint:
            return True
        record = read_legacy_endpoint(folder)
        files = ((RESULT_FILE, record.result_sha256), (EXPORTED_SCHEME_FILE, record.exported_scheme_sha256))
        return record.gradient_id == project.gradient_id and all(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest for name, digest in files)
    except (OSError, ValueError):
        return False


def _surrogate_present(project: LegacyProject | None, job: LegacyJob | None) -> bool:
    if project is not None:
        return project.surrogate_present
    return job is not None and Path(job.surrogate).is_file()


def read_history(directory: Path) -> LegacyHistory:
    """網頁一份工作的全貌；先認版本，舊的才讀內容。讀不懂的那一份記進 ``problems``，其餘照讀。"""
    standing = job_standing(directory)
    if standing != "legacy":
        return LegacyHistory(standing, problems=(str(ReadOnlyFolder(standing)),) if standing != "direct" else ())
    problems: list[str] = []
    job: LegacyJob | None = None
    try:
        job = read_legacy_job(directory)
    except (OSError, ValueError) as error:
        problems.append(_said(JOB_FILE, error))
    folders = search_folders(directory)
    if len(folders) > 1:
        problems.append("一份工作底下有好幾個搜尋資料夾")
    folder = folders[0] if len(folders) == 1 else None
    project, result, endpoint = (None, None, None) if folder is None else _read_folder(folder, problems)
    missing: tuple[str, ...] = ()
    try:
        recompute_source(directory)
    except MissingParts as error:
        missing = error.missing
    return LegacyHistory(
        standing, job=job, folder=folder, project=project, result=result, endpoint=endpoint, not_started=not folders,
        partner_missing=job is not None and _partner_missing(directory, job),
        surrogate_missing=not _surrogate_present(project, job), missing=missing, problems=tuple(problems))


def exported_scheme(source: RecomputeSource) -> Scheme:
    """舊終點匯出的那一份方案，逐位等於終點檔記的摘要才收；只讀。"""
    record = read_legacy_endpoint(source.folder)
    content = (source.folder / EXPORTED_SCHEME_FILE).read_bytes()
    if record.exported_scheme != EXPORTED_SCHEME_FILE or hashlib.sha256(content).hexdigest() != record.exported_scheme_sha256:
        raise ValueError("終點匯出的方案檔跟終點檔記的摘要對不上（匯出之後被換過），不能照它另算")
    return scheme_from_document(json.loads(content))


def started_scheme(directory: Path) -> Scheme:
    """開跑那一刻的房間方案快照；只讀。"""
    return scheme_from_document(json.loads((directory / SCHEME_SNAPSHOT).read_bytes()))
