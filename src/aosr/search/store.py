"""每次搜尋自己的資料夾：固定原方案、搜尋設定、評分設定與身分版本。"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import FurnitureKind
from aosr.reporting.result import PurposeSettings
from aosr.reporting.scheme import Scheme, has_room_objects, speaker_pair_ids
from aosr.reporting.validation import SchemeProblem, SchemeValidationError, furniture_problems
from aosr.search.furniture_prefilter import original_placement_problems
from aosr.search.labels import SPEAKER_SETUP
from aosr.search.layout_settings import LayoutSettings
from aosr.search.settings import SearchSettings


SEARCH_STORE_VERSION: Final = "aosr.search_store.v1"
JSON_SUFFIX = ".json"
JSONL_SUFFIX = ".jsonl"
STDERR_SUFFIX = ".stderr"
PROJECT_FILE = f"project{JSON_SUFFIX}"
SETTINGS_FILE = f"settings{JSON_SUFFIX}"
PURPOSE_FILE = f"purpose{JSON_SUFFIX}"
IDENTITY_FILE = f"identity{JSON_SUFFIX}"
LEDGER_FILE = f"ledger{JSONL_SUFFIX}"
CANDIDATES_DIR = "candidates"
REFINE_DIR = "verification"
REFINE_LEDGER_FILE = f"refine{JSONL_SUFFIX}"
FEM_DIR = "fem-parts"
ROOM_PREP_DIR = "room-prep"
STOP_FILE = "stop"
REFINE_STOP_FILE = "refine-stop"
REQUIRED_VERSIONS = frozenset(("python", "optuna", "numpy"))
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


@dataclass(frozen=True)
class SearchIdentity:
    """設計紙第四節的物理身分、程式指紋與當次用途評分設定。"""

    physics_identity: str
    program_fingerprint: str
    purpose_settings: PurposeSettings


class _SettingsSnapshot(BaseModel):
    """搜尋總表及它的內容摘要，讀回不能接受失配。"""

    model_config = FROZEN
    settings: SearchSettings
    fingerprint: str

    @model_validator(mode="after")
    def _matches(self) -> Self:
        if self.fingerprint != self.settings.fingerprint:
            raise ValueError("settings fingerprint mismatch")
        return self


class _IdentitySnapshot(BaseModel):
    """有版號、可驗型別的身分與呼叫端提供的版本快照。"""

    model_config = FROZEN
    store_version: Literal["aosr.search_store.v1"]
    search_id: str = Field(min_length=1, strict=True)
    physics_identity: str = Field(min_length=1, strict=True)
    program_fingerprint: str = Field(min_length=1, strict=True)
    versions: dict[StrictStr, StrictStr]

    @model_validator(mode="after")
    def _required_versions(self) -> Self:
        missing = REQUIRED_VERSIONS - self.versions.keys()
        if missing:
            raise ValueError(f"missing versions: {sorted(missing)}")
        return self


def candidate_name(trial_number: int) -> str:
    """試算編號 → 候選結果在搜尋資料夾裡的相對名字；帳本列的 result_file 與 candidate_path 共用這一支。"""
    if type(trial_number) is not int or trial_number < 0:
        raise ValueError("trial_number must be an integer >= 0")
    return f"{CANDIDATES_DIR}/trial-{trial_number:06d}{JSON_SUFFIX}"


def refine_result_name(trial_number: int | None) -> str:
    """細算結果相對搜尋資料夾的檔名；None 是原方案，候選沿用篩選的編號格式。帳列與路徑都用它，不各寫一份。"""
    name = f"baseline{JSON_SUFFIX}" if trial_number is None else Path(candidate_name(trial_number)).name
    return f"{REFINE_DIR}/{name}"


def refine_scheme_id(search_id: str, trial_number: int | None) -> str:
    """細算方案在搜尋代號後加 verification（驗證）後綴，與篩選方案分開。"""
    name = "baseline" if trial_number is None else Path(candidate_name(trial_number)).stem
    return f"{search_id}-{name}-verification"


def _write_snapshot(path: Path, document: Mapping[str, object]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(document), ensure_ascii=False, indent=1, allow_nan=False) + "\n")


def _check_purpose(project: Scheme, settings: SearchSettings, purpose: PurposeSettings) -> None:
    if project.purpose != settings.purpose or purpose.purpose != settings.purpose:
        raise ValueError("project, search settings and purpose settings must have the same purpose")


def check_search_axis(project: Scheme) -> None:
    """第六節第 6 條：驗證軸只給細算的候選；候選沿用專案場景，專案寫了驗證軸整場就會用 1 Hz 軸跑。"""
    if project.scene.low_frequency_axis not in (None, LowFrequencyAxis.SEARCH, LowFrequencyAxis.SEARCH_48):
        raise ValueError("searches run on the search axis; the verification axis is only for refining candidates")


def check_project_furniture_layout(project: Scheme) -> None:
    """拒收輸入錯（家具擺放錯、喇叭高度跟擺法推出值不同）；直達被擋依 B4 放行。"""
    if not has_room_objects(project) and project.speaker_setup is None:
        return
    problems = tuple(problem for problem in furniture_problems(project) if not problem.path.startswith("pairs."))
    if problems:
        raise SchemeValidationError(problems)


def check_single_cloud(project: Scheme) -> None:
    """搜尋候選照 `aosr.search.layout.cloud_center_xy` 重算天雲中心，規則只定得出一片（#1147）。

    兩片以上會被搬到同一個中心疊在一起，整場候選全判擺放錯；建目錄之前就拒收，不讓它安靜地跑完一場沒有合法候選的搜尋。
    """
    clouds = [item.furniture_id for item in project.furniture or () if item.kind == FurnitureKind.CEILING_CLOUD]
    if len(clouds) > 1:
        raise SchemeValidationError((SchemeProblem("furniture",
            f"搜尋時天雲中心跟著每個候選的喇叭與主位重算，規則只定得出一片天雲；這份方案有 {len(clouds)} 片"
            f"（{'、'.join(clouds)}），請只留一片"),))


def check_side_panel_front_wall(project: Scheme, settings: LayoutSettings) -> None:
    """固定側反射板（#2013）固定在房間、不跟著換牆：這一場搜尋換了前牆，候選的面向就跟側板記的前牆對不上。

    建目錄之前就白話拒收，不讓整批候選跑到一半才丟方案驗證錯。
    """
    for pair in project.side_panels or ():
        if pair.front_wall != settings.front_wall:
            raise SchemeValidationError((SchemeProblem("side_panels",
                f"側板 {pair.pair_id} 是照前牆 {pair.front_wall} 擺的，這一場搜尋的前牆是 {settings.front_wall}；"
                f"側板固定在房間、不跟著換牆，請把搜尋前牆設成 {pair.front_wall}，或先移除側板"),))


def reject_stage_one(store: SearchStore, entry: str) -> None:
    """第二階段的函式庫入口在寫任何檔之前拒收第一階段資料夾，跟命令列分流同一條；函式庫直接呼叫也擋（#884）。"""
    if store.settings.stage is not None:
        raise ValueError(f"這是第一階段搜尋資料夾，第二階段的{entry}不接第一階段")


def speaker_height(project: Scheme) -> float:
    """搜尋只有一個固定高度；用方案座標原值，左右不同先拒收。"""
    left_id, right_id = speaker_pair_ids(project)
    left, right = project.speakers[left_id].z, project.speakers[right_id].z
    if left != right:
        raise SchemeValidationError((SchemeProblem("speakers",
            f"搜尋只用一個喇叭高度：左 {left!r} m、右 {right!r} m 不同"),))
    return left


def _check_speaker_settings(project: Scheme, settings: LayoutSettings) -> None:
    setup = project.speaker_setup
    if setup is None:
        return
    height = speaker_height(project)
    problems = original_placement_problems(project,
        contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    if problems:
        raise SchemeValidationError(problems)
    differences: list[SchemeProblem] = []
    if settings.speaker_height_m != height:
        differences.append(SchemeProblem("settings.layout.speaker_height_m",
            f"搜尋設定的喇叭高度 {settings.speaker_height_m!r} m 跟方案的 {height!r} m 不同"))
    for field, expected in setup.cabinet.model_dump().items():
        actual = getattr(settings.cabinet, field)
        if actual != expected:
            written = "沒寫（照箱高一半）" if actual is None else f" {actual!r} m"
            differences.append(SchemeProblem(f"settings.layout.cabinet.{field}",
                f"搜尋設定的{SPEAKER_SETUP[field]}{written}，跟方案的 {expected!r} m 不同"))
    if differences:
        raise SchemeValidationError(tuple(differences))


def fill_settings_document(project: Scheme, document: object) -> object:
    """設定檔省略、可從方案推出的三格照方案補：鎖座位時的耳高、有喇叭設定時的喇叭高與箱體。

    命令列開搜尋與網頁開搜尋共用這一支（#700），其餘一格不補；已寫的值照原樣留給建資料夾時核對。
    """
    if not isinstance(document, dict) or not isinstance(document.get("layout"), dict):
        return document
    layout = dict(document["layout"])
    if layout.get("seat_locked") is True:
        layout.setdefault("ear_height_m", project.receiver_set.primary.position_m[2])
    if project.speaker_setup is not None:
        layout.setdefault("speaker_height_m", speaker_height(project))
        layout.setdefault("cabinet", project.speaker_setup.cabinet.model_dump(mode="json"))
    return {**document, "layout": layout}


def checked_inputs(project: Scheme, settings: SearchSettings) -> tuple[Scheme, SearchSettings]:
    """建搜尋資料夾之前對方案與設定的全部檢查（用途核對與驗證軸除外，那兩道要評分設定）；不寫任何檔。

    回補上搜尋軸的方案與重新驗過的設定；網頁開跑前的預覽（#700）跟建資料夾走同一支。
    """
    project = Scheme.model_validate(project)
    if project.scene.low_frequency_axis is None:
        project = project.model_copy(update={"scene": project.scene.model_copy(
            update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})})
    if settings.stage is not None:
        from aosr.config.paths import config_path
        from aosr.config.quality_targets import load_quality_targets
        from aosr.reporting.stage_one_result import check_stage_one_prerequisites
        from aosr.scoring.stage_one_score import stage_one_score_settings

        from aosr.reporting.stage_one_walls import refit_problem

        # 第一階段用這間房自己的牆（老闆 12-04）：門窗分區照收；房型會變時每面分區要重排得出來（補滿區同一種材料）。
        check_stage_one_prerequisites(project)
        problem = refit_problem(project) if settings.layout.room_range is not None else None
        if problem is not None:
            raise ValueError(problem)
        try:
            stage_one_score_settings(load_quality_targets(config_path("quality_targets.toml")), project.purpose)
        except KeyError as error:
            raise ValueError(str(error)) from error
    check_project_furniture_layout(project)
    check_single_cloud(project)
    settings = SearchSettings.model_validate(settings.canonical())
    from aosr.search.layout import check_cloud_tilt

    check_cloud_tilt(project, settings.layout, stage_one=settings.stage is not None)
    check_side_panel_front_wall(project, settings.layout)
    _check_speaker_settings(project, settings.layout)
    from aosr.search.seat_lock import (
        check_desk_reach, check_listening_reach, check_room_plan, check_room_range, check_seat_lock, check_seat_rear,
    )

    check_room_plan(project, settings.layout, stage_one=settings.stage == "stage_one_fem_only")
    check_seat_lock(project, settings.layout)
    check_seat_rear(project, settings.layout)
    check_desk_reach(project, settings.layout)
    check_room_range(project, settings.layout)
    if settings.layout.room_range is None:
        check_listening_reach(project, settings.layout)
    return project, settings


def reject_linked_room_prep(root: Path) -> None:
    """房間預備資料夾只准是它上層裡真的那一個（還沒建也行）；是符號連結就拒收，不跟著寫到別處（#1974）。"""
    if root.is_symlink() or not root.resolve().is_relative_to(root.parent.resolve()):
        raise ValueError(f"房間預備資料夾是符號連結或指到搜尋資料夾外，不寫進去；請移掉這個連結再跑：{root}")


class SearchStore:
    """新搜尋用新代號；只提供候選結果路徑，不求解、不儲存候選結果。"""

    def __init__(self, path: Path, project: Scheme, settings: SearchSettings,
                 identity: SearchIdentity, snapshot: _IdentitySnapshot) -> None:
        self._path = path
        self._project = project.model_copy(deep=True)
        self._settings = settings.model_copy(deep=True)
        self._identity = SearchIdentity(identity.physics_identity, identity.program_fingerprint,
                                        identity.purpose_settings.model_copy(deep=True))
        self._snapshot = snapshot.model_copy(deep=True)

    @classmethod
    def create(cls, root: Path, *, project: Scheme, settings: SearchSettings,
               identity: SearchIdentity, versions: Mapping[str, str]) -> SearchStore:
        """先驗輸入再建新資料夾；碰到既有代號就報錯，完全不寫入該資料夾。"""
        project, settings = checked_inputs(project, settings)
        purpose = PurposeSettings.model_validate(identity.purpose_settings.model_dump(mode="json"))
        _check_purpose(project, settings, purpose)
        check_search_axis(project)
        snapshot = _IdentitySnapshot(
            store_version=SEARCH_STORE_VERSION, search_id=uuid.uuid4().hex,
            physics_identity=identity.physics_identity, program_fingerprint=identity.program_fingerprint,
            versions=dict(versions),
        )
        path = root / snapshot.search_id
        root.mkdir(parents=True, exist_ok=True)
        path.mkdir(exist_ok=False)
        (path / CANDIDATES_DIR).mkdir(exist_ok=False)
        settings_snapshot = _SettingsSnapshot(settings=settings, fingerprint=settings.fingerprint)
        for name, document in (
            (PROJECT_FILE, project.model_dump(mode="json")),
            (SETTINGS_FILE, settings_snapshot.model_dump(mode="json")),
            (PURPOSE_FILE, purpose.model_dump(mode="json")),
            (IDENTITY_FILE, snapshot.model_dump(mode="json")),
        ):
            _write_snapshot(path / name, document)
        return cls(path, project, settings, SearchIdentity(identity.physics_identity, identity.program_fingerprint, purpose), snapshot)

    @classmethod
    def open(cls, path: Path) -> SearchStore:
        """四份快照皆驗型別、版號、搜尋摘要與用途，拒絕混用或被改過的設定。"""
        project = Scheme.model_validate_json((path / PROJECT_FILE).read_bytes())
        settings = _SettingsSnapshot.model_validate_json((path / SETTINGS_FILE).read_bytes(),
                                                        context={"read_only_snapshot": True}).settings
        purpose = PurposeSettings.model_validate_json((path / PURPOSE_FILE).read_bytes())
        snapshot = _IdentitySnapshot.model_validate_json((path / IDENTITY_FILE).read_bytes())
        _check_purpose(project, settings, purpose)
        if snapshot.search_id != path.name:
            raise ValueError("search id does not match the directory name")
        if not (path / CANDIDATES_DIR).is_dir():
            raise ValueError("missing candidates directory")
        identity = SearchIdentity(snapshot.physics_identity, snapshot.program_fingerprint, purpose)
        return cls(path, project, settings, identity, snapshot)

    @property
    def search_id(self) -> str:
        return self._snapshot.search_id

    @property
    def path(self) -> Path:
        return self._path

    def open_folder_lock(self) -> int:
        """開搜尋資料夾本身的描述子給命令列拿鎖；鎖目錄、不另開鎖檔，拿鎖不會讓資料夾多出任何檔。

        函式庫只提供描述子、不拿鎖（同一行程對同一目錄再開一次描述子拿鎖會跟自己衝突）。
        """
        return os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)

    @property
    def fem_path(self) -> Path:
        """共用分片根目錄；第一次計算才建立，讀舊搜尋不要求它已存在。"""
        return self.path / FEM_DIR

    @property
    def room_prep_path(self) -> Path:
        """同一間房共用的房間預備檔（#1974）；第一次計算才建立，讀舊搜尋不要求它已存在，刪掉只是重算一份。連到別處就拒收。"""
        path = self.path / ROOM_PREP_DIR
        reject_linked_room_prep(path)
        return path

    @property
    def project(self) -> Scheme:
        return self._project.model_copy(deep=True)

    @property
    def settings(self) -> SearchSettings:
        return self._settings.model_copy(deep=True)

    @property
    def identity(self) -> SearchIdentity:
        return SearchIdentity(self._identity.physics_identity, self._identity.program_fingerprint,
                              self._identity.purpose_settings.model_copy(deep=True))

    @property
    def versions(self) -> Mapping[str, str]:
        return MappingProxyType(self._snapshot.versions)

    def candidate_path(self, trial_number: int) -> Path:
        """試算編號命名的完整結果路徑；這一步只給路徑。"""
        return self.path / candidate_name(trial_number)

    @property
    def refine_dir(self) -> Path:
        """細算結果的新子資料夾；只給路徑，不在開搜尋時建立。"""
        return self.path / REFINE_DIR

    def refine_result_path(self, trial_number: int | None) -> Path:
        """None 是原方案；編號格式沿用篩選，但所有結果另存細算資料夾。"""
        return self.path / refine_result_name(trial_number)

    @property
    def refine_ledger_path(self) -> Path:
        """細算帳放在搜尋根目錄，與篩選帳分開。"""
        return self.path / REFINE_LEDGER_FILE

    @property
    def feedback_path(self) -> Path:
        """根層的回饋事件檔；內容逐行 JSON（交換資料格式），不改搜尋帳版號。"""
        return self.path / "feedback-events"

    def ensure_refine_dir(self) -> None:
        """第一次需要保存細算結果才建；已有資料夾照樣沿用。"""
        self.refine_dir.mkdir(exist_ok=True)

    @staticmethod
    def scheme_path_for(result_path: Path) -> Path:
        """工作方案放在完整結果旁邊，命名由搜尋資料夾統一。"""
        return result_path.with_name(f"{result_path.stem}-scheme{JSON_SUFFIX}")

    @staticmethod
    def stderr_path_for(result_path: Path) -> Path:
        """子行程錯誤輸出放在同一資料夾，不跟結果或方案混用。"""
        return result_path.with_name(f"{result_path.stem}{STDERR_SUFFIX}")

    @property
    def ledger_path(self) -> Path:
        return self.path / LEDGER_FILE

    @property
    def baseline_path(self) -> Path:
        """主對話判斷：原方案單獨保存，不佔試算編號。"""
        return self.path / f"baseline{JSON_SUFFIX}"

    @property
    def status_path(self) -> Path:
        return self.path / f"status{JSON_SUFFIX}"

    @property
    def stop_path(self) -> Path:
        """每批開始前檢查的使用者停止記號。"""
        return self.path / STOP_FILE

    @property
    def refine_stop_path(self) -> Path:
        """細算獨立停止記號；搜尋曾被停過不會停止後續細算。"""
        return self.path / REFINE_STOP_FILE
