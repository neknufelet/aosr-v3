"""01「採用這一間」帶進 02 的兩份提醒（#1991）：現在這一份方案的早反射提醒單，與它來自哪一間決賽房、那一間附近擺位的低頻摘要。

**交接紀錄是側檔。** 放在資料目錄的 ``stage-one-handoffs/<方案代號>.json``，只記「哪一場、第幾間、採用那一刻的房間與擺位」；
方案檔一個位元組都不動，所以方案版本、搜尋帳本、低頻與物理身分都不會因為有沒有交接而變。附近擺位的數字不抄一份，
要看的時候回原本那場搜尋的資料夾讀、重新核對。

**採用了還不算，存了才算。** 採用當下先記一筆；之後存方案，房間與擺位跟那一筆相同（差不到 :data:`SAME_M`）才認定這份方案
來自那一間，另存新名字也跟著帶過去。之後再改房、改擺位或改牆面，來源照樣留著，但每一項是否還吻合照實標。
採用後沒存就改掉擺位、又直接另存成新名字的，認不出來源，那一份就沒有來源可講。

兩份都只提醒、不計分、不淘汰；讀不到、算不出來就寫原因，不擋 02 開方案，也不擋採用與存檔。
"""
from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from aosr.geometry.shoebox import Room
from aosr.gui.gradient_jobs import write_text_atomic
from aosr.gui.material_editor import user_library_path
from aosr.gui.material_names import registered_entry
from aosr.gui.plan_corners import opening_matcher
from aosr.gui.scheme_view import view_path
from aosr.gui.zone_design import DesignSettings, read_design
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries, full_library
from aosr.physics.report_plan import RoomPlan
from aosr.reporting.early_reflection_advisory import NOTICE, early_reflection_advisory
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import own_walls_key
from aosr.search.stage_one_reflections import OpeningRule, builtin_opening, pick_openings
from aosr.search.store import SearchStore

HANDOFF_DIR: Final = "stage-one-handoffs"
KEEP: Final = 10
# 網頁表單來回會把座標四捨五入到小數第 9 位；差不到一微米就是同一個位置。
SAME_M: Final = 1e-6
SOURCE_SAME = "目前的房間、擺位與牆面還是採用時那一間，附近擺位的數字適用"
_LOG = logging.getLogger(__name__)
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Vec3 = tuple[float, float, float]


class FinalistGeometry(BaseModel):
    """採用那一刻的房間與擺位：外框、平面推切量（沒有平面與全零平面同樣是空的）、喇叭與每一個座位點。"""

    model_config = _FROZEN
    room_m: Vec3
    plan: tuple[str, tuple[float, ...]] | None
    speakers: dict[str, Vec3]
    receivers: dict[str, Vec3]

    @classmethod
    def of(cls, room: Room, plan: RoomPlan | None, speakers: Mapping[str, Vec3], receivers: Mapping[str, Vec3]) -> Self:
        cells: tuple[float, ...] = () if plan is None else (
            *(value for side in (plan.left, plan.right) for value in (side.front_inset_m, side.back_inset_m)),
            *(value for corner in (plan.front_left, plan.front_right, plan.back_left, plan.back_right)
              for value in (corner.along_end_m, corner.along_side_m)))
        return cls(room_m=(room.Lx, room.Ly, room.Lz), plan=(plan.front_wall, cells) if plan is not None and any(cells) else None,
                   speakers=dict(speakers), receivers=dict(receivers))

    @classmethod
    def of_scheme(cls, scheme: Scheme) -> Self:
        return cls.of(scheme.scene.room_m, scheme.scene.plan, {name: point.as_tuple() for name, point in scheme.speakers.items()},
                      {point.receiver_id: point.position_m for point in scheme.receiver_set.points})

    def same_room(self, other: FinalistGeometry) -> bool:
        if (self.plan is None) != (other.plan is None):
            return False
        if self.plan is not None and other.plan is not None and (
                self.plan[0] != other.plan[0] or not _near(self.plan[1], other.plan[1])):
            return False
        return _near(self.room_m, other.room_m)

    def same_placement(self, other: FinalistGeometry) -> bool:
        return all(one.keys() == two.keys() and all(_near(place, two[name]) for name, place in one.items())
                   for one, two in ((self.speakers, other.speakers), (self.receivers, other.receivers)))


def _near(one: Sequence[float], other: Sequence[float]) -> bool:
    return all(abs(a - b) <= SAME_M for a, b in zip(one, other, strict=True))


class FinalistHandoff(BaseModel):
    """採用一次的紀錄；``walls_key`` 有值就是存成方案了（存的那一刻牆面的指紋）。"""

    model_config = _FROZEN
    job_id: str
    search_id: str
    trial_number: int = Field(ge=0)
    adopted_at: str
    geometry: FinalistGeometry
    walls_key: str | None = None


class HandoffFile(BaseModel):
    """一份方案的採用紀錄，新的在前、最多留 :data:`KEEP` 筆。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.stage_one_handoff.v1"] = "aosr.stage_one_handoff.v1"
    scheme_id: str
    adoptions: tuple[FinalistHandoff, ...] = ()


def handoff_path(data_dir: Path, scheme_id: str) -> Path:
    """代號規則跟方案旁邊的畫面側檔同一條。"""
    return data_dir / HANDOFF_DIR / view_path(data_dir, scheme_id).name


def read_handoffs(data_dir: Path, scheme_id: str) -> HandoffFile:
    """沒有側檔回空的；壞掉或裝的是別份方案丟 ValueError，不當成沒有。"""
    path = handoff_path(data_dir, scheme_id)
    if not path.is_file():
        return HandoffFile(scheme_id=scheme_id)
    found = HandoffFile.model_validate_json(path.read_bytes())
    if found.scheme_id != scheme_id:
        raise ValueError(f"交接紀錄裡寫的是方案「{found.scheme_id}」，不是「{scheme_id}」")
    return found


def _write(data_dir: Path, scheme_id: str, adoptions: Sequence[FinalistHandoff]) -> None:
    path = handoff_path(data_dir, scheme_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, HandoffFile(scheme_id=scheme_id, adoptions=tuple(adoptions[:KEEP])).model_dump_json())


def remember_adoption(data_dir: Path, scheme_id: str, job_id: str, search_id: str, trial: int,
                      adopted: Mapping[str, object]) -> None:
    """照真的回給網頁的那一份記房間與擺位；記不進去只寫日誌，採用照常。"""
    try:
        document = json.loads(json.dumps(adopted))
        plan = document["plan"]
        geometry = FinalistGeometry.of(Room(**document["room_m"]), None if plan is None else RoomPlan.model_validate(plan),
            {name: (point["x"], point["y"], point["z"]) for name, point in document["speakers"].items()}, document["receivers"])
        fresh = FinalistHandoff(job_id=job_id, search_id=search_id, trial_number=trial, geometry=geometry,
                                adopted_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))
        _write(data_dir, scheme_id, [fresh, *read_handoffs(data_dir, scheme_id).adoptions])
    except (OSError, ValueError, KeyError, TypeError) as error:
        _LOG.warning("採用第一階段試算 %s 的交接紀錄沒寫成：%s", trial, error)


def _all_adoptions(data_dir: Path) -> list[FinalistHandoff]:
    """每一份方案的採用紀錄，採用時間新的在前；壞掉的那一份跳過。"""
    found: list[FinalistHandoff] = []
    for path in sorted((data_dir / HANDOFF_DIR).glob("*.json")):
        try:
            found.extend(HandoffFile.model_validate_json(path.read_bytes()).adoptions)
        except (OSError, ValueError) as error:
            _LOG.warning("交接紀錄 %s 讀不回，略過：%s", path.name, error)
    return sorted(found, key=lambda item: item.adopted_at, reverse=True)


def note_saved(data_dir: Path, scheme: Scheme, *, created: bool) -> None:
    """方案存好之後呼叫：房間與擺位跟某一筆採用相同，就把那一筆記到這個名字底下、排最前面。

    ``created``：這個名字是這一次新建的，同名的舊紀錄是以前刪掉的那一份留下的，不沿用。記不進去只寫日誌，存檔照常。"""
    try:
        if not (data_dir / HANDOFF_DIR).is_dir():
            return
        now = FinalistGeometry.of_scheme(scheme)
        own = () if created else read_handoffs(data_dir, scheme.scheme_id).adoptions
        kept = own
        match = next((item for item in (*own, *_all_adoptions(data_dir))
                      if item.geometry.same_room(now) and item.geometry.same_placement(now)), None)
        if match is not None:
            # 牆面指紋只在第一次存的那一刻記；之後（改了牆再存、另存新名字）都帶著原本那一個，才標得出牆改過。
            sealed = match if match.walls_key is not None else match.model_copy(update={"walls_key": own_walls_key(scheme)})
            kept = (sealed, *(item for item in own if (item.job_id, item.trial_number) != (match.job_id, match.trial_number)))
        if kept != own or (created and handoff_path(data_dir, scheme.scheme_id).exists()):
            _write(data_dir, scheme.scheme_id, kept)
    except (OSError, ValueError) as error:
        _LOG.warning("方案「%s」的第一階段交接紀錄沒跟著存：%s", scheme.scheme_id, error)


def _opening_rule(library: Sequence[LibraryEntry], settings: DesignSettings | None) -> OpeningRule:
    """02 認得比搜尋那一邊多：使用者自己的材料庫與設計設定都在，跟分區頁認門窗同一條。"""
    matches = opening_matcher(library)

    def rule(wall: str, zone_id: str, material: SurfaceMaterial) -> bool | None:
        setting = None if settings is None else settings.zones.get(wall, {}).get(zone_id)
        behind = material.wall if isinstance(material, MountedOnWall) else material
        if (setting is not None and setting.opening is not None) or matches(behind, setting):
            return True
        return False if registered_entry(behind, library) is not None else builtin_opening(wall, zone_id, material)

    return rule


def _no_reflections(error: object) -> dict[str, object]:
    return {"state": "failed", "notice": NOTICE, "basis": "現在存著的這一份方案",
            "reason": f"早反射提醒沒算成：{'；'.join(str(error).splitlines())}", "openings": [], "unrecognized_zones": [],
            "summary": None, "ceiling": None, "corners": None}


def live_reflections(data_dir: Path, scheme: Scheme) -> dict[str, object]:
    """現在存著的這一份方案當場算一次（純幾何、毫秒級）；幾何核心不收的給白話原因。"""
    try:
        library: tuple[LibraryEntry, ...] = tuple(full_library(user_library_path(data_dir)))
    except (OSError, ValueError):
        library = builtin_entries()
    try:
        settings = read_design(data_dir, scheme.scheme_id)
    except (OSError, ValueError):
        settings = None
    try:
        openings, unrecognized = pick_openings(scheme, _opening_rule(library, settings))
        advisory = early_reflection_advisory(scheme, openings=openings)
    except ValueError as error:
        return _no_reflections(error)
    document = advisory.model_dump(mode="json", include={"openings", "summary", "ceiling", "corners"})
    return _no_reflections("") | {"state": "done", "reason": "", "unrecognized_zones": list(unrecognized), **document}


def _nearby_of(data_dir: Path, source: FinalistHandoff) -> tuple[dict[str, object] | None, str]:
    """回原本那場搜尋的資料夾讀那一間的附近擺位、重新核對；（內容、讀不到的原因）。"""
    from aosr.search.stage_one_shortlist import seat_nearby

    try:
        store = SearchStore.open(data_dir / "searches" / source.search_id)
        found = seat_nearby(store, source.trial_number)
    except (OSError, ValueError, KeyError) as error:
        return None, f"原本那場搜尋的資料夾讀不到：{'；'.join(str(error).splitlines())}"
    return (None, "那一場細算沒有附近擺位這份附件") if found is None else (found.model_dump(mode="json"), "")


def _changed_note(room: bool, placement: bool, walls: bool) -> str:
    changed = [name for name, same in (("房間", room), ("擺位", placement), ("牆面材料", walls)) if not same]
    return SOURCE_SAME if not changed else f"採用之後改過{'、'.join(changed)}，附近擺位的數字只供原決賽擺位參考"


def _no_source(reason: str) -> dict[str, object]:
    return {"state": "failed", "notice": NOTICE, "reason": "；".join(reason.splitlines())}


def finalist_source(data_dir: Path, scheme: Scheme) -> dict[str, object] | None:
    """這份方案來自第一階段哪一間；從來沒採用過回 None。"""
    try:
        saved = [item for item in read_handoffs(data_dir, scheme.scheme_id).adoptions if item.walls_key is not None]
    except (OSError, ValueError) as error:
        return _no_source(f"交接紀錄讀不回：{error}")
    if not saved:
        return None
    source, now = saved[0], FinalistGeometry.of_scheme(scheme)
    room, placement = source.geometry.same_room(now), source.geometry.same_placement(now)
    walls = source.walls_key == own_walls_key(scheme)
    nearby, reason = _nearby_of(data_dir, source)
    return {"state": "found", "notice": NOTICE, "reason": reason, "job_id": source.job_id, "search_id": source.search_id,
            "trial": source.trial_number, "adopted_at": source.adopted_at, "room_matches": room, "placement_matches": placement,
            "walls_match": walls, "matches": room and placement and walls, "note": _changed_note(room, placement, walls),
            "nearby_placements": nearby}


def reminders(data_dir: Path, scheme: Scheme) -> dict[str, object]:
    """02 讀方案時多給的兩格；任何一格出意外（連沒料到的錯）都只影響自己那一格，方案照樣開得起來。"""
    try:
        live = live_reflections(data_dir, scheme)
    except Exception as error:
        _LOG.exception("方案「%s」的早反射提醒出了沒料到的錯", scheme.scheme_id)
        live = _no_reflections(f"{type(error).__name__}：{error}")
    try:
        source = finalist_source(data_dir, scheme)
    except Exception as error:
        _LOG.exception("方案「%s」追回決賽來源時出了沒料到的錯", scheme.scheme_id)
        source = _no_source(f"來源沒追成：{type(error).__name__}：{error}")
    return {"early_reflections": live, "finalist_source": source}
