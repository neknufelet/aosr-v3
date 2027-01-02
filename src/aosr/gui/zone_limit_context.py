"""分區限制檢查的草稿脈絡：平面、殼上面積與換料紀錄是否仍有效。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room
from aosr.gui.material_names import replaced_stale
from aosr.gui.opening_lock import OpeningScene, panel_problem
from aosr.gui.zone_areas import draft_zone_areas, zone_has_area
from aosr.gui.zone_construction import Bounds, ComparisonMaterial, ComparisonWalls
from aosr.gui.zone_design import ZoneDesign
from aosr.gui.zone_result import BaselineRefused, original_walls
from aosr.gui.zone_targets import DepthTargets
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import ConstructionEntry, builtin_entries
from aosr.geometry.report_surfaces import SurfaceZone
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme

Level = Literal["red", "warn", "note"]


class Problem(BaseModel):
    """一條沒過的限制：代號、白話、輕重（紅＝擋、警告與說明只顯示）。"""

    model_config = ConfigDict(frozen=True)
    code: str
    level: Level
    text: str


def expanded_zones(scheme: Scheme) -> Mapping[str, Sequence[SurfaceZone]]:
    """分區材料直接讀；六面數字沿用放回原牆的入口，由唯一出生地還原固定阻抗材料。"""
    zones = scheme.scene.surface_zones_by_wall
    if zones is not None:
        return zones
    return original_walls(scheme, scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                          directivity=load_directivity_defaults(config_path("directivity_defaults.toml"))).zones


def has_effective_area(areas: Mapping[str, Mapping[str, float | None]], wall: str, zone: str) -> bool:
    """分區頁與開跑共用：已確認面積為零才略過，草稿還算不出面積的區照常檢查。"""
    return zone_has_area(areas, wall, zone)


def effective_zones[T](zones: Mapping[str, Mapping[str, T]],
                       areas: Mapping[str, Mapping[str, float | None]]) -> dict[str, dict[str, T]]:
    """給開跑檢查的設定副本，只留仍有有效面積的區；原設定與方案材料保留。"""
    return {wall: {zone: item for zone, item in items.items() if has_effective_area(areas, wall, zone)}
            for wall, items in zones.items()}


class ZoneLimitContext(ABC):
    """供限制檢查的材料目錄繼承；草稿與材料讀取仍由呼叫端持有。"""

    document: Mapping[str, object]
    original_id: str | None
    _openings: OpeningScene | None = None
    # 判到是門窗的那幾區（牆 → 區 → {kind: 門／窗／看不出, unlocked, removable, searchable}），給分區頁畫鎖、叫名字、
    # 列可拆做法用（#2010）；一區都沒有是 None。
    opening_marks: dict[str, dict[str, dict[str, object]]] | None = None

    @abstractmethod
    def required(self) -> DepthTargets | None:
        """取得材料目錄，並由呼叫端記錄讀取問題。"""
        ...

    @property
    @abstractmethod
    def targets(self) -> DepthTargets | None:
        """材料目錄；讀不進來是 None，由呼叫端另外記讀取問題。"""
        ...

    @property
    @abstractmethod
    def original(self) -> ComparisonWalls | None:
        """指的原方案的原牆；沒指是 None。"""
        ...

    def opening(self, room: Room, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial | None,
                setting: ZoneDesign | None, lines: list[Problem]) -> ZoneDesign | None:
        """這一區是門窗時的 Phase 3 鎖（#1979，:mod:`aosr.gui.opening_lock`）：回開跑實際用的設定，拒收的每一句標紅
        加進 ``lines``；不是門窗的區原樣回、不加。"""
        if self._openings is None:
            targets = self.targets
            self._openings = OpeningScene(room, () if targets is None else targets.entries, self.design_plan, lambda: self.original)
        found = self._openings.judge(wall, key, box, material, setting)
        lines.extend(Problem(code="opening_locked", level="red", text=text) for text in found.refusals)
        if found.opening:
            record = None if setting is None else setting.opening
            before = None if material is None else self._openings.before(wall, key, box, material, setting)
            marks = self.opening_marks = self.opening_marks or {}
            marks.setdefault(wall, {})[key] = {"kind": self._openings.kind(before, record),
                                                "unlocked": record is not None and record.unlocked, **self._removable(wall)}
        return found.setting

    def _removable(self, wall: str) -> dict[str, list[str]]:
        """這一面門窗能做成活動板（門是門面貼板）的那幾筆構造（``panel_problem`` 過得了的）；``searchable`` 再扣掉背後要接原牆的
        （開跑預設清單也不放它們，``OpeningScene.judge``）。只給畫面列選項，准不准照舊由判決與換材料那一支定。"""
        assert self._openings is not None
        cache = self.__dict__.setdefault("_removable_cache", {})
        if wall not in cache:
            usable = [entry for entry in self._openings.library if panel_problem(entry, wall) is None]
            cache[wall] = {"removable": [entry.id for entry in usable],
                           "searchable": [entry.id for entry in usable
                                          if not (isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall")]}
        return cast(dict[str, list[str]], cache[wall])

    def replaced(self, setting: ZoneDesign | None, material: ComparisonMaterial) -> bool:
        """這一區（或貼層背後那一塊）是不是「設計設定記著 ``replaced_entry``、那一筆還沒過期」：過期就照現在放的東西照常判、
        不算加貼深度（Fable F-L4；協調方收窄：照代號判過期，那一筆從材料庫刪了但這一區放的還是它就照 5-03 照量）。"""
        if setting is None or setting.replaced_entry is None or self.original_id is not None:
            return False
        targets = self.required()
        return not replaced_stale(material, setting.replaced_entry, (targets.entries if targets is not None else ()) or builtin_entries())

    @cached_property
    def areas(self) -> dict[str, dict[str, float | None]]:
        """這份草稿每一區真的在房間殼上的面積（整塊被平面裁掉的區是 0；殼建不起來時每區是 None）。"""
        return draft_zone_areas(self.document)

    @cached_property
    def folded_materials(self) -> dict[str, SurfaceMaterial]:
        """草稿裡六個數字還原的材料；草稿尚未能成為方案或放回原牆時不另造材料。"""
        try:
            zones = expanded_zones(Scheme.model_validate(self.document))
        except (ValidationError, BaselineRefused):
            return {}
        return {wall: cells[0].material for wall, cells in zones.items()}

    def zone_material(self, wall: str, setting: ZoneDesign | None, material: SurfaceMaterial | None,
                      folded: float | None) -> SurfaceMaterial | None:
        """只有搜尋區明記換過背材才展開六面數字；其餘區沿用原來的數字檢查。"""
        if folded is None:
            return material
        if setting is None or setting.mode != "search" or setting.backing_entry is None:
            return None
        return self.folded_materials.get(wall)

    @cached_property
    def design_plan(self) -> RoomPlan | None:
        """這一份方案帶的平面（推牆、切角）；沒有或讀不出來是長方體。"""
        scene = self.document.get("scene")
        plan = scene.get("plan") if isinstance(scene, Mapping) else None
        if not isinstance(plan, Mapping):
            return None
        try:
            return RoomPlan.model_validate(plan)
        except ValidationError:
            return None
