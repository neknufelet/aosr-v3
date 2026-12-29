"""門窗處置解析成材料（#1979，Phase 2 用）：原樣用原本的門窗、厚窗簾用內建那一筆文獻表面、活動板與門面貼棉（只給門，#1985）
用使用者指定的吸音構造。

門窗的尺寸與位置一律不動，只換那一區的表面材料與散射。活動板與門面貼棉怎麼放（貼在門窗前面，或剛背的構造整塊取代）跟分區頁指定材料
同一支 ``zone_modes.zone_material``，不另訂一套。處置之前的那一片門窗記在 :class:`~aosr.gui.opening_contract.OpeningZone`，
之後換處置或放回原樣都從它算，不會一層疊一層。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from aosr.gui.material_surfaces import HEAVY_CURTAIN_ID, OpeningKind
from aosr.gui.opening_contract import DOOR_FACE, OpeningTreatment, OpeningZone, door_only_words
from aosr.gui.opening_lock import OpeningScene, library_opening_kind, panel_problem
from aosr.gui.zone_construction import ComparisonWalls
from aosr.gui.zone_design import WHOLE_WALL_KEY, ZoneDesign
from aosr.gui.zone_modes import Origin, ZoneMaterialError, zone_material
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries, fixed_surface
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme


class OpeningTreatmentError(ValueError):
    """這個處置套不上；訊息是給畫面的白話。"""


@dataclass(frozen=True)
class ResolvedTreatment:
    """一個門窗處置之後那一區放的表面材料與散射（沒有就是照預設值）。"""

    material: SurfaceMaterial
    scattering: MaterialScattering | None


def resolve_treatment(original: SurfaceMaterial, treatment: OpeningTreatment, library: Sequence[LibraryEntry], *,
                      wall: str | None = None, scattering: MaterialScattering | None = None,
                      kind: OpeningKind | None = None) -> ResolvedTreatment:
    """``original`` 是處置之前的那一片門窗、``scattering`` 是它自己的散射；``library`` 是整份材料庫（內建加使用者）；
    ``kind`` 是它是門還是窗，沒給照材料庫認。"""
    if isinstance(original, MountedOnWall):
        raise OpeningTreatmentError("處置之前的門窗不能是已經貼了一層的構造；請先換回原本的門窗")
    if treatment.kind == "original":
        return ResolvedTreatment(original, scattering)
    if treatment.kind == "heavy_curtain":
        curtain = next(entry for entry in builtin_entries() if entry.id == HEAVY_CURTAIN_ID)
        material = fixed_surface(curtain)
        assert material is not None
        return ResolvedTreatment(material, curtain.scattering)
    door_face = treatment.kind == DOOR_FACE
    if door_face and (known := kind or library_opening_kind(original, library)) != "door":
        raise OpeningTreatmentError(door_only_words(known))
    panel = next((entry for entry in library if entry.id == treatment.panel_entry), None)
    if panel is None:
        raise OpeningTreatmentError(f"{'門面貼棉' if door_face else '活動板'}指定的「{treatment.panel_entry}」材料庫裡找不到；請換一筆吸音構造")
    if (problem := panel_problem(panel, wall, door_face=door_face)) is not None:
        raise OpeningTreatmentError(problem)
    try:
        change = zone_material(original, Origin(original, "current"), panel, wall)
    except ZoneMaterialError as exc:
        raise OpeningTreatmentError(str(exc)) from exc
    return ResolvedTreatment(change.material, panel.scattering)


def _treated_zone(zone: SurfaceZone, wall: str, key: str, treatment: OpeningTreatment, record: OpeningZone | None,
                  scene: OpeningScene) -> tuple[SurfaceZone, OpeningZone]:
    setting = None if record is None else ZoneDesign(mode="fixed", opening=record)
    width, height = wall_size_m(scene.room, wall)
    box = (zone.u_m, zone.v_m) if isinstance(zone, RectangleZone) else ((0.0, width), (0.0, height))
    before = scene.before(wall, key, box, zone.material, setting)
    if before is None:
        raise OpeningTreatmentError(f"{wall} 分區 {key} 不是門窗，不能選門窗的處置")
    if before == fixed_surface(scene.curtain):
        raise OpeningTreatmentError(f"{wall} 分區 {key} 現在掛的是厚吸音窗簾，又沒有記原本是哪一片門窗；請先換回原本的門窗")
    # 跟第三階段的鎖同一支：假的「處置之前」不准拿來還原，這裡記下去的那一片，到了分區頁與開跑也才不會被拒收。
    if (false := scene.false_original(wall, key, box, zone.material, before)) is not None:
        raise OpeningTreatmentError(f"{wall} 分區 {key}：{false}")
    now = zone.material.wall if isinstance(zone.material, MountedOnWall) else zone.material
    if (false := scene.false_kind((now, before), record)) is not None:
        raise OpeningTreatmentError(f"{wall} 分區 {key}：{false}")
    kind = scene.kind(before, record)
    if record is not None and record.door_faces and kind == "window":
        raise OpeningTreatmentError(f"{wall} 分區 {key}：{door_only_words(kind)}")
    # 有紀錄就照紀錄；沒有紀錄而且外面貼了一層的，那一區帶的散射是貼層的、不是門窗的，不當成門窗的記。
    own = (record.original_scattering if record is not None and record.original is not None
           else None if isinstance(zone.material, MountedOnWall) else zone.scattering)
    resolved = resolve_treatment(before, treatment, scene.library, wall=wall, scattering=own, kind=kind)
    kept = {} if record is None else {"panels": record.panels, "door_faces": record.door_faces, "unlocked": record.unlocked}
    made = OpeningZone.model_validate({"treatment": treatment, "kind": kind, "original": before, "original_scattering": own, **kept})
    return zone.model_copy(update={"material": resolved.material, "scattering": resolved.scattering}), made


def treat_openings(scheme: Scheme, treatments: Mapping[str, Mapping[str, OpeningTreatment]],
                   library: Sequence[LibraryEntry] = (), *, records: Mapping[str, Mapping[str, OpeningZone]] | None = None,
                   original: ComparisonWalls | None = None) -> tuple[Scheme, dict[str, dict[str, OpeningZone]]]:
    """一份方案的幾個門窗各選一種處置（牆 → 區代號 → 處置）：回換好的方案，與每一區要存進設計設定的門窗紀錄。

    沒列到的區原封不動；列到的不是門窗、方案裡沒有、或處置套不上就整份拒收，不做一半。``records`` 是之前存的門窗紀錄。

    紀錄記的那一片與種類，一律先跟方案裡現在看得到的門窗（拆掉貼層）核，材料庫認得出不是門窗的也擋；現在掛著厚窗簾、或材料庫
    認不出現在那一片的，才照紀錄。``original``：設計設定指的原方案的原牆（``zone_construction.read_original`` 讀出來的那一份），
    給了就再拿同一個位置的門窗核那一片。哪一項對不上都拒收。"""
    walls = scheme.scene.surface_zones_by_wall or {}
    scene = OpeningScene(scheme.scene.room_m, tuple(library), scheme.scene.plan, lambda: original)
    made: dict[str, dict[str, OpeningZone]] = {}
    changed: dict[str, tuple[SurfaceZone, ...]] = {wall: tuple(zones) for wall, zones in walls.items()}
    for wall, chosen in treatments.items():
        for key, treatment in chosen.items():
            index = next((at for at, zone in enumerate(changed.get(wall, ()))
                          if (zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY) == key), None)
            if index is None:
                raise OpeningTreatmentError(f"方案裡沒有 {wall} 分區 {key} 這一個門窗")
            zones = list(changed[wall])
            record = (records or {}).get(wall, {}).get(key)
            zones[index], found = _treated_zone(zones[index], wall, key, treatment, record, scene)
            changed[wall] = tuple(zones)
            made.setdefault(wall, {})[key] = found
    if not made:
        return scheme, made
    moved = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"surface_zones_by_wall": changed})})
    try:
        return Scheme.model_validate(moved.model_dump(mode="json")), made
    except ValidationError as exc:
        raise OpeningTreatmentError("換了門窗處置之後方案過不了檢查") from exc
