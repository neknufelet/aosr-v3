"""挑材料頁那張房間圖要的資料（老闆 11-29「為什麼不是直接出房間模型點、auto1 auto2 誰知道是哪一面」）。

圖跟「這間房貼什麼」同一套畫法與號碼：號碼與位置名在瀏覽器照 ``zone_names.js`` 的 ``nameZones`` 算（兩頁同一支），
這裡只把它要的原料排好——房間尺寸、牆名、切區容差與自動補格的前綴、喇叭與主位、每一區的框與材料庫那一筆
（門、窗、地毯靠它認），再加上這一跑每一區的做法、准用材料、背後換上去的那一筆、最深。

這一支只排資料，不判限制、不改存檔；深度的值照開跑計畫（``SearchPlan.max_depths`` 已扣掉背後）與設計設定的背後那一筆。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from aosr.config.material_gradient import NONE_TARGET, is_fixed_target
from aosr.gui.gradient_plan import SearchPlan, zone_of
from aosr.gui.material_names import material_name, plain_words, registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_edit import EDGE_MERGE_TOL
from aosr.gui.zone_limits import backing_depth_m
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.zone_fill import FILL_PREFIX
from aosr.reporting.display import listening_point_label, speaker_label
from aosr.reporting.scheme import Scheme

_MODE_SHOWN = {"search": "search", "fixed": "fixed", "keep_original": "keep"}


def _special(entry: LibraryEntry, builtin_ids: frozenset[str]) -> str | None:
    """門、窗、地毯（同 ``zone_names.js`` 的 ``zoneSpecialName``）；不是回 None。"""
    group = placement(entry, builtin=entry.id in builtin_ids).group
    if group == "door_window":
        return "門" if "門" in entry.label else "窗" if "窗" in entry.label else None
    return "地毯" if group == "floor" and "carpet" in entry.id else None


def _entry_json(entry: LibraryEntry | None, builtin_ids: frozenset[str]) -> dict[str, object] | None:
    """門、窗、地毯的認法要的三格（同 ``zone_names.js`` 的 ``zoneSpecialName``）。"""
    if entry is None:
        return None
    group = placement(entry, builtin=entry.id in builtin_ids).group
    return {"id": entry.id, "label": entry.label, "placement": {"group": group}}


def _fixed_words(material: SurfaceMaterial, entry: LibraryEntry | None, library: Sequence[LibraryEntry]) -> str:
    """指定的區貼了什麼：材料庫那一筆的名字；貼在原牆上的講貼上去的那幾層；都不是就是原本的牆（不印阻抗數字）。"""
    if isinstance(material, MountedOnWall):
        return plain_words(material, library) or material_name(material, library).shown()
    return entry.label if entry is not None else "原本的牆"


def _targets(plan: SearchPlan, surface: str, labels: Mapping[str, str]) -> list[str] | None:
    """准用材料的顯示名；沒寫清單是 None（全部可調材料都試，也試不貼）。"""
    targets = plan.allowed.get(surface)
    if targets is None:
        return None
    words = []
    for target in targets:
        if target == NONE_TARGET:
            words.append("不貼")
        elif is_fixed_target(target):
            code = target.removeprefix("fixed:")
            words.append(labels.get(code, code))
        else:
            words.append(labels.get(target, target))
    return words


def zone_map(scheme: Scheme, design: DesignSettings | None, plan: SearchPlan, library: Sequence[LibraryEntry],
             builtin_ids: frozenset[str], labels: Mapping[str, str]) -> dict[str, object]:
    """一份方案的房間圖原料。``library`` 是內建＋使用者材料（認門窗、寫固定區的名字）；``labels`` 是代號 → 顯示名。"""
    room = scheme.scene.room_m
    modes = dict(zip(plan.surfaces, plan.modes, strict=True))
    presets = dict(zip(plan.surfaces, plan.presets, strict=True))
    walls: dict[str, list[dict[str, object]]] = {}
    for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items():
        rows: list[dict[str, object]] = []
        for zone in zones:
            key = zone.id if isinstance(zone, RectangleZone) else "whole_wall"
            surface = next(item for item in plan.surfaces if zone_of(item) == (wall, key))
            mode = modes[surface]
            entry = registered_entry(zone.material, library)
            # 「指定」但其實沒貼東西（還是原本的牆）跟「這間房貼什麼」一樣畫成保留原樣；門、窗、地毯也是原本就在的東西。
            pasted = isinstance(zone.material, MountedOnWall) or (entry is not None and _special(entry, builtin_ids) is None)
            shown = "keep" if mode == "fixed" and not pasted else _MODE_SHOWN[mode]
            row: dict[str, object] = {"key": key, "mode": shown, "entry": _entry_json(entry, builtin_ids)}
            if isinstance(zone, RectangleZone):
                row.update(u_m=list(zone.u_m), v_m=list(zone.v_m))
            item = design.zones.get(wall, {}).get(key) if design is not None else None
            if mode == "search":
                row["allowed"] = _targets(plan, surface, labels)
                start = presets[surface]
                row["start"] = labels.get(start, start) if start else None
                if surface in plan.max_depths:
                    row["front_m"] = plan.max_depths[surface]
                backing = backing_depth_m(design, wall, key, zone.material)
                if item is not None and item.backing_entry is not None:
                    row["backing"] = labels.get(item.backing_entry, item.backing_entry)
                    row["backing_m"] = backing or 0.0
            elif shown == "fixed":
                row["words"] = _fixed_words(zone.material, entry, library)
            rows.append(row)
        walls[wall] = rows
    markers: list[dict[str, object]] = []
    roles = {channel.speaker_id: channel.role for channel in scheme.channel_group.channels}
    for speaker_id, point in scheme.speakers.items():
        name = speaker_label(roles.get(speaker_id, speaker_id))
        markers.append({"kind": "speaker", "name": name, "point": [point.x, point.y, point.z]})
    primary = scheme.receiver_set.primary
    markers.append({"kind": "seat", "name": listening_point_label(primary.receiver_id), "point": list(primary.position_m)})
    return {"room": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz}, "wall_names": wall_words(scheme),
            "tolerance_m": EDGE_MERGE_TOL, "fill_prefix": FILL_PREFIX, "markers": markers, "walls": walls}
