"""挑材料頁那張房間圖要的資料（老闆 11-29「為什麼不是直接出房間模型點、auto1 auto2 誰知道是哪一面」）。

圖跟「這間房貼什麼」同一套畫法與號碼：號碼與位置名在瀏覽器照 ``zone_names.js`` 的 ``nameZones`` 算（兩頁同一支），
這裡只把它要的原料排好——房間尺寸、牆名、切區容差與自動補格的前綴、喇叭與主位、每一區的框與材料庫那一筆
（門、窗、地毯靠它認），再加上這一跑每一區的做法、准用材料、背後換上去的那一筆、最深。

這一支只排資料，不判限制、不改存檔；深度的值照開跑計畫（``SearchPlan.max_depths`` 已扣掉背後）與設計設定的背後那一筆。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from aosr.config.material_gradient import NONE_TARGET, is_fixed_target
from aosr.gradient.depth_fit import depth_assembly
from aosr.gui.gradient_plan import SearchPlan, zone_of
from aosr.gui.material_names import material_name, plain_words, registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.reference_only import reference_only
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_edit import EDGE_MERGE_TOL
from aosr.gui.zone_construction import ComparisonWalls, OriginalProblem, different_from_original
from aosr.gui.zone_limits import backing_depth_m, depth_cap
from aosr.materials.construction_models import Assembly, Layer, MountedOnWall, SurfaceMaterial, layer_depth_m
from aosr.materials.library import LibraryEntry
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.zone_fill import FILL_PREFIX, wall_size_m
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


_FACINGS = {"perforated": "孔板", "micro_perforated": "微孔板", "slotted": "縫板"}


def _layer_json(layer: Layer) -> dict[str, object]:
    """右欄剖面圖一層：種類（畫法）、一兩個字的名字、厚度（公尺；布與沒填板厚的板當 0，畫成一條線）。"""
    if layer.kind == "porous":
        return {"kind": "porous", "word": "泡棉" if layer.material_class == "foam" else "棉", "m": layer.thickness_m}
    if layer.kind == "air":
        return {"kind": "air", "word": "空腔", "m": layer.thickness_m}
    if layer.kind == "board" or layer.kind == "fabric":
        return {"kind": "sheet", "word": "板" if layer.kind == "board" else "布", "m": layer_depth_m(layer)}
    return {"kind": "facing", "word": _FACINGS[layer.kind], "m": layer.thickness_m}


def section_layers(material: SurfaceMaterial | None) -> list[dict[str, object]] | None:
    """貼上去的那幾層（房間側 → 牆體側）：貼在原牆上的是貼上去那幾層；多層構造是它自己、實測表是它的底構造
    （量總深同一份，``depth_assembly``）；固定阻抗看不出多深，回 None：畫不出剖面。"""
    layers = material.layers if isinstance(material, MountedOnWall) else getattr(depth_assembly(material), "layers", None)
    return None if layers is None else [_layer_json(layer) for layer in layers]


def _same_as_original(original: ComparisonWalls | OriginalProblem | None, scheme: Scheme, wall: str, zone: object) -> bool:
    """裸構造（沒貼東西的多層構造）跟指的原本那一份同一個位置一模一樣：是原牆，不是指定材料了東西
    （同「這間房貼什麼」的判法 ``different_from_original``；審查 #1374）。"""
    material = getattr(zone, "material", None)
    if original is None or not isinstance(material, Assembly):
        return False
    room = scheme.scene.room_m
    if isinstance(zone, RectangleZone):
        box = (zone.u_m[0], zone.u_m[1]), (zone.v_m[0], zone.v_m[1])
        key = zone.id
    else:
        width, height = wall_size_m(room, wall)
        box, key = ((0.0, width), (0.0, height)), "whole_wall"
    return different_from_original(original, room, wall, key, box, material, scheme.scene.plan).state == "original"


def _targets(plan: SearchPlan, surface: str, labels: Mapping[str, str]) -> tuple[list[str] | None, list[str]]:
    """准用材料的顯示名，和上限擋掉、放不下的那幾組（審查 #1374：沒寫清單時不能一律說「全部可調材料」）。
    沒寫清單又沒有逐組判決時准用是 None（全部可調材料都試，也試不貼）。"""
    targets = plan.allowed.get(surface)
    lines = plan.depth_targets.get(surface, ())
    blocked = [line.label for line in lines if not line.usable]
    if lines:
        # 計畫的准用清單已經拿掉家族涵蓋的成品（程式不另外試它）：照最後那份清單列，不照逐組判決全列（逐塊審主線第五步 Astra 5b 5-18）。
        usable = [line.label for line in lines if line.usable and (targets is None or line.target in targets)]
        return usable + (["不貼"] if targets is None or NONE_TARGET in targets else []), blocked
    if targets is None:
        return None, blocked
    words = []
    for target in targets:
        if target == NONE_TARGET:
            words.append("不貼")
        elif is_fixed_target(target):
            code = target.removeprefix("fixed:")
            words.append(labels.get(code, code))
        else:
            words.append(labels.get(target, target))
    return words, blocked


def _design_item(design: DesignSettings | None, wall: str, key: str,
                 entry: LibraryEntry | None) -> tuple[ZoneDesign | None, bool]:
    """這一區的設計設定，以及「記著這一塊是材料庫哪一筆直接取代牆面的（replaced_entry）、那一筆卻刪了」：
    刪了就認不出名字，但也不是原牆（逐塊審主線第五步 Astra 5b 5-19：修前畫成保留原牆）。"""
    item = design.zones.get(wall, {}).get(key) if design is not None else None
    return item, entry is None and item is not None and item.replaced_entry is not None


def zone_map(scheme: Scheme, design: DesignSettings | None, plan: SearchPlan, library: Sequence[LibraryEntry],
             builtin_ids: frozenset[str], labels: Mapping[str, str],
             original: ComparisonWalls | OriginalProblem | None = None) -> dict[str, object]:
    """一份方案的房間圖原料。``library`` 是內建＋使用者材料（認門窗、寫固定區的名字）；``labels`` 是代號 → 顯示名；
    ``original`` 是設計設定指的原本那一份的牆（認沒動過的裸構造；沒指是 None）。"""
    room = scheme.scene.room_m
    modes = dict(zip(plan.surfaces, plan.modes, strict=True))
    presets = dict(zip(plan.surfaces, plan.presets, strict=True))
    # (牆, 區) → 計畫的面片代號，照計畫實際的面片對回去，不從區代號猜（矩形區叫 whole_wall 時猜成整面牆名，#1224 補審再審）。
    named = {zone_of(surface): surface for surface in plan.surfaces}
    by_wall: dict[str, list[object]] = {wall: list(zones) for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items()}
    # 六面折成數字的舊方案沒有分區清單：每一面照計畫是整面一區（審查 #1374：不然圖上一區都沒有）。
    for surface in plan.surfaces:
        wall, key = zone_of(surface)
        if wall not in by_wall and key == "whole_wall":
            by_wall[wall] = [None]
    walls: dict[str, list[dict[str, object]]] = {}
    for wall, zones in by_wall.items():
        rows: list[dict[str, object]] = []
        for zone in zones:
            key = zone.id if isinstance(zone, RectangleZone) else "whole_wall"
            surface = named[(wall, key)]
            mode = modes[surface]
            material = getattr(zone, "material", None)
            entry = None if material is None else registered_entry(material, library)
            # 「指定」但其實沒貼東西（還是原本的牆）跟「這間房貼什麼」一樣畫成初始材質；門、窗、地毯也是原本就在的東西；
            # 跟原本那一份同一個位置一模一樣的裸構造也是原牆。
            item, gone = _design_item(design, wall, key, entry)
            pasted = isinstance(material, MountedOnWall) or (
                (gone or (entry is not None and _special(entry, builtin_ids) is None))
                and not _same_as_original(original, scheme, wall, zone))
            shown = "keep" if mode == "fixed" and not pasted else _MODE_SHOWN[mode]
            row: dict[str, object] = {"key": key, "mode": shown, "entry": _entry_json(entry, builtin_ids)}
            if isinstance(zone, RectangleZone):
                row.update(u_m=list(zone.u_m), v_m=list(zone.v_m))
            if mode == "search":
                row["allowed"], blocked = _targets(plan, surface, labels)
                if blocked:
                    row["blocked"] = blocked
                start = presets[surface]
                row["start"] = labels.get(start, start) if start else None
                if surface in plan.max_depths:
                    row["front_m"] = plan.max_depths[surface]
                backing = backing_depth_m(design, wall, key, material)
                if item is not None and item.backing_entry is not None:
                    row["backing"] = labels.get(item.backing_entry, item.backing_entry)
                    row["backing_m"] = backing or 0.0
                    row["backing_layers"] = section_layers(material)
                    # 剖面圖上那一筆的名字：鋼板直接貼棉那一類寫 VPR（老闆 11-29「底牆是 VPR 怎麼辦」），其他寫「背後」。
                    row["backing_short"] = "VPR" if reference_only(material) else "背後"
            elif shown == "fixed" and material is not None:
                row["words"] = material_name(material, library).shown() if gone else _fixed_words(material, entry, library)
                row["layers"] = section_layers(material)
                cap = depth_cap(design, wall, key)
                if cap is not None:
                    row["cap_m"] = cap.value_m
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
