"""挑材料頁那張房間圖要的資料（老闆 11-29「為什麼不是直接出房間模型點、auto1 auto2 誰知道是哪一面」）。

圖跟「這間房貼什麼」同一套畫法、同一份分類與號碼（``tally``：每一區算哪一類、叫 A-1 還是 B-1，見 ``zone_tally``，#2088）；
切出來的斜牆也在圖上（``faces``）。位置名在瀏覽器照 ``zone_names.js`` 的 ``nameZones`` 算，這裡只把它要的原料排好——房間尺寸、
牆名、切區容差與自動補格的前綴、喇叭與主位、每一區的框與材料庫那一筆，再加上這一跑每一區的做法、准用材料、背後換上去的
那一筆、最深。

這一支只排資料，不判限制、不改存檔；深度的值照開跑計畫（``SearchPlan.max_depths`` 已扣掉背後）與設計設定的背後那一筆。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from pydantic import TypeAdapter

from aosr.config.material_gradient import NONE_TARGET, is_fixed_target, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.depth_fit import depth_assembly
from aosr.gui.gradient_plan import SearchPlan, library_depth_targets, zone_of
from aosr.gui.material_names import impedance_words, material_name, plain_words, registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.reference_only import reference_only
from aosr.gui.corner_zone_edit import corner_entries
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_block_names import FaceLabel, face_labels
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings
from aosr.gui.zone_edit import EDGE_MERGE_TOL
from aosr.gui.zone_construction import ComparisonWalls, OriginalProblem
from aosr.gui.zone_limits import backing_depth_m, depth_cap, zone_limits
from aosr.gui.zone_tally import Tally, zone_tally
from aosr.materials.construction_models import Layer, MountedOnWall, SurfaceMaterial, layer_depth_m
from aosr.materials.library import LibraryEntry
from aosr.physics.report_plan import corner_widths
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.physics.zone_fill import FILL_PREFIX
from aosr.reporting.display import listening_point_label, speaker_label
from aosr.reporting.scheme import Scheme

_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)


class _Zone(NamedTuple):
    """圖上一區：區代號、材料（六面折成數字的是 None）、矩形框（整面一區是 None）。"""

    key: str
    material: SurfaceMaterial | None
    box: RectangleZone | None


def _entry_json(entry: LibraryEntry | None, builtin_ids: frozenset[str]) -> dict[str, object] | None:
    """門、窗、地毯的認法要的三格（同 ``zone_names.js`` 的 ``zoneSpecialName``）。"""
    if entry is None:
        return None
    group = placement(entry, builtin=entry.id in builtin_ids).group
    return {"id": entry.id, "label": entry.label, "placement": {"group": group}}


def _fixed_words(material: SurfaceMaterial, entry: LibraryEntry | None, library: Sequence[LibraryEntry]) -> str:
    """指定的區貼了什麼：材料庫那一筆的名字；貼在原牆上的講貼上去的那幾層；換過、材料庫卻認不出是哪一筆的講材料本身。"""
    if entry is not None and not isinstance(material, MountedOnWall):
        return entry.label
    return plain_words(material, library) or material_name(material, library).shown()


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


# 圖上每一列的做法（``gradient.js`` 認這幾個字）：門窗在那裡併在初始材質，是不是門窗看 ``tally``。
_ROW_MODE = {"search": "search", "fixed": "fixed", "keep": "keep", "opening": "keep", "unknown": "unknown"}


def _tally(scheme: Scheme, document: Mapping[str, object], design: DesignSettings | None, library: Sequence[LibraryEntry],
           builtin_ids: frozenset[str], original: ComparisonWalls | OriginalProblem | None,
           faces: Mapping[str, FaceLabel]) -> Tally:
    """每一區算哪一類：跟「這間房貼什麼」那一頁同一支（``zone_tally``），聽同一把限制判決。"""
    targets = library_depth_targets(load_material_gradient_settings(config_path("material_gradient.toml")),
                                    [entry for entry in library if entry.id not in builtin_ids],
                                    read_original=None if original is None else lambda _: original)
    limits = zone_limits(document, None if design is None else design.model_dump(mode="json"), None, lambda: targets)
    return zone_tally(document, design, limits, targets.entries, faces)


def _faces_json(scheme: Scheme, faces: Mapping[str, FaceLabel]) -> list[dict[str, object]]:
    """畫圖要的每一面，照面字母排：字母、牆名；斜牆另帶寬（公尺）、畫面左右要不要翻、兩端各接哪一面（u=0 那一端在前）。"""
    plan = scheme.scene.plan
    widths = corner_widths(plan, scheme.scene.room_m) if plan is not None else {}
    found: list[dict[str, object]] = []
    for wall, face in faces.items():
        item: dict[str, object] = {"wall": wall, "letter": face["letter"], "name": face["name"]}
        if "beside" in face:
            item.update(width_m=widths[wall], flip_u=face["flip_u"], beside=list(face["beside"]))
        found.append(item)
    return found


def _zones_by_face(scheme: Scheme, document: Mapping[str, object], faces: Mapping[str, FaceLabel]) -> dict[str, list[_Zone]]:
    """每一面的每一區：（區代號、材料、矩形框）。六面折成數字的舊方案沒有分區清單，每一面是整面一區（審查 #1374：不然圖上
    一區都沒有），材料留空；沒切過的斜牆不是設計面片，照它自己的材質或跟著側牆（#2088：修前斜牆整個沒畫）。"""
    scene = scheme.scene
    by_wall: dict[str, Sequence[SurfaceZone]] = dict(scene.surface_zones_by_wall or {})
    for corner, cells in ((scene.plan.corner_zones if scene.plan is not None else None) or {}).items():
        by_wall[corner] = cells
    found = {wall: [_Zone(zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY, zone.material,
                          zone if isinstance(zone, RectangleZone) else None) for zone in zones] for wall, zones in by_wall.items()}
    for wall in faces:
        if wall not in found:
            whole = corner_entries(document, wall)[0]["material"] if wall in CORNER_WORDS else None
            found[wall] = [_Zone(WHOLE_WALL_KEY, None if whole is None else _MATERIAL.validate_python(whole), None)]
    return found


def zone_map(scheme: Scheme, design: DesignSettings | None, plan: SearchPlan, library: Sequence[LibraryEntry],
             builtin_ids: frozenset[str], labels: Mapping[str, str],
             original: ComparisonWalls | OriginalProblem | None = None) -> dict[str, object]:
    """一份方案的房間圖原料。``library`` 是內建＋使用者材料（認門窗、寫固定區的名字）；``labels`` 是代號 → 顯示名；
    ``original`` 是設計設定指的原本那一份的牆（認沒動過的裸構造；沒指是 None）。"""
    room = scheme.scene.room_m
    document = scheme.model_dump(mode="json")
    faces = face_labels(document, room)
    tally = _tally(scheme, document, design, library, builtin_ids, original, faces)
    presets = dict(zip(plan.surfaces, plan.presets, strict=True))
    # (牆, 區) → 計畫的面片代號，照計畫實際的面片對回去，不從區代號猜（矩形區叫 whole_wall 時猜成整面牆名，#1224 補審再審）。
    named = {zone_of(surface): surface for surface in plan.surfaces}
    walls: dict[str, list[dict[str, object]]] = {}
    for wall, zones in _zones_by_face(scheme, document, faces).items():
        rows: list[dict[str, object]] = []
        for key, material, box in zones:
            kind = tally[wall][key]["kind"]
            entry = None if material is None else registered_entry(material, library)
            row: dict[str, object] = {"key": key, "mode": _ROW_MODE[kind], "entry": _entry_json(entry, builtin_ids)}
            if box is not None:
                row.update(u_m=list(box.u_m), v_m=list(box.v_m))
            if kind == "search":
                surface = named[(wall, key)]
                row["allowed"], blocked = _targets(plan, surface, labels)
                if blocked:
                    row["blocked"] = blocked
                start = presets[surface]
                row["start"] = labels.get(start, start) if start else None
                if surface in plan.max_depths:
                    row["front_m"] = plan.max_depths[surface]
                item = design.zones.get(wall, {}).get(key) if design is not None else None
                if item is not None and item.backing_entry is not None:
                    row["backing"] = labels.get(item.backing_entry, item.backing_entry)
                    row["backing_m"] = backing_depth_m(design, wall, key, material) or 0.0
                    row["backing_layers"] = section_layers(material)
                    # 剖面圖上那一筆的名字：鋼板直接貼棉那一類寫 VPR（老闆 11-29「底牆是 VPR 怎麼辦」），其他寫「背後」。
                    row["backing_short"] = "VPR" if reference_only(material) else "背後"
            elif kind == "fixed" and material is None:
                # 六面折成數字的舊方案換過的那一面只剩一個阻抗值，照它寫，不留空。
                row["words"] = impedance_words((scheme.scene.impedance_pa_s_per_m_by_wall or {})[wall])
            elif kind == "fixed" and material is not None:
                row["words"] = _fixed_words(material, entry, library)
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
            "tolerance_m": EDGE_MERGE_TOL, "fill_prefix": FILL_PREFIX, "markers": markers, "walls": walls,
            "tally": tally, "faces": _faces_json(scheme, faces)}
