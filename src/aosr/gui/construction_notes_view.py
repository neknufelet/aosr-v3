"""結果頁「牆面材料計算提醒」那一段：逐對註記只顯示一次，牆、斜牆與層以白話標明（從 result_view 拆出來）。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from aosr.gui.measured_view import measured_note_text
from aosr.gui.wall_words import CORNER_WORDS, corner_zone_words, wall_words
from aosr.geometry.report_whole_walls import whole_wall_entries
from aosr.reporting.result import SchemeResult

if TYPE_CHECKING:
    from aosr.materials.construction_models import ConstructionNote
    from aosr.geometry.report_surfaces import SurfaceZone


def construction_notes(result: SchemeResult) -> tuple[str, ...]:
    """逐對註記只顯示一次；牆與層以白話標明，外推頻率來自保存的當次註記。

    非長方形房間斜牆自己給的材料記在角名下（#1403 第四刀 a2），照整面一種材料那樣列在六面後面。"""
    from aosr.physics.wall_surfaces import extrapolated_frequency_text, merge_construction_notes
    from aosr.geometry.plan_walls import CORNERS
    from aosr.geometry.shoebox import Wall
    from aosr.materials.construction_models import ConstructionNote

    merged: dict[str, tuple[ConstructionNote, ...]] = {}
    for pair in result.pairs:
        for wall_name, notes in (pair.report.construction_notes_by_wall or {}).items():
            merge_construction_notes(merged, wall_name, notes)
    lines = []
    zones = result.scheme.scene.surface_zones_by_wall or {}
    materials = whole_wall_entries(zones)
    # 牆名跟著方案走（#1134）：定得出前牆時叫前後左右。
    walls = wall_words(result.scheme)
    for wall in Wall.all():
        if wall.wall_name() in zones and wall.wall_name() not in materials:
            # 分區的牆：計算端把各區註記併成一面，分不出是哪一區的第幾層，照註記原文列、標「分區」。
            for note in merged.get(wall.wall_name(), ()):
                if note.code == "measured_table_model_fill":
                    text = _zoned_fill_text(note, zones[wall.wall_name()])
                else:
                    text = (f"{note.message.split('：', 1)[0]}：{extrapolated_frequency_text(note.frequencies_hz)} "
                            "超出材料模型原研究的量測範圍，仍以外推照算" if note.frequencies_hz else note.message)
                lines.append(f"{walls[wall.wall_name()]}（分區）{text}")
            continue
        lines.extend(_material_note_lines(walls[wall.wall_name()], materials.get(wall.wall_name()),
                                          merged.get(wall.wall_name(), ())))
    plan = result.scheme.scene.plan
    corners = {str(name): item for name, item in ((plan.corner_materials if plan is not None else None) or {}).items()}
    zoned = {str(name): cells for name, cells in ((plan.corner_zones if plan is not None else None) or {}).items()}
    for corner in CORNERS:
        if corner in merged:
            item = corners.get(corner)
            lines.extend(_material_note_lines(CORNER_WORDS[corner], item.material if item is not None else None,
                                              merged[corner]))
        # 斜牆分區（#2026 第三棒）：每一區的註記記在子圖層名「角名.區代號」下，照那一區自己的材料列。
        for zone in zoned.get(corner, ()):
            if f"{corner}.{zone.id}" in merged:
                lines.extend(_material_note_lines(corner_zone_words(corner, zone.id), zone.material, merged[f"{corner}.{zone.id}"]))
    return tuple(lines)


def _zoned_fill_text(note: ConstructionNote, zones: Sequence[SurfaceZone]) -> str:
    """分區的牆上實測表的表外補值（逐塊審主線第五步 Astra 5b 5-12）：不是模型外推，不說「超出原研究範圍」；
    這面牆每一份實測表的上下界都一樣才照它切成表下、表上兩段，對不齊（各區不同表）就逐點列，不跨過實測範圍連成一段。"""
    from aosr.physics.wall_surfaces import extrapolated_frequency_text
    from aosr.materials.construction_models import MeasuredImpedance, MountedOnWall

    tables = [zone.material.wall if isinstance(zone.material, MountedOnWall) else zone.material for zone in zones]
    bounds = {(table.points[0].frequency_hz, table.points[-1].frequency_hz)
              for table in tables if isinstance(table, MeasuredImpedance)}
    if len(bounds) == 1:
        return f"{note.message}；模型補值頻點 {extrapolated_frequency_text(note.frequencies_hz, table_bounds_hz=bounds.pop())}"
    return "模型補值：實測表外以底構造計算，頻點 " + "、".join(f"{frequency:g} Hz" for frequency in note.frequencies_hz)


def _material_note_lines(label: str, material: object, notes: tuple[ConstructionNote, ...]) -> list[str]:
    """一面整面一種材料（或沒給材料的構造牆）那幾行註記。"""
    from aosr.physics.wall_surfaces import extrapolated_frequency_text
    from aosr.materials.construction import wall_note_place
    from aosr.materials.construction_models import MeasuredImpedance, MountedOnWall

    lines = []
    table = material.wall if isinstance(material, MountedOnWall) else material
    for note in notes:
        if note.code == "measured_table_model_fill" and isinstance(table, MeasuredImpedance):
            bounds = table.points[0].frequency_hz, table.points[-1].frequency_hz
            frequencies = extrapolated_frequency_text(note.frequencies_hz, table_bounds_hz=bounds)
            lines.append(f"{label}：{note.message}；模型補值頻點 {frequencies}")
            continue
        if isinstance(material, MountedOnWall) and note.layer_index is not None:
            # 新增層與原牆同號註記各自一行：層編號接著往牆體側數，這裡寫回「原牆第 k 層」。
            place = wall_note_place(material, note.layer_index)
            text = (f"{extrapolated_frequency_text(note.frequencies_hz)} 超出材料模型原研究的量測範圍，仍以外推照算"
                    if note.frequencies_hz else note.message.removeprefix(f"{place}："))
            lines.append(f"{label}{place}：{measured_note_text(text)}")
            continue
        if note.frequencies_hz:
            text = f"{extrapolated_frequency_text(note.frequencies_hz)} 超出材料模型原研究的量測範圍，仍以外推照算"
        else:
            base = "底構造" if isinstance(material, MeasuredImpedance) else ""
            text = note.message.removeprefix(f"{base}第 {note.layer_index} 層：")
        base = "底構造" if isinstance(material, MeasuredImpedance) else ""
        if isinstance(material, MeasuredImpedance):
            text = measured_note_text(text)
        lines.append(f"{label}{base}第 {note.layer_index} 層：{text}")
    return lines
