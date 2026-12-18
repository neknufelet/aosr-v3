"""家具材質與報告說明只讀當次存檔路徑表，不查現行材質登記簿。"""
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.physics.report_furniture import FurnitureRecord
from aosr.reporting.display import (
    FURNITURE_ESTIMATE_NOTE, FURNITURE_MATERIALS, FURNITURE_MATERIAL_NOTES, FURNITURE_WOOD_CLOUD_NOTE,
    FURNITURE_MODEL_TITLE, FURNITURE_REASON, FURNITURE_REFLECTION_NOTE, FURNITURE_TRANSMISSION_NOTE,
    FURNITURE_REVERBERATION_REPORT_NOTE, FURNITURE_FINITE_SIZE_NOTE, FURNITURE_DIRECTIVITY_NOTE,
    FURNITURE_MATERIAL_UNREADABLE_NOTE, SIDE_PANEL_ABSORPTION_NOTE, SIDE_PANEL_MATERIAL_NOTES, SIDE_PANEL_SECONDARY_NOTE,
    furniture_name, furniture_unknown_text,
)
from aosr.reporting.furniture_layout import furniture_boxes, side_panel_wall_clearances
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme, has_room_objects, side_panel_records


def furniture_rows(result: SchemeResult) -> tuple[tuple[str, str, str], ...]:
    """取主位的存檔路徑表材質；未知頻帶不可改查現在的登記簿。"""
    primary = result.scheme.receiver_set.primary.receiver_id
    table = next((pair.report.path_table for pair in result.pairs
                  if pair.receiver_id == primary and pair.report.path_table is not None), None)
    if not has_room_objects(result.scheme) or table is None:
        return ()
    items: dict[str, FurnitureRecord] = {item.furniture_id: item for item in result.scheme.furniture or ()}
    items.update({item.furniture_id: item for item in side_panel_records(result.scheme)})
    return tuple((furniture_name(items[row.furniture_id].kind, row.furniture_id),
                  _material_text(items[row.furniture_id].kind, row.material),
                  furniture_unknown_text(row.unknown_bands_hz)) for row in table.furniture_materials or ())


def _material_text(kind: str, material: str) -> str:
    text = f"{FURNITURE_MATERIALS[material]}；{FURNITURE_ESTIMATE_NOTE}"
    if material in FURNITURE_MATERIAL_NOTES:
        text += f"；{FURNITURE_MATERIAL_NOTES[material]}"
    if kind == "ceiling_cloud" and material == "wood":
        text += f"；{FURNITURE_WOOD_CLOUD_NOTE}"
    if kind == "side_panel":
        text += f"；{SIDE_PANEL_MATERIAL_NOTES[material]}"
    return text


def furniture_material_lines(result: SchemeResult) -> tuple[str, ...]:
    return tuple("；".join(value for value in row if value) for row in furniture_rows(result))


def side_panel_clearance_lines(scheme: Scheme) -> tuple[str, ...]:
    """每片側板離自己那一側側牆的淨距；聆聽軸偏離中線時兩片不同，照實列。

    非長方形房間另有別的牆（切角斜牆、前後牆）比側牆更近時，同一行補上離最近牆面的淨距，兩個數各自標明。"""
    if scheme.side_panels is None:
        return ()
    layout = furniture_boxes(scheme, contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    lines = []
    for row in side_panel_wall_clearances(scheme, layout):
        side = "左" if row.side == "left" else "右"
        line = f"側板 {row.furniture_id}（{side}片）離它那一側側牆淨距 {row.clearance_m:.3f} m"
        if row.nearest_wall == "nearest_plan_wall" and row.nearest_wall_m is not None:
            line += f"；離最近的牆面（含切角斜牆）淨距 {row.nearest_wall_m:.3f} m"
        lines.append(line)
    return tuple(lines)


def furniture_report_notes(result: SchemeResult | None, *, unreadable_first: bool = False,
                           side_panels: bool | None = None) -> tuple[str, ...]:
    """缺第一名結果時保留模型範圍，不以專案或現行登記簿猜材質。

    有固定側反射板（``side_panels`` 沒給就看結果方案）時另加 #701 二次互射未計入、只計正面吸音與兩片離牆淨距。"""
    materials = (furniture_material_lines(result) if result is not None else
                 (FURNITURE_MATERIAL_UNREADABLE_NOTE,) if unreadable_first else ())
    panels = side_panels if side_panels is not None else (result is not None and result.scheme.side_panels is not None)
    extra = ((SIDE_PANEL_SECONDARY_NOTE, SIDE_PANEL_ABSORPTION_NOTE,
              *(side_panel_clearance_lines(result.scheme) if result is not None else ())) if panels else ())
    return (FURNITURE_MODEL_TITLE, FURNITURE_REASON, FURNITURE_REFLECTION_NOTE, *materials,
            FURNITURE_FINITE_SIZE_NOTE, FURNITURE_DIRECTIVITY_NOTE,
            FURNITURE_TRANSMISSION_NOTE, FURNITURE_REVERBERATION_REPORT_NOTE, *extra)
