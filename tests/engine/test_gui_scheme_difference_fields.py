"""遞迴檢查 Scheme 每個欄位；連動欄位逐名說明，不靠空清單保險冒充逐項比較。"""
from __future__ import annotations

from copy import deepcopy
import math
import re
from dataclasses import fields, is_dataclass
from typing import TypeAlias, cast, get_args, get_origin

from pydantic import BaseModel
import pytest

from aosr.gui.compare_view import SchemeChange, scheme_differences
from aosr.materials.library import builtin_entries
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._bonded_backing_cases import MELAMINE_BONDED, STEEL_2_5MM
from tests.engine._furniture_scheme_results import scheme_pair as scheme_pair
from tests.engine._speaker_setup_cases import setup


Json: TypeAlias = None | bool | str | int | float | list["Json"] | dict[str, "Json"]


# 固定側反射板（#2013）只做後端：兩份方案側板不同時，比較頁照後援列「其他設定（未逐項列出）」承接、不漏報；
# 逐項列出由軌道 C 第 3 棒（畫面）接手，那一棒要把下面 12 條豁免拿掉（指揮 2026-12-18 核准甲案）。
_SIDE_PANEL_PENDING = "#2013 只做後端；側板不同時比較頁列「其他設定（未逐項列出）」，逐項列出由軌道 C 第 3 棒接手並移除這條豁免。"

EXEMPTIONS = {
    "scene.surface_zones_by_wall[][].material.fill_rule": "Literal 只收第一版補值規則；實測格式考卷拒收其他值，預設值隨方案保存。",
    "scene.surface_zones_by_wall[][].material.base_assembly.kind": "底構造只收 Assembly；實測格式考卷拒收固定阻抗與巢狀實測表。",
    "scene.surface_zones_by_wall[][].material.wall.fill_rule": "原牆是實測表時同頂層實測表：Literal 只收第一版補值規則，預設值隨方案保存。",
    "scene.surface_zones_by_wall[][].material.wall.base_assembly.kind": "原牆是實測表時同頂層實測表：底構造只收 Assembly。",
    "schema_version": "Literal 固定版號，方案驗證器拒收其他值。",
    "scheme_id": "施工單明定排除方案代號；它不是方案設定。",
    "channel_group.channels[].role": "恰好兩個聲道且比較對引用角色，須連動修改。",
    "channel_group.channels[].speaker_id": "恰好兩支喇叭且不能未使用，須連動修改。",
    "channel_group.comparisons[].left_role": "比較對須引用存在的兩個聲道角色，須連動修改。",
    "channel_group.comparisons[].right_role": "比較對須引用存在的兩個聲道角色，須連動修改。",
    "receiver_set.points[].role": "唯一主位與至少一個周圍點不能單獨換角色，須連動修改。",
    "side_panels[].pair_id": _SIDE_PANEL_PENDING,
    "side_panels[].front_wall": _SIDE_PANEL_PENDING,
    "side_panels[].axis_m": _SIDE_PANEL_PENDING,
    "side_panels[].distance_from_front_wall_m": _SIDE_PANEL_PENDING,
    "side_panels[].offset_from_axis_m": _SIDE_PANEL_PENDING,
    "side_panels[].center_height_m": _SIDE_PANEL_PENDING,
    "side_panels[].width_m": _SIDE_PANEL_PENDING,
    "side_panels[].height_m": _SIDE_PANEL_PENDING,
    "side_panels[].thickness_m": _SIDE_PANEL_PENDING,
    "side_panels[].yaw_deg": _SIDE_PANEL_PENDING,
    "side_panels[].tilt_deg": _SIDE_PANEL_PENDING,
    "side_panels[].material": _SIDE_PANEL_PENDING,
    # 斜牆分區（#2026）的一區跟牆面分區的矩形同一型：材料那四格 Literal 同上；area 只收矩形，沒有方案改得到。
    "scene.plan.corner_zones[][].area": "斜牆分區只收矩形（Literal 固定 rectangle）；整面一種材質改給 corner_materials，兩種互換由 _corner_zone_fields 驗。",
    "scene.plan.corner_zones[][].material.fill_rule": "同牆面分區：Literal 只收第一版補值規則；實測格式考卷拒收其他值，預設值隨方案保存。",
    "scene.plan.corner_zones[][].material.base_assembly.kind": "同牆面分區：底構造只收 Assembly；實測格式考卷拒收固定阻抗與巢狀實測表。",
    "scene.plan.corner_zones[][].material.wall.fill_rule": "同牆面分區：原牆是實測表時 Literal 只收第一版補值規則，預設值隨方案保存。",
    "scene.plan.corner_zones[][].material.wall.base_assembly.kind": "同牆面分區：原牆是實測表時底構造只收 Assembly。",
}


def _compared(a: Scheme, b: Scheme) -> tuple[SchemeChange, ...]:
    """逐欄比較；順便核比較頁的簡要版（#2263）：每一條改動剛好落在一句裡，不漏、不重複，字裡沒有浮點尾巴。"""
    from aosr.gui.compare_brief import brief_changes

    rows, brief = scheme_differences(a, b), brief_changes(a, b, builtin_entries())
    assert sorted(path for item in brief for path in item.paths) == sorted(row.path for row in rows)
    assert not [item for item in brief if re.search(r"[0-9]\.[0-9]{7,}", item.text)]
    return rows


def _leaves(annotation: object, prefix: str = "") -> set[str]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return set().union(*(_leaves(field.annotation, f"{prefix}.{name}" if prefix else name)
                              for name, field in annotation.model_fields.items()))
    if isinstance(annotation, type) and is_dataclass(annotation):
        return {f"{prefix}.{field.name}" for field in fields(annotation)}
    args = get_args(annotation)
    child_prefix = prefix + ("[]" if get_origin(annotation) in (list, tuple, dict) else "")
    nested = set().union(*(_leaves(arg, child_prefix)
                           for arg in args)) if args else set()
    descendants = nested - {prefix, child_prefix}
    return descendants or {prefix}


def _child(value: Json, key: str | int) -> Json:
    if isinstance(value, dict) and isinstance(key, str):
        return value[key]
    if isinstance(value, list) and isinstance(key, int):
        return value[key]
    raise TypeError("考卷的欄位路徑與資料形狀不符")


def _change(document: dict[str, Json], path: tuple[str | int, ...], value: Json) -> Scheme:
    changed = deepcopy(document)
    cursor: Json = changed
    for key in path[:-1]:
        cursor = _child(cursor, key)
    key = path[-1]
    if isinstance(cursor, dict) and isinstance(key, str):
        cursor[key] = value
    elif isinstance(cursor, list) and isinstance(key, int):
        cursor[key] = value
    else:
        raise TypeError("考卷的欄位路徑與資料形狀不符")
    return Scheme.model_validate(changed)


def test_every_scheme_model_field_is_compared_or_has_named_reason(scheme_pair: tuple[SchemeResult, ...]) -> None:
    scheme = scheme_pair[1].scheme
    document = cast(dict[str, Json], scheme.model_dump(mode="json"))
    seen = set()
    cases: dict[str, tuple[tuple[str | int, ...], Json]] = {
        "purpose": (("purpose",), "other_purpose"),
        "source_model": (("source_model",), "omnidirectional"),
        "scene.sound_speed_m_s": (("scene", "sound_speed_m_s"), 344.0),
        "scene.density_kg_m3": (("scene", "density_kg_m3"), 1.3),
        "scene.reflection_order_k": (("scene", "reflection_order_k"), 4),
        "scene.low_frequency_axis": (("scene", "low_frequency_axis"), "verification_linear_1hz"),
        "scene.impedance_pa_s_per_m_by_wall": (("scene", "impedance_pa_s_per_m_by_wall", "x0"), 5000.0),
        "scene.scattering_by_wall": (("scene", "scattering_by_wall"), {wall: 0.2 for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}),
        "channel_group.feature_match_tolerance_hz": (("channel_group", "feature_match_tolerance_hz"), 2.0),
        "receiver_set.points[].receiver_id": (("receiver_set", "points", 1, "receiver_id"), "side-new"),
        "receiver_set.points[].position_m": (("receiver_set", "points", 1, "position_m"), [3.12, 4.0, 1.2]),
        "receiver_set.points[].importance": (("receiver_set", "points", 1, "importance"), 2.0),
        "receiver_set.points[].direction_relative_to_primary": (("receiver_set", "points", 1, "direction_relative_to_primary"), "right"),
        "furniture[].furniture_id": (("furniture", 0, "furniture_id"), "seat-new"),
        "furniture[].kind": (("furniture", 0, "kind"), "chair"),
        "furniture[].material": (("furniture", 0, "material"), "leather"),
    }
    for name, (path, value) in cases.items():
        changes = _compared(scheme, _change(document, path, value))
        assert changes and all(row.path != "other_settings" for row in changes), name
        seen.add(name)
    seen.update(_numeric_fields(scheme, document))
    seen.update(_cloud_fields(scheme))
    seen.update(_speaker_fields(scheme))
    seen.update(_surface_fields(scheme))
    seen.update(_rectangle_fields(scheme))
    seen.update(_plan_fields(document))
    seen.update(_corner_material_fields(document))
    seen.update(_corner_zone_fields(document))
    seen.update(_zone_scattering_fields())
    assert _leaves(Scheme) == seen | EXEMPTIONS.keys()
    assert all(EXEMPTIONS.values())


def _plan_fields(document: dict[str, Json]) -> set[str]:
    """房型（#1403）每一格各改一次，只出那一列；長方形對有平面時，各格那一邊寫長方形，不寫「未設定」。"""
    # 每格各一份字典：同一份掛在四個角，deepcopy 會保留共用，改一角就四角一起動。
    plan: Json = {"front_wall": "x0", **{part: {"front_inset_m": 0.0, "back_inset_m": 0.0} for part in ("left", "right")},
                  **{part: {"along_end_m": 0.0, "along_side_m": 0.0}
                     for part in ("front_left", "front_right", "back_left", "back_right")}}
    data = deepcopy(document)
    cast(dict[str, Json], data["scene"])["plan"] = plan
    original = Scheme.model_validate(data)
    names = {"front_wall"} | {f"{part}.{end}_inset_m" for part in ("left", "right") for end in ("front", "back")}
    names |= {f"{part}.along_{leg}_m" for part in ("front_left", "front_right", "back_left", "back_right")
              for leg in ("end", "side")}
    for name in names:
        value: Json = "y0" if name == "front_wall" else 0.6
        rows = _compared(original, _change(data, ("scene", "plan", *name.split(".")), value))
        assert {row.path for row in rows} == {f"scene.plan.{name}"}, name
        assert all("未設定" not in row.a_text + row.b_text for row in rows), name
    rows = _compared(Scheme.model_validate(document), original)
    assert {row.path for row in rows} == {f"scene.plan.{name}" for name in names}
    assert {row.a_text for row in rows} == {"長方形（不推不切）"}
    return {f"scene.plan.{name}" for name in names}


def _corner_material_fields(document: dict[str, Json]) -> set[str]:
    """斜牆自己的材質（#1403 第四刀 a2）：材料照整面一區那一格的同一句白話（``material_summary``）比，所以每一個材料欄位
    比不比得出來，跟 :func:`_surface_fields` 那一組同一個證明；這裡逐類各改一次證明接上了：一個角一列、散射另一列、
    沒給的那一邊寫「跟側牆一樣」。實測表斜牆不收（門口擋），那幾格沒有方案改得到。"""
    cut = {"along_end_m": 0.8, "along_side_m": 0.8}
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan: dict[str, Json] = {"front_wall": "x0", **{part: {"front_inset_m": 0.0, "back_inset_m": 0.0} for part in ("left", "right")},
                             "front_left": dict(zero), "front_right": dict(zero), "back_left": dict(cut), "back_right": dict(cut)}
    board: Json = {"kind": "assembly", "layers": [{"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
                                                  {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}
    data = deepcopy(document)
    cast(dict[str, Json], data["scene"])["plan"] = plan
    bare = Scheme.model_validate(data)
    corner = ("scene", "plan", "corner_materials")
    one = _change(data, corner, {"back_left": {"material": board}})
    one_document = cast(dict[str, Json], one.model_dump(mode="json"))
    left = "scene.plan.corner_materials.back_left"
    rows = _compared(bare, one)
    assert [(row.path, row.a_text) for row in rows] == [(f"{left}.material", "跟側牆一樣")]
    cases: tuple[tuple[tuple[str | int, ...], Json, set[str]], ...] = (
        ((*corner, "back_left", "material", "layers", 1, "thickness_m"), 0.2, {f"{left}.material"}),
        ((*corner, "back_left", "material", "layers", 0), {"kind": "air", "thickness_m": 0.1}, {f"{left}.material"}),
        ((*corner, "back_left", "material"), {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}, {f"{left}.material"}),
        ((*corner, "back_left", "scattering"), {"value": 0.3, "source": "考卷"}, {f"{left}.scattering"}),
        ((*corner, "back_right"), {"material": board}, {"scene.plan.corner_materials.back_right.material"}),
    )
    for path, value, expected in cases:
        rows = _compared(one, _change(one_document, path, value))
        assert {row.path for row in rows} == expected, path
        assert all(row.a_text != row.b_text and "未設定" not in row.a_text + row.b_text for row in rows), path
    banded = _change(one_document, (*corner, "back_left", "scattering"),
                     {"bands": [{"frequency_hz": 500.0, "value": 0.2}, {"frequency_hz": 2000.0, "value": 0.6}], "source": "考卷"})
    moved = _change(cast(dict[str, Json], banded.model_dump(mode="json")),
                    (*corner, "back_left", "scattering", "bands", 1, "frequency_hz"), 4000.0)
    assert {row.path for row in _compared(banded, moved)} == {f"{left}.scattering"}
    return {leaf for leaf in _leaves(Scheme) if leaf.startswith("scene.plan.corner_materials[].")}


def _corner_zone_fields(document: dict[str, Json]) -> set[str]:
    """斜牆分區（#2026）比法同牆面分區：一區一列（位置與材料，整區模型比、不是比印出來的字），散射另一列，只列改到的那幾區；
    材料每一格比不比得出來，跟 :func:`_corner_material_fields` 同一個理由，這裡逐類各改一次證明接上了。
    一邊沒有那一區時照實寫：跟側牆一樣、整面一種材質、沒有這一區、沒帶散射；整面材質那一列在分區那一邊寫「分區（見各區）」。"""
    from tests.engine.test_measured_impedance import measured

    width = math.hypot(0.8, 0.8)
    height = cast(float, cast(dict[str, Json], cast(dict[str, Json], document["scene"])["room_m"])["Lz"])
    cut: dict[str, Json] = {"along_end_m": 0.8, "along_side_m": 0.8}
    zero: dict[str, Json] = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan: dict[str, Json] = {"front_wall": "x0", **{part: {"front_inset_m": 0.0, "back_inset_m": 0.0} for part in ("left", "right")},
                             "front_left": dict(zero), "front_right": dict(zero), "back_left": dict(cut), "back_right": dict(cut)}
    board: Json = {"kind": "assembly", "layers": [{"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
                                                  {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}
    constant: Json = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}

    def two(axis: str, at: float) -> Json:
        """兩區：沿 u 或 v 在 ``at`` 切一刀（另一軸給整段），a 區板、b 區固定阻抗。"""
        u, v = (0.0, width), (0.0, height)
        cells = [((0.0, at), v), ((at, width), v)] if axis == "u" else [(u, (0.0, at)), (u, (at, height))]
        return [{"area": "rectangle", "id": name, "u_m": [us[0], us[1]], "v_m": [vs[0], vs[1]], "material": material}
                for name, (us, vs), material in zip(("a", "b"), cells, (board, constant), strict=True)]

    data = deepcopy(document)
    cast(dict[str, Json], data["scene"])["plan"] = plan
    bare = Scheme.model_validate(data)
    zones = ("scene", "plan", "corner_zones")
    split = _change(data, zones, {"back_left": two("u", width / 2)})
    left = "scene.plan.corner_zones.back_left"
    # 一邊沒分區：分區那幾列在另一邊寫「跟側牆一樣」（那一角沒有自己的材質）。
    rows = _compared(bare, split)
    assert [(row.path, row.a_text) for row in rows] == [(f"{left}.a", "跟側牆一樣"), (f"{left}.b", "跟側牆一樣")]
    # 整面一種材質（corner_materials）對分區（area 能換的另一種）：整面那一列寫「分區（見各區）」，分區那幾列寫「整面一種材質」。
    whole = _change(data, ("scene", "plan", "corner_materials"), {"back_left": {"material": board}})
    for one, other, ours, theirs in ((whole, split, "a_text", "b_text"), (split, whole, "b_text", "a_text")):
        rows_by_path = {row.path: row for row in _compared(one, other)}
        assert set(rows_by_path) == {"scene.plan.corner_materials.back_left.material", f"{left}.a", f"{left}.b"}
        assert getattr(rows_by_path["scene.plan.corner_materials.back_left.material"], theirs) == "分區（見各區）"
        assert {getattr(rows_by_path[f"{left}.{zone}"], ours) for zone in ("a", "b")} == {"整面一種材質"}
    vertical = _change(data, zones, {"back_left": two("v", 1.0)})
    cases: tuple[tuple[Scheme, tuple[str | int, ...], Json, set[str]], ...] = (
        (split, (*zones, "back_left", 1, "id"), "renamed", {f"{left}.b", f"{left}.renamed"}),
        (split, (*zones, "back_left"), two("u", width * 0.4), {f"{left}.a", f"{left}.b"}),
        (vertical, (*zones, "back_left"), two("v", 1.2), {f"{left}.a", f"{left}.b"}),
        (split, (*zones, "back_left", 0, "material", "layers", 1, "thickness_m"), 0.2, {f"{left}.a"}),
        (split, (*zones, "back_left", 0, "material", "layers", 0), {"kind": "air", "thickness_m": 0.1}, {f"{left}.a"}),
        (split, (*zones, "back_left", 0, "material"), constant, {f"{left}.a"}),
        (split, (*zones, "back_left", 1, "material", "impedance_pa_s_m"), 1300.0, {f"{left}.b"}),
        (split, (*zones, "back_left", 0, "material"), cast(Json, measured()), {f"{left}.a"}),
        (split, (*zones, "back_left", 0, "scattering"), {"value": 0.3, "source": "考卷"}, {f"{left}.a.scattering"}),
        (split, (*zones, "back_right"), two("u", width / 2),
         {"scene.plan.corner_zones.back_right.a", "scene.plan.corner_zones.back_right.b"}),
    )
    for start, path, value, expected in cases:
        changed = _change(cast(dict[str, Json], start.model_dump(mode="json")), path, value)
        for one, other in ((start, changed), (changed, start)):
            rows = _compared(one, other)
            assert {row.path for row in rows} == expected, path
            assert all(row.a_text != row.b_text and "未設定" not in row.a_text + row.b_text for row in rows), path
    _corner_zone_scattering(split, f"{left}.a.scattering")
    return {leaf for leaf in _leaves(Scheme) if leaf.startswith("scene.plan.corner_zones[][].")} - EXEMPTIONS.keys()


def _corner_zone_scattering(split: Scheme, row_path: str) -> None:
    """斜牆分區的散射（#2026，接 :func:`_corner_zone_fields`）：後左斜牆 a 區沒帶散射的那一邊寫「沒帶（照側牆）」；
    散射的數、出處、逐頻帶每一格各改一次，只出那一區的散射一列，兩邊的字看得出不同。"""
    document = cast(dict[str, Json], split.model_dump(mode="json"))
    cell: tuple[str | int, ...] = ("scene", "plan", "corner_zones", "back_left", 0, "scattering")
    one = _change(document, cell, {"value": 0.3, "source": "考卷"})
    assert [(row.path, row.a_text) for row in _compared(split, one)] == [(row_path, "沒帶（照側牆）")]
    banded = _change(document, cell, {"bands": [{"frequency_hz": 500.0, "value": 0.2},
                                                {"frequency_hz": 2000.0, "value": 0.6}], "source": "考卷"})
    one_document = cast(dict[str, Json], one.model_dump(mode="json"))
    banded_document = cast(dict[str, Json], banded.model_dump(mode="json"))
    for start, start_document, path, value in ((one, one_document, (*cell, "value"), 0.4),
                                               (one, one_document, (*cell, "source"), "考卷二"),
                                               (banded, banded_document, (*cell, "bands", 1, "value"), 0.7),
                                               (banded, banded_document, (*cell, "bands", 1, "frequency_hz"), 4000.0)):
        rows = _compared(start, _change(start_document, path, value))
        assert [row.path for row in rows] == [row_path], path
        assert rows[0].a_text != rows[0].b_text, path


def _rectangle_fields(scheme: Scheme) -> set[str]:
    """矩形的面積種類、代號、兩軸都要比得出來（#1083）：改的是最後一區（不是第一區），
    比較一區一列、只列改到的那幾區；最後一區換材料只出那一列。"""
    from tests.engine._surface_zone_cases import NEW, rectangle_document, rectangle_scene, zone_document

    base = Scheme.model_validate(rectangle_document() | {"scene": rectangle_scene(only_wall="x0")})
    for field in ("area", "id", "u_m", "v_m", "material"):
        scene = rectangle_scene(only_wall="x0")
        zones = cast(dict[str, list[dict[str, object]]], scene[NEW])
        if field == "id":
            zones["x0"][-1]["id"] = "renamed"
        elif field == "material":
            cast(dict[str, object], zones["x0"][-1]["material"])["impedance_pa_s_m"] = 1234.5
        elif field in ("u_m", "v_m"):
            midpoint = 2.0 if field == "u_m" else 1.5
            for zone in zones["x0"]:
                zone[field] = [1.0 if edge == midpoint else edge for edge in cast(list[float], zone[field])]
        changed = (Scheme.model_validate(zone_document()) if field == "area"
                   else Scheme.model_validate(rectangle_document() | {"scene": scene}))
        expected = {"area": {"x0", "x0.r0_c0", "x0.r0_c1", "x0.r1_c0", "x0.r1_c1"}, "id": {"x0.r1_c1", "x0.renamed"},
                    "u_m": {"x0.r0_c0", "x0.r0_c1", "x0.r1_c0", "x0.r1_c1"},
                    "v_m": {"x0.r0_c0", "x0.r0_c1", "x0.r1_c0", "x0.r1_c1"}, "material": {"x0.r1_c1"}}[field]
        for left, right in ((base, changed), (changed, base)):
            changes = _compared(left, right)
            assert {row.path for row in changes} == {f"scene.{NEW}.{key}" for key in expected}, field
            assert all(row.material and row.a_text != row.b_text and "未設定" not in row.a_text + row.b_text
                       for row in changes), field
    return {f"scene.{NEW}[][].{field}" for field in ("area", "id", "u_m", "v_m")}


def _zone_scattering_fields() -> set[str]:
    """分區材料帶的散射係數（#1400）：數、出處、逐頻帶每一格各改一次，只出那一區的散射一列；
    帶與不帶也比得出來，材料那一格不跟著多一列（整面與矩形各試一次）。"""
    from tests.engine._surface_zone_cases import NEW, rectangle_document, rectangle_scene

    document = cast(dict[str, Json], rectangle_document() | {"scene": rectangle_scene(only_wall="x0")})
    bands: Json = [{"frequency_hz": 500.0, "value": 0.2}, {"frequency_hz": 2000.0, "value": 0.6}]
    for zone, key in ((("ceiling", 0), "ceiling"), (("x0", -1), "x0.r1_c1")):
        cell = ("scene", NEW, *zone, "scattering")
        plain = Scheme.model_validate(document)
        one = _change(document, cell, {"value": 0.3, "source": "考卷"})
        banded = _change(document, cell, {"bands": bands, "source": "考卷"})
        cases = ((plain, one), (one, _change(cast(dict[str, Json], one.model_dump(mode="json")), (*cell, "value"), 0.4)),
                 (one, _change(cast(dict[str, Json], one.model_dump(mode="json")), (*cell, "source"), "考卷二")),
                 (banded, _change(cast(dict[str, Json], banded.model_dump(mode="json")), (*cell, "bands", 1, "value"), 0.7)),
                 (banded, _change(cast(dict[str, Json], banded.model_dump(mode="json")),
                                  (*cell, "bands", 1, "frequency_hz"), 4000.0)))
        for left, right in cases:
            rows = _compared(left, right)
            assert [row.path for row in rows] == [f"scene.zone_scattering.{key}"], (key, rows)
            assert rows[0].a_text != rows[0].b_text
        assert "沒帶" in _compared(plain, one)[0].a_text
    return {f"scene.{NEW}[][].scattering.{name}" for name in ("value", "source", "bands[].frequency_hz", "bands[].value")}


def _speaker_fields(scheme: Scheme) -> set[str]:
    document = cast(dict[str, Json], scheme.model_dump(mode="json") | {"speaker_setup": setup()})
    original = Scheme.model_validate(document)
    cases: dict[str, Json] = {"kind": "floorstanding", "mount": "desk", "representative": False,
                              "cabinet.width_m": 0.22, "cabinet.depth_m": 0.29, "cabinet.height_m": 0.36,
                              "cabinet.acoustic_center_behind_front_m": 0.01,
                              "cabinet.acoustic_center_above_bottom_m": 0.21}
    for name, value in cases.items():
        if name in ("kind", "mount"):
            # 類型與擺法須連動；桌面還要一張桌子。逐名證明各欄位有自己的差異列。
            changed = cast(dict[str, Json], scheme.model_dump(mode="json") |
                           {"speaker_setup": setup("floorstanding", "floor")})
            if name == "mount":
                changed = cast(dict[str, Json], scheme.model_dump(mode="json") |
                               {"speaker_setup": setup("bookshelf", "desk")})
                changed["furniture"] = [cast(Json, {"furniture_id": "table", "kind": "desk", "material": "wood",
                    "width_m": 1.0, "depth_m": 0.5, "height_m": 0.03,
                    "placement": {"forward_m": 1.0, "left_m": 0.0, "bottom_height_m": 0.7, "yaw_deg": 0}})]
            other = Scheme.model_validate(changed)
        else:
            other = _change(document, ("speaker_setup", *name.split(".")), value)
        rows = {row.path: row for row in _compared(original, other)}
        assert f"speaker_setup.{name}" in rows
        assert "other_settings" not in rows
    return {f"speaker_setup.{name}" for name in cases}


def _numeric_fields(scheme: Scheme, document: dict[str, Json]) -> set[str]:
    paths: list[tuple[str, tuple[str | int, ...]]] = [(f"scene.room_m.{axis}", ("scene", "room_m", axis)) for axis in ("Lx", "Ly", "Lz")]
    paths += [(f"speakers[].{axis}", ("speakers", "left", axis)) for axis in ("x", "y", "z")]
    paths += [(f"furniture[].{field}", ("furniture", 0, field)) for field in ("width_m", "depth_m", "height_m")]
    paths += [(f"furniture[].placement.{field}", ("furniture", 0, "placement", field))
              for field in ("forward_m", "left_m", "bottom_height_m", "yaw_deg")]
    for name, path in paths:
        value: Json = document
        for key in path:
            value = _child(value, key)
        assert isinstance(value, float | int)
        changed = _change(document, path, value + (90 if path[-1] == "yaw_deg" else 0.01))
        changes = _compared(scheme, changed)
        assert changes and all(row.path != "other_settings" for row in changes), name
    return {name for name, _ in paths}


def _cloud_fields(scheme: Scheme) -> set[str]:
    document = cast(dict[str, Json], scheme.model_dump(mode="json"))
    item = _child(_child(document, "furniture"), 0)
    assert isinstance(item, dict)
    item.update(kind="ceiling_cloud", material="wood", placement={"bottom_center_m": [2.0, 3.0, 2.0], "yaw_deg": 0})
    cloud = Scheme.model_validate(document)
    cases: tuple[tuple[str, Json], ...] = (("bottom_center_m", [2.1, 3.0, 2.0]), ("yaw_deg", 90), ("tilt_deg", 8.0))
    for field, value in cases:
        changes = _compared(cloud, _change(document, ("furniture", 0, "placement", field), value))
        assert {row.path for row in changes} == {f"furniture.seat.placement.{field}"}
    # 水平那份存檔沒有 tilt_deg 這一格，比較照樣列成 0 對 8，不寫「未設定」（#695）。
    tilt, = _compared(cloud, _change(document, ("furniture", 0, "placement", "tilt_deg"), 8.0))
    assert "未設定" not in tilt.a_text + tilt.b_text
    return {"furniture[].placement.bottom_center_m", "furniture[].placement.yaw_deg", "furniture[].placement.tilt_deg"}


def _surface_fields(scheme: Scheme) -> set[str]:
    from tests.engine._surface_zone_cases import NEW, OLD, zone_scene

    document = cast(dict[str, Json], scheme.model_dump(mode="json"))
    scene = cast(dict[str, Json], document["scene"])
    scene.pop(OLD)
    scene[NEW] = cast(Json, zone_scene(mixed=True)[NEW])
    original = Scheme.model_validate(document)
    cases: dict[str, tuple[tuple[str | int, ...], Json]] = {
        "backing": (("floor", 0, "material", "backing"), "air"),
        "layers[].thickness_m": (("floor", 0, "material", "layers", 1, "thickness_m"), 0.2),
        "layers[].surface_mass_kg_m2": (("floor", 0, "material", "layers", 0, "surface_mass_kg_m2"), 0.3),
        "layers[].resistance_pa_s_m": (("floor", 0, "material", "layers", 0, "resistance_pa_s_m"), 90.0),
        "impedance_pa_s_m": (("ceiling", 0, "material", "impedance_pa_s_m"), 2000.0),
        "kind": (("floor", 0, "material"), {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}),
        "layers[].kind": (("floor", 0, "material", "layers", 0), {"kind": "air", "thickness_m": 0.1}),
    }
    for name, (path, value) in cases.items():
        changes = _compared(original, _change(document, ("scene", NEW, *path), value))
        assert changes and all(row.path != "other_settings" for row in changes), name
    porous: Json = {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 10000.0,
                    "model": "wilson_2015", "material_class": "fibrous", "porosity": 0.98, "tortuosity": 1.1}
    porous_scheme = _change(document, ("scene", NEW, "floor", 0, "material", "layers", 0), porous)
    porous_document = cast(dict[str, Json], porous_scheme.model_dump(mode="json"))
    parameters: dict[str, Json] = {"flow_resistivity_pa_s_m2": 12000.0, "material_class": "foam",
                                  "porosity": 0.97, "tortuosity": 1.2}
    for name, value in parameters.items():
        changed = _change(porous_document, ("scene", NEW, "floor", 0, "material", "layers", 0, name), value)
        assert {row.path for row in _compared(porous_scheme, changed)} == {f"scene.{NEW}.floor"}
    miki: Json = {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 10000.0,
                  "model": "miki", "material_class": "fibrous"}
    changed = _change(porous_document, ("scene", NEW, "floor", 0, "material", "layers", 0), miki)
    assert {row.path for row in _compared(porous_scheme, changed)} == {f"scene.{NEW}.floor"}
    names = set(cases) | {f"layers[].{name}" for name in parameters} | {"layers[].model"}
    names |= {f"layers[].{name}" for name in _facing_fields(document, ("scene", NEW, "floor", 0, "material", "layers"))}
    return {f"scene.{NEW}[][].material.{name}" for name in names} | _measured_surface_fields(document) | _mounted_surface_fields(document)


# 布、微孔、一般圓孔（長方格＋背面貼布）、長縫與多孔流阻來源：起點層與要逐一改的欄位。
_FACINGS: tuple[tuple[dict[str, Json], dict[str, Json]], ...] = (
    ({"kind": "fabric", "surface_mass_kg_m2": .1, "flow_resistance_pa_s_m": 200.}, {"flow_resistance_pa_s_m": 300.}),
    ({"kind": "perforated", "thickness_m": .0125, "hole_diameter_m": .008, "hole_spacing_m": .018,
      "hole_pattern": "rectangular", "hole_spacing_2_m": .02, "backing_fabric_surface_mass_kg_m2": .063,
      "backing_fabric_flow_resistance_pa_s_m": 236.},
     {"hole_diameter_m": .009, "hole_spacing_m": .019, "hole_spacing_2_m": .021,
      "backing_fabric_surface_mass_kg_m2": .07, "backing_fabric_flow_resistance_pa_s_m": 250.}),
    ({"kind": "micro_perforated", "thickness_m": .0005, "hole_diameter_m": .0005, "hole_spacing_m": .005,
      "hole_pattern": "square"}, {"hole_pattern": "staggered_60"}),
    ({"kind": "micro_perforated", "thickness_m": .0005, "hole_diameter_m": .0005, "open_area": .01}, {"open_area": .02}),
    ({"kind": "slotted", "thickness_m": .0125, "slot_width_m": .006, "slot_spacing_m": .03},
     {"slot_width_m": .007, "slot_spacing_m": .032}),
    ({"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 19100., "material_class": "fibrous"},
     {"flow_resistivity_source": "density_table"}),
)


def _facing_fields(document: dict[str, Json], layers: tuple[str | int, ...]) -> set[str]:
    """第一層換成各新面層，每一格各改一次，證明差異表逐欄看得到、不落進其他設定。"""
    from tests.engine._surface_zone_cases import NEW

    names: set[str] = set()
    for start, changes in _FACINGS:
        original = _change(document, (*layers, 0), start)
        data = cast(dict[str, Json], original.model_dump(mode="json"))
        for name, value in changes.items():
            rows = _compared(original, _change(data, (*layers, 0, name), value))
            assert {row.path for row in rows} == {f"scene.{NEW}.floor"}, name
            names.add(name)
    # #1171 黏住鋼板的背襯：位置規則要它最後一層、緊接薄板，所以整串換成「鋼板＋黏住的背襯」再逐格改。
    original = _change(document, layers, cast(Json, [STEEL_2_5MM, MELAMINE_BONDED]))
    data = cast(dict[str, Json], original.model_dump(mode="json"))
    for name, value in {"frame_compression_modulus_pa": 60000., "frame_loss_factor": .1}.items():
        rows = _compared(original, _change(data, (*layers, 1, name), value))
        assert {row.path for row in rows} == {f"scene.{NEW}.floor"}, name
        names.add(name)
    return names


def _mounted_surface_fields(document: dict[str, Json]) -> set[str]:
    """貼在原牆上的構造（#990）：原牆（material.wall）的每一格各改一次——多層構造、固定阻抗與實測表三種原牆，
    多孔參數與各新面層同頂層構造那一套，實測表那一套同頂層實測表；新增層的欄位名跟頂層構造同一組葉子。"""
    from tests.engine._surface_zone_cases import NEW

    floor: tuple[str | int, ...] = ("scene", NEW, "floor", 0, "material")
    node: Json = cast(Json, document)
    for key in floor:
        node = cast(dict[str, Json], node)[key] if isinstance(key, str) else cast(list[Json], node)[key]
    assembly = cast(dict[str, Json], deepcopy(node))
    mounted: Json = {"kind": "mounted_on_wall", "layers": assembly["layers"], "wall": cast(Json, assembly)}
    original = _change(document, floor, mounted)
    data = cast(dict[str, Json], original.model_dump(mode="json"))
    wall: tuple[str | int, ...] = (*floor, "wall")
    porous: Json = {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 10000.0,
                    "model": "wilson_2015", "material_class": "fibrous", "porosity": 0.98, "tortuosity": 1.1}
    cases: dict[str, tuple[tuple[str | int, ...], Json]] = {
        "backing": (("backing",), "air"),
        "layers[].thickness_m": (("layers", 1, "thickness_m"), 0.2),
        "layers[].surface_mass_kg_m2": (("layers", 0, "surface_mass_kg_m2"), 0.3),
        "layers[].resistance_pa_s_m": (("layers", 0, "resistance_pa_s_m"), 90.0),
        "kind": ((), {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}),
        "layers[].kind": (("layers", 0), {"kind": "air", "thickness_m": 0.1}),
    }
    for name, (path, value) in cases.items():
        rows = _compared(original, _change(data, (*wall, *path), value))
        assert {row.path for row in rows} == {f"scene.{NEW}.floor"}, name
    porous_scheme = _change(data, (*wall, "layers", 0), porous)
    porous_data = cast(dict[str, Json], porous_scheme.model_dump(mode="json"))
    parameters: dict[str, Json] = {"flow_resistivity_pa_s_m2": 12000.0, "material_class": "foam", "porosity": 0.97, "tortuosity": 1.2}
    for name, value in parameters.items():
        rows = _compared(porous_scheme, _change(porous_data, (*wall, "layers", 0, name), value))
        assert {row.path for row in rows} == {f"scene.{NEW}.floor"}, name
    miki: Json = {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 10000.0, "model": "miki", "material_class": "fibrous"}
    rows = _compared(porous_scheme, _change(porous_data, (*wall, "layers", 0), miki))
    assert {row.path for row in rows} == {f"scene.{NEW}.floor"}
    constant = _change(data, wall, {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0})
    rows = _compared(constant, _change(cast(dict[str, Json], constant.model_dump(mode="json")), (*wall, "impedance_pa_s_m"), 2100.0))
    assert {row.path for row in rows} == {f"scene.{NEW}.floor"}
    names = set(cases) | {f"layers[].{name}" for name in parameters} | {"impedance_pa_s_m", "layers[].model"}
    names |= {f"layers[].{name}" for name in _facing_fields(data, (*wall, "layers"))}
    measured = {name.removeprefix(f"scene.{NEW}[][].material.") for name in _measured_surface_fields(data, wall)}
    return {f"scene.{NEW}[][].material.wall.{name}" for name in names | measured}


def _measured_surface_fields(document: dict[str, Json],
                             prefix: tuple[str | int, ...] | None = None) -> set[str]:
    """實測表的每一格各改一次；prefix 給了就是那一格材料（貼在原牆上的構造的原牆），回的名字照頂層實測表寫。"""
    from tests.engine.test_measured_impedance import measured
    from tests.engine._surface_zone_cases import NEW
    measured_material = measured()
    base = cast(dict[str, object], measured_material['base_assembly'])
    layers = cast(list[dict[str, object]], base['layers'])
    layers.append({'kind': 'porous', 'thickness_m': .05, 'flow_resistivity_pa_s_m2': 19100.,
        'material_class': 'fibrous', 'model': 'wilson_2015', 'porosity': .98, 'tortuosity': 1.1})
    prefix = ('scene', NEW, 'floor', 0, 'material') if prefix is None else prefix
    original = _change(document, prefix, cast(Json, measured_material))
    data = cast(dict[str, Json], original.model_dump(mode='json'))
    cases: dict[str, tuple[tuple[str | int, ...], Json]] = {
        'source_and_conditions': (('source_and_conditions',), '另一支量測管'),
        'points[].frequency_hz': (('points', 0, 'frequency_hz'), 110.),
        'points[].real_pa_s_m': (('points', 0, 'real_pa_s_m'), 410.),
        'points[].imag_pa_s_m': (('points', 0, 'imag_pa_s_m'), -210.),
        'base_assembly.backing': (('base_assembly', 'backing'), 'air'),
        'base_assembly.layers[].kind': (('base_assembly', 'layers', 0), {'kind': 'air', 'thickness_m': .02}),
        'base_assembly.layers[].thickness_m': (('base_assembly', 'layers', 1, 'thickness_m'), .04),
        'base_assembly.layers[].surface_mass_kg_m2': (('base_assembly', 'layers', 0, 'surface_mass_kg_m2'), .2),
        'base_assembly.layers[].resistance_pa_s_m': (('base_assembly', 'layers', 0, 'resistance_pa_s_m'), 90.),
        'base_assembly.layers[].flow_resistivity_pa_s_m2': (('base_assembly', 'layers', 2, 'flow_resistivity_pa_s_m2'), 20000.),
        'base_assembly.layers[].material_class': (('base_assembly', 'layers', 2, 'material_class'), 'foam'),
        'base_assembly.layers[].porosity': (('base_assembly', 'layers', 2, 'porosity'), .97),
        'base_assembly.layers[].tortuosity': (('base_assembly', 'layers', 2, 'tortuosity'), 1.2),
        'base_assembly.layers[].model': (('base_assembly', 'layers', 2), {'kind': 'porous', 'model': 'miki',
            'thickness_m': .05, 'flow_resistivity_pa_s_m2': 19100., 'material_class': 'fibrous'}),
    }
    for name, (path, value) in cases.items():
        rows = _compared(original, _change(data, (*prefix, *path), value))
        assert {row.path for row in rows} == {f'scene.{NEW}.floor'}, name
    names = set(cases) | {f'base_assembly.layers[].{name}' for name in _facing_fields(data, (*prefix, 'base_assembly', 'layers'))}
    return {f'scene.{NEW}[][].material.{name}' for name in names}


def test_zone_scattering_that_differs_past_six_digits_still_shows_up() -> None:
    """審查 4a 16：同一區的散射係數只差在小數第 8 位（0.12345671 對 0.12345672），另外左喇叭挪 0.1 公尺：
    差異列要列出那一區的散射，而且兩邊印出來的字要看得出不同（不是兩格一樣的字）。"""
    from tests.engine._surface_zone_cases import NEW, rectangle_document, rectangle_scene

    document = cast(dict[str, Json], rectangle_document() | {"scene": rectangle_scene(only_wall="x0")})
    cell = ("scene", NEW, "ceiling", 0, "scattering")
    left = _change(document, cell, {"value": 0.12345671, "source": "考卷"})
    nudged = _change(cast(dict[str, Json], left.model_dump(mode="json")), (*cell, "value"), 0.12345672)
    right = _change(cast(dict[str, Json], nudged.model_dump(mode="json")), ("speakers", "left", "x"),
                    nudged.speakers["left"].x + 0.1)
    rows = {row.path: row for row in _compared(left, right)}
    assert set(rows) == {"scene.zone_scattering.ceiling", "speakers.left.x"}, rows
    assert rows["scene.zone_scattering.ceiling"].a_text != rows["scene.zone_scattering.ceiling"].b_text


def test_corner_scattering_that_differs_past_six_digits_still_shows_up() -> None:
    """審查 4a 16 同類（協調方 12-04 指定一起修）：斜牆自己的散射係數只差在小數第 8 位（0.12345671 對 0.12345672），
    另外左喇叭挪 0.1 公尺：差異列要列出那個角的散射，而且兩邊印出來的字要看得出不同。"""
    from tests.engine._surface_zone_cases import rectangle_document

    document = deepcopy(cast(dict[str, Json], rectangle_document()))
    cut: Json = {"along_end_m": 0.8, "along_side_m": 0.8}
    zero: Json = {"along_end_m": 0.0, "along_side_m": 0.0}
    cast(dict[str, Json], document["scene"])["plan"] = {
        "front_wall": "x0", **{part: {"front_inset_m": 0.0, "back_inset_m": 0.0} for part in ("left", "right")},
        "front_left": zero, "front_right": zero, "back_left": cut, "back_right": zero,
        "corner_materials": {"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0},
                                           "scattering": {"value": 0.12345671, "source": "考卷"}}}}
    left = Scheme.model_validate(document)
    cell = ("scene", "plan", "corner_materials", "back_left", "scattering", "value")
    nudged = _change(cast(dict[str, Json], left.model_dump(mode="json")), cell, 0.12345672)
    right = _change(cast(dict[str, Json], nudged.model_dump(mode="json")), ("speakers", "left", "x"),
                    nudged.speakers["left"].x + 0.1)
    path = "scene.plan.corner_materials.back_left.scattering"
    rows = {row.path: row for row in _compared(left, right)}
    assert set(rows) == {path, "speakers.left.x"}, rows
    assert rows[path].a_text != rows[path].b_text
