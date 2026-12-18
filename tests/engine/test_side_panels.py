"""固定側反射板（#2013）：成對設定展開、本地面、平滑、盒對盒淨空、整對拒收、正面吸音、搜尋計數與 #701 揭露。

期望值都在考卷裡用另一套寫法手算（向量公式、面積公式、手定座標），不從展開器或驗證器倒推。
參考房 6×4×3、前牆 x0、聆聽者面向 −x、左手邊是 −y；喇叭 (1, 1.3)／(1, 2.5)、主位 (3.2, 1.9)，高都是 1.2。
"""
from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import (
    FurnitureBox, PanelFace, Vec3, box_gap_m, plane_bounce_point, point_inside_box, segment_blocked_by_box,
)
from aosr.geometry.furniture_kinds import FurnitureKind
from aosr.geometry.shoebox import Room
from aosr.physics.furniture_paths import Furniture, furniture_path_amplitude, single_bounce_furniture_paths
from aosr.physics.furniture_scene import furniture_absorption_area_m2
from aosr.physics.report_furniture import AbsoluteFurniture
from aosr.reporting.display import SIDE_PANEL_ABSORPTION_NOTE, SIDE_PANEL_SECONDARY_NOTE
from aosr.reporting.early_reflection_advisory import SIDE_PANEL_NOTICE, early_reflection_advisory
from aosr.reporting.furniture_display import furniture_report_notes
from aosr.reporting.furniture_layout import furniture_boxes, side_panel_wall_clearances
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme, absolute_furniture
from aosr.reporting.side_panels import SidePanelPair, expand_pair
from aosr.reporting.validation import SchemeValidationError, furniture_problems
from aosr.search import furniture_prefilter, layout
from aosr.search import run as search_run
from aosr.search.report import build_report, render_text
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore
from tests.engine import _search_run_cases
from tests.engine._furniture_cases import relative_item
from tests.engine._search_furniture_cases import FurnitureCompute, enqueue_hand_placements
from tests.engine._search_run_cases import ENGINE, RUN_DATE, make_store, rows, run
from tests.engine._search_store_cases import reference_project
from tests.engine._side_panel_cases import panel_document, panel_pair, panel_scheme, solved

ROOM = Room(6.0, 4.0, 3.0)
MARGIN = 1e-6
CONTACT_REL = furniture_contact_rel(default_precision_contracts_path())
FACING = {"x0": (-1.0, 0.0), "xL": (1.0, 0.0), "y0": (0.0, -1.0), "yL": (0.0, 1.0)}
PAIR_NOTE = "（側板左右成對，任一片放不下整對拒收）"
FREQUENCIES = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)
IMPEDANCE = (411.6 * 20.0,) * len(FREQUENCIES)
LEFT_SPEAKER: Vec3 = (1.0, 1.3, 1.2)
MAIN: Vec3 = (3.2, 1.9, 1.2)


def box_of(item: AbsoluteFurniture) -> FurnitureBox:
    return FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
                        bottom_center_m=item.bottom_center_m, yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg,
                        margin_m=MARGIN)


def expanded(**changes: object) -> tuple[FurnitureBox, FurnitureBox]:
    left, right = expand_pair(SidePanelPair.model_validate(panel_pair(**changes)), ROOM)
    return box_of(left), box_of(right)


def front(box: FurnitureBox) -> tuple[Vec3, Vec3]:
    face = next(face for face in box.faces if face.direction == PanelFace.FRONT)
    return face.center_m, face.normal


# ---- 展開：位置、鏡像與正負號 ----

@pytest.mark.parametrize("wall", ("x0", "xL", "y0", "yL"))
def test_pair_expands_into_mirrored_panels_with_signed_angles(wall: str) -> None:
    """抓：左右放反、右片沒鏡像、偏角正負號反了（正值要朝座位）、傾角往下，或板中心被當成盒底。"""
    fx, fy = FACING[wall]
    left_hand = (-fy, fx)
    along, lateral = (0, 1) if fx != 0.0 else (1, 0)
    axis = 1.9 if lateral == 1 else 3.0
    yaw, tilt, thickness = 15.0, 5.0, 0.05
    boxes = expanded(front_wall=wall, axis_m=axis, yaw_deg=yaw, tilt_deg=tilt)
    front_coordinate = 0.0 if wall.endswith("0") else (ROOM.Lx, ROOM.Ly)[along]
    for sign, box in zip((1.0, -1.0), boxes, strict=True):
        center = [0.0, 0.0, 1.2]
        center[along] = front_coordinate - 2.0 * (fx, fy)[along]
        center[lateral] = axis + sign * 1.5 * left_hand[lateral]
        assert box.center_m == pytest.approx(tuple(center), abs=1e-12)
        # 正面法向＝cos 偏·cos 傾·（朝聆聽軸）＋ sin 偏·cos 傾·（朝座位，背向前牆）＋ sin 傾·（朝上）。
        toward_axis = (-sign * left_hand[0], -sign * left_hand[1])
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        normal = (cy * ct * toward_axis[0] - sy * ct * fx, cy * ct * toward_axis[1] - sy * ct * fy, st)
        face_center, face_normal = front(box)
        assert face_normal == pytest.approx(normal, abs=1e-12)
        assert face_center == pytest.approx(tuple(c + thickness / 2.0 * n for c, n in zip(center, normal, strict=True)),
                                            abs=1e-12)
    # 右片嚴格是左片對聆聽軸的鏡像：中心與法向的橫向分量反號、其餘相同。
    (left_center, left_normal), (right_center, right_normal) = front(boxes[0]), front(boxes[1])
    for index in range(3):
        if index == lateral:
            assert right_center[index] - axis == pytest.approx(axis - left_center[index], abs=1e-12)
            assert right_normal[index] == pytest.approx(-left_normal[index], abs=1e-12)
        else:
            assert right_center[index] == pytest.approx(left_center[index], abs=1e-12)
            assert right_normal[index] == pytest.approx(left_normal[index], abs=1e-12)


def test_panel_faces_use_local_names() -> None:
    """抓：轉過的側板還用房間方向（上／下／±x／±y）命名，反射路徑表就分不出打到正面還是背面。"""
    left, _ = expanded()
    assert [face.direction for face in left.faces] == list(PanelFace)
    assert left.rotated
    _, normal = front(left)
    back = next(face for face in left.faces if face.direction == PanelFace.BACK)
    assert back.normal == pytest.approx(tuple(-value for value in normal), abs=1e-12)


# ---- 方案驗證 ----

def test_scheme_stores_one_pair_and_expands_two_panels() -> None:
    scheme = panel_scheme(panel_pair())
    dumped = json.loads(scheme.model_dump_json())
    assert dumped["side_panels"] == [panel_pair()]
    assert Scheme.model_validate(dumped) == scheme
    items = absolute_furniture(scheme) or ()
    assert [(item.furniture_id, item.kind) for item in items] == [
        ("sp-left", FurnitureKind.SIDE_PANEL), ("sp-right", FurnitureKind.SIDE_PANEL)]
    # 沒有側板的方案不多寫這一格（舊方案檔與指紋不動）。
    plain = Scheme.model_validate(panel_document())
    assert "side_panels" not in json.loads(plain.model_dump_json())
    assert Scheme.model_validate(panel_document() | {"side_panels": []}).side_panels is None


@pytest.mark.parametrize(("changes", "furniture", "message"), [
    ({"front_wall": "xL"}, None, "側板 sp 的前牆 xL 不是方案面向的那面牆 x0"),
    ({"yaw_deg": 90.0}, None, "側板角度必須是絕對值小於 90 度的有限數字"),
    ({"tilt_deg": -90.0}, None, "側板角度必須是絕對值小於 90 度的有限數字"),
    ({"material": "fabric"}, None, "material"),
    ({"thickness_m": 0.0}, None, "thickness_m"),
    ({}, [relative_item(furniture_id="sp-left")], "側板 sp 展開後的代號 sp-left 跟其他家具或側板重複"),
    ({}, [relative_item(kind="side_panel")], "側板只能用 side_panels 成對設定，不能當一件家具單獨擺"),
])
def test_scheme_refuses_bad_pairs(changes: dict[str, object], furniture: list[object] | None, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        panel_scheme(panel_pair(**changes), furniture=furniture)


def test_duplicate_pair_ids_are_refused() -> None:
    with pytest.raises(ValidationError, match="側板代號不可重複：sp"):
        panel_scheme(panel_pair(), panel_pair(distance_from_front_wall_m=4.5))


# ---- 0 度與直角路徑一致、轉角平滑 ----

def _paths(boxes: tuple[FurnitureBox, ...]) -> list[tuple[Vec3, float, float, tuple[complex, ...]]]:
    furniture = tuple(Furniture(f"item-{index}", box) for index, box in enumerate(boxes))
    out = []
    for path in single_bounce_furniture_paths(LEFT_SPEAKER, MAIN, furniture, c=343.0, margin_m=MARGIN):
        _, pressure = furniture_path_amplitude(path, FREQUENCIES, IMPEDANCE, rho_c=411.6, c=343.0)
        out.append((path.hit, path.dist_m, path.cos_theta, pressure))
    return sorted(out, key=lambda row: row[0])


def test_zero_angles_match_the_upright_box_paths() -> None:
    """抓：0／0 度的側板跟同尺寸正放盒子（桌板）反射或聲壓不同，或極小偏角走本地座標時跳一階。"""
    left, right = expanded(yaw_deg=0.0, tilt_deg=0.0)
    assert not left.rotated and not right.rotated
    upright = tuple(FurnitureBox(kind="desk", width_m=box.width_m, depth_m=box.depth_m, height_m=box.height_m,
                                 bottom_center_m=box.bottom_center_m, yaw_deg=box.yaw_deg, margin_m=MARGIN)
                    for box in (left, right))
    reference = _paths(upright)
    assert reference
    for boxes in ((left, right), expanded(yaw_deg=1e-9, tilt_deg=0.0), expanded(yaw_deg=0.0, tilt_deg=1e-9)):
        actual = _paths(boxes)
        assert len(actual) == len(reference)
        for (hit, distance, cosine, pressure), (hit0, distance0, cosine0, pressure0) in zip(actual, reference, strict=True):
            assert hit == pytest.approx(hit0, abs=1e-8)
            assert distance == pytest.approx(distance0, abs=1e-8)
            assert cosine == pytest.approx(cosine0, abs=1e-8)
            assert all(abs(a - b) <= 1e-8 * abs(b) + 1e-15 for a, b in zip(pressure, pressure0, strict=True))
    # 剛好 0／0 度不經三角函數（直角查表），只差末位：實測側板面中心高算到 1.2、桌板走房間軸算式算到 1.1999999999999997，
    # 右片第一條邊是 −x、桌板是 +x（菲涅耳加總順序跟著變）；相對 1e-12 以內。
    for (hit, distance, cosine, pressure), (hit0, distance0, cosine0, pressure0) in zip(_paths((left, right)), reference,
                                                                                         strict=True):
        assert (hit, distance, cosine) == (hit0, distance0, cosine0)
        assert all(abs(a - b) <= 1e-12 * abs(b) for a, b in zip(pressure, pressure0, strict=True))


def _front_energy(**changes: object) -> float:
    left, _ = expanded(**changes)
    path = next(path for path in single_bounce_furniture_paths(LEFT_SPEAKER, MAIN, (Furniture("sp-left", left),),
                                                               c=343.0, margin_m=MARGIN)
                if path.face_direction == PanelFace.FRONT)
    _, pressure = furniture_path_amplitude(path, FREQUENCIES, IMPEDANCE, rho_c=411.6, c=343.0)
    return sum(abs(value) ** 2 for value in pressure)


@pytest.mark.parametrize(("name", "start", "fixed"), [("yaw_deg", 0.0, {"tilt_deg": 5.0}),
                                                       ("tilt_deg", -10.0, {"yaw_deg": 15.0})])
def test_angle_sweep_is_smooth_without_steps(name: str, start: float, fixed: dict[str, object]) -> None:
    """抓：轉角掃過時正面反射整條出現或消失（階梯）；有板邊菲涅耳平滑，步長縮四倍、最大鄰差也要跟著縮。"""
    values = [_front_energy(**{name: start + 0.1 * step}, **fixed) for step in range(301 if name == "yaw_deg" else 201)]
    assert all(value > 0.0 for value in values)
    coarse = max(abs(values[i + 4] - values[i]) for i in range(len(values) - 4))
    fine = max(abs(values[i + 1] - values[i]) for i in range(len(values) - 1))
    assert coarse > 0.0
    assert fine <= 0.5 * coarse, (fine, coarse)


# ---- 盒對盒淨空 ----

def _two_pairs(shift: float) -> Scheme:
    """兩組同樣轉 30 度的平行側板，b 組中心沿正面法向 (sin30, cos30) 推開 shift：外框重疊，實體間隙＝shift − 厚度。"""
    yaw = math.radians(30.0)
    a = panel_pair(pair_id="a", yaw_deg=30.0, tilt_deg=0.0)
    b = panel_pair(pair_id="b", yaw_deg=30.0, tilt_deg=0.0, distance_from_front_wall_m=2.0 + shift * math.sin(yaw),
                   offset_from_axis_m=1.5 - shift * math.cos(yaw))
    return panel_scheme(a, b)


def test_true_box_gap_accepts_panels_whose_outer_frames_overlap() -> None:
    scheme = _two_pairs(0.2)
    layout_boxes = {item.furniture_id: item.box for item in furniture_boxes(scheme, contact_rel=CONTACT_REL).furniture}
    first, second = layout_boxes["a-left"], layout_boxes["b-left"]
    # 外框三軸都重疊：舊的外框判法會誤判太近。
    assert all(low1 < high2 and low2 < high1 for low1, high1, low2, high2 in
               zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))
    assert box_gap_m(first, second) == pytest.approx(0.2 - 0.05, abs=1e-12)
    assert furniture_problems(scheme) == ()


def test_true_box_overlap_rejects_the_whole_pair() -> None:
    problems = furniture_problems(_two_pairs(0.03))
    assert [problem.path for problem in problems] == ["furniture"]
    assert problems[0].message == f"側板 a-left 與 側板 b-left 的間隙必須超過接觸界線{PAIR_NOTE}"


# ---- 整對拒收 ----

FRONT_LEFT_CUT = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                  "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                  "front_left": {"along_end_m": 1.8, "along_side_m": 1.8},
                  "front_right": {"along_end_m": 0.0, "along_side_m": 0.0},
                  "back_left": {"along_end_m": 0.0, "along_side_m": 0.0},
                  "back_right": {"along_end_m": 0.0, "along_side_m": 0.0}}


@pytest.mark.parametrize(("changes", "expected"), [
    # 左片中心 y＝1.9−1.88＝0.02，板厚與偏角讓它伸出 y＝0 的側牆。
    ({"offset_from_axis_m": 1.88}, "側板 sp-left 超出房間接觸界線（穿牆、穿地或穿天花）"),
    # 板高 1.2、中心離地 2.6：頂到 3.2，天花在 3.0。
    ({"center_height_m": 2.6}, "側板 sp-left 超出房間接觸界線（穿牆、穿地或穿天花）"),
    # 中心離地 0.5：板底到 −0.1。
    ({"center_height_m": 0.5}, "側板 sp-left：懸空家具的底面必須高於地板並超過接觸界線"),
    # 板中心正好在左喇叭 (1, 1.3, 1.2)。
    ({"distance_from_front_wall_m": 1.0, "offset_from_axis_m": 0.6, "yaw_deg": 0.0, "tilt_deg": 0.0},
     "喇叭 left 在側板 sp-left 的內部超過接觸界線"),
    # 板中心正好在左側周圍點 (3.2, 1.8, 1.2)：包住座位。
    ({"distance_from_front_wall_m": 3.2, "offset_from_axis_m": 0.1, "yaw_deg": 0.0, "tilt_deg": 0.0},
     "座位 left 在側板 sp-left 的內部超過接觸界線"),
])
def test_one_bad_panel_rejects_the_pair(changes: dict[str, object], expected: str) -> None:
    problems = furniture_problems(panel_scheme(panel_pair(**changes)))
    assert [(problem.path, problem.message) for problem in problems] == [("furniture", expected + PAIR_NOTE)]


def test_panel_through_a_slanted_corner_wall_rejects_the_pair() -> None:
    """抓：切角房只核外框、不核斜牆。左前角沿兩邊各切 1.8 m（斜牆 x＋y＝1.8），左片最靠前的角 x＋y≈1.65。"""
    document = panel_document(panel_pair(distance_from_front_wall_m=1.6))
    scene = cast(dict[str, object], document["scene"])
    scene["plan"] = FRONT_LEFT_CUT
    scheme = Scheme.model_validate(document)
    corners = furniture_boxes(Scheme.model_validate(panel_document(panel_pair(distance_from_front_wall_m=1.6))),
                              contact_rel=CONTACT_REL).furniture[0].box.corners_m
    assert min(x + y for x, y, _ in corners) < 1.8 and all(0.0 < y < 4.0 and 0.0 < x < 6.0 for x, y, _ in corners)
    assert [(problem.path, problem.message) for problem in furniture_problems(scheme)] == [
        ("furniture", f"側板 sp-left 超出平面（伸進切掉的角或推進來的牆外）的接觸界線{PAIR_NOTE}")]


def test_panel_too_close_to_furniture_rejects_the_pair() -> None:
    """沙發 seat 的盒子 y∈[0.9, 1.9]、頂在 0.6；左片中心 (2, 0.9, 1.2)、底在 0.6，兩者貼在一起。"""
    scheme = panel_scheme(panel_pair(offset_from_axis_m=1.0, yaw_deg=0.0, tilt_deg=0.0), furniture=[relative_item()])
    assert [(problem.path, problem.message) for problem in furniture_problems(scheme)] == [
        ("furniture", f"家具 seat 與 側板 sp-left 的間隙必須超過接觸界線{PAIR_NOTE}")]


def test_panels_blocking_direct_sound_name_the_pair() -> None:
    """左片在 y＝1.6、右片在 y＝2.2（x 1.5～2.5），正好橫在左、右喇叭到主位的直達上。"""
    problems = furniture_problems(panel_scheme(panel_pair(offset_from_axis_m=0.3, yaw_deg=0.0, tilt_deg=0.0)))
    by_path = {problem.path: problem.message for problem in problems}
    assert by_path["pairs.left.main"] == f"不符合擺位要求：喇叭 left 到座位 main 的直達路徑被側板 sp-left 擋住{PAIR_NOTE}"
    assert by_path["pairs.right.main"] == f"不符合擺位要求：喇叭 right 到座位 main 的直達路徑被側板 sp-right 擋住{PAIR_NOTE}"


# ---- 吸音只計正面、淨距照實回報 ----

def test_absorption_counts_only_the_front_face() -> None:
    """抓：側板照懸空家具算六面（會把貼牆吸音板高估一倍多），或厚度跑進吸音面積。"""
    with config_path("furniture_materials.toml").open("rb") as stream:
        curve = tomllib.load(stream)["absorptive_cloud"]["default"]
    alpha = curve["absorption"][curve["band_center_hz"].index(1000.0)]
    for thickness in (0.05, 0.2):
        left, right = expand_pair(SidePanelPair.model_validate(panel_pair(material="absorptive_cloud",
                                                                          thickness_m=thickness)), ROOM)
        area = furniture_absorption_area_m2((left, right), (1000.0,), 411.6)
        assert area == pytest.approx((2.0 * 1.0 * 1.2 * alpha,), rel=1e-15)


def test_wall_clearances_are_reported_per_panel() -> None:
    """聆聽軸 1.9 偏離房間中線 2.0：左片離 y＝0、右片離 y＝4 的淨距不同，照最靠牆的角各自回報。"""
    scheme = panel_scheme(panel_pair())
    rows_ = side_panel_wall_clearances(scheme, furniture_boxes(scheme, contact_rel=CONTACT_REL))
    yaw, tilt = math.radians(15.0), math.radians(5.0)
    # 最靠牆的角：中心橫向 ± 半寬·sin 偏 ± 半厚·cos 偏·cos 傾 ± 半高·cos 偏·sin 傾。
    reach = 0.5 * math.sin(yaw) + 0.025 * math.cos(yaw) * math.cos(tilt) + 0.6 * math.cos(yaw) * math.sin(tilt)
    assert [(row.furniture_id, row.side, row.nearest_wall) for row in rows_] == [
        ("sp-left", "left", "side_wall"), ("sp-right", "right", "side_wall")]
    assert rows_[0].clearance_m == pytest.approx(0.4 - reach, abs=1e-12)
    assert rows_[1].clearance_m == pytest.approx(4.0 - 3.4 - reach, abs=1e-12)


# ---- 正式管線：左右對稱與 #701 揭露 ----

@pytest.fixture(scope="module")
def symmetric_result() -> SchemeResult:
    return solved(panel_scheme(panel_pair(), symmetric=True))


def test_symmetric_room_gives_mirrored_channels(symmetric_result: SchemeResult) -> None:
    """寬 3.8 m、聆聽軸在中線：左喇叭打左片跟右喇叭打右片的路徑，延遲、距離與能量都要相同。"""
    tables = {pair.speaker_id: pair.report.path_table for pair in symmetric_result.pairs if pair.receiver_id == "main"}
    rows_by_side = {}
    for speaker, panel in (("left", "sp-left"), ("right", "sp-right")):
        table = tables[speaker]
        assert table is not None
        rows_by_side[speaker] = sorted((row for row in table.rows if row.furniture_id == panel),
                                       key=lambda row: str(row.furniture_face))
    assert rows_by_side["left"]
    assert len(rows_by_side["left"]) == len(rows_by_side["right"])
    for left, right in zip(rows_by_side["left"], rows_by_side["right"], strict=True):
        assert left.furniture_face == right.furniture_face
        assert left.delay_s == pytest.approx(right.delay_s, rel=1e-12)
        assert left.distance_m == pytest.approx(right.distance_m, rel=1e-12)
        assert left.relative_direct_energy == pytest.approx(right.relative_direct_energy, rel=1e-9, abs=1e-15)


def test_report_notes_disclose_secondary_reflections(symmetric_result: SchemeResult) -> None:
    notes = furniture_report_notes(symmetric_result)
    assert SIDE_PANEL_SECONDARY_NOTE in notes and "#701" in SIDE_PANEL_SECONDARY_NOTE
    assert SIDE_PANEL_ABSORPTION_NOTE in notes
    assert any(line.startswith("側板 sp-left（左片）離它那一側側牆淨距") for line in notes)
    assert any(line.startswith("側板 sp-right（右片）離它那一側側牆淨距") for line in notes)
    assert any("固定側反射板" in line for line in notes)
    # 沒有側板就不寫這幾行。
    assert SIDE_PANEL_SECONDARY_NOTE not in furniture_report_notes(None)
    assert SIDE_PANEL_SECONDARY_NOTE in furniture_report_notes(None, side_panels=True)


def test_early_reflection_advisory_discloses_secondary_reflections() -> None:
    advisory = early_reflection_advisory(panel_scheme(panel_pair()))
    assert advisory.side_panel_notice == SIDE_PANEL_NOTICE and "#701" in SIDE_PANEL_NOTICE
    assert "side_panel_notice" in json.loads(advisory.model_dump_json())
    plain = early_reflection_advisory(Scheme.model_validate(panel_document()))
    assert plain.side_panel_notice is None
    assert "side_panel_notice" not in json.loads(plain.model_dump_json())


# ---- 第二階段：側板不調、因側板剔除要計數 ----

# 側板中心離前牆 2.0、離聆聽軸 0.8（左片 y＝1.1、右片 y＝2.7）：原方案合法。
SEARCH_PAIR = panel_pair(offset_from_axis_m=0.8, yaw_deg=0.0, tilt_deg=0.0)


def _panel_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, batch: int = 3,
                 layout_changes: dict[str, object] | None = None) -> tuple[SearchStore, Path]:
    original = reference_project

    def with_panels(path: Path) -> Scheme:
        project = original(path)
        return Scheme.model_validate(project.model_dump() | {"side_panels": [SEARCH_PAIR]})

    monkeypatch.setattr(_search_run_cases, "reference_project", with_panels)
    return make_store(tmp_path, budget=3, batch=batch, convergence=1, layout_changes=layout_changes)


def test_search_keeps_panels_fixed_and_counts_their_rejections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """前距 1.5：喇叭箱移到 x＝1.5、y＝1.4／2.6，跟固定側板撞（拿掉側板就合法）；另兩個候選合法、照算。"""
    enqueue_hand_placements(monkeypatch, placements=[(1.5, 2.0), (1.0, 1.5), (1.0, 2.5)])
    store, registry = _panel_store(tmp_path, monkeypatch)
    assert store.project.side_panels is not None
    # 搜尋空間沒有側板的維度；候選原樣帶著側板。
    assert not any("panel" in name for name in layout.space_for(store.settings.layout))
    placement = layout.place(store.project, store.settings.layout, layout.LayoutParams(1.5, 1.2, 2.0))
    candidate = layout.to_scheme(store.project, placement, "probe")
    assert candidate.side_panels == store.project.side_panels
    assert furniture_prefilter.rejected_by_side_panels(candidate, store.settings.layout, contact_rel=CONTACT_REL)
    status = run(store, registry, FurnitureCompute(store))
    recorded = rows(store)
    assert [row.outcome for row in recorded] == ["illegal", "scored", "scored"]
    assert status.side_panel_rejected == 1
    report = build_report(store, quality_targets_path=registry, run_date=RUN_DATE)
    assert report.search.side_panel_rejected == 1
    assert "其中因固定側反射板被剔除 1 個" in render_text(report)


def test_rejections_by_other_reasons_are_not_counted_on_panels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, _ = _panel_store(tmp_path, monkeypatch)
    settings = store.settings.layout
    legal = layout.to_scheme(store.project, layout.place(store.project, settings, layout.LayoutParams(1.0, 1.2, 1.5)), "a")
    assert not furniture_prefilter.rejected_by_side_panels(legal, settings, contact_rel=CONTACT_REL)
    # 前距 1.0、聆聽距離 0.5：主位 (1.5, 2)，桌板擋在左喇叭到周圍點的直達上（既有家具搜尋考卷手算過）；
    # 拿掉側板照樣不合法，不算側板的。
    near = layout.to_scheme(store.project, layout.place(store.project, settings, layout.LayoutParams(1.0, 1.2, 0.5)), "b")
    assert not furniture_prefilter.check(near, contact_rel=CONTACT_REL)
    blocked = Scheme.model_validate(near.model_dump() | {"furniture": [relative_item(
        furniture_id="desk", kind="desk", material="wood", width_m=0.3, depth_m=0.3, height_m=0.5,
        placement={"forward_m": 0.25, "left_m": 0.4, "bottom_height_m": 1.0, "yaw_deg": 0})]})
    assert furniture_prefilter.check(blocked, contact_rel=CONTACT_REL)
    assert not furniture_prefilter.rejected_by_side_panels(blocked, settings, contact_rel=CONTACT_REL)
    # 沒有側板的方案一律不算。
    bare = Scheme.model_validate(blocked.model_dump(exclude={"side_panels"}))
    assert not furniture_prefilter.rejected_by_side_panels(bare, settings, contact_rel=CONTACT_REL)


def test_mirror_point_on_rotated_front_face_obeys_reflection_law() -> None:
    """抓：任意偏角時鏡面點沒落在本地正面所在平面上，或入射角不等於反射角（板邊外的鏡面點由菲涅耳係數漸弱）。"""
    left, _ = expanded(yaw_deg=23.0, tilt_deg=-7.0)
    face = next(face for face in left.faces if face.direction == PanelFace.FRONT)
    hit = plane_bounce_point(LEFT_SPEAKER, MAIN, face, margin_m=MARGIN)
    if hit is None:
        pytest.fail("左喇叭與主位都在左片正面外側，正面所在平面上一定有鏡面點")
    center, normal = face.center_m, face.normal
    assert sum((h - c) * n for h, c, n in zip(hit, center, normal, strict=True)) == pytest.approx(0.0, abs=1e-12)
    incoming = [h - s for h, s in zip(hit, LEFT_SPEAKER, strict=True)]
    outgoing = [r - h for r, h in zip(MAIN, hit, strict=True)]
    cos_in = sum(a * n for a, n in zip(incoming, normal, strict=True)) / math.hypot(*incoming)
    cos_out = sum(a * n for a, n in zip(outgoing, normal, strict=True)) / math.hypot(*outgoing)
    assert cos_in == pytest.approx(-cos_out, abs=1e-12)


def test_stage_one_refuses_side_panels() -> None:
    """第一階段只算空房六面；帶側板的方案不能悄悄當空房算。"""
    from aosr.reporting.stage_one_result import check_stage_one_prerequisites
    with pytest.raises(ValueError, match="第一階段不放固定側反射板，請移除側板"):
        check_stage_one_prerequisites(Scheme.model_validate(panel_document(panel_pair()) | {"source_model": "omnidirectional"}))


def test_compare_page_does_not_hide_side_panel_differences() -> None:
    """守 #2013 那 12 條比較頁豁免的理由：側板不同時比較頁至少列「其他設定」，不能兩份看起來一樣（第 3 棒逐項列出後拿掉）。"""
    from aosr.gui.compare_view import scheme_differences
    turned = panel_scheme(panel_pair(yaw_deg=20.0))
    for first, second in ((panel_scheme(panel_pair()), turned), (Scheme.model_validate(panel_document()), turned)):
        assert [row.path for row in scheme_differences(first, second)] == ["other_settings"]


def test_rotated_panel_encloses_and_blocks_by_its_solid_not_its_outer_frame() -> None:
    """抓：轉了偏角、沒傾斜的側板，「包住座位／擋直達」還照外框判。轉 30 度的薄板，外框角落是空的。

    左片中心 (2, 0.4, 1.2)、正面法向 n＝(sin30, cos30, 0)：中心沿 n 推 0.2 m 的點在外框內、離板面 0.175 m。"""
    left, _ = expanded(yaw_deg=30.0, tilt_deg=0.0)
    assert left.rotated and not left.tilted
    n = (math.sin(math.radians(30.0)), math.cos(math.radians(30.0)), 0.0)
    center = left.center_m
    gap = (center[0] + 0.2 * n[0], center[1] + 0.2 * n[1], center[2])
    assert all(low < value < high for low, value, high in zip(left.minimum_m, gap, left.maximum_m, strict=True))
    assert not point_inside_box(gap, left, margin_m=MARGIN)
    assert point_inside_box(center, left, margin_m=MARGIN)
    # 垂直穿過那個空角的線段不擋；穿過板心的擋。
    assert not segment_blocked_by_box((gap[0], gap[1], 0.1), (gap[0], gap[1], 2.9), left, margin_m=MARGIN)
    assert segment_blocked_by_box((center[0], center[1], 0.1), (center[0], center[1], 2.9), left, margin_m=MARGIN)
    # 方案層：寬 0.3 m、轉 30 度的左片中心正好在左側周圍點 (3.2, 1.8, 1.2)，照實體判一樣是包住座位、整對拒收
    # （主位 (3.2, 1.9) 離左片板面 0.1·cos30＝0.087 m，在板外；兩片之間還留約 6.7 mm）。
    problems = furniture_problems(panel_scheme(panel_pair(distance_from_front_wall_m=3.2, offset_from_axis_m=0.1,
                                                          width_m=0.3, yaw_deg=30.0, tilt_deg=0.0)))
    assert [(problem.path, problem.message) for problem in problems] == [
        ("furniture", f"座位 left 在側板 sp-left 的內部超過接觸界線{PAIR_NOTE}")]


def test_side_panel_rejections_survive_batches_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：因側板剔除數只累加在記憶體、跨批或接續後掉數（帳本已寫、狀態沒存就被砍）。數字要照帳本現算。"""
    enqueue_hand_placements(monkeypatch, placements=[(1.0, 1.5), (1.5, 2.0), (1.0, 2.5)])
    store, registry = _panel_store(tmp_path, monkeypatch, batch=1)
    status = run(store, registry, FurnitureCompute(store))
    assert [row.outcome for row in rows(store)] == ["scored", "illegal", "scored"]
    assert status.side_panel_rejected == 1
    # 模擬「帳本寫了、狀態還停在剔除數 0 就被砍」：接續時要從帳本補回來，不歸零、不重複加。
    crashed = status.model_copy(update={"state": "running", "side_panel_rejected": 0})
    store.status_path.write_text(crashed.model_dump_json(), encoding="utf-8")
    resumed = search_run.resume_search(store, compute=FurnitureCompute(store), probe=lambda: store.identity,
                                       registry_path=registry, run_date=RUN_DATE, engine_version=ENGINE)
    assert resumed.side_panel_rejected == 1
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).side_panel_rejected == 1


def test_search_that_turns_the_front_wall_refuses_side_panels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """側板固定在房間、不跟著換牆：這一場搜尋的前牆換成 xL，建目錄時就白話拒收，不讓批次跑到一半丟驗證錯。"""
    with pytest.raises(SchemeValidationError, match="側板 sp 是照前牆 x0 擺的，這一場搜尋的前牆是 xL"):
        _panel_store(tmp_path, monkeypatch, layout_changes={"front_wall": "xL"})
