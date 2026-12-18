"""固定側反射板（#2013）第 1 輪審查 F1、F2：喇叭箱體與腳架下方空間跟側板用真實盒對盒判定，搜尋與單次驗證同一條。

F1：轉過的側板跟箱體明明分得開（三維分離軸量得到 58 mm），搜尋卻把水平凸包沿整段高度拉成柱子誤判穿入。
F2：方案給了箱體尺寸、箱體實撞側板，單次驗證與 ``run_scheme`` 卻只看聲學中心點、照樣放行。
期望值都在考卷裡另用八角投影（不經產品的分離軸）手算；參考房 6×4×3、喇叭 (1, 1.3)／(1, 2.5)、主位 (3.2, 1.9)，高都是 1.2。
"""
from __future__ import annotations

import math
from itertools import product
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import FurnitureBox, Vec3, contact_margin_m
from aosr.reporting.furniture_layout import furniture_boxes
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import SchemeValidationError, furniture_problems, validate_scheme
from aosr.search import furniture_prefilter
from aosr.search.constraints import Reason, Violation
from aosr.search.layout_settings import Cabinet, LayoutSettings
from tests.engine._directivity import DIRECTIVITY
from tests.engine._side_panel_cases import CAPABILITIES, panel_document, panel_pair, solved

CONTACT_REL = furniture_contact_rel(default_precision_contracts_path())
MARGIN = contact_margin_m((6.0, 4.0, 3.0), contact_rel=CONTACT_REL)
PAIR_NOTE = "（側板左右成對，任一片放不下整對拒收）"
# 落地喇叭：寬 0.2、深 0.3、高 1.3，聲學中心離前面板 0.1、離箱底 1.2（喇叭高 1.2，箱底落地）。
FLOOR_CABINET = {"width_m": 0.2, "depth_m": 0.3, "height_m": 1.3, "acoustic_center_behind_front_m": 0.1,
                 "acoustic_center_above_bottom_m": 1.2}
# 書架喇叭放腳架：寬 0.2、深 0.25、高 0.35，聲學中心離箱底 0.2，箱底在 1.0，腳架佔 0～1.0。
STAND_CABINET = {"width_m": 0.2, "depth_m": 0.25, "height_m": 0.35, "acoustic_center_behind_front_m": 0.1,
                 "acoustic_center_above_bottom_m": 0.2}
SPEAKERS: dict[str, Vec3] = {"left": (1.0, 1.3, 1.2), "right": (1.0, 2.5, 1.2)}
MAIN = (3.2, 1.9)
# F1 反例：前距 1、軸距 0.48、中心高 1.7、寬 0.3、偏 5°、傾 −45°（審查 clear.py）。
CLEAR: dict[str, object] = {"distance_from_front_wall_m": 1.0, "width_m": 0.3, "offset_from_axis_m": 0.48, "center_height_m": 1.7,
         "yaw_deg": 5.0, "tilt_deg": -45.0}
# F2 反例：前距 1、軸距 0.68、中心高 1.2、不轉；左片 y 在 1.195～1.245，箱體內點 (1, 1.22, 1.2) 同時在板內（審查 cab.py）。
OVERLAP: dict[str, object] = {"distance_from_front_wall_m": 1.0, "offset_from_axis_m": 0.68, "yaw_deg": 0.0, "tilt_deg": 0.0}


def scheme_with(pair: dict[str, object], *, setup: dict[str, object] | None) -> Scheme:
    document = panel_document(panel_pair(**pair))
    if setup is not None:
        document["speaker_setup"] = setup
    return Scheme.model_validate(document)


def floorstanding() -> dict[str, object]:
    return {"kind": "floorstanding", "mount": "floor", "representative": False, "cabinet": FLOOR_CABINET}


def on_stand() -> dict[str, object]:
    return {"kind": "bookshelf", "mount": "stand", "representative": False, "cabinet": STAND_CABINET}


def search_settings(cabinet: dict[str, float]) -> LayoutSettings:
    # check_candidate 只讀箱體與禁區兩格；禁區留空，只看箱體跟側板。
    return cast(LayoutSettings, SimpleNamespace(cabinet=Cabinet(**cabinet), keep_out=()))


def cabinet_corners(speaker: Vec3, cabinet: dict[str, float], *, low: float, high: float) -> list[Vec3]:
    """手算箱體（或腳架柱）八角：前面板朝主位水平方向，聲學中心在前面板後方、左右置中。"""
    dx, dy = MAIN[0] - speaker[0], MAIN[1] - speaker[1]
    norm = math.hypot(dx, dy)
    fx, fy = dx / norm, dy / norm
    front = cabinet["acoustic_center_behind_front_m"]
    half = cabinet["width_m"] / 2.0
    return [(speaker[0] + f * fx - w * fy, speaker[1] + f * fy + w * fx, z)
            for f, w, z in product((front, front - cabinet["depth_m"]), (-half, half), (low, high))]


def projected_gap(first: list[Vec3], second: list[Vec3], box: FurnitureBox, cabinet_axes: list[Vec3]) -> float:
    """八角直接投影到 15 條軸（兩盒各三條本地軸與兩兩外積）：較大下緣減較小上緣取最大，正值是分得開。"""
    def cross(a: Vec3, b: Vec3) -> Vec3:
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    axes = [*box.axes, *cabinet_axes]
    axes += [c for a in box.axes for b in cabinet_axes if math.hypot(*(c := cross(a, b))) > 1e-9]
    gap = -math.inf
    for axis in axes:
        one = [sum(p * q for p, q in zip(point, axis, strict=True)) for point in first]
        two = [sum(p * q for p, q in zip(point, axis, strict=True)) for point in second]
        length = math.hypot(*axis)
        gap = max(gap, (max(min(one), min(two)) - min(max(one), max(two))) / length)
    return gap


def floor_cabinet_gap(scheme: Scheme, panel_index: int, speaker: str) -> float:
    corners = cabinet_corners(SPEAKERS[speaker], FLOOR_CABINET, low=0.0, high=1.3)
    dx, dy = MAIN[0] - SPEAKERS[speaker][0], MAIN[1] - SPEAKERS[speaker][1]
    norm = math.hypot(dx, dy)
    axes: list[Vec3] = [(dx / norm, dy / norm, 0.0), (-dy / norm, dx / norm, 0.0), (0.0, 0.0, 1.0)]
    box = furniture_boxes(scheme, contact_rel=CONTACT_REL).furniture[panel_index].box
    return projected_gap(list(box.corners_m), corners, box, axes)


def test_tilted_panel_clear_of_cabinet_passes_search_and_validation() -> None:
    """F1 抓：箱體對轉過的側板用「水平凸包×整段高度」的柱子判穿入，58 mm 淨空被當成穿入 0.289 m 而剔除、算進側板剔除數。"""
    scheme = scheme_with(CLEAR, setup=floorstanding())
    assert floor_cabinet_gap(scheme, 0, "left") > 0.058
    assert floor_cabinet_gap(scheme, 1, "right") > 0.058
    settings = search_settings(FLOOR_CABINET)
    assert furniture_prefilter.check(scheme, contact_rel=CONTACT_REL) == ()
    assert furniture_prefilter.check_candidate(scheme, settings, contact_rel=CONTACT_REL) == ()
    assert furniture_prefilter.scheme_placement_hits(scheme, contact_rel=CONTACT_REL) == ()
    assert not furniture_prefilter.rejected_by_side_panels(scheme, settings, contact_rel=CONTACT_REL)
    assert furniture_problems(scheme) == ()


def test_cabinet_inside_panel_rejected_by_search_and_single_run() -> None:
    """雙向另一半（F1 對照＋F2 抓）：箱體實撞側板，搜尋照原契約的水平退出量拒收並記在側板頭上；
    單次驗證、``validate_scheme``（``run_scheme`` 同一條入口）也要整對拒收、點名哪支喇叭撞哪一片。"""
    scheme = scheme_with(OVERLAP, setup=floorstanding())
    assert floor_cabinet_gap(scheme, 0, "left") < -0.04
    settings = search_settings(FLOOR_CABINET)
    # 原契約的水平退出量（左右對稱，同一個值），跟修補前逐位相同。
    assert furniture_prefilter.check_candidate(scheme, settings, contact_rel=CONTACT_REL) == (
        Violation(Reason.CABINET_IN_FURNITURE, 0.09409986328219455),)
    assert [(hit.reason, hit.furniture_id, hit.speaker_id) for hit in
            furniture_prefilter.scheme_placement_hits(scheme, contact_rel=CONTACT_REL)] == [
        (Reason.CABINET_IN_FURNITURE, "sp-left", "left"), (Reason.CABINET_IN_FURNITURE, "sp-right", "right")]
    assert furniture_prefilter.rejected_by_side_panels(scheme, settings, contact_rel=CONTACT_REL)
    expected = (
        ("speakers.left.side_panels.sp-left", f"喇叭 left 的箱體與側板 sp-left 的間隙必須超過接觸界線{PAIR_NOTE}"),
        ("speakers.right.side_panels.sp-right", f"喇叭 right 的箱體與側板 sp-right 的間隙必須超過接觸界線{PAIR_NOTE}"))
    assert tuple((problem.path, problem.message) for problem in furniture_problems(scheme)) == expected
    problems = validate_scheme(scheme.model_dump(mode="json"), capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert tuple((problem.path, problem.message) for problem in problems) == expected
    with pytest.raises(SchemeValidationError) as caught:
        solved(scheme)
    assert tuple((problem.path, problem.message) for problem in caught.value.problems) == expected


def test_cabinet_touching_panel_within_contact_band_is_rejected_by_both() -> None:
    """抓：三維判定說太近、但舊的水平退出量是 0（不轉的板子貼著箱體最外角）時，那一筆被「超過接觸界線才留」的濾網默默丟掉，
    搜尋放行、單次驗證卻拒收（搜尋跑到一半才丟驗證錯）。左片上緣放在箱體最靠 −y 的角外半份接觸界線。"""
    corners = cabinet_corners(SPEAKERS["left"], FLOOR_CABINET, low=0.0, high=1.3)
    low_y = min(y for _, y, _ in corners)
    offset = 1.9 + 0.025 - low_y + MARGIN / 2.0
    scheme = scheme_with({**OVERLAP, "offset_from_axis_m": offset}, setup=floorstanding())
    assert 0.0 < floor_cabinet_gap(scheme, 0, "left") <= MARGIN
    found = furniture_prefilter.check_candidate(scheme, search_settings(FLOOR_CABINET), contact_rel=CONTACT_REL)
    assert [violation.reason for violation in found] == [Reason.CABINET_IN_FURNITURE]
    assert found[0].amount_m >= MARGIN
    assert [problem.path for problem in furniture_problems(scheme)] == [
        "speakers.left.side_panels.sp-left", "speakers.right.side_panels.sp-right"]


def test_stand_space_under_cabinet_is_checked_against_panels() -> None:
    """F2 抓：書架喇叭放腳架，低處的側板（0.2～0.8 m）伸進腳架下方的空間；搜尋已擋（對照），單次驗證要點名腳架。"""
    scheme = scheme_with({**OVERLAP, "offset_from_axis_m": 0.6, "center_height_m": 0.5, "height_m": 0.6},
                         setup=on_stand())
    found = furniture_prefilter.check_candidate(scheme, search_settings(STAND_CABINET), contact_rel=CONTACT_REL)
    assert [violation.reason for violation in found] == [Reason.STAND_SPACE_OCCUPIED]
    assert tuple((problem.path, problem.message) for problem in furniture_problems(scheme)) == (
        ("speakers.left.side_panels.sp-left", f"喇叭 left 腳架下方的空間與側板 sp-left 的間隙必須超過接觸界線{PAIR_NOTE}"),
        ("speakers.right.side_panels.sp-right",
         f"喇叭 right 腳架下方的空間與側板 sp-right 的間隙必須超過接觸界線{PAIR_NOTE}"))


def test_without_cabinet_size_only_the_acoustic_centre_is_checked() -> None:
    """對照：方案沒給箱體尺寸（沒有 speaker_setup）時只驗聲學中心點不在板內；同一組會撞箱體的板子照舊放行（能力表明講）。"""
    scheme = scheme_with(OVERLAP, setup=None)
    assert furniture_problems(scheme) == ()


def test_cabinet_solid_matches_the_search_cabinet_prism() -> None:
    """抓：單次驗證與搜尋各建一份箱體、朝向或前後算反；共用的箱體盒八角要等於搜尋棱柱的八角（含腳架柱）。"""
    from aosr.reporting.furniture_layout import speaker_solids

    for setup, cabinet in ((floorstanding(), FLOOR_CABINET), (on_stand(), STAND_CABINET)):
        scheme = scheme_with(CLEAR, setup=setup)
        solids = speaker_solids(scheme, furniture_boxes(scheme, contact_rel=CONTACT_REL), Cabinet(**cabinet))
        for speaker, point in SPEAKERS.items():
            bottom = point[2] - cabinet["acoustic_center_above_bottom_m"]
            expected = cabinet_corners(point, cabinet, low=bottom, high=bottom + cabinet["height_m"])
            got = solids[speaker]
            assert len(got.cabinet.corners_m) == 8
            assert all(min(math.dist(a, b) for b in expected) < 1e-12 for a in got.cabinet.corners_m)
            assert all(min(math.dist(a, b) for b in got.cabinet.corners_m) < 1e-12 for a in expected)
            if setup["mount"] == "stand":
                assert got.stand is not None
                column = cabinet_corners(point, cabinet, low=0.0, high=bottom)
                assert all(min(math.dist(a, b) for b in column) < 1e-12 for a in got.stand.corners_m)
                assert all(min(math.dist(a, b) for b in got.stand.corners_m) < 1e-12 for a in column)
            else:
                assert got.stand is None
