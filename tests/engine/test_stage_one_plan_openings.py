"""不規則房換尺寸時，門窗被平面裁掉一截就算放不下（逐塊審主線第六步 Astra 高 6b-02）。

修前搜尋只拿外框牆寬判門窗放不放得下：兩側內縮的房間前牆比外框短，2 m² 的窗被裁成 1.2 m² 照樣送進有限元素，
判定的放不下量卻是 0（使用者指定的窗只蓋到一部分，那一題的牆跟原房不是同一間）。
複查（H2）：只算比原房多裁的、只看四面直立牆——原房本來就被平面裁到的分區、地板天花板照多邊形裁的，都不算放不下。
"""
from __future__ import annotations

import pytest

from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import RoomPlan
from aosr.physics.zone_fill import Box, fill_wall
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from aosr.search.layout import project_in
from tests.engine.test_stage_one_own_walls import zoned_project

WALL = {"kind": "constant_impedance", "impedance_pa_s_m": 2500.0}
GLASS = {"kind": "constant_impedance", "impedance_pa_s_m": 800.0}
CORNER = {"along_end_m": 0.0, "along_side_m": 0.0}


def _inset_project(inset_m: float, zoned: dict[str, tuple[float, float, list[Box]]] | None = None) -> Scheme:
    """6×4×3 的房間、前牆 x0（寬 4 m）兩側各內縮 ``inset_m``；預設前牆中間一扇 2×1 m 的窗（u 1–3、v 1–2），其餘補滿。
    ``zoned`` 換成別的分區：牆 → （寬、高、使用者指定的幾區），不是 ``auto`` 補滿的都當門窗。"""
    document = zoned_project().model_dump(mode="json")
    zoned = zoned or {"x0": (4.0, 3.0, [Box("window", (1.0, 3.0), (1.0, 2.0))])}
    walls: dict[str, list[dict[str, object]]] = {
        wall: [{"area": "whole_wall", "material": WALL}] for wall in ("floor", "ceiling", "x0", "xL", "y0", "yL")}
    for wall, (width, height, given) in zoned.items():
        boxes = fill_wall(wall, width, height, given, min_side_m=0.001).zones
        walls[wall] = [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
                        "material": WALL if box.id.startswith("auto") else GLASS} for box in boxes]
    side = {"front_inset_m": inset_m, "back_inset_m": inset_m}
    document["scene"]["surface_zones_by_wall"] = walls
    document["scene"]["plan"] = {"front_wall": "x0", "left": side, "right": side, "front_left": CORNER,
                                 "front_right": CORNER, "back_left": CORNER, "back_right": CORNER}
    return Scheme.model_validate(document)


def test_a_window_cut_by_the_plan_after_shrinking_is_reported_short() -> None:
    project = _inset_project(0.8)
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0)), project, plan_searched=False)
    assert short == 0.0  # 原尺寸：前牆 0.8–3.2 m，窗 1–3 m 整扇在牆上
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)), project, plan_searched=False)
    # 房寬 3 m：前牆只剩 0.8–2.2 m（1.4 m）。切角 H2 起門窗先照原大小挪進剩下的直牆（窗從 1–3 m 推到 0.8–2.8 m），
    # 推完還超出的 0.6 m 才是放不下的量（修前不挪、直接算被裁掉的 0.8 m）。
    assert short == pytest.approx(0.6, abs=1e-9)


def test_a_rectangular_room_is_not_affected() -> None:
    project = _inset_project(0.0)
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)), project, plan_searched=False)
    assert short == 0.0


@pytest.mark.parametrize("zoned", [
    # 原房的窗本來就有 0.3 m 落在內縮之外（前牆 0.8–3.2 m、窗 0.5–3 m）。
    {"x0": (4.0, 3.0, [Box("window", (0.5, 3.0), (1.0, 2.0))])},
    # 地板整面分成兩區：外框四角本來就在房外，地板照平面多邊形裁，不是門窗。
    {"floor": (6.0, 4.0, [Box("rug", (0.0, 3.0), (0.0, 4.0)), Box("wood", (3.0, 6.0), (0.0, 4.0))])},
    # 前牆整面分上下兩區（腰板／上段）：原房本來就被兩側內縮裁掉。
    {"x0": (4.0, 3.0, [Box("dado", (0.0, 4.0), (0.0, 1.0)), Box("upper", (0.0, 4.0), (1.0, 3.0))])},
], ids=["clipped-window", "floor-zones", "full-width-bands"])
def test_what_the_original_room_already_cuts_is_not_short(zoned: dict[str, tuple[float, float, list[Box]]]) -> None:
    project = _inset_project(0.8, zoned)
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0)), project, plan_searched=False)
    assert short == 0.0


def test_only_the_cut_beyond_the_original_counts() -> None:
    # 窗 0.5–3 m：原房前牆 0.8–3.2 m 裁掉 0.3 m；房寬縮到 3 m（前牆 0.8–2.2 m、窗不用挪）裁掉 1.1 m，多裁 0.8 m。
    project = _inset_project(0.8, {"x0": (4.0, 3.0, [Box("window", (0.5, 3.0), (1.0, 2.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)), project, plan_searched=False)
    assert short == pytest.approx(0.8, abs=1e-9)


def test_a_floor_zone_cut_by_the_plan_after_resizing_is_not_short() -> None:
    # 地板分區照平面多邊形裁：房間換尺寸、內縮比例不變，地板被裁的量跟著變，但不是門窗放不下。
    project = _inset_project(0.8, {"floor": (6.0, 4.0, [Box("rug", (0.0, 3.0), (0.0, 4.0)), Box("wood", (3.0, 6.0), (0.0, 4.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 2.5)), project, plan_searched=False)
    assert short == 0.0
    plan = project.scene.plan
    assert plan is not None
    deeper = plan.model_copy(update={"left": plan.left.model_copy(update={"front_inset_m": 1.0, "back_inset_m": 1.0}),
                                     "right": plan.right.model_copy(update={"front_inset_m": 1.0, "back_inset_m": 1.0})})
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0), deeper, replace_plan=True), project, plan_searched=True)
    assert short == 0.0


@pytest.mark.parametrize("length", [6.5, 7.0, 9.0])
def test_a_window_on_a_slanted_side_wall_still_fits_a_longer_room(length: float) -> None:
    # 側牆前內縮 0.8、後不內縮：斜牆比外框長，窗整扇在牆上；房間加長斜得更少，不能算成多裁。
    project = _inset_project(0.8, {"y0": (6.0, 3.0, [Box("window", (1.0, 3.0), (1.0, 2.0))])})
    plan = project.scene.plan
    assert plan is not None
    side = plan.left.model_copy(update={"front_inset_m": 0.8, "back_inset_m": 0.0})
    project = project.model_copy(update={"scene": project.scene.model_copy(update={
        "plan": plan.model_copy(update={"left": side, "right": side})})})
    _, short = refit_walls(project_in(project, Room(length, 4.0, 3.0)), project, plan_searched=False)
    assert short == 0.0


def _deeper(project: Scheme, inset_m: float) -> RoomPlan:
    """把平面兩側的前後內縮都改成 ``inset_m``（房間外框不變）。"""
    plan = project.scene.plan
    assert plan is not None
    side = plan.left.model_copy(update={"front_inset_m": inset_m, "back_inset_m": inset_m})
    return plan.model_copy(update={"left": side, "right": side})


def test_full_width_bands_shrink_with_the_plan_wall() -> None:
    """整面寬的使用者分區（腰板、上段）跟著平面牆一起縮：內縮比原房深不算放不下。"""
    project = _inset_project(0.8, {"x0": (4.0, 3.0, [Box("dado", (0.0, 4.0), (0.0, 1.0)),
                                                    Box("upper", (0.0, 4.0), (1.0, 3.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0), _deeper(project, 1.0), replace_plan=True),
                           project, plan_searched=True)
    assert short == 0.0


def test_partial_band_is_still_short_when_cut_more() -> None:
    """只佔一段的分區照舊：被平面多裁就算放不下（對照）。"""
    project = _inset_project(0.8, {"x0": (4.0, 3.0, [Box("band", (0.5, 3.0), (0.0, 1.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0), _deeper(project, 1.0), replace_plan=True),
                           project, plan_searched=True)
    assert short == pytest.approx(0.2, abs=1e-9)


def test_full_width_band_shrinks_when_the_original_room_had_no_inset() -> None:
    """原房沒有內縮時，整面寬的腰板照樣跟著平面牆一起縮：候選兩側各內縮 1 m 不算放不下。"""
    project = _inset_project(0.0, {"x0": (4.0, 3.0, [Box("dado", (0.0, 4.0), (0.0, 1.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0), _deeper(project, 1.0), replace_plan=True),
                           project, plan_searched=True)
    assert short == 0.0


def test_partial_band_matching_the_candidate_width_is_not_full_width() -> None:
    """原房只佔一段的分區，候選外框縮到剛好等於它時不算整面寬：比原房多裁的照舊算放不下。"""
    # 原房前牆 4 m、兩側各內縮 0.8 m，分區 u 0–3 只佔一段；候選外框寬 3 m、內縮照舊，分區剛好等於候選牆寬。
    project = _inset_project(0.8, {"x0": (4.0, 3.0, [Box("band", (0.0, 3.0), (0.0, 1.0))])})
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)), project, plan_searched=False)
    assert short == pytest.approx(0.8, abs=1e-9)
