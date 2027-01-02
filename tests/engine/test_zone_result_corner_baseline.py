"""切角房的原牆基準要把斜牆也換回原方案的（Astra 補審第十二批 #1096 第 7 條）。

修前基準沿用設計那一份的平面：原方案斜牆 2100、設計改成 480，基準的斜牆還是 480，判成「每一區都跟原牆一樣」。
數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.build_list import build_list
from aosr.gui.zone_construction import resolve_original_walls
from aosr.gui.zone_result import Baseline, BaselineRefused, derive_baseline, original_walls
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.scattering import MaterialScattering
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._zone_result_cases import mounted, original_x0
from tests.engine._zoned_report_cases import small_scheme

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT = {"along_end_m": 0.6, "along_side_m": 0.6}
S = MaterialScattering(value=0.4, source="考卷自填")


def _corner(material: object, scattering: MaterialScattering | None = None) -> dict[str, object]:
    document: dict[str, object] = {"material": material}
    if scattering is not None:
        document["scattering"] = scattering.model_dump(mode="json")
    return document


def _planned(scheme_id: str, corners: dict[str, dict[str, object]] | None, *, back_left: dict[str, float] = CUT,
             base: Scheme | None = None) -> Scheme:
    plan = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": back_left, "back_right": NO_CUT,
        "corner_materials": corners})
    document = (base or small_scheme(zoned=True)).model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document | {"scheme_id": scheme_id})


def _constant(value: float) -> dict[str, object]:
    return ConstantImpedance(impedance_pa_s_m=value).model_dump(mode="json")


def _pointed(design: Scheme, original: Scheme) -> Baseline:
    return derive_baseline(design, original_walls(original, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY))


def test_the_baseline_takes_the_slanted_wall_from_the_original_scheme() -> None:
    """抓基準沿用設計的斜牆：只改了斜牆（2100→480），基準要換回 2100、算動過。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    baseline = _pointed(design, original)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=2100.0)
    assert baseline.changed


def test_only_the_slanted_walls_scattering_differing_still_counts_as_changed() -> None:
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(2100.0), S)})
    baseline = _pointed(design, original)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].scattering is None and baseline.changed
    assert not _pointed(original, original).changed


def test_a_different_plan_is_refused_by_name() -> None:
    """平面（推牆、切角）對不上就不比：斜牆對不到原方案哪一面。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))}, back_left={"along_end_m": 0.7, "along_side_m": 0.7})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    with pytest.raises(BaselineRefused, match="平面"):
        _pointed(design, original)
    with pytest.raises(BaselineRefused, match="平面"):
        _pointed(design, small_scheme(zoned=True))


def test_without_an_original_a_mounted_slanted_wall_is_unwrapped_like_the_zones() -> None:
    """沒指原方案：斜牆是貼在原牆上的構造就拆回原牆（散射不帶，同逐區）；不是構造就照舊。"""
    wall = original_x0()
    design = _planned("design", {"back_left": _corner(mounted(wall).model_dump(mode="json"), S)})
    plan = derive_baseline(design).scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == wall and plan.corner_materials["back_left"].scattering is None
    assert derive_baseline(design).changed
    kept = _planned("design", {"back_left": _corner(_constant(480.0))})
    assert not derive_baseline(kept).changed


def _front_right(scheme_id: str, corners: dict[str, dict[str, object]] | None, base: Scheme) -> Scheme:
    """前牆 y0、切 front_right（那一側的側牆是 x0）。"""
    plan = RoomPlan.model_validate({
        "front_wall": "y0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": CUT, "back_left": NO_CUT, "back_right": NO_CUT, "corner_materials": corners})
    document = base.model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document | {"scheme_id": scheme_id})


def _whole_x0(material: object) -> Scheme:
    document = small_scheme(zoned=True).model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["x0"] = [{"area": "whole_wall", "material": material}]
    return Scheme.model_validate(document)


def test_an_original_whose_slanted_wall_follows_its_side_wall_fills_it_in() -> None:
    """抓原方案斜牆沒寫（跟側牆走）、設計把那一側側牆分了區：基準斜牆沒材質、整份拒比（審查）。補成原方案側牆那一種。"""
    side = mounted(original_x0()).model_dump(mode="json")
    original = _front_right("orig", None, _whole_x0(side))
    design = _front_right("design", {"front_right": _corner(_constant(480.0))}, small_scheme(zoned=True))
    baseline = _pointed(design, original)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["front_right"].material == mounted(original_x0()) and baseline.changed


def test_pinning_the_slanted_wall_to_what_the_side_wall_already_gives_is_not_a_change() -> None:
    """抓設計把斜牆寫死成原方案側牆同一種，仍判動過、白開一場基準（審查）。"""
    wall = original_x0()
    # 地板貼一層（兩份一樣），方案才不會被正規化成六個數字（六個數字的非長方形原方案另有限制，不在這一題）。
    base = small_scheme(zoned=True).model_dump(mode="json")
    base["scene"]["surface_zones_by_wall"]["x0"] = [{"area": "whole_wall", "material": wall.model_dump(mode="json")}]
    floor = base["scene"]["surface_zones_by_wall"]["floor"][0]["material"]
    base["scene"]["surface_zones_by_wall"]["floor"] = [{"area": "whole_wall", "material": mounted(
        ConstantImpedance.model_validate(floor)).model_dump(mode="json")}]
    shared = Scheme.model_validate(base)
    original = _front_right("orig", None, shared)
    design = _front_right("design", {"front_right": _corner(wall.model_dump(mode="json"))}, shared)
    assert not _pointed(design, original).changed


def test_the_route_that_reads_the_original_keeps_its_slanted_walls() -> None:
    """抓結果頁讀原方案的那一條（``resolve_original_walls``）把原方案的場景放進設計時留了設計的平面：原方案斜牆 2100、
    設計改 480，基準的斜牆還是 480、判成「沒動」（逐塊審主線第一步 #1，兩輪）。直接呼叫 ``original_walls`` 的題目抓不到。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    walls = resolve_original_walls(original, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    baseline = derive_baseline(design, walls)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=2100.0)
    assert baseline.changed


def test_the_route_that_reads_the_original_refuses_a_different_cut() -> None:
    """同一條路：原方案切角 0.7、設計 0.6，斜牆對不上，要拒比，不能拿設計的切法照比。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))}, back_left={"along_end_m": 0.7, "along_side_m": 0.7})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    with pytest.raises(BaselineRefused):
        derive_baseline(design, resolve_original_walls(original, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY))


def test_a_changed_slanted_wall_is_in_the_build_list() -> None:
    """抓斜牆改了、結果頁施工清單卻是空的（逐塊審主線第四步 Astra 高 4a-01）：總覽寫「沒有貼東西」、3D 與 CSV 也沒有它。
    修後斜牆照分區那樣進施工清單：貼哪裡寫角名、面積＝斜邊長乘房高、3D 那一塊帶斜牆地板上兩端（房間座標）。"""
    from aosr.gui.build_list import build_list
    scheme = _planned("design", {"back_left": _corner(mounted(original_x0()).model_dump(mode="json"))})
    baseline = derive_baseline(scheme)
    assert baseline.corner_changed
    built = build_list(baseline, scheme, ())
    assert built is not None
    room = scheme.scene.room_m
    area = math.hypot(CUT["along_end_m"], CUT["along_side_m"]) * room.Lz
    row = next(item for item in built.rows if "左後斜牆" in item.where_text)
    assert row.area_text == f"{area:.1f} m²" and row.where_text == "左後斜牆"
    (patch,) = row.patches
    # 前牆 x0、後牆 xL、左牆 y0：左後角在 (Lx, 0)，沿後牆切 0.6 到 (Lx, 0.6)、沿左牆切 0.6 到 (Lx − 0.6, 0)。
    assert patch.wall == "back_left" and patch.ends_m is not None
    assert {tuple(round(value, 9) for value in end) for end in patch.ends_m} == {
        (round(room.Lx, 9), round(CUT["along_end_m"], 9)), (round(room.Lx - CUT["along_side_m"], 9), 0.0)}
    assert patch.u_m == pytest.approx((0.0, area / room.Lz)) and patch.v_m == (0.0, room.Lz)
    zones = sum(zone.area_m2 for zone in baseline.zones if zone.design != zone.baseline and zone.area_m2 > 0.0)
    assert built.lead_text == f"貼 {zones + area:.1f} m² 以後"


def test_an_unchanged_slanted_wall_is_not_in_the_build_list() -> None:
    """控制組：斜牆跟基準一樣就不列（斜牆那一格有，只是沒改）。"""
    from aosr.gui.build_list import build_list
    scheme = _planned("design", {"back_left": _corner(original_x0().model_dump(mode="json"))})
    baseline = derive_baseline(scheme)
    assert not baseline.corner_changed and [corner.corner for corner in baseline.corners] == ["back_left"]
    built = build_list(baseline, scheme, ())
    assert built is None or all("斜牆" not in row.where_text for row in built.rows)


def test_a_slanted_wall_that_follows_its_side_wall_is_counted_once() -> None:
    """抓斜牆沒自己給材質、跟著改過的側牆走時算兩次（複審 H1）：那一面斜牆的面積已算進側牆整面一區，施工清單的
    總面積要等於逐區面積加起來，不另列斜牆。"""
    from aosr.gui.build_list import build_list
    from aosr.gui.zone_areas import zone_areas
    from aosr.geometry.report_surfaces import WholeWallZone
    base = small_scheme(zoned=True)
    document = base.model_dump(mode="json")
    zones = document["scene"]["surface_zones_by_wall"]
    (whole,) = (WholeWallZone.model_validate(zone) for zone in zones["y0"])
    assert isinstance(whole.material, ConstantImpedance)
    zones["y0"] = [whole.model_copy(update={"material": mounted(whole.material)}).model_dump(mode="json")]
    scheme = _planned("design", None, base=Scheme.model_validate(document))
    baseline = derive_baseline(scheme)
    built = build_list(baseline, scheme, ())
    assert built is not None
    areas = zone_areas(scheme)
    changed = sum(areas.get((zone.wall, zone.zone_id), 0.0) for zone in baseline.zones if zone.design != zone.baseline)
    assert built.lead_text == f"貼 {changed:.1f} m² 以後"
    assert all("斜牆" not in row.where_text for row in built.rows)


def test_slanted_walls_with_different_scattering_get_separate_build_rows() -> None:
    scatterings = (MaterialScattering(value=0.2, source="考卷自填"), MaterialScattering(value=0.8, source="考卷自填"))
    corners = ("back_left", "back_right")
    design = _planned("design", {key: _corner(_constant(480.0), scattering)
                                 for key, scattering in zip(corners, scatterings, strict=True)})
    document = design.model_dump(mode="json")
    document["scene"]["plan"]["back_right"] = {"along_end_m": 0.4, "along_side_m": 0.6}
    design = Scheme.model_validate(document)
    document["scheme_id"] = "orig"
    document["scene"]["plan"]["corner_materials"] = {key: _corner(_constant(2100.0)) for key in corners}
    baseline = _pointed(design, Scheme.model_validate(document))
    built = build_list(baseline, design, ())
    assert built is not None
    assert len(built.rows) == 2, built.rows
    for corner, name in (("back_left", "左後斜牆"), ("back_right", "右後斜牆")):
        area = next(item.area_m2 for item in baseline.corners if item.corner == corner)
        row = next(row for row in built.rows if name in row.where_text)
        assert row.where_text == name and row.area_text == f"{area:.1f} m²"


def test_a_slanted_wall_only_changing_scattering_is_in_the_build_list() -> None:
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(2100.0), S)})
    built = build_list(_pointed(design, original), design, ())
    assert built is not None
    assert len(built.rows) == 1 and built.rows[0].where_text == "左後斜牆"
