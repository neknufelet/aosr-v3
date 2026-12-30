"""#1468：多層家族（#1564：其他可調參數或不調的層）也照共用比法，材料庫、家族設定、搜尋一條尺走到底。

共用比法是 ``config.material_gradient.exceeds_depth_cap``：各層照寫下來相加，剛好等於上限時多出的那一格浮點尾數照收，
不另加容差數字。多層的面放不放得進（``extra_depth.fits_with_extras``、``depth_fit._snap_fits``）、可行判準（``is_feasible``）
與投影最淺那一角（``extra_depth.project_sum``、``project_to_limits``）都把不調的層加回去對原上限照它判（``stack_total``，
#1468 審查 M1）；上限扣掉不調的層的頂（``room_under_fixed``）只產生數值，照嚴格比算。
三格情境都是可調 VPR（鋼板 1.5 毫米＋背襯，上限 51.5 毫米，0.05＋0.0015 得 0.051500000000000004）：
只調背襯（鋼板是不調的層）、板重調（鋼板板厚是其他可調參數）、背襯規格 3／5 公分的取規格退步探針。
控制組：上限往下一個浮點數（總深多兩格）或少 0.1 毫米，照擋——上限本身沒有放寬。
數字全部自編（同 ``test_material_library_vpr``），不是任何真房間或文獻的值。只用 numpy，在這個行程裡算、不求值。
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from aosr.geometry.shoebox import Wall
from aosr.gradient import descent
from aosr.gradient import start_config
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import family_fit
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials import search_library
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from tests.engine.test_material_library_vpr import VPR, _backing, _mass, _plate, _thickness, _vpr
from tests.engine._start_designs import box_points
from tests.engine.test_vpr_search_family import _designs, _load, _materials

CAP = 0.0515
UNDER = math.nextafter(CAP, 0.0)


def _backing_only(cap: float, low: float = 0.05) -> dict[str, object]:
    """只調背襯（產品規格 ``low``／5 或 8 公分）：鋼板板重不調，接成家族時是不調的層 1.5 毫米。"""
    high = 0.08 if low == 0.05 else 0.05
    return _vpr(layers=[_plate(), _backing(low)], variables=[_thickness(range=[low, high], choices=[low, high], initial=low)],
                max_total_depth_m=cap)


def _with_cap(designs: tuple[SurfaceDesign, ...], cap: float) -> tuple[SurfaceDesign, ...]:
    """有樣板的那一面換一個總深上限（沒有樣板的面不收上限，原樣留著）。"""
    return tuple(replace(design, max_total_depth_m=cap) if design.material is not None else design for design in designs)


def test_backing_only_family_fits_a_cap_equal_to_its_depth() -> None:
    """(1) 只調背襯：背襯 5 公分＋不調的鋼板 1.5 毫米，個案上限 51.5 毫米。修前「上限扣不調的層」那條路
    （``room_under_fixed`` 得 0.049999999999999996，再嚴格比）說放不下，修後照共用比法放得下；材料自己寫 51.5 毫米也收，
    起點可行、取規格不動它。控制組：上限往下一個浮點數、少 0.1 毫米照擋。"""
    family = _materials(_load(_backing_only(0.05 + 0.0015))).settings.family[-1]
    assert (family.extra, family.fixed_depth_m, 0.05 + 0.0015) == ((), 0.0015, 0.051500000000000004)
    assert family_fit(family, CAP).usable
    assert not family_fit(family, UNDER).usable
    designs = _designs(_materials(_load(_backing_only(CAP))))
    theta = descent.baseline_theta(designs)
    assert theta.tolist() == [0.05] and descent.is_feasible(theta, designs)
    assert descent.snap_to_specs(theta, designs).theta.tolist() == [0.05]
    for cap in (UNDER, 0.0514):
        with pytest.raises(ValidationError, match="最薄排法的總深"):
            _load(_backing_only(cap))


def test_plate_tuned_start_at_the_cap_is_feasible() -> None:
    """(2) 板重調：背襯 5 公分＋鋼板板厚初值 1.5 毫米（其他可調參數），初值總深 0.051500000000000004、上限 51.5 毫米。
    材料庫收、接成搜尋家族也收，起點可行、取規格不動它、起點投影後可行。控制組：設計的上限換成往下一個浮點數，起點不可行；
    材料寫那個上限照擋。"""
    entry = _load(_vpr(layers=[_plate(), _backing(0.05)], variables=[_mass()], max_total_depth_m=CAP))
    assert search_library.vpr_search_family(entry)[0].max_total_depth_m == CAP
    designs = _designs(_materials(entry))
    theta = descent.baseline_theta(designs)
    assert theta.tolist() == [0.05, 0.0015] and theta[0] + theta[1] == 0.051500000000000004
    assert descent.is_feasible(theta, designs)
    assert descent.snap_to_specs(theta, designs).theta.tolist() == theta.tolist()
    lower, upper = descent.design_bounds(designs)
    assert descent.is_feasible(descent.project_to_limits(theta, lower, upper, descent.depth_limits(designs)), designs)
    under = _with_cap(designs, UNDER)
    assert not descent.is_feasible(theta, under)
    with pytest.raises(ValidationError, match="初值總深"):
        _load(_vpr(layers=[_plate(), _backing(0.05)], variables=[_mass()], max_total_depth_m=UNDER))


def test_snapping_a_layered_face_lands_on_a_feasible_spec() -> None:
    """(3) 退步探針：背襯規格 3／5 公分、初值 3 公分、上限 51.5 毫米，鋼板是不調的層（沒有算深度的其他參數，
    取規格走 ``fits_with``；修 #1468 審查 M1 前退回 ``thickness_fits`` 拿扣過的頂比，之後走 ``fits_with_extras``
    把不調的層加回去對原上限比）。從 0.0499 取規格得 5 公分，可行判準也要判可行——
    合併 #1564 之後取規格放寬、可行判準嚴格，兩邊判得不一樣。控制組：上限往下一個浮點數，退到 3 公分、5 公分不可行。"""
    designs = _designs(_materials(_load(_backing_only(CAP, low=0.03))))
    near = np.asarray([0.0499])
    snapped = descent.snap_to_specs(near, designs)
    assert snapped.theta.tolist() == [0.05]
    assert descent.is_feasible(snapped.theta, designs)
    under = _with_cap(designs, UNDER)
    assert descent.snap_to_specs(near, under).theta.tolist() == [0.03]
    assert not descent.is_feasible(np.asarray([0.05]), under)


def _kept() -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=12348.0) for wall in Wall.all()}


@pytest.mark.parametrize("tuned", ("backing", "plate"))
@pytest.mark.parametrize("case_cap", (False, True), ids=("own_cap", "case_cap_equal"))
def test_search_start_swap_and_training_at_the_cap(tuned: str, case_cap: bool) -> None:
    """開跑那幾條路（同 ``test_family_depth_cap`` 對舊家族走的那一串）：剛好等於上限的可調 VPR（只調背襯、板重調）
    起跑設計建得起、起點投影與取規格後可行、重調盒界建得起；從內建 48K 棉把地板換成這一族可行；盒子裡走得到的每一點都匯出得了材料。
    ``case_cap_equal`` 是地板再給一個跟材料自己一樣的個案上限。修前只調背襯那一格：無空腔的面起點投影嚴格切到
    扣掉鋼板的上限（0.049999999999999996），切到盒界下限 5 公分外面，取規格拒收「θ 超出盒界」。"""
    variables = [_thickness(range=[0.05, 0.08], choices=[0.05, 0.08], initial=0.05)] if tuned == "backing" else [_mass()]
    entry = _load(_vpr(layers=[_plate(), _backing(0.05)], variables=variables, max_total_depth_m=CAP))
    chosen = _materials(entry)
    caps = {"floor": CAP} if case_cap else None
    designs = start_config.designs_for((VPR,) * 6, chosen.settings, kept=_kept(), table=chosen.presets, max_depths=caps)
    theta = descent.baseline_theta(designs)
    assert descent.is_feasible(theta, designs)
    lower, upper = descent.design_bounds(designs)
    projected = descent.project_to_limits(theta, lower, upper, descent.depth_limits(designs))
    assert descent.is_feasible(projected, designs)
    snapped = descent.snap_to_specs(projected, designs)
    assert descent.is_feasible(snapped.theta, designs)
    descent.retune_bounds(snapped.theta, designs)
    start = start_config.designs_for(("glass_wool_48k_50mm_gap50",) * 6, chosen.settings, kept=_kept(), table=chosen.presets)
    context = rounds.TemplateContext(chosen.settings, chosen.presets, {wall.wall_name(): item for wall, item in _kept().items()},
                                     lambda designs: pytest.fail("換樣板不應求值"), max_depths=caps)
    swapped, swapped_theta = rounds.swap(start, descent.baseline_theta(start), "floor", VPR, context)
    assert descent.is_feasible(swapped_theta, swapped)
    for point in box_points(designs):
        assert len(materials_from_surfaces(designs, point, chosen.settings)) == 6
