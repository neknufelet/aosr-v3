"""#1202-1：可最佳化材料的總深剛好等於上限，從材料庫一路照收到搜尋真的開得起來（不再存得進、開跑才拒）。

棉 50 毫米加空腔 1.5 毫米、上限 51.5 毫米：兩個數相加多出一格浮點尾數（0.051500000000000004，恰是上限往上的下一個浮點數）。
材料庫、接成家族（``FamilySettings``）、開跑核材料（``run.check_user_families``）、起跑設計（``designs_for``）、
起點投影（``project_to_limits``）、取規格（``snap_to_specs``）、重調盒界、候選與換樣板（``template_rounds.swap``）
都用同一條比法（設定層 ``exceeds_depth_cap``：只放過這一格，不另加容差數字）。
三格：最薄排法剛好等於上限（``minimum``）、只有初值剛好等於（``initial``）、沒有浮點尾數本來就剛好等於（``exact``，
0.05＋0.05 恰是 0.1，修前修後都收，確認不受影響）。
控制組：上限少 0.1 毫米，或上限往下一個浮點數（總深就比上限多兩格浮點），材料庫與搜尋照擋——上限本身沒有放寬。
開跑核材料要開雙精度，走既有的子行程探針（``test_material_gradient_library._probe``）；其餘只用 numpy，在這個行程裡算。
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings, stack_total
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import start_config
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import fitting_thicknesses
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials import library, search_library
from aosr.materials.construction_models import Assembly, ConstantImpedance, SurfaceMaterial
from tests.engine._extra_family_cases import (
    PLATE, PLATE_EXTRA, _designs as _extras_designs, _family as _extras_family, _settings as _extras_settings,
)
from tests.engine._start_designs import box_points
from tests.engine.test_material_gradient_library import _probe

_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
WOOL = "trial_wool_at_cap"
CAP = 0.0515
START = "glass_wool_48k_50mm_gap50"
# 格名 → (空腔初值, 上限, 最薄排法也剛好等於上限)。
CELLS = {"minimum": (0.0015, CAP, True), "initial": (0.0015, CAP, False), "exact": (0.05, 0.1, True)}


def _document(cell: str, *, cap: float | None = None) -> dict[str, object]:
    """自編的一筆可最佳化材料：棉厚 50 毫米不調；空腔初值照格，最薄排法也是那個空腔（``minimum``／``exact``）或可以沒有空腔。"""
    cavity, own_cap, at_minimum = CELLS[cell]
    return {"kind": "optimizable", "id": WOOL, "label": "貼上限試棉（自編）", "provenance": "model", "source": "考卷自編",
            "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
            "porous_thickness": {"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05},
            "cavity": {"adjustable": True, "range_m": [cavity if at_minimum else 0.0, 0.05 + cavity], "initial_m": cavity},
            "max_total_depth_m": own_cap if cap is None else cap}


def _write_library(folder: Path, document: dict[str, object]) -> Path:
    path = folder / "materials.json"
    path.write_text(json.dumps({"schema_version": library.SCHEMA_VERSION, "materials": [document]}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _chosen(folder: Path, cell: str) -> search_library.SearchMaterials:
    """正式那條路：材料庫檔寫進 ``tmp_path``、讀回、接成搜尋家族。"""
    entries = search_library.read_user_entries(_write_library(folder, _document(cell)))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    return search_library.with_user_materials(settings, start_config.presets_table(), entries)


def _kept() -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=12348.0) for wall in Wall.all()}


@pytest.mark.parametrize("cell", tuple(CELLS))
def test_optimizable_material_at_the_cap_saves_and_becomes_a_family(tmp_path: Path, cell: str) -> None:
    """剛好等於上限：材料庫讀得回這一筆，接成搜尋家族照收，家族的總深上限就是材料自己的那一個。"""
    entries = search_library.read_user_entries(_write_library(tmp_path, _document(cell)))
    assert [entry.id for entry in entries] == [WOOL]
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    chosen = search_library.with_user_materials(settings, presets, entries)
    family = chosen.settings.family_by_id(WOOL)
    cavity, cap, _ = CELLS[cell]
    assert (family.max_total_depth_m, family.initial_thickness_m, family.initial_cavity_m) == (cap, 0.05, cavity)
    assert chosen.entries == entries


@pytest.mark.parametrize("cell", ("minimum", "initial"))
@pytest.mark.parametrize("cap", (0.0514, math.nextafter(CAP, 0.0)), ids=("tenth_mm_under", "one_float_under"))
def test_optimizable_material_over_the_cap_is_still_refused(tmp_path: Path, cell: str, cap: float) -> None:
    """控制組：上限少 0.1 毫米，或上限往下一個浮點數（總深比上限多兩格浮點），材料庫照擋、讀不進來，搜尋不開。"""
    document = _document(cell, cap=cap)
    with pytest.raises(ValidationError, match="最薄排法的總深" if cell == "minimum" else "初值總深"):
        _ENTRY.validate_python(document)
    with pytest.raises(search_library.MaterialsRefused, match="讀不進來"):
        search_library.read_user_entries(_write_library(tmp_path, document))


@pytest.mark.parametrize("cell", tuple(CELLS))
def test_pre_search_material_check_accepts_the_family_at_the_cap(tmp_path: Path, cell: str) -> None:
    """開跑核材料（``run.check_user_families``，雙精度子行程）：剛好等於上限的家族建得起樣板、初值可行、物理算得出。"""
    entries = search_library.read_user_entries(_write_library(tmp_path, _document(cell)))
    assert _probe(tmp_path, list(entries)) == {"ok": True}


def _start_designs(chosen: search_library.SearchMaterials, caps: dict[str, float] | None) -> tuple[SurfaceDesign, ...]:
    """起跑設計（``designs_for``，六面都是這一族）；``caps`` 是個案上限（面名 → 公尺）。"""
    return start_config.designs_for((WOOL,) * 6, chosen.settings, kept=_kept(), table=chosen.presets, max_depths=caps)


@pytest.mark.parametrize("cell", tuple(CELLS))
@pytest.mark.parametrize("case_cap", (False, True), ids=("own_cap", "case_cap_equal"))
def test_search_start_at_the_cap_is_feasible(tmp_path: Path, cell: str, case_cap: bool) -> None:
    """搜尋起點：起跑設計建得起；樣板初值可行；起點投影、取規格之後都可行，重調盒界與候選建得起。
    ``case_cap_equal`` 是地板再給一個跟材料自己一樣的個案上限（生效上限取兩邊較嚴，一樣大）。"""
    chosen = _chosen(tmp_path, cell)
    designs = _start_designs(chosen, {"floor": CELLS[cell][1]} if case_cap else None)
    theta = descent.baseline_theta(designs)
    assert descent.is_feasible(theta, designs)
    lower, upper = descent.design_bounds(designs)
    projected = descent.project_to_limits(theta, lower, upper, descent.depth_limits(designs))
    assert descent.is_feasible(projected, designs)
    snapped = descent.snap_to_specs(projected, designs)
    assert descent.is_feasible(snapped.theta, designs)
    assert [choice.thickness_m for choice in snapped.surfaces] == [0.05] * 6
    descent.retune_bounds(snapped.theta, designs)
    family = chosen.settings.family_by_id(WOOL)
    assert fitting_thicknesses(family.thicknesses_m, family.max_total_depth_m, family.cavity_range_m[0]) == (0.05,)
    assert loop.candidates_from_gradient(snapped.theta, np.zeros_like(snapped.theta), designs, chosen.settings) == ()


@pytest.mark.parametrize("cell", tuple(CELLS))
@pytest.mark.parametrize("case_cap", (False, True), ids=("own_cap", "case_cap_equal"))
def test_template_swap_into_the_family_at_the_cap(tmp_path: Path, cell: str, case_cap: bool) -> None:
    """換樣板：從內建 48K 棉起跑、把地板換成剛好等於上限的這一族，新 θ 可行；有個案上限時走投影那一把。"""
    chosen = _chosen(tmp_path, cell)
    kept = _kept()
    start = start_config.designs_for((START,) * 6, chosen.settings, kept=kept, table=chosen.presets)
    context = rounds.TemplateContext(chosen.settings, chosen.presets, {wall.wall_name(): item for wall, item in kept.items()},
                                     lambda designs: pytest.fail("換樣板不應求值"), max_depths={"floor": CELLS[cell][1]} if case_cap else None)
    designs, theta = rounds.swap(start, descent.baseline_theta(start), "floor", WOOL, context)
    assert descent.is_feasible(theta, designs)


def test_search_start_one_float_under_the_cap_is_still_refused(tmp_path: Path) -> None:
    """控制組（搜尋那一層）：個案上限往下一個浮點數，最薄排法就比它多出兩格浮點，起跑設計照擋；
    把設計的上限換成那一格，可行判準、起點投影、取規格也照擋——只放過剛好等於上限多出的那一格。"""
    chosen = _chosen(tmp_path, "minimum")
    under = math.nextafter(CAP, 0.0)
    with pytest.raises(ValueError, match="放不下家族"):
        _start_designs(chosen, {"floor": under})
    designs = tuple(replace(design, max_total_depth_m=under) for design in _start_designs(chosen, None))
    theta = descent.baseline_theta(designs)
    assert not descent.is_feasible(theta, designs)
    lower, upper = descent.design_bounds(designs)
    with pytest.raises(ValueError, match="沒有交集"):
        descent.project_to_limits(theta, lower, upper, descent.depth_limits(designs))
    with pytest.raises(ValueError, match="放得進總深度上限"):
        descent.snap_to_specs(theta, designs)


@pytest.mark.parametrize("cell", tuple(CELLS))
def test_surrogate_training_sets_at_the_cap_build(tmp_path: Path, cell: str) -> None:
    """剛好等於上限的這一族，搜尋盒子裡走得到的每一點都匯出得了材料（``minimum`` 格的空腔都落在下界，厚度加空腔恰好多上限
    一格浮點，要收）。原本拿舊替身的訓練組考，訓練隨舊替身退場後改拿盒子的初值、兩端與抽樣點（#2216）。"""
    chosen = _chosen(tmp_path, cell)
    designs = _start_designs(chosen, None)
    for theta in box_points(designs):
        materials = materials_from_surfaces(designs, theta, chosen.settings)
        assert len(materials) == 6 and all(isinstance(item, Assembly) for item in materials.values())


# 建議總深兩端（#1468 家族深度第二段 ③）：格名 → (棉厚, 空腔範圍, 空腔初值, 合計最深, 建議總深, 收不收)。
# 前兩格：棉 0.1＋空腔下界 0.05 得 0.15000000000000002，比建議總深 0.15 多一格浮點尾數；第三格：棉 0.02＋空腔上界 0.12 得
# 0.13999999999999999，比建議總深 0.14 少一格。後兩格是控制組：建議總深真的比最淺排法淺、比最深排法深，照擋。
SUGGESTED_CASES: dict[str, tuple[float, tuple[float, float], float, float | None, float, bool]] = {
    "low_end_cap_equal": (0.1, (0.05, 0.2), 0.05, 0.15, 0.15, True),
    "low_end_cap_wide": (0.1, (0.05, 0.2), 0.05, 0.3, 0.15, True),
    "high_end": (0.02, (0.0, 0.12), 0.12, None, 0.14, True),
    "low_end_under": (0.1, (0.05, 0.2), 0.05, 0.3, 0.14, False),
    "high_end_over": (0.02, (0.0, 0.12), 0.12, None, 0.1401, False),
}


def suggested_document(case: str) -> dict[str, object]:
    """自編的一筆可最佳化材料：棉厚不調、空腔可調，合計最深與建議總深照格（瀏覽器那一題拿同一份比前端）。"""
    wool, cavity, initial, cap, suggested, _ = SUGGESTED_CASES[case]
    return _document("exact") | {
        "porous": {"kind": "porous", "thickness_m": wool, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": False, "range_m": [wool, wool], "initial_m": wool},
        "cavity": {"adjustable": True, "range_m": list(cavity), "initial_m": initial},
        "max_total_depth_m": cap, "suggested_total_depth_m": suggested}


@pytest.mark.parametrize("case", tuple(SUGGESTED_CASES))
def test_suggested_depth_ends_use_the_shared_rule(case: str) -> None:
    """#1468 家族深度第二段 ③（審查 M2）：建議總深寫的剛好是層能排的最淺（或最深）那個十進位數，層照寫下來相加多（或少）
    一格浮點尾數，修前拒收「建議總深 0.15 排不出來：層能排的範圍 0.15000000000000002～…」，修後照共用比法收；
    真的排不出來的照擋。"""
    document = suggested_document(case)
    assert (0.1 + 0.05, 0.02 + 0.12) == (0.15000000000000002, 0.13999999999999999)
    if SUGGESTED_CASES[case][-1]:
        entry = _ENTRY.validate_python(document)
        assert isinstance(entry, library.OptimizableEntry) and entry.suggested_total_depth_m == SUGGESTED_CASES[case][4]
        return
    with pytest.raises(ValidationError, match="建議總深"):
        _ENTRY.validate_python(document)


# 有不調的層的面（#1468 家族深度第二段，審查 M1）：上限扣掉不調的層得到的「頂」只拿來產生數值（切空腔、投影、重調盒界），
# 照主線的嚴格算法；收不收另外照 exceeds_depth_cap(stack_total(…, 不調的層), 上限) 判。兩種面：舊家族 48K 棉（棉厚＋空腔，
# 投影走二維那一支、取規格走 _depth_room）與板厚可調的合成家族（棉厚＋空腔＋板厚，投影走 project_sum、取規格走
# cavity_with_extras）。上限與不調的層是審查原文那兩組數字（合成題，不求值）。
LAYERED_KINDS = ("wool", "plate")


def _layered_designs(kind: str, cap: float, fixed: float) -> tuple[SurfaceDesign, ...]:
    """地板貼這一種面、其餘剛性，上限換成 ``cap``、不調的層換成 ``fixed``。"""
    if kind == "wool":
        designs = surface_design.wall_designs_from_presets((START, None, None, None, None, None),
                                                   load_material_gradient_settings(config_path("material_gradient.toml")),
                                                   load_construction_presets(config_path("construction_presets.toml")))
    else:
        designs = _extras_designs(_extras_settings(_extras_family(PLATE, [PLATE_EXTRA])), PLATE)
    return tuple(replace(design, max_total_depth_m=cap, fixed_depth_m=fixed) if design.material is not None else design
                 for design in designs)


def _stack(theta: np.ndarray, design: SurfaceDesign, fixed: float) -> float:
    """地板那一面的總深，照 ``stack_total`` 的加法：棉厚＋空腔，再加板厚，最後加不調的層。"""
    count = len(design.variables)
    return stack_total(float(theta[0]), float(theta[1]), [float(value) for value in theta[2:count]], fixed)


@pytest.mark.parametrize("kind", LAYERED_KINDS)
def test_layered_face_values_never_pass_the_cap(kind: str) -> None:
    """上限 0.15、不調的層 0.05：修前頂照共用比法推成 0.10000000000000002（主線 0.09999999999999999），投影、取規格切空腔與
    重調盒界都切到這個頂，產生的總深 0.15000000000000002 超過上限。修後頂照主線嚴格算，切出來的空腔（高於空腔下界）總深用
    純加法比不超過 0.15（這裡刻意不用 exceeds_depth_cap：那一條放過一格，修前也會綠）。空腔放在下界的那一組是「合法規格＋
    下界」本來的十進位數（棉 0.1＋空腔 0＋不調的層 0.05 得 0.15000000000000002），不是切出來的，照共用比法收、判可行
    （協調方定案：規格本身的值剛好等於上限、一格尾數內就收；切出來的值照主線嚴格切，不准產生超上限的值）。
    舊家族那一格另外點名：從棉 0.1 取規格，棉照樣是 0.1（不被退回 0.05，主線拿扣過的頂嚴格比會退）、空腔就是下界 0
    （修前切到頂得 1.3877787807814457e-17，是切出來的、總深 0.15000000000000002）、可行。"""
    designs = _layered_designs(kind, 0.15, 0.05)
    design = designs[0]
    lower, upper = descent.design_bounds(designs)
    limits = descent.depth_limits(designs)
    projected = descent.project_to_limits(upper.copy(), lower, upper, limits)
    assert _stack(projected, design, 0.05) <= 0.15, projected.tolist()
    for thickness in design.legal_thicknesses_m:
        theta = upper.copy()
        theta[0] = thickness
        snapped = descent.snap_to_specs(theta, designs).theta
        assert snapped[1] == lower[1] or _stack(snapped, design, 0.05) <= 0.15, (thickness, snapped.tolist())
        assert descent.is_feasible(snapped, designs)
        widest = snapped.copy()
        widest[1] = descent.retune_bounds(snapped, designs)[1][1]
        assert widest[1] == lower[1] or _stack(widest, design, 0.05) <= 0.15, (thickness, widest.tolist())
    if kind == "wool":
        theta = upper.copy()
        theta[0] = 0.1
        at_floor = descent.snap_to_specs(theta, designs).theta
        assert at_floor.tolist() == [0.1, float(lower[1])], at_floor.tolist()
        assert _stack(at_floor, design, 0.05) == math.nextafter(0.15, math.inf)
        assert descent.is_feasible(at_floor, designs)


@pytest.mark.parametrize("kind", LAYERED_KINDS)
def test_layered_face_start_exactly_at_the_cap_is_kept(kind: str) -> None:
    """上限 0.12、不調的層 0.022：「棉＋空腔（＋板厚）」0.098 加不調的層恰是 0.12。修前頂推成 0.09799999999999999（主線 0.098），
    起點判成超過上限（``descent_start`` 先問 ``_within_limits``），被投影推成 0.0979…9。修後起點不動、可行、取規格也不動。"""
    designs = _layered_designs(kind, 0.12, 0.022)
    design = designs[0]
    theta = np.asarray([0.05, 0.048] if kind == "wool" else [0.05, 0.045, 0.003])
    assert _stack(theta, design, 0.022) == 0.12
    lower, upper = descent.design_bounds(designs)
    limits = descent.depth_limits(designs)
    assert descent._within_limits(theta, limits)
    assert descent.project_to_limits(theta, lower, upper, limits).tolist() == theta.tolist()
    assert descent.is_feasible(theta, designs)
    assert descent.snap_to_specs(theta, designs).theta.tolist() == theta.tolist()
