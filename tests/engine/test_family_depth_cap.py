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
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.construction_presets import load_construction_presets
from aosr.config.construction_environment import construction_environment
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.material_gradient import (
    MOUNT_ON_WALL, MaterialGradientSettings, load_material_gradient_settings, room_under_fixed, stack_total,
)
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import run
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import fitting_thicknesses
from aosr.gradient.extra_depth import fits_with_extras
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.surrogate_coverage import (
    COVERAGE_VERSION, NOT_TRAINED_TEXT, SurrogateNotTrainedOn, check_covers, coverage_for, family_coverage, reachable_families,
)
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gradient.surrogate_training import FaceSpec, MaterialSet, TrainingSets
from aosr.materials import library, search_library
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.materials.search_library import LibraryPreset, PresetMaterial, SearchMaterials
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_zones_case import scheme
from tests.engine._surrogate_coverage import trained_on
from tests.engine.test_material_gradient_extras import PLATE, PLATE_EXTRA
from tests.engine.test_material_gradient_extras import _designs as _extras_designs
from tests.engine.test_material_gradient_extras import _family as _extras_family
from tests.engine.test_material_gradient_extras import _settings as _extras_settings
from tests.engine.test_material_gradient_library import _probe
from tests.engine.test_surrogate_training import SAMPLING, _user_sets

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
    return search_library.with_user_materials(settings, run.presets_table(), entries)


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
    return run.designs_for((WOOL,) * 6, chosen.settings, kept=_kept(), table=chosen.presets, max_depths=caps)


@pytest.mark.parametrize("cell", tuple(CELLS))
@pytest.mark.parametrize("case_cap", (False, True), ids=("own_cap", "case_cap_equal"))
def test_search_start_at_the_cap_is_feasible(tmp_path: Path, cell: str, case_cap: bool) -> None:
    """搜尋起點：起跑設計建得起；樣板初值可行；起點投影、取規格之後都可行，重調盒界與候選建得起，替身抽樣的厚度也收這一格。
    ``case_cap_equal`` 是地板再給一個跟材料自己一樣的個案上限（生效上限取兩邊較嚴，一樣大）。"""
    chosen = _chosen(tmp_path, cell)
    designs = _start_designs(chosen, {"floor": CELLS[cell][1]} if case_cap else None)
    theta = search.baseline_theta(designs)
    assert search.is_feasible(theta, designs)
    lower, upper = search.design_bounds(designs)
    projected = search.project_to_limits(theta, lower, upper, search.depth_limits(designs))
    assert search.is_feasible(projected, designs)
    snapped = search.snap_to_specs(projected, designs)
    assert search.is_feasible(snapped.theta, designs)
    assert [choice.thickness_m for choice in snapped.surfaces] == [0.05] * 6
    search.retune_bounds(snapped.theta, designs)
    family = chosen.settings.family_by_id(WOOL)
    assert fitting_thicknesses(family.thicknesses_m, family.max_total_depth_m, family.cavity_range_m[0]) == (0.05,)
    assert loop.candidates_from_gradient(snapped.theta, np.zeros_like(snapped.theta), designs, chosen.settings) == ()


@pytest.mark.parametrize("cell", tuple(CELLS))
@pytest.mark.parametrize("case_cap", (False, True), ids=("own_cap", "case_cap_equal"))
def test_template_swap_into_the_family_at_the_cap(tmp_path: Path, cell: str, case_cap: bool) -> None:
    """換樣板：從內建 48K 棉起跑、把地板換成剛好等於上限的這一族，新 θ 可行；有個案上限時走投影那一把。"""
    chosen = _chosen(tmp_path, cell)
    kept = _kept()
    start = run.designs_for((START,) * 6, chosen.settings, kept=kept, table=chosen.presets)
    context = rounds.TemplateContext(chosen.settings, chosen.presets, {wall.wall_name(): item for wall, item in kept.items()},
                                     lambda designs: pytest.fail("換樣板不應求值"), max_depths={"floor": CELLS[cell][1]} if case_cap else None)
    designs, theta = rounds.swap(start, search.baseline_theta(start), "floor", WOOL, context)
    assert search.is_feasible(theta, designs)


def test_search_start_one_float_under_the_cap_is_still_refused(tmp_path: Path) -> None:
    """控制組（搜尋那一層）：個案上限往下一個浮點數，最薄排法就比它多出兩格浮點，起跑設計照擋；
    把設計的上限換成那一格，可行判準、起點投影、取規格也照擋——只放過剛好等於上限多出的那一格。"""
    chosen = _chosen(tmp_path, "minimum")
    under = math.nextafter(CAP, 0.0)
    with pytest.raises(ValueError, match="放不下家族"):
        _start_designs(chosen, {"floor": under})
    designs = tuple(replace(design, max_total_depth_m=under) for design in _start_designs(chosen, None))
    theta = search.baseline_theta(designs)
    assert not search.is_feasible(theta, designs)
    lower, upper = search.design_bounds(designs)
    with pytest.raises(ValueError, match="沒有交集"):
        search.project_to_limits(theta, lower, upper, search.depth_limits(designs))
    with pytest.raises(ValueError, match="放得進總深度上限"):
        search.snap_to_specs(theta, designs)


@pytest.mark.parametrize("cell", tuple(CELLS))
def test_surrogate_training_sets_at_the_cap_build(tmp_path: Path, cell: str) -> None:
    """建替身那一步（``surrogate_training.TrainingSets.materials``）：剛好等於上限的這一族，訓練組與留出組每一組都建得出材料
    （``minimum`` 格的角點、最薄、隨機組空腔都落在下界，厚度加空腔恰好多上限一格浮點，要收）。"""
    entries = search_library.read_user_entries(_write_library(tmp_path, _document(cell)))
    sets, _ = _user_sets(*entries)
    groups = sets.training_sets() + sets.holdout_sets()
    assert any(face.family == WOOL for group in groups for face in group.faces)
    for group in groups:
        sets.materials(group)


def test_surrogate_training_set_two_floats_over_the_cap_is_refused(tmp_path: Path) -> None:
    """控制組（建替身那一步）：空腔從下界一格一格往上加到厚度加空腔恰好比上限多兩格浮點（等於拿上限往下一個浮點數去比剛好那一組），
    照樣拒——共用比法只放過一格。"""
    entries = search_library.read_user_entries(_write_library(tmp_path, _document("minimum")))
    sets, _ = _user_sets(*entries)
    allowed = math.nextafter(CAP, math.inf)
    cavity = CELLS["minimum"][0]
    while 0.05 + cavity <= allowed:
        cavity = math.nextafter(cavity, math.inf)
    assert 0.05 + cavity == math.nextafter(allowed, math.inf)
    face = FaceSpec("mounted", WOOL, 0.05, cavity)
    # 拒收句照主線 #1564 改寫後的那一句（建替身那層把板厚也算進去）；合主線時這一題沒跟著換，照實補上
    with pytest.raises(ValueError, match=re.escape("「多兩格浮點」厚度加空腔（加板厚）超過總深度上限")):
        sets.materials(MaterialSet("多兩格浮點", MOUNT_ON_WALL, tuple(face for _ in sets.keys)))


def test_fixed_surface_member_at_the_cap_is_inside_the_trained_depth(tmp_path: Path) -> None:
    """#1468 家族深度第二段 ②（審查 M1）：家族成員 100 毫米棉＋200 毫米空腔放在命令列固定面（``--fixed-surface``）、上限 0.3 公尺，
    兩個數相加得 0.30000000000000004（恰是上限往上的下一個浮點數）。家族設定、可行判準那一條加法（``thickness_fits``）與建替身都照
    共用比法收它；涵蓋檢查（``surrogate_coverage`` 固定面構造那一條）修前用普通加法嚴格比，說它「總深超出訓練過的上限」拒收，
    修後同一條比法收。控制組（總深真的超過訓練上限照拒）在 ``test_surrogate_coverage`` 的固定面總深那一題。"""
    document = _document("exact") | {
        "porous": {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": False, "range_m": [0.1, 0.1], "initial_m": 0.1},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.2], "initial_m": 0.2}, "max_total_depth_m": 0.3}
    assert 0.1 + 0.2 == math.nextafter(0.3, math.inf)
    entries = search_library.read_user_entries(_write_library(tmp_path, document))
    chosen = search_library.with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                                run.presets_table(), entries)
    assert search.thickness_fits(np.float64(0.3), np.float64(0.1), np.float64(0.2))
    training = trained_on(tmp_path / "surrogate.npz", chosen)
    check_covers(training, chosen, reachable=reachable_families(chosen.settings, [], {}, (WOOL,)), fixed_surfaces={"x0@r0_c0": WOOL})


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
        designs = search.wall_designs_from_presets((START, None, None, None, None, None),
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
    lower, upper = search.design_bounds(designs)
    limits = search.depth_limits(designs)
    projected = search.project_to_limits(upper.copy(), lower, upper, limits)
    assert _stack(projected, design, 0.05) <= 0.15, projected.tolist()
    for thickness in design.legal_thicknesses_m:
        theta = upper.copy()
        theta[0] = thickness
        snapped = search.snap_to_specs(theta, designs).theta
        assert snapped[1] == lower[1] or _stack(snapped, design, 0.05) <= 0.15, (thickness, snapped.tolist())
        assert search.is_feasible(snapped, designs)
        widest = snapped.copy()
        widest[1] = search.retune_bounds(snapped, designs)[1][1]
        assert widest[1] == lower[1] or _stack(widest, design, 0.05) <= 0.15, (thickness, widest.tolist())
    if kind == "wool":
        theta = upper.copy()
        theta[0] = 0.1
        at_floor = search.snap_to_specs(theta, designs).theta
        assert at_floor.tolist() == [0.1, float(lower[1])], at_floor.tolist()
        assert _stack(at_floor, design, 0.05) == math.nextafter(0.15, math.inf)
        assert search.is_feasible(at_floor, designs)


@pytest.mark.parametrize("kind", LAYERED_KINDS)
def test_layered_face_start_exactly_at_the_cap_is_kept(kind: str) -> None:
    """上限 0.12、不調的層 0.022：「棉＋空腔（＋板厚）」0.098 加不調的層恰是 0.12。修前頂推成 0.09799999999999999（主線 0.098），
    起點判成超過上限（``descent_start`` 先問 ``_within_limits``），被投影推成 0.0979…9。修後起點不動、可行、取規格也不動。"""
    designs = _layered_designs(kind, 0.12, 0.022)
    design = designs[0]
    theta = np.asarray([0.05, 0.048] if kind == "wool" else [0.05, 0.045, 0.003])
    assert _stack(theta, design, 0.022) == 0.12
    lower, upper = search.design_bounds(designs)
    limits = search.depth_limits(designs)
    assert search._within_limits(theta, limits)
    assert search.project_to_limits(theta, lower, upper, limits).tolist() == theta.tolist()
    assert search.is_feasible(theta, designs)
    assert search.snap_to_specs(theta, designs).theta.tolist() == theta.tolist()


# 替身盒子與涵蓋檢查（#1468 家族深度第二段，審查 M2）：「最厚哪一格放得進」要跟搜尋同一支（``extra_depth.fits_with_extras``），
# 不准先把板厚下限扣掉再叫 ``fitting_thicknesses``（兩次減法的捨入跟搜尋的加法不一樣）。數字是審查原文那一組（自編）：
# 棉 0.0495、空腔下限 0.01、板厚下限 0.0032、不調的層 0.0015、上限 0.0642，相加 0.06420000000000001 恰是上限往上一格。
M2_PRESET = "m2_plate_wool_gap"
M2_FAMILY = "m2_plate_wool"
M2_CAP = 0.0642


def _m2_materials(cap: float) -> tuple[MaterialGradientSettings, tuple[PresetMaterial, ...]]:
    """不調的板 1.5 毫米＋板厚可調的板（下限 3.2 毫米）＋棉（3 或 4.95 公分）＋空腔（1～5 公分），上限 ``cap``。"""
    material: dict[str, object] = {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.0015},
        {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.0032},
        {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.03, "flow_resistivity_pa_s_m2": 19100.0},
        {"kind": "air", "thickness_m": 0.01}]}
    family: dict[str, object] = {
        "id": M2_FAMILY, "presets": [M2_PRESET], "thicknesses_m": [0.03, 0.0495], "fixed_depth_m": 0.0015,
        "cavity_range_m": [0.01, 0.05], "max_total_depth_m": cap, "template_preset": M2_PRESET,
        "initial_thickness_m": 0.03, "initial_cavity_m": 0.01,
        "extra": [{"layer": 2, "field": "thickness_m", "range_m": [0.0032, 0.005], "initial_m": 0.0032}]}
    return _extras_settings(family), (*run.presets_table(), LibraryPreset(id=M2_PRESET, material=material))


def _m2_sets(settings: MaterialGradientSettings, presets: tuple[PresetMaterial, ...]) -> TrainingSets:
    """建替身的抽樣設定（同 ``test_surrogate_training._user_sets``，換成這一份搜尋設定與構造清單）。"""
    base = scheme()
    assert base.scene.low_frequency_axis is not None
    axis = low_frequency_axis_frequencies(base.scene.low_frequency_axis)[0]
    saved = run.scene_wall_materials(base, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    air, ranges = construction_environment(density_kg_m3=base.scene.density_kg_m3, sound_speed_m_s=base.scene.sound_speed_m_s)
    return TrainingSets(saved, settings, SAMPLING, air=air, ranges=ranges, frequencies_hz=axis, presets=presets,
                        user_families=(M2_FAMILY,))


@pytest.mark.parametrize(("cap", "thickest", "snaps"), ((M2_CAP, 0.0495, True), (math.nextafter(M2_CAP, 0.0), 0.04949999999999998, False)),
                         ids=("at_cap", "one_float_under"))
def test_surrogate_box_and_coverage_take_the_wool_the_search_takes(cap: float, thickest: float, snaps: bool) -> None:
    """搜尋（``fits_with_extras``：不調的層加回去對原上限照共用比法判）收棉 0.0495；修前替身盒子與涵蓋檢查先算
    「頂減板厚下限」0.05949999999999999 再叫 ``fitting_thicknesses``，0.0495＋0.01 得 0.059500000000000004 被拒，
    最厚那一格沒進訓練與涵蓋紀錄、搜尋卻走得到。修後兩邊跟搜尋同一支，厚度範圍到 0.0495。
    控制組：上限往下一個浮點數（總深多兩格），取規格只落得到 0.03，但連續下降照嚴格比走得到 0.04949999999999998，
    盒子與涵蓋跟著到那裡（逐塊審主線第三步高 3b-01：替身要涵蓋搜尋求值的每一點），不到 0.0495——沒有放寬。"""
    assert stack_total(0.0495, 0.01, [0.0032], 0.0015) == math.nextafter(M2_CAP, math.inf)
    top = np.float64(room_under_fixed(cap, 0.0015))
    searched = fits_with_extras(top, np.float64(0.0495), np.float64(0.01), [np.float64(0.0032)], 0.0015, cap)
    assert searched == snaps
    settings, presets = _m2_materials(cap)
    coverage = {row.id: row for row in family_coverage(settings, presets)}[M2_FAMILY]
    assert coverage.thickness_m == (0.03, thickest)
    assert _m2_sets(settings, presets).boxes[M2_FAMILY].thickness == (0.03, thickest)


# 舊替身的涵蓋紀錄（審查 M2 之後，協調方定案：涵蓋版本常數不升）。涵蓋檢查（``surrogate_coverage.check_covers`` →
# ``_problems``）逐家族比紀錄裡的厚度、空腔、其他參數範圍與總深上限，不比版本號：沒受影響的家族舊紀錄照收，
# 受影響的多層家族（舊替身沒訓練到最厚那一格、搜尋卻走得到）判成沒涵蓋、要重建。
# 修前（9ba208a7 的 src）``family_coverage`` 對這一份設定記的厚度範圍：產品三族 (0.05, 0.2)，M2 家族 (0.03, 0.03)。
PRE_FIX_THICKNESS: dict[str, tuple[float, float]] = {
    "glass_wool_48k": (0.05, 0.2), "glass_wool_24k": (0.05, 0.2), "glass_wool_96k": (0.05, 0.2), M2_FAMILY: (0.03, 0.03)}


def _pre_fix_record(folder: Path, materials: SearchMaterials) -> Path:
    """修前建模會寫下的涵蓋紀錄：照產品的 :func:`coverage_for` 由這一場材料生成，只把厚度範圍換成修前算出來的那幾個值
    （其餘欄位修前修後一樣），照訓練說明的格式（版本＋coverage 一節）寫進 ``folder``。"""
    coverage = coverage_for(materials)
    assert coverage is not None
    old = coverage.model_copy(update={"families": tuple(row.model_copy(update={"thickness_m": PRE_FIX_THICKNESS[row.id]})
                                                        for row in coverage.families)})
    path = folder / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": old.model_dump(mode="json")}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def test_old_coverage_still_covers_the_families_m2_did_not_touch(tmp_path: Path) -> None:
    """產品設定檔的三族沒有板也沒有不調的層，M2 前後涵蓋記的厚度範圍一樣：修前寫下的舊紀錄，修後這一場只走得到這三族時照收。"""
    settings, presets = _m2_materials(M2_CAP)
    materials = SearchMaterials(settings, presets, ())
    product = {family.id for family in load_material_gradient_settings(config_path("material_gradient.toml")).family}
    assert product == set(PRE_FIX_THICKNESS) - {M2_FAMILY}
    now = {row.id: row.thickness_m for row in family_coverage(settings, presets)}
    assert {family: now[family] for family in product} == {family: PRE_FIX_THICKNESS[family] for family in product}
    check_covers(_pre_fix_record(tmp_path, materials), materials, reachable=product)


def test_old_coverage_misses_the_thickest_wool_of_the_layered_family(tmp_path: Path) -> None:
    """M2 那個多層家族：舊替身只訓練到棉 0.03，搜尋走得到 0.0495。修前涵蓋也只記到 0.03、舊紀錄照收（就是審查說的漏洞），
    修後判成沒涵蓋，拒收句點名家族與兩段厚度範圍、說要重建；產品三族不在拒收句裡。"""
    settings, presets = _m2_materials(M2_CAP)
    materials = SearchMaterials(settings, presets, ())
    with pytest.raises(SurrogateNotTrainedOn) as refused:
        check_covers(_pre_fix_record(tmp_path, materials), materials)
    assert str(refused.value) == f"{NOT_TRAINED_TEXT}：家族 {M2_FAMILY} 的厚度範圍 [0.03, 0.0495] 超出訓練過的 [0.03, 0.03]"
