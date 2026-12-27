"""搜尋厚度上界對齊「深度放得下的最厚規格」與 150 mm（100＋50 兩層）規格走過整條鏈（#2162，Florian 2026-12-25）。

引擎自己的判法在 ``test_material_gradient_max_depth.py`` 與 ``test_material_gradient_extras.py``；這裡核網頁跟引擎同一個數字、
厚度尺、左右對稱、替身的驗證點、施工清單與設定檔的疊層登記。數字全是考卷自己編的（房間是 ``_zone_range_control`` 的假房間）。"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import MOUNT_ON_WALL, FamilySettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, run
from aosr.gradient.boundary import scheme_patch_keys, surface_id
from aosr.gradient.depth_fit import ZoneRange, target_fit
from aosr.gradient.fixed_surfaces import ranged_starts
from aosr.gradient.material_gradient import baseline_theta
from aosr.gradient.surrogate_training import TrainingSets
from aosr.gradient.ties import TieRefused
from aosr.gui.app import STATIC
from aosr.gui.build_list import build_list
from aosr.gui.gradient_plan import SearchPlan, used_ranges
from aosr.gui.zone_result import derive_baseline
from aosr.materials.construction_models import MountedOnWall
from aosr.materials.library import ConstructionEntry, LibraryEntry, OptimizableEntry, builtin_entries, dump_user_library, full_library
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._zone_range_control import SETTINGS, WOOL, control_plan, control_scheme
from tests.engine._material_gradient_zones_case import scheme as zoned_scheme
from tests.engine._zone_result_cases import original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0
from tests.engine.test_surrogate_training import SAMPLING, _sets
from tests.engine.test_zone_range import _limits, _ranged
from tests.engine.test_zone_range_search import start_designs

WOOL24 = "glass_wool_24k"
FAMILIES = ("glass_wool_48k", WOOL24, "glass_wool_96k")
FRONT = ("x0@b", "x0@a")
SIDES = ("y0@s", "yL@s")
Line = dict[str, object]


def _capped(cap: float, extra: dict[str, object] | None = None) -> dict[str, object]:
    return _ranged({name: {"max_depth_m": cap, **(extra or {})} for name in (*FRONT, *SIDES)})


def _engine_thickest(plan: SearchPlan, surface: str, family: str) -> float:
    """命令列真的拿去開跑的那一份設計（``cli.start_designs`` → ``fixed_surfaces``）裡，這一面這一族的厚度上界。"""
    pair = FRONT if surface in FRONT else SIDES
    presets = tuple(SETTINGS.family_by_id(family).template_preset if name in pair else old
                    for name, old in zip(plan.surfaces, plan.presets, strict=True))
    started, _ = start_designs(plan.model_copy(update={"presets": presets}))
    return next(design for design in started if design.surface_id == surface).upper[0]


def _page_lines(document: dict[str, object], surface: str) -> dict[str, Line]:
    wall, _, zone = surface.partition("@")
    caps = cast(dict[str, dict[str, dict[str, list[Line]]]], _limits(document)["caps"])
    return {str(line["target"]): line for line in caps[wall][zone]["targets"]}


@pytest.mark.parametrize(("cap", "thickest"), [(0.12, 0.10), (0.15, 0.15), (0.19, 0.15), (0.20, 0.20)])
def test_web_preview_shows_the_same_thickest_wool_as_the_engine(cap: float, thickest: float) -> None:
    """抓網頁跟引擎各算各的：分區頁檢查、開跑預覽寫的最厚棉，要等於命令列開跑那一份設計的厚度上界。"""
    document = _capped(cap)
    plan = control_plan(document)
    for surface in (*FRONT, *SIDES):
        preview = {line.target: line.model_dump() for line in plan.depth_targets[surface]}
        page = _page_lines(document, surface)
        for family in (WOOL, WOOL24):
            assert _engine_thickest(plan, surface, family) == thickest
            assert preview[family].get("thickest_m") == page[family].get("thickest_m") == thickest, (surface, family)
        for line in (*page.values(), *preview.values()):  # 不貼、固定材料沒有這一格
            assert line["target"] in FAMILIES or "thickest_m" not in line


def test_web_preview_of_a_ranged_zone_is_cut_to_what_the_engine_can_reach() -> None:
    """抓預覽照搬使用者填的範圍、不扣深度：範圍棉 50～200、空腔至少 50，上限 160 時引擎只走到 100 mm
    （100＋50 放得下、150＋50 放不下），預覽的棉厚與產品厚度也只到 100 mm。"""
    given: dict[str, object] = {"ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.05, 0.2]}}}
    document = _capped(0.16, given)
    plan = control_plan(document)
    shown = used_ranges(plan, SETTINGS)
    for surface in (*FRONT, *SIDES):
        assert _engine_thickest(plan, surface, WOOL) == 0.10
        assert shown[surface][WOOL] == {"porous_m": [0.05, 0.10], "thicknesses_m": [0.05, 0.10], "cavity_m": [0.05, 0.2]}
        assert _page_lines(document, surface)[WOOL].get("thickest_m") == 0.10


def test_left_and_right_stop_at_the_same_spec() -> None:
    """抓左右對稱兩面的厚度界不一樣（會被 ``ties`` 擋下開不了跑）：同樣上限 120 mm，兩邊都停在 100 mm。"""
    plan = control_plan(_capped(0.12))
    assert plan.ties
    designs = {design.surface_id: design for design in start_designs(plan)[0]}
    for left, right in (FRONT, SIDES):
        assert designs[left].upper[0] == designs[right].upper[0] == 0.10
        assert designs[left].legal_thicknesses_m == designs[right].legal_thicknesses_m


@pytest.mark.parametrize("family", FAMILIES)
def test_new_surrogates_are_checked_at_every_spec_between_thinnest_and_thickest(family: str) -> None:
    """抓新替身沒在 150 mm 驗過：驗證組裡每一族每一個夾在最薄與最厚之間的規格（100、150 mm）都要指名放一次，
    不是靠亂數碰巧抽到附近。"""
    named = {face.thickness_m for item in _sets().holdout_sets() if "隨機" not in item.label
             for face in item.faces if face.family == family}
    assert {0.10, 0.15} <= named


def _wool_on_wall(family: str, thickness_m: float, gap_m: float = 0.0) -> MountedOnWall:
    entry = next(item for item in builtin_entries() if isinstance(item, OptimizableEntry) and item.id == family)
    layers = [entry.porous.model_copy(update={"thickness_m": thickness_m}).model_dump(mode="json")]
    if gap_m:
        layers.append({"kind": "air", "thickness_m": gap_m})
    return MountedOnWall.model_validate({"kind": "mounted_on_wall", "layers": layers,
                                         "wall": original_x0().model_dump(mode="json")})


@pytest.mark.parametrize("family", FAMILIES)
def test_build_list_says_150_mm_wool_is_two_boards(family: str) -> None:
    """抓施工清單只寫 150 mm、現場找不到這種單片：150 mm 要寫「100＋50 兩層」，50、100、200 mm 不寫。"""
    def words(material: MountedOnWall) -> str:
        scheme = with_x0(split_x0(material, original_x0()))
        built = build_list(derive_baseline(scheme), scheme, builtin_entries())
        assert built is not None
        return built.rows[0].method_text

    assert words(_wool_on_wall(family, 0.15)).endswith(" 150 mm（100＋50 兩層）")
    assert words(_wool_on_wall(family, 0.15, 0.02)).endswith(" 150 mm（100＋50 兩層）＋20 mm 空腔")
    for plain in (0.05, 0.10, 0.20):
        assert "兩層" not in words(_wool_on_wall(family, plain, 0.03))


SETTINGS_TEXT = config_path("material_gradient.toml").read_text(encoding="utf-8").split("[[stacked]]")[0].replace(
    "thicknesses_m = [0.050, 0.100, 0.200]", "thicknesses_m = [0.050, 0.100, 0.150, 0.200]")


@pytest.mark.parametrize(("rows", "message"), [
    ([(WOOL, 0.15, [0.10, 0.10])], "加起來"),
    ([(WOOL, 0.12, [0.07, 0.05])], "合法厚度"),
    ([(WOOL, 0.15, [0.12, 0.03])], "合法厚度"),
    ([(WOOL, 0.15, [0.10, 0.05])] * 2, "兩次"),
    ([(f'{WOOL}", "{WOOL}', 0.15, [0.10, 0.05])], "兩次"),
    ([("glass_wool_48kk", 0.15, [0.10, 0.05])], "glass_wool_48kk.*家族表"),
    ([("", 0.15, [0.10, 0.05])], "家族表"),
    ([("single_150", 0.15, [0.20, -0.05])], "greater than 0"),
    ([(WOOL, 0.15, [0.20, -0.05])], "greater than 0"),
    ([(WOOL, 0.15, [0.15, 0.0])], "greater than 0"),
])
def test_stacked_boards_that_do_not_add_up_are_refused(tmp_path: Path, rows: list[tuple[str, float, list[float]]],
                                                       message: str) -> None:
    """抓設定檔把疊層寫錯：片厚加起來要等於那個規格，那個規格與每一片都要是這一族的合法厚度（正的），不准重複列；
    家族代號打錯也要拒收，不准照收之後施工清單悄悄少寫兩層。"""
    path = tmp_path / "settings.toml"
    path.write_text(SETTINGS_TEXT + "".join(
        f'\n[[stacked]]\nfamilies = ["{family}"]\nthickness_m = {thickness}\nboards_m = {boards}\n'
        for family, thickness, boards in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_material_gradient_settings(path)


def test_settings_without_any_stack_still_load(tmp_path: Path) -> None:
    """抓舊設定檔（完全沒有疊層那一節）因為新檢查讀不進來。"""
    path = tmp_path / "settings.toml"
    path.write_text(SETTINGS_TEXT, encoding="utf-8")
    assert load_material_gradient_settings(path).stacked == ()


# ---- 施工清單認疊厚（退修第 2 項） ----


def _method(material: MountedOnWall, library: Sequence[LibraryEntry]) -> str:
    scheme = with_x0(split_x0(material, original_x0()))
    built = build_list(derive_baseline(scheme), scheme, library)
    assert built is not None
    return built.rows[0].method_text


def _named(material: MountedOnWall, *, product: bool = False) -> ConstructionEntry:
    return ConstructionEntry(kind="construction", id="own_name", label="自編吸音構造", source="考卷自編", provenance="model",
                             layers=material.layers, backing="zone_wall", product=product, placement="wall")


def _sold_as(*choices: float) -> OptimizableEntry:
    """多孔參數跟內建 48K 一樣、只賣 ``choices`` 這幾種單片的另一種棉（考卷自編）。"""
    entry = next(item for item in builtin_entries() if isinstance(item, OptimizableEntry) and item.id == WOOL)
    return OptimizableEntry.model_validate(entry.model_dump() | {
        "id": "single_board", "label": "單片棉（自編）", "template_preset": None, "preset_members": (),
        "porous": entry.porous.model_copy(update={"thickness_m": choices[0]}),
        "porous_thickness": {"adjustable": True, "range_m": (choices[0], choices[-1]), "choices_m": choices, "initial_m": choices[0]},
        "cavity": {"adjustable": True, "range_m": (0.02, 0.05), "initial_m": 0.02}})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("gap", [0.0, 0.02])
def test_a_material_with_its_own_name_still_says_how_to_stack(family: str, gap: float) -> None:
    """抓材料庫另有同構造的自訂名稱時整句換成那個名字、疊法不見：名字留著，150 mm 照樣寫兩層；
    100 mm 棉加 50 mm 空腔總深一樣是 150，不是疊厚，不准寫。"""
    material = _wool_on_wall(family, 0.15, gap)
    words = _method(material, (*builtin_entries(), _named(material)))
    assert words.startswith("自編吸音構造") and "100＋50 兩層" in words
    plain = _wool_on_wall(family, 0.10, 0.05)
    assert _method(plain, (*builtin_entries(), _named(plain))) == "自編吸音構造"
    assert "兩層" not in _method(plain, builtin_entries())


def test_a_whole_bought_product_is_not_told_to_be_stacked() -> None:
    """抓買來的整塊成品（材料庫勾了不拆）被叫去用兩片棉疊。"""
    material = _wool_on_wall(WOOL, 0.15)
    assert _method(material, (*builtin_entries(), _named(material, product=True))) == "自編吸音構造"


def test_a_single_board_of_the_same_wool_is_not_told_to_be_stacked() -> None:
    """抓照聲學參數猜家族：另一種棉參數跟 48K 一樣、只賣 150／200 mm 單片，這一層可能是它，不准斷言是 100＋50 兩層；
    它做不出這一份（只賣 50／100，或沒有這麼小的空腔）時就只剩 48K，照寫兩層。"""
    material = _wool_on_wall(WOOL, 0.15, 0.02)
    words = _method(material, (*builtin_entries(), _sold_as(0.15, 0.2)))
    assert "兩層" not in words and "單片或疊厚" in words
    assert "100＋50 兩層" in _method(material, (*builtin_entries(), _sold_as(0.05, 0.1)))
    assert "100＋50 兩層" in _method(_wool_on_wall(WOOL, 0.15), (*builtin_entries(), _sold_as(0.15, 0.2)))


@pytest.mark.parametrize("thickness", [0.1499995, 0.15000000000000002, 0.1500005, 0.150002])
def test_only_the_exact_spec_is_two_boards(thickness: float) -> None:
    """抓自己加的近似：登記的是 150 mm，讀回來不是這個數字的層不准推定成那個規格。"""
    assert "兩層" not in _method(_wool_on_wall(WOOL, thickness), builtin_entries())


def test_another_material_of_150_mm_is_not_two_boards() -> None:
    material = _wool_on_wall(WOOL, 0.15)
    other = material.layers[0].model_copy(update={"flow_resistivity_pa_s_m2": 21789.0})
    assert "兩層" not in _method(material.model_copy(update={"layers": (other,)}), builtin_entries())


def _saved_library(folder: Path, *entries: LibraryEntry) -> Sequence[LibraryEntry]:
    """真的存成使用者材料庫再讀回來（順序照給的）。"""
    path = folder / "materials.json"
    path.write_text(dump_user_library(entries), encoding="utf-8")
    return full_library(path)


@pytest.mark.parametrize("product_first", [False, True])
def test_the_order_of_the_library_never_turns_a_whole_product_into_two_boards(product_first: bool, tmp_path: Path) -> None:
    """抓同一份構造登記了兩筆（一筆普通、一筆整塊成品）時，照排在前面的那一筆斷言要疊兩層：牆上只剩層、看不出選的是哪一筆，
    兩種順序都只准寫中性的那一句。"""
    material = _wool_on_wall(WOOL, 0.15)
    ordinary = _named(material)
    product = _named(material, product=True).model_copy(update={"id": "whole", "label": "整塊購買"})
    pair = (product, ordinary) if product_first else (ordinary, product)
    words = _method(material, _saved_library(tmp_path, *pair))
    assert "兩層" not in words and "單片或疊厚" in words


@pytest.mark.parametrize(("gap", "expected"), [(0.02, "單片或疊厚"), (0.04, "100＋50 兩層"), (0.05, "100＋50 兩層")])
def test_a_single_board_that_is_too_deep_for_itself_does_not_count(gap: float, expected: str, tmp_path: Path) -> None:
    """抓單片那一種自己的總深硬上限沒算進去：它只賣 150／200 mm、空腔 20～50 mm、總深最多 170 mm；150＋20 剛好到上限、分不出來，
    150＋40、150＋50 它做不出來，只剩 48K 疊兩層。"""
    limited = OptimizableEntry.model_validate(_sold_as(0.15, 0.2).model_dump() | {"max_total_depth_m": 0.17})
    words = _method(_wool_on_wall(WOOL, 0.15, gap), _saved_library(tmp_path, limited))
    assert expected in words and ("兩層" in words) == (gap > 0.02)


# ---- 厚度尺（退修第 3 項） ----

_NODE = """globalThis.window = globalThis; require(process.argv[1]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(input.map(verdict => { const state = window.zoneDepthRuler.read({verdict, fresh: true, wall: 'x0', zone: 'b', asked: true});
  return {rows: state.rows, say: window.zoneDepthRuler.words(state)}; })));"""


def _rulers(documents: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    done = subprocess.run(["node", "-e", _NODE, str(STATIC / "zone_depth_ruler.js")], capture_output=True, text=True, encoding="utf-8",
                          input=json.dumps([_limits(document) for document in documents]), timeout=30, check=False,
                          env=forward_cpu_pins(child_process_env()))
    assert done.returncode == 0, done.stderr
    return cast(list[dict[str, object]], json.loads(done.stdout))


def test_the_ruler_draws_only_depths_that_can_be_built() -> None:
    """抓厚度尺把上限當成做得到的厚度：24K、96K 沒有空腔，80／120／150 mm 的區實心段要停在 50／100／150（自己最厚 200）；
    48K 有空腔補得滿，實心段照舊到上限、不准縮成只剩棉厚。數字來自真的 ``/api/zone-limits`` 回覆。"""
    caps, bare = (80, 120, 150), ("glass_wool_24k", "glass_wool_96k")
    states = _rulers([_ranged({name: {"allowed": [*FAMILIES, "none"], "max_depth_m": cap / 1000} for name in FRONT}) for cap in caps])
    for cap, most, state in zip(caps, (50, 100, 150), states, strict=True):
        rows = {str(row["target"]): (row["effective"], row["own"]) for row in cast(list[dict[str, object]], state["rows"])}
        assert rows == {WOOL: (cap, 300)} | dict.fromkeys(bare, (most, 200)), cap
    assert states[1]["say"] == "24K 玻璃棉、96K 玻璃棉照現成厚度最多 100，其他用到 120。"


def _family(**changes: object) -> MaterialGradientSettings:
    """48K 改幾格之後單獨成一份設定。"""
    base = SETTINGS.family_by_id(WOOL)
    return SETTINGS.model_copy(update={"stacked": (), "family": (FamilySettings.model_validate(base.model_dump() | changes),)})


PLATE = {"layer": 1, "field": "thickness_m", "range_m": (0.009, 0.018), "initial_m": 0.009}


@pytest.mark.parametrize(("changes", "cap", "reach", "own"), [
    ({}, 0.12, 0.12, 0.30), ({}, 0.0505, 0.05, 0.30),  # 空腔薄於 1 mm 匯出時整層拿掉
    ({"cavity_range_m": (0.0, 0.03), "initial_cavity_m": 0.0}, 0.095, 0.08, 0.23),  # 空腔最多 30：50＋30、100＋0 放不下
    ({"initial_cavity_m": None}, 0.12, 0.10, 0.20),
    ({"initial_cavity_m": None, "fixed_depth_m": 0.012}, 0.12, 0.112, 0.212),
    ({"initial_cavity_m": None, "fixed_depth_m": 0.012}, 0.11, 0.062, 0.212),
    ({"initial_cavity_m": None, "presets": ("glass_wool_48k_50mm",), "template_preset": "glass_wool_48k_50mm", "extra": (PLATE,)},
     0.115, 0.115, 0.218),  # 連續的板厚補得滿
    ({"initial_cavity_m": None, "presets": ("glass_wool_48k_50mm",), "template_preset": "glass_wool_48k_50mm",
      "extra": (PLATE | {"choices_m": (0.009, 0.012, 0.018)},)}, 0.115, 0.112, 0.218),  # 板厚有規格：100＋12
])
def test_reachable_total_depth_counts_every_layer(changes: dict[str, object], cap: float, reach: float, own: float) -> None:
    """抓可達總深只看棉厚、或只看上限：空腔、不調的層、可調的板（連續或有規格）都要算，而且不超過上限。"""
    fit = target_fit(WOOL, cap, _family(**changes), {})
    assert fit.reach_m == pytest.approx(reach) and fit.own_reach_m == pytest.approx(own)


# ---- 左右綁定比深度切過的規格（退修第 4 項） ----


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("end", [0.15, 0.2])
def test_ranges_that_end_up_the_same_under_the_cap_still_pair(family: str, end: float) -> None:
    """抓綁定拿沒扣深度的原文比：兩面都限 120 mm、棉厚一面填到 100、一面填到 150／200，實際都只剩 50、100，要照樣成對。
    起跑是 48K，24K、96K 是換樣板才用得到的候選，也要照同一個上限切過再比。"""
    def zone(top: float) -> dict[str, object]:
        return {"allowed": [*FAMILIES, "none"], "max_depth_m": 0.12, "ranges": {family: {"porous_m": [0.05, top]}}}

    plan = control_plan(_ranged({FRONT[0]: zone(0.1), FRONT[1]: zone(end)}))
    assert FRONT in plan.ties
    legal = {design.surface_id: design.legal_thicknesses_m for design in start_designs(plan)[0]}
    assert legal[FRONT[0]] == legal[FRONT[1]] == (0.05, 0.1)


@pytest.mark.parametrize(("left", "right", "caps"), [
    ((0.05, 0.1), (0.05, 0.15), (0.16, 0.16)), ((0.05, 0.1), (0.1, 0.15), (0.12, 0.12)), ((0.05, 0.1), (0.05, 0.1), (0.12, 0.13))])
def test_ranges_that_really_differ_still_do_not_pair(left: tuple[float, float], right: tuple[float, float],
                                                     caps: tuple[float, float]) -> None:
    """抓放太寬：深度切過仍不一樣的棉厚、或兩面深度上限不同，照舊不成對；硬要綁就拒收。"""
    plan = control_plan(_ranged({name: {"max_depth_m": cap, "ranges": {WOOL: {"porous_m": list(given)}}}
                                 for name, given, cap in zip(FRONT, (left, right), caps, strict=True)}))
    assert FRONT not in plan.ties
    with pytest.raises(TieRefused):
        start_designs(plan.model_copy(update={"ties": (FRONT,)}))


# ---- 寫了可調範圍的區，起跑樣板本來就不合家族照樣拒收（第二輪退修第 3 項） ----


def _start(settings: MaterialGradientSettings, preset: str, cap: float | None, given: ZoneRange) -> list[float]:
    """命令列組起跑配置那一條：只有 x0@b 起跑貼 ``preset``，回它的起點。"""
    placed, where = control_scheme(), FRONT[0]
    names = [surface_id(key) for key in scheme_patch_keys(placed)]
    ranges = {where: {WOOL: given}}
    designs, _ = cli.start_designs(  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        placed, settings, run.presets_table(), tuple(preset if name == where else None for name in names), mount=MOUNT_ON_WALL,
        fixed={}, caps={} if cap is None else {where: cap}, allowed={}, capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ranges=ranges)
    return [float(value) for value in baseline_theta(designs, ranged_starts(designs, ranges))]


@pytest.mark.parametrize("cap", [0.08, 0.12, None])
@pytest.mark.parametrize(("preset", "old", "new", "given", "words"), [
    ("glass_wool_48k_100mm", "thicknesses_m = [0.050, 0.100, 0.150, 0.200]", "thicknesses_m = [0.050]",
     ZoneRange(porous_m=(0.05, 0.05)), "layer1.thickness_m"),
    ("glass_wool_48k_50mm_gap100", "cavity_range_m = [0.0, 0.250]", "cavity_range_m = [0.0, 0.050]",
     ZoneRange(porous_m=(0.05, 0.2)), "layer2.thickness_m"),
    ("glass_wool_48k_50mm_gap100", "cavity_range_m = [0.0, 0.250]", "cavity_range_m = [0.0, 0.050]",
     ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.03)), "layer2.thickness_m")])
def test_writing_a_range_does_not_let_in_a_start_the_family_never_allowed(
        preset: str, old: str, new: str, given: ZoneRange, words: str, cap: float | None, tmp_path: Path) -> None:
    """抓這一區只要寫了範圍（原封不動也算），本來就超出家族的起跑樣板就被悄悄投影成合法的：48K 只賣 50 mm 卻拿 100 mm 起跑、
    或空腔最多 50 mm 卻拿 100 mm 起跑，不管上限多少、範圍怎麼寫都拒收。"""
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "settings.toml"
    path.write_text(text.replace(old, new, 1).replace('families = ["glass_wool_48k", ', "families = ["), encoding="utf-8")
    with pytest.raises(ValueError, match=f"超出盒界.*{words}"):
        _start(load_material_gradient_settings(path), preset, cap, given)


@pytest.mark.parametrize(("preset", "cap", "given", "expected"), [
    ("glass_wool_48k_100mm", None, ZoneRange(porous_m=(0.05, 0.05)), [0.05]),
    ("glass_wool_48k_100mm", 0.08, ZoneRange(porous_m=(0.05, 0.2)), [0.05]),
    ("glass_wool_48k_100mm", 0.12, ZoneRange(porous_m=(0.05, 0.2)), [0.1]),
    ("glass_wool_48k_50mm_gap100", None, ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.0, 0.03)), [0.1, 0.03]),
    ("glass_wool_48k_50mm_gap100", 0.12, ZoneRange(porous_m=(0.05, 0.2)), [0.05, 0.07])])
def test_a_legal_start_cut_by_the_range_or_the_depth_is_still_moved(preset: str, cap: float | None, given: ZoneRange,
                                                                   expected: list[float]) -> None:
    """抓上一題守過頭：樣板本來合這一族，只是被這一區的範圍或深度切到外面，照舊投影進去（#1199）。"""
    assert _start(SETTINGS, preset, cap, given) == pytest.approx(expected)


# ---- 150 mm 是最厚那一格時也要驗到（退修第 6 項） ----


def _write_kept_holdout_specs(totals: Sequence[float], target: str) -> None:
    """（在開了雙精度的子行程裡跑）剔掉跟訓練重複的之後，留出組裡每一族指名放過的厚度，一份設定一筆，寫進 ``target``。最後一份只有
    一族、只賣 50 與 150 mm：那一組整房同一種，容易跟訓練的角點逐位相同。"""
    base = _sets()

    def kept_specs(settings: MaterialGradientSettings) -> dict[str, list[float]]:
        listed = {family.id for family in settings.family}
        weights = SAMPLING.sampling.family_weights if len(listed) > 1 else dict.fromkeys(listed, 1.0)
        sampling = SAMPLING.model_copy(update={"sampling": SAMPLING.sampling.model_copy(update={"family_weights": weights})})
        sets = TrainingSets(base.saved, settings, sampling, air=base.air, ranges=base.ranges, frequencies_hz=(125.0, 250.0))
        training = sets.training_sets()
        kept, _ = sets.independent_sets([sets.impedances(item) for item in training], sets.holdout_sets(), deduplicate=True)
        sets.require_every_family(training, kept)
        return {name: sorted({face.thickness_m for item in kept if "隨機" not in item.label for face in item.faces
                              if face.family == name and face.thickness_m is not None}) for name in sorted(listed)}

    found = [kept_specs(SETTINGS.model_copy(update={"family": tuple(
        family.model_copy(update={"max_total_depth_m": total}) for family in SETTINGS.family)})) for total in totals]
    only = SETTINGS.family_by_id(WOOL24).model_copy(update={"thicknesses_m": (0.05, 0.15), "max_total_depth_m": 0.15})
    found.append(kept_specs(SETTINGS.model_copy(update={"family": (only,)})))
    Path(target).write_text(json.dumps(found), encoding="utf-8")


def test_new_surrogates_are_checked_at_150_mm_even_when_it_is_the_thickest(tmp_path: Path) -> None:
    """抓材料自己的總深上限 150～199 mm 時 150 mm 變成最厚那一格、只進訓練不進驗證：剔掉跟訓練重複的之後三族都要還有
    100 與 150；只有一族、中間沒有別的規格時也要有 150。"""
    totals, target = (0.15, 0.17, 0.199, 0.3), tmp_path / "specs.json"
    code = ("from aosr.runtime import configure_jax; configure_jax(platforms='cpu', enable_x64=True); "
            f"from tests.engine.test_search_thickness_specs import _write_kept_holdout_specs as write; write({totals!r}, {str(target)!r})")
    done = subprocess.run([sys.executable, "-c", code], env=forward_cpu_pins(child_process_env(threads=1)) | {"TMPDIR": str(tmp_path)},
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, encoding="utf-8", timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    *shared, lone = cast(list[dict[str, list[float]]], json.loads(target.read_text(encoding="utf-8")))
    missing = {total: [name for name in FAMILIES if not {0.10, 0.15} <= set(found[name])] for total, found in zip(totals, shared, strict=True)}
    assert missing == dict.fromkeys(totals, []) and 0.15 in lone[WOOL24], (shared, lone)


def test_a_leftover_middle_spec_is_still_checked_on_every_face() -> None:
    """抓補原牆補太多：出貨設定三族的 150 mm 夾在中間、不會跟角點重複，五片的房間剩下單獨一種時照舊整房都放它。"""
    sets = _sets()
    sets.keys = sets.keys[:5]
    last = [item for item in sets.holdout_sets() if item.label.startswith("各家族中間規格輪流")][-1]
    assert {(face.family, face.thickness_m) for face in last.faces} == {("glass_wool_96k", 0.15)}


def _write_specs_after_a_clash(target: str) -> None:
    """（在開了雙精度的子行程裡跑）兩種情況剔掉重複之後，留出組裡每一族指名放過的厚度，寫進 ``target``：
    ``saved``＝把指名的那一組存進方案（訓練因此先有了它）；``plain``＝沒有 ``[[stacked]]`` 的舊寫法。
    每一種都核：補完再剔一次一組都不少（真的跟訓練、彼此都不重複）。"""
    base, found = _sets(), {}

    def kept(saved: TrainingSets, settings: MaterialGradientSettings) -> dict[str, list[float]]:
        sets = TrainingSets(saved.saved, settings, SAMPLING, air=saved.air, ranges=saved.ranges, frequencies_hz=(125.0, 250.0))
        training = [sets.impedances(item) for item in sets.training_sets()]
        held, impedances = sets.independent_sets(training, sets.holdout_sets(), deduplicate=True)
        assert len(held) == len(impedances) and sets.independent_sets(training, held, deduplicate=True)[0] == held
        sets.require_every_family(sets.training_sets(), held)
        return {name: sorted({face.thickness_m for item in held if "隨機" not in item.label for face in item.faces
                              if face.family == name and face.thickness_m is not None}) for name in FAMILIES}

    for total in (0.15, 0.17, 0.199, 0.3):
        settings = SETTINGS.model_copy(update={"family": tuple(
            family.model_copy(update={"max_total_depth_m": total}) for family in SETTINGS.family)})
        first = TrainingSets(base.saved, settings, SAMPLING, air=base.air, ranges=base.ranges, frequencies_hz=(125.0, 250.0))
        named = next(item for item in first.holdout_sets() if item.label.startswith("各家族中間規格輪流"))
        document = zoned_scheme().model_dump(mode="json")
        for key, material in first.materials(named).items():
            assert isinstance(key, tuple) and material is not None
            wall, name = key
            for zone in document["scene"]["surface_zones_by_wall"][wall.wall_name()]:
                if zone.get("id", "") == name:
                    zone["material"] = material.model_dump(mode="json")
        found[f"saved {total}"] = kept(_sets(Scheme.model_validate(document)), settings)
        found[f"plain {total}"] = kept(base, settings.model_copy(update={"stacked": ()}))
    found["plain, 150 is the thickest sold"] = kept(base, SETTINGS.model_copy(update={"stacked": (), "family": tuple(
        family.model_copy(update={"thicknesses_m": (0.05, 0.1, 0.15)}) for family in SETTINGS.family)}))
    Path(target).write_text(json.dumps(found), encoding="utf-8")


def test_150_mm_is_still_checked_when_the_saved_room_took_the_named_set(tmp_path: Path) -> None:
    """抓存檔的方案剛好就是指名那一組（訓練先有了它，留出那一組被當重複剔掉）、或設定檔沒有疊層那一節時，三族的 150 mm
    一片都沒驗到：剔掉重複之後每一族都要還有 100 與 150，而且真的跟訓練不重複。"""
    target = tmp_path / "specs.json"
    code = ("from aosr.runtime import configure_jax; configure_jax(platforms='cpu', enable_x64=True); "
            f"from tests.engine.test_search_thickness_specs import _write_specs_after_a_clash as write; write({str(target)!r})")
    done = subprocess.run([sys.executable, "-c", code], env=forward_cpu_pins(child_process_env(threads=1)) | {"TMPDIR": str(tmp_path)},
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, encoding="utf-8", timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    found = cast(dict[str, dict[str, list[float]]], json.loads(target.read_text(encoding="utf-8")))
    missing = {case: [name for name in FAMILIES if not {0.10, 0.15} <= set(specs[name])] for case, specs in found.items()}
    assert len(found) == 9 and missing == dict.fromkeys(found, []), found
