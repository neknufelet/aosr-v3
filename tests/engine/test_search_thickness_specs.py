"""搜尋厚度上界對齊「深度放得下的最厚規格」與 150 mm（100＋50 兩層）規格走過整條鏈（#2162，Florian 2026-12-25）。

引擎自己的判法在 ``test_material_gradient_max_depth.py`` 與 ``test_material_gradient_extras.py``；這裡核網頁跟引擎同一個數字、
左右對稱、替身的驗證點、施工清單與設定檔的疊層登記。數字全是考卷自己編的（房間是 ``_zone_range_control`` 的假房間）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.build_list import build_list
from aosr.gui.gradient_plan import SearchPlan, used_ranges
from aosr.gui.zone_result import derive_baseline
from aosr.materials.construction_models import MountedOnWall
from aosr.materials.library import OptimizableEntry, builtin_entries
from tests.engine._zone_range_control import SETTINGS, WOOL, control_plan
from tests.engine._zone_result_cases import original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0
from tests.engine.test_surrogate_training import _sets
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
])
def test_stacked_boards_that_do_not_add_up_are_refused(tmp_path: Path, rows: list[tuple[str, float, list[float]]],
                                                       message: str) -> None:
    """抓設定檔把疊層寫錯：片厚加起來要等於那個規格，那個規格與每一片都要是這一族的合法厚度，不准重複列。"""
    path = tmp_path / "settings.toml"
    path.write_text(SETTINGS_TEXT + "".join(
        f'\n[[stacked]]\nfamilies = ["{family}"]\nthickness_m = {thickness}\nboards_m = {boards}\n'
        for family, thickness, boards in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_material_gradient_settings(path)


def test_the_shipped_stacks_name_real_families() -> None:
    """抓出貨的設定檔把疊層的家族代號打錯（載入時這一份沒有的家族會跳過、不拒收）：每一個代號都要是產品家族。"""
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    named = {family for item in settings.stacked for family in item.families}
    assert named and named <= {family.id for family in settings.family}
