"""第 2 份搜尋的起點規則（#2081）：只從各區可用清單與深度上限內挑、跟第 1 份不同、固定面不動、同樣輸入同一個結果。"""
from __future__ import annotations

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, SearchPlan, TargetLine
from aosr.gui.second_start import no_second_reason, second_start

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
TEMPLATE = {family.id: family.template_preset for family in SETTINGS.family}
ORDER = [family.id for family in SETTINGS.family]


def _plan(presets: tuple[str | None, ...], *, modes: tuple[str, ...] | None = None,
          allowed: dict[str, tuple[str, ...]] | None = None, blocked: dict[str, tuple[str, ...]] | None = None,
          ties: tuple[tuple[str, str], ...] = ()) -> SearchPlan:
    surfaces = tuple(f"x0@{index}" for index in range(len(presets)))
    chosen = modes if modes is not None else ("search",) * len(presets)
    lines = {surface: tuple(TargetLine(target=target, label=target, usable=False, effective_m=None, blocker="case", text="放不下")
                            for target in targets) for surface, targets in (blocked or {}).items()}
    return SearchPlan.model_validate({
        "surfaces": surfaces, "modes": chosen, "presets": presets,
        "fixed_surfaces": {surface: "scheme-material" for surface, mode in zip(surfaces, chosen, strict=True) if mode != "search"},
        "max_depths": {}, "family": ORDER[0], "max_steps": 60, "request": GradientRequest(),
        "allowed": allowed or {}, "depth_targets": lines, "ties": ties})


def test_every_zone_moves_to_the_next_material_in_settings_order() -> None:
    """抓第 2 份跟第 1 份一樣、或亂挑（沒照設定檔順序）。開頁範例：全部可調材料、從 48K 開始。"""
    first = TEMPLATE[ORDER[0]]
    assert second_start(_plan((first, first)), SETTINGS) == (TEMPLATE[ORDER[1]], TEMPLATE[ORDER[1]])


def test_the_last_material_wraps_to_the_first() -> None:
    last = TEMPLATE[ORDER[-1]]
    assert second_start(_plan((last,)), SETTINGS) == (TEMPLATE[ORDER[0]],)


def test_only_ticked_materials_are_used() -> None:
    """抓第 2 份挑了那一區沒勾的材料（搜尋會拒收，也違反使用者的限制）。"""
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first,), allowed={"x0@0": (ORDER[0], ORDER[2])})
    assert second_start(plan, SETTINGS) == (TEMPLATE[ORDER[2]],)


def test_materials_that_do_not_fit_the_depth_limit_are_skipped() -> None:
    """抓第 2 份挑了深度上限放不下的材料。"""
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first,), blocked={"x0@0": (ORDER[1],)})
    assert second_start(plan, SETTINGS) == (TEMPLATE[ORDER[2]],)


def test_a_zone_with_one_material_and_none_starts_bare() -> None:
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first,), allowed={"x0@0": (ORDER[0], "none")})
    assert second_start(plan, SETTINGS) == (None,)


def test_fixed_zones_never_change() -> None:
    """抓第 2 份動了指定材料或保留原牆的面。"""
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first, None, None), modes=("search", "fixed", "keep_original"))
    assert second_start(plan, SETTINGS) == (TEMPLATE[ORDER[1]], None, None)


def test_zones_without_an_alternative_keep_the_first_start() -> None:
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first, first), allowed={"x0@1": (ORDER[0],)})
    assert second_start(plan, SETTINGS) == (TEMPLATE[ORDER[1]], first)


@pytest.mark.parametrize("allowed", [{"x0@0": (ORDER[0],)}, {"x0@0": ("none",)}])
def test_no_zone_can_change_means_no_second_run(allowed: dict[str, tuple[str, ...]]) -> None:
    """抓沒得換時硬開一份一樣的（兩張卡跑出同一個結果）。"""
    preset = None if allowed["x0@0"] == ("none",) else TEMPLATE[ORDER[0]]
    assert second_start(_plan((preset,), allowed=allowed), SETTINGS) is None


def test_paired_zones_keep_one_start() -> None:
    """抓成對兩片（左右對稱）第 2 份起點不同（搜尋會拒收成對兩片樣板不同）。"""
    first = TEMPLATE[ORDER[0]]
    together = _plan((first, first), ties=(("x0@0", "x0@1"),))
    assert second_start(together, SETTINGS) == (TEMPLATE[ORDER[1]], TEMPLATE[ORDER[1]])
    apart = _plan((first, first), allowed={"x0@1": (ORDER[0],)}, ties=(("x0@0", "x0@1"),))
    assert second_start(apart, SETTINGS) is None


def test_same_plan_gives_the_same_second_start() -> None:
    first = TEMPLATE[ORDER[0]]
    plan = _plan((first, TEMPLATE[ORDER[2]], None), modes=("search", "search", "fixed"), allowed={"x0@1": (ORDER[2], "none")})
    assert {second_start(plan, SETTINGS) for _ in range(5)} == {(TEMPLATE[ORDER[1]], None, None)}


def test_a_zone_the_search_never_touches_is_no_second_start() -> None:
    """引擎不搜的那一區（房間裡沒有牆面，#2243）換了材料，兩份還是同一個搜尋：它照第 1 份、它的清單也不算；只剩它換得了就沒有第 2 份。"""
    first, other = TEMPLATE[ORDER[0]], TEMPLATE[ORDER[1]]
    one: dict[str, tuple[str, ...]] = {"x0@0": (ORDER[0],)}
    assert second_start(_plan((first, first), allowed=one), SETTINGS, idle={"x0@1"}) is None
    assert second_start(_plan((first, first), allowed=one), SETTINGS) == (first, other)
    assert second_start(_plan((first, first)), SETTINGS, idle={"x0@1"}) == (other, first)
    listed = _plan((first, first), allowed={"x0@1": (ORDER[0], "fixed:panel")})
    assert second_start(listed, SETTINGS, idle={"x0@1"}) == (other, first) and second_start(listed, SETTINGS) is None
    assert no_second_reason(listed, idle={"x0@1"}) == "沒有別的材料可換" and no_second_reason(listed) == "可用清單有指定成品"
