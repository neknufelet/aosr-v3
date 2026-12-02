"""取規格、相鄰候選、重調上界與家族可用性都用同一條「厚度＋空腔下界 ≤ 總深度上限」（Astra 補審第十二批 #1101 第 1 條）。

修前取規格用減法（上限減厚度 ≥ 空腔下界），可行性用加法（:func:`is_feasible`）：0.12 − 0.11 ＝ 0.009999999999999995 小於
0.01，11 cm 棉＋1 cm 空腔、上限 12 cm 本來可行，取規格卻退到 7 cm、相鄰候選從 7 cm 往上找不到、重調上界比下界還低。
同一條在 0.25 − 0.20 ＝ 0.04999999999999999（20 cm 棉＋5 cm 空腔、上限 25 cm）也成立。
"""
from __future__ import annotations

import numpy as np
import pytest

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as search
from aosr.gradient.depth_fit import family_fit
from aosr.gradient.material_gradient_loop import candidates_from_gradient
from aosr.config.construction_presets import load_construction_presets

# (合法厚度, 空腔下界, 總深度上限, 貼上限的那一個厚度)：兩組都是相減捨入到下界以下、相加剛好等於上限。
EDGES = [((0.05, 0.07, 0.11), 0.01, 0.12, 0.11), ((0.05, 0.10, 0.20), 0.05, 0.25, 0.20)]


def _setup(legal: tuple[float, ...], low: float, cap: float) -> tuple[MaterialGradientSettings, tuple[search.SurfaceDesign, ...]]:
    base = load_material_gradient_settings(config_path("material_gradient.toml"))
    family = base.family[0].model_copy(update={"thicknesses_m": legal, "cavity_range_m": (low, 0.25), "max_total_depth_m": cap})
    settings = base.model_copy(update={"family": (family, *base.family[1:])})
    presets = load_construction_presets(config_path("construction_presets.toml"))
    designs = search.wall_designs_from_presets(("glass_wool_48k_50mm_gap50", None, None, None, None, None), settings, presets)
    assert designs[0].legal_thicknesses_m == legal and designs[0].lower[1] == low and designs[0].max_total_depth_m == cap
    return settings, designs


def _theta(designs: tuple[search.SurfaceDesign, ...], thickness: float, cavity: float) -> np.ndarray:
    theta = np.asarray(search.baseline_theta(designs), dtype=np.float64)
    theta[0], theta[1] = thickness, cavity
    return theta


@pytest.mark.parametrize(("legal", "low", "cap", "edge"), EDGES)
def test_snap_keeps_the_thickness_that_fits_with_the_cavity_floor(legal: tuple[float, ...], low: float, cap: float,
                                                                     edge: float) -> None:
    """抓取規格把可行的厚度＋空腔下界判成放不下、退到較薄的一格。"""
    _, designs = _setup(legal, low, cap)
    theta = _theta(designs, edge, low)
    assert search.is_feasible(theta, designs)
    snapped = search.snap_to_specs(theta, designs)
    floor = snapped.surfaces[0]
    assert (floor.thickness_m, floor.cavity_m, floor.thickness_retreated) == (edge, low, False)
    assert snapped.theta[0] == edge and snapped.theta[1] == low and search.is_feasible(snapped.theta, designs)


@pytest.mark.parametrize(("legal", "low", "cap", "edge"), EDGES)
def test_a_thicker_neighbour_that_fits_is_a_candidate(legal: tuple[float, ...], low: float, cap: float, edge: float) -> None:
    """抓相鄰候選從薄一格往上找不到剛好貼上限的那一格（空腔切到下界）。"""
    settings, designs = _setup(legal, low, cap)
    below = legal[legal.index(edge) - 1]
    theta = _theta(designs, below, low)
    assert search.is_feasible(theta, designs)
    gradient = np.zeros_like(theta)
    gradient[0] = -1.0  # 變厚會變好：往厚一格那一個要排得進來
    thicker = [c for c in candidates_from_gradient(theta, gradient, designs, settings) if c.surface_id == designs[0].surface_id
               and c.thickness_m == edge]
    assert len(thicker) == 1 and thicker[0].cavity_m == low
    moved = theta + np.asarray(thicker[0].delta)
    assert search.is_feasible(moved, designs)


@pytest.mark.parametrize(("legal", "low", "cap", "edge"), EDGES)
def test_retune_box_keeps_the_feasible_start_inside(legal: tuple[float, ...], low: float, cap: float, edge: float) -> None:
    """抓重調上界取「上限減厚度」捨入後比空腔下界還低：盒界顛倒，起點自己就在盒外。"""
    _, designs = _setup(legal, low, cap)
    theta = _theta(designs, edge, low)
    lower, upper = search.retune_bounds(theta, designs)
    assert lower[1] <= theta[1] <= upper[1]
    assert edge + upper[1] <= cap


@pytest.mark.parametrize(("legal", "low", "cap", "edge"), EDGES)
def test_family_with_the_thinnest_at_the_edge_is_usable(legal: tuple[float, ...], low: float, cap: float, edge: float) -> None:
    """抓網頁入口（換樣板可用性）跟取規格判法不同：最薄就是貼上限那一格時要判可用。"""
    settings, _ = _setup(legal, low, cap)
    family = settings.family[0].model_copy(update={"thicknesses_m": (edge,)})
    assert family_fit(family, cap).usable


@pytest.mark.parametrize(("legal", "low", "cap", "edge"), EDGES)
def test_surrogate_sampling_box_never_puts_the_cavity_below_its_floor(legal: tuple[float, ...], low: float, cap: float,
                                                                        edge: float) -> None:
    """抓替身抽樣的空腔上界仍用相減：貼上限那一格的上界捨入到空腔下界以下，角點與亂抽都落在盒外（審查）。"""
    from aosr.gradient.surrogate_training import _FamilyBox
    box = _FamilyBox(thickness=(edge, edge), cavity=(low, 0.25), max_total_m=cap)
    assert low <= box.room(edge) and edge + box.room(edge) <= cap
