"""換材料時散射跟著材料走（#2216）：搜尋打分、匯出方案、正式 04、結果頁讀到的是同一份，舊牆的散射不留；逐頻帶散射的整條評分也在這裡。

房間是夾具那間自編 8×6×4 公尺房（``_direct_engine_cases.table_house``）與兩間每一片都是擴散板的房。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Final, NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient.descent import baseline_theta
from aosr.gradient.impedance_angles import design_scattering
from aosr.gradient.six_category_gpu import double_precision_score_arrays, score_array_names
from aosr.gradient.surface_design import designs_from_presets, fixed_candidate_design
from aosr.gui.zone_result import derive_baseline
from aosr.materials.scattering import MaterialScattering, scattering_row
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.materials.search_library import FixedCandidate
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_inputs
from aosr.scoring import _six_category_build
from aosr.scoring.six_category_jax import SixCategoryConstants
from tests.engine import _direct_engine_cases as case
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_cases import _presets, _settings


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.coarse_scoring():
        yield


@pytest.fixture(scope="module")
def house() -> case.TableHouse:
    return case.table_house()


def test_the_search_score_of_scattering_by_band_is_the_score_of_the_exported_scheme(house: case.TableHouse) -> None:
    """搜尋打的分等於把匯出方案用同一份聲壓交給正式 numpy 管線重評的分：六類各自在尺內、總分在加權和內；換上去的材料帶逐頻帶散射
    （一個數與沒帶的在 ``test_direct_scattering.py``）。"""
    score = house.score("bands")
    house.agrees(np.asarray(score.aux.categories[:6], dtype=np.float64), score.product_total, "bands")
    assert [bool(flag) for flag in score.aux.categories[6:12]] == [True] * 6


# ---- 固定材料自帶的散射 ----

def _by_frequency(rows: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    return rows if rows.ndim == 2 else np.repeat(rows[:, None], count, axis=1)


def _formal_rows(scheme: Scheme, names: tuple[str, ...], report: tuple[float, ...]) -> NDArray[np.float64]:
    """正式 04 收到這份方案時每一片的散射：走它自己讀方案的入口，不經搜尋那一支。"""
    inputs = next(iter(checked_inputs(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)[1].values()))[1]
    return _by_frequency(_six_category_build._scattering_by_patch(inputs, names, report), len(report))


def test_the_search_and_the_exported_scheme_use_the_scattering_of_the_material(house: case.TableHouse) -> None:
    """``x0@a`` 整塊換上固定材料：帶一個數與逐頻帶兩種，搜尋打分的那一列與匯出方案那一區都是材料自己的，原方案的 0.12 不留；其他片不動。
    三種各自用正式 04 讀方案的那一支再讀一次也相同。"""
    report = tuple(np.asarray(house.six.union_frequencies_hz)[house.six.report_indices].tolist())
    place, before = house.names.index(case.SWAPPED), _by_frequency(house.six.scattering_by_patch, len(report))
    assert before[place].tolist() == [0.12] * len(report)
    for form in ("value", "bands"):
        carried = case.CARRIED[form]
        assert carried is not None
        rows = _by_frequency(case.scoring_looks(house.scheme, house.six, house.designs(form))[0], len(report))
        assert rows[place].tolist() == list(carried.on_axis(report)), form
        np.testing.assert_array_equal(np.delete(rows, place, axis=0), np.delete(before, place, axis=0))
        exported = case.written_back(house.scheme, house.designs(form), house.theta)
        assert case.scheme_cells(exported)[case.SWAPPED].scattering == carried
        np.testing.assert_array_equal(_formal_rows(exported, house.names, report), rows)


def test_a_material_without_scattering_falls_back_to_the_wall_or_the_default(house: case.TableHouse) -> None:
    """固定材料沒帶散射：匯出那一區不留舊數字，搜尋改用那面牆填的值；那面牆也沒填才是產品預設。"""
    walls = house.scheme.scene.scattering_by_wall
    assert walls is not None and len({walls["x0"], case.ORIGINAL.value, MATERIAL_SCATTERING_DEFAULT_S}) == 3
    designs, place = house.designs("none"), house.names.index(case.SWAPPED)
    assert case.scheme_cells(case.written_back(house.scheme, designs, house.theta))[case.SWAPPED].scattering is None
    for given, expected in ((walls, walls["x0"]), ({}, MATERIAL_SCATTERING_DEFAULT_S), (None, MATERIAL_SCATTERING_DEFAULT_S)):
        row = design_scattering(designs, house.six, scattering_by_wall=given).scattering_by_patch[place]
        assert np.unique(row).tolist() == [expected]
    assert np.unique(case.scoring_looks(house.scheme, house.six, designs)[0][place]).tolist() == [walls["x0"]]


@pytest.mark.parametrize("form", ("value", "bands"))
def test_shared_single_precision_scoring_keeps_the_scattering_of_the_material(house: case.TableHouse, form: str) -> None:
    """單精度材料那一條整場共用同一份雙精度評分陣列：進評分的是材料自己的散射，不是共用那一份裡原區的；評過別種散射再評一次逐位相同，
    分數跟沒帶散射的不同。"""
    place, name = house.names.index(case.SWAPPED), "scattering_by_patch"
    slot = score_array_names(house.six).index(name)
    shared = double_precision_score_arrays(house.six)
    np.testing.assert_array_equal(np.asarray(shared[slot]), house.six.scattering_by_patch)
    state = house.state(form, single=True)
    fed = house.objective._material(state)[2][slot]
    report = tuple(np.asarray(house.six.union_frequencies_hz)[house.six.report_indices].tolist())
    carried = case.CARRIED[form]
    assert carried is not None and np.asarray(fed)[place].tolist() == list(carried.on_axis(report)) and fed.dtype == jnp.float64
    first = house.score(form, single=True)
    plain = house.score("none", single=True)
    house.scored.pop((form, True))
    again = house.score(form, single=True)
    assert again.objective_total == first.objective_total != plain.objective_total
    np.testing.assert_array_equal(np.asarray(house.objective._arrays[slot]), house.six.scattering_by_patch)


# ---- 擴散板換材 ----

PANEL = MaterialScattering(value=0.7, source="合成考卷：換材料前的擴散板")


PANEL_BANDS = MaterialScattering.model_validate({"source": "合成考卷：新材料逐頻帶散射", "bands": [
    {"frequency_hz": 250.0, "value": 0.2}, {"frequency_hz": 4000.0, "value": 0.9}]})


REPLACEMENTS: Final[Mapping[str, MaterialScattering | None]] = {
    "family": None, "fixed_none": None, "carried": case.CARRIED["value"], "bands": PANEL_BANDS, "keep": PANEL}


class Panels(NamedTuple):
    scheme: Scheme
    six: SixCategoryConstants
    target: str


@pytest.fixture(scope="module")
def panels() -> Callable[[str, float | None], Panels]:
    made: dict[tuple[str, float | None], Panels] = {}

    def get(layout: str, wall_value: float | None) -> Panels:
        """每一片原本都是散射 0.7 的擴散板；``wall_value`` 是每面牆另外填的整面值。"""
        if (layout, wall_value) not in made:
            base = six_cases.scheme_case("zoned" if layout == "rectangle" else "changed_wall")
            zones = {wall: tuple(zone.model_copy(update={"scattering": PANEL}) for zone in cells)
                     for wall, cells in (base.scene.surface_zones_by_wall or {}).items()}
            walls = None if wall_value is None else dict.fromkeys(zones, wall_value)
            scheme = Scheme.model_validate(base.model_copy(update={"scene": base.scene.model_copy(
                update={"surface_zones_by_wall": zones, "scattering_by_wall": walls})}).model_dump())
            made[layout, wall_value] = Panels(scheme, six_cases.constants(scheme), "x0@a" if layout == "rectangle" else "x0")
        return made[layout, wall_value]
    return get


@pytest.mark.parametrize("wall_value", (None, 0.23))
@pytest.mark.parametrize("kind", tuple(REPLACEMENTS))
@pytest.mark.parametrize("layout", ("rectangle", "whole"))
def test_a_replaced_panel_has_one_scattering_everywhere(panels: Callable[[str, float | None], Panels], layout: str, kind: str,
                                                       wall_value: float | None) -> None:
    """擴散板（0.7）換成棉、沒帶散射的固定材料、帶一個數的、帶逐頻帶的、或原樣保留：搜尋打分、匯出方案、正式 04、結果頁四處同一份；
    沒帶散射就退回整面值或產品預設，舊的 0.7 不留；其他片都還是 0.7。"""
    scheme, c, target = panels(layout, wall_value)
    names, carried = tuple(str(name) for name in c.patch_ids), REPLACEMENTS[kind]
    kept = {name: zone.material for name, zone in case.scheme_cells(scheme).items()}
    designs = designs_from_presets(tuple((name, case.START_PRESET if name == target and kind == "family" else None) for name in names), _settings(), _presets(), kept=kept)
    if kind in ("fixed_none", "carried", "bands"):
        listed = {"fixed:panel": FixedCandidate(id="fixed:panel", material={"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}, scattering=carried)}
        designs = tuple(fixed_candidate_design(target, "fixed:panel", listed, "rigid") if item.surface_id == target else item for item in designs)
    report = tuple(np.asarray(c.union_frequencies_hz)[c.report_indices].tolist())
    fallback = MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value
    expected = [fallback] * len(report) if carried is None else list(carried.on_axis(report))
    exported = case.written_back(scheme, designs, np.asarray(baseline_theta(designs), dtype=np.float64))
    wall, _, zone_id = target.partition("@")
    cell = case.scheme_cells(exported)[target]
    (page,) = (zone for zone in derive_baseline(exported).zones if zone.wall == wall and zone.zone_id == (zone_id or "whole_wall"))
    searched = _by_frequency(case.scoring_looks(scheme, c, designs)[0], len(report))
    formal, place = _formal_rows(exported, names, report), names.index(target)
    found = {"search": searched[place].tolist(), "formal": formal[place].tolist(), "export": list(scattering_row(cell.scattering, wall_value, report)),
             "page": list(scattering_row(page.design_scattering, wall_value, report))}
    assert all(row == expected for row in found.values()), found
    if carried is None:
        assert 0.7 not in expected and "scattering" not in cell.model_dump()
    for rows in (searched, formal):
        assert np.all(np.delete(rows, place, axis=0) == 0.7)
