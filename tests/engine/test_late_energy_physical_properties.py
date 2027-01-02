"""晚期混響改用無規入射吸音率後的獨立物理性質考卷。"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials import catalog_absorption
from aosr.physics import late_decay, late_energy
from aosr.physics.geometric_lane import solve_geometric_lane
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.wall_surfaces import impedance_absorption_rows
from aosr.physics.furniture_scene import furniture_absorption_area_m2, furniture_adjusted_absorption
from aosr.physics.crossover import _room_measures
from tests.engine._furniture_absorption_cases import ITEMS
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value


_ROOT = Path(__file__).resolve().parents[2]
_UNIFORM_CASES = ("flat", "lowabs")
# 五項物理性質的相對差界線（登記簿那一條）；T20／T30 對精確常數 Eyring 的界線，
# T20 那張紙寫「與晚期混響性質同一常數」，所以讀同一條，不讀合成衰減那一條。
_TOLERANCE_REL = contract_value("late_energy_physical_property")
_DECAY_TOLERANCE_REL = contract_value("late_energy_physical_property")
_INSIDE = (1.0 - MUTANT_MARGIN) * _TOLERANCE_REL
_OUTSIDE = (1.0 + MUTANT_MARGIN) * _TOLERANCE_REL


def _inputs(case_name: str) -> late_energy.LateEnergyInputs:
    return late_energy.load_late_energy_inputs(
        _ROOT / "blueprint" / f"reference_art_{case_name}.json"
    )


def _with_furniture(inputs: late_energy.LateEnergyInputs, furnished: bool) -> late_energy.LateEnergyInputs:
    if not furnished:
        return inputs
    af = furniture_absorption_area_m2(ITEMS, inputs.frequencies_hz, inputs.rho_c_pa_s_per_m)
    rows = furniture_adjusted_absorption(inputs.room, inputs.frequencies_hz,
        {wall: inputs.absorption_by_wall[wall.wall_name()] for wall in Wall.all()}, af)
    return replace(inputs, absorption_by_wall={wall.wall_name(): row for wall, row in rows.items()})


def _uniform_mean(inputs: late_energy.LateEnergyInputs, furnished: bool) -> tuple[float, ...]:
    """獨立總量真值，不用調整函式的輸出作為預期。"""
    _, areas = _room_measures(inputs.room)
    surface_area = sum(areas.values())
    af = furniture_absorption_area_m2(ITEMS, inputs.frequencies_hz, inputs.rho_c_pa_s_per_m) if furnished else (0.0,) * len(inputs.frequencies_hz)
    return tuple((surface_area * alpha + extra) / surface_area for alpha, extra in
                 zip(inputs.absorption_by_wall[Wall.FLOOR.wall_name()], af, strict=True))


def _relative_difference(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


def _normal_incidence_absorption(zeta: float) -> float:
    """考卷自行算實數正規化阻抗的垂直入射吸音率。"""
    return 4.0 * zeta / (zeta + 1.0) ** 2


@pytest.mark.parametrize("n_per_wall", (2, 3, 6))
def test_form_factors_preserve_reciprocity_and_close_every_row(
    n_per_wall: int,
) -> None:
    """抓交換矩陣漏做雙邊對稱縮放，因而破壞面積加權互易或列和。"""
    patches = late_energy._patch_geometry(Room(7.0, 4.0, 2.5), n_per_wall)
    form_factors = late_energy._form_factors(patches)
    exchange = patches.areas[:, None] * form_factors
    reciprocity_scale = np.maximum(np.abs(exchange), np.abs(exchange.T))
    reciprocity = np.divide(
        np.abs(exchange - exchange.T),
        reciprocity_scale,
        out=np.zeros_like(exchange),
        where=reciprocity_scale > 0.0,
    )
    row_difference = np.abs(np.sum(form_factors, axis=1) - 1.0)

    assert float(np.max(reciprocity)) <= _TOLERANCE_REL
    assert float(np.max(row_difference)) <= _TOLERANCE_REL


@pytest.mark.parametrize("case_name", _UNIFORM_CASES)
@pytest.mark.parametrize("furnished", (False, True))
def test_uniform_raw_energy_matches_sabine_diffuse_field(case_name: str, furnished: bool) -> None:
    """抓無規入射吸音率、源項、正規化或 Eyring 前 raw 能量接錯。"""
    base = _inputs(case_name)
    averages = _uniform_mean(base, furnished)
    inputs = _with_furniture(base, furnished)
    result = late_energy.solve_late_energy(inputs)
    surface_area = 2.0 * (
        inputs.room.Lx * inputs.room.Ly
        + inputs.room.Ly * inputs.room.Lz
        + inputs.room.Lx * inputs.room.Lz
    )
    for band, alpha in zip(result.bands, averages, strict=True):
        assert _relative_difference(band.alpha_bar, alpha) <= _TOLERANCE_REL
        sabine = 4.0 * DIFFUSE_MONOPOLE_4PI * (1.0 - alpha) / (
            surface_area * alpha
        )
        assert (
            _relative_difference(band.raw_reverberant_energy, sabine)
            <= _TOLERANCE_REL
        )


@pytest.mark.parametrize("furnished", (False, True))
def test_steady_state_patch_absorption_equals_source_power(furnished: bool) -> None:
    """抓反射算子方向、互易、源項或 patch 吸收功率接錯。

    ``B=(I-diag(1-alpha)F)^-1 E`` 是 patch 出射度，``H=F B`` 是入射度；
    每格吸收功率因此是 ``A_i alpha_i H_i``，總和要等於 ``sum(A_i E_i)``。
    """
    inputs = _with_furniture(_inputs("varied"), furnished)
    problem = late_energy._reflection_problem(inputs)
    form_factors = late_energy._form_factors(problem.patches)
    alpha_patch = problem.alpha_by_wall[problem.patches.wall_index, :]
    source = np.full(
        problem.patches.areas.size,
        1.0 / np.sum(problem.patches.areas),
        dtype=np.float64,
    )
    identity = np.eye(problem.patches.areas.size, dtype=np.float64)
    source_power = float(np.dot(problem.patches.areas, source))
    for index in range(len(inputs.frequencies_hz)):
        outgoing = np.linalg.solve(identity - problem.transfer[:, :, index], source)
        incident = form_factors @ outgoing
        absorbed_by_patch = problem.patches.areas * alpha_patch[:, index] * incident
        absorbed_power = float(np.sum(absorbed_by_patch))
        assert (
            _relative_difference(absorbed_power, source_power)
            <= _TOLERANCE_REL
        )


@pytest.mark.parametrize("furnished", (False, True))
def test_identical_floor_halves_equal_whole_wall_late_energy(furnished: bool) -> None:
    """抓同阻抗地板分成兩區後，patch 指派或面積權重改變晚期能量。"""
    inputs = _with_furniture(_inputs("varied"), furnished)
    whole = late_energy.solve_late_energy(inputs)
    problem = late_energy._reflection_problem(inputs)
    form_factors = late_energy._form_factors(problem.patches)
    alpha_patch = problem.alpha_by_wall[problem.patches.wall_index, :].copy()
    floor = np.flatnonzero(problem.patches.wall_index == Wall.all().index(Wall.FLOOR))
    left = floor[problem.patches.centroids[floor, 0] < inputs.room.Lx / 2.0]
    right = floor[problem.patches.centroids[floor, 0] >= inputs.room.Lx / 2.0]
    for frequency_index, alpha in enumerate(
        inputs.absorption_by_wall[Wall.FLOOR.wall_name()]
    ):
        alpha_patch[left, frequency_index] = alpha
        alpha_patch[right, frequency_index] = alpha
    transfer = np.asarray(
        (1.0 - alpha_patch)[:, None, :] * form_factors[:, :, None],
        dtype=np.float64,
    )
    split_raw = late_energy._exact_raw_energy(transfer, problem.patches.areas)
    split_alpha_bar = np.einsum(
        "p,pf->f", problem.patches.areas, alpha_patch
    ) / np.sum(problem.patches.areas)
    split = split_raw * np.asarray(
        [late_energy._eyring_ratio(float(alpha)) for alpha in split_alpha_bar]
    )
    for band, split_energy in zip(whole.bands, split, strict=True):
        assert (
            _relative_difference(float(split_energy), band.late_reverberant_energy)
            <= _TOLERANCE_REL
        )


@pytest.mark.parametrize("case_name", _UNIFORM_CASES)
@pytest.mark.parametrize("furnished", (False, True))
def test_uniform_decay_matches_exact_constant_eyring(case_name: str, furnished: bool) -> None:
    """抓 T20/T30 沒有回到同一無規入射吸音率的精確指數衰減時間。"""
    base = _inputs(case_name)
    averages = _uniform_mean(base, furnished)
    inputs = _with_furniture(base, furnished)
    sound_speed_m_s = 343.0
    energy = late_energy.solve_late_energy(inputs)
    decay = late_decay.solve_late_decay(inputs, sound_speed_m_s=sound_speed_m_s)
    volume = inputs.room.Lx * inputs.room.Ly * inputs.room.Lz
    surface_area = 2.0 * (
        inputs.room.Lx * inputs.room.Ly
        + inputs.room.Ly * inputs.room.Lz
        + inputs.room.Lx * inputs.room.Lz
    )
    for energy_band, decay_band, alpha in zip(energy.bands, decay.bands, averages, strict=True):
        assert _relative_difference(energy_band.alpha_bar, alpha) <= _TOLERANCE_REL
        exact = (
            24.0
            * math.log(10.0)
            / sound_speed_m_s
            * volume
            / (-surface_area * math.log1p(-alpha))
        )
        assert (
            _relative_difference(decay_band.t20_s, exact)
            <= _DECAY_TOLERANCE_REL
        )
        assert decay_band.t30_s is not None
        assert (
            _relative_difference(decay_band.t30_s, exact)
            <= _DECAY_TOLERANCE_REL
        )


def test_late_energy_uses_random_incidence_for_complex_impedance() -> None:
    """抓晚期混響未依新紙使用無規入射，或複數阻抗沒有逐帶走 Paris 積分。"""
    base = _inputs("flat")
    impedance = complex(2.0, 0.3) * base.rho_c_pa_s_per_m
    inputs = replace(
        base,
        absorption_by_wall=impedance_absorption_rows({
            wall: tuple(impedance for _frequency in base.frequencies_hz)
            for wall in Wall.wall_names()
        }, base.rho_c_pa_s_per_m),
    )
    expected = catalog_absorption.complex_random_incidence_absorption(2.0 + 0.3j)
    result = late_energy.solve_late_energy(inputs)
    assert all(band.alpha_bar == expected for band in result.bands)


@pytest.mark.parametrize(
    "zeta",
    (1.6, 2.0, 4.0, 40.0),
)
def test_random_incidence_exceeds_normal_above_paris_peak(
    zeta: float,
) -> None:
    """換號點就是 Paris 頂點（ζ≈1.567；頂點上兩者只差捨入等級，所以不取頂點本身）；抓硬側 ``alpha_d > alpha_n`` 被倒置。"""
    diffuse = catalog_absorption.complex_random_incidence_absorption(zeta)
    normal = _normal_incidence_absorption(zeta)
    assert diffuse > normal


@pytest.mark.parametrize("zeta", (1.0, 1.4))
def test_random_incidence_is_below_normal_before_paris_peak(zeta: float) -> None:
    """換號點就是 Paris 頂點；抓軟側 ζ=1、1.4 的 ``alpha_d < alpha_n`` 被倒置。"""
    diffuse = catalog_absorption.complex_random_incidence_absorption(zeta)
    normal = _normal_incidence_absorption(zeta)
    assert diffuse < normal


def test_mutant_beyond_tolerance_is_red() -> None:
    """真值在界線內推 δ 判綠、界線外推 δ 判紅（兩側各 δ）。

    受驗的是這一條登記的其中一項性質、也是五項裡最咬得住互易的那一項：面積加權
    交換矩陣的互易失配 ``max|G_ij−G_ji| / max(|G_ij|,|G_ji|)``。控制組把最壞那一格
    往界線內推 δ、變異組往界線外推 δ，判準與產品考卷用的是同一條
    ``≤ _TOLERANCE_REL``；界線外那一組必須判紅（也就是誠實的判決欄記成不通過），
    而整支考卷本身不炸——它不 raise，只是斷言那一格落在界線外。
    """
    patches = late_energy._patch_geometry(Room(7.0, 4.0, 2.5), 3)
    exchange = patches.areas[:, None] * late_energy._form_factors(patches)
    reciprocity_scale = np.maximum(np.abs(exchange), np.abs(exchange.T))
    base = np.divide(
        np.abs(exchange - exchange.T),
        reciprocity_scale,
        out=np.zeros_like(exchange),
        where=reciprocity_scale > 0.0,
    )

    def worst_reciprocity(perturbation: float) -> float:
        """把互相對稱的那一對格之一推開，讓最壞失配落在指定的比值上。"""
        moved = exchange.copy()
        row, column = np.unravel_index(np.argmax(base), base.shape)
        moved[row, column] += perturbation * abs(exchange[row, column])
        scale = np.maximum(np.abs(moved), np.abs(moved.T))
        return float(
            np.max(
                np.divide(
                    np.abs(moved - moved.T),
                    scale,
                    out=np.zeros_like(moved),
                    where=scale > 0.0,
                )
            )
        )

    assert worst_reciprocity(_INSIDE) <= _TOLERANCE_REL
    assert worst_reciprocity(_OUTSIDE) > _TOLERANCE_REL



# 實部 0 的阻抗（剛性背板加空氣腔那種只存不吸的面）：#1468 第二步 2-17 起換算收下、吸音率恰為 0。
_LOSSLESS = complex(0.0, 900.0)
_ABSORBING = complex(3000.0, 100.0)
_LANE_FREQUENCIES = (125.0, 500.0, 2000.0)
_LANE_RHO_C = 413.0


def _box_lane_late_energy(impedance: dict[str, complex]) -> tuple[float, ...]:
    """使用者會走到的長方體入口：固定阻抗進幾何路（晚期那一欄經吸音率換算再解晚期能量）。"""
    lane = solve_geometric_lane(
        source_model=SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL), room=Room(6.0, 4.0, 3.0),
        source=Point(1.3, 1.7, 1.2), receiver=Point(4.1, 2.3, 1.1), sound_speed_m_s=343.0,
        rho_c_pa_s_per_m=_LANE_RHO_C, frequencies_hz=_LANE_FREQUENCIES, impedance_by_wall=impedance,
        scattering_by_wall={wall: 0.1 for wall in impedance},
    )
    return lane.late_energy


def test_box_late_energy_refuses_a_frequency_where_no_wall_absorbs() -> None:
    """#1468 包戊 F1：六面都是實部 0 的阻抗，每個頻率的吸音率都是 0，I−T 奇異。

    修前幾何路默默回約 5.6e15 的假數字（直接解也是）；要清楚說沒有任何一面會吸音，不准是 LinAlgError、不准回數字。
    幾何路走逐階那一支，命令列那支走只求總量那一支，兩支都要擋。
    """
    lossless = {wall: _LOSSLESS for wall in Wall.wall_names()}
    with pytest.raises(ValueError, match="沒有任何一面會吸音，晚期能量算不出來") as lane:
        _box_lane_late_energy(lossless)
    assert not isinstance(lane.value, np.linalg.LinAlgError)
    inputs = late_energy.LateEnergyInputs(
        Room(6.0, 4.0, 3.0), _LANE_RHO_C, _LANE_FREQUENCIES,
        impedance_absorption_rows({wall: (z,) * len(_LANE_FREQUENCIES) for wall, z in lossless.items()}, _LANE_RHO_C),
        n_per_wall=6, domain_alpha_bar_max=math.inf,
    )
    with pytest.raises(ValueError, match="沒有任何一面會吸音，晚期能量算不出來") as direct:
        late_energy.solve_late_energy(inputs)
    assert not isinstance(direct.value, np.linalg.LinAlgError)


def test_box_late_energy_with_one_lossless_wall_is_still_finite() -> None:
    """控制組（2-17 原題）：只有天花板實部 0、吸音率 0，其他五面會吸音，晚期照樣是有限的正數。"""
    impedance = {wall: _ABSORBING for wall in Wall.wall_names()} | {"ceiling": _LOSSLESS}
    energies = _box_lane_late_energy(impedance)
    assert len(energies) == len(_LANE_FREQUENCIES)
    assert all(math.isfinite(energy) and energy > 0.0 for energy in energies)
