"""#702 板邊菲涅耳係數的公式考卷：值域、兩端極限、對獨立數值積分、密軸補點。

入口一律是改動前後都有的 ``furniture_path_amplitude`` 與 ``build_path_table``。
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from aosr.config.frequency_axis import GEOMETRIC_BAND_FREQUENCIES_HZ
from aosr.geometry.furniture import FaceDirection, FurnitureBox, Vec3
from aosr.physics.finite_reflector import finite_size_energy
from aosr.geometry.shoebox import Wall
from aosr.physics.furniture_paths import Furniture, room_path_transmission
from aosr.physics.room_paths import image_source_paths
from tests.engine import _fresnel_edge_cases as cases

# 暫定，合併前請 Florian 核准：公式係數對獨立數值積分的最大絕對誤差。
INTEGRAL_ERROR_LIMIT = 1e-12
# 暫定，合併前請 Florian 核准：0.5 Hz 密軸補點對逐點直算的最大絕對誤差（跟公式誤差是兩件事）。
DENSE_AXIS_ERROR_LIMIT = 2e-5

OCTAVES = tuple(62.5 * 2.0 ** step for step in range(8))
# （名字, 聲源, 接收點）；板子 1.2×0.8 m、頂面 z=1、中心在原點。
RAYS: tuple[tuple[str, Vec3, Vec3], ...] = (
    ("normal", (0.0, 0.0, 2.5), (0.0, 0.0, 2.2)),
    ("one_way_oblique", (-1.2, 0.0, 1.8), (1.2, 0.0, 1.8)),
    ("two_way_oblique", (-1.1, -0.7, 1.7), (1.0, 0.9, 2.1)),
    ("near_edge", (-0.7, 0.1, 1.8), (1.8, 0.2, 1.9)),
    ("outside", (-0.2, 0.0, 1.8), (2.2, 0.3, 1.8)),
    ("grazing", (-2.0, 0.1, 1.02), (2.0, -0.1, 1.02)),
)


def _amplitude(box: Furniture, source: Vec3, receiver: Vec3, frequencies: tuple[float, ...]) -> cases.FloatArray:
    return cases.reflection_amplitude(
        cases.face_path((box,), box.furniture_id, FaceDirection.TOP, source, receiver), frequencies)


def _top_hit(source: Vec3, receiver: Vec3) -> tuple[Vec3, Vec3, float, float]:
    """頂面 z=1 的鏡面點、入射方向與兩段距離；手算，不借產品的反射點。"""
    above, below = source[2] - 1.0, receiver[2] - 1.0
    t = above / (above + below)
    hit = (source[0] + t * (receiver[0] - source[0]), source[1] + t * (receiver[1] - source[1]), 1.0)
    near, far = math.dist(source, hit), math.dist(hit, receiver)
    ray = ((hit[0] - source[0]) / near, (hit[1] - source[1]) / near, (hit[2] - source[2]) / near)
    return hit, ray, near, far


@pytest.mark.parametrize(("name", "source", "receiver"), RAYS, ids=[ray[0] for ray in RAYS])
def test_reflection_matches_independent_integration(name: str, source: Vec3, receiver: Vec3) -> None:
    """逐頻對獨立高斯積分的 min(1,|W|)；含斜切投影、靠邊、鏡面點在面外與掠射。"""
    box = cases.panel((1.2, 0.8))
    top = next(face for face in box.box.faces if face.direction == FaceDirection.TOP)
    hit, ray, near, far = _top_hit(source, receiver)
    expected = np.array([min(1.0, abs(cases.integrated_face(top, hit, ray, near, far, f))) for f in OCTAVES])
    actual = _amplitude(box, source, receiver, OCTAVES)
    assert float(np.max(np.abs(actual - expected))) < INTEGRAL_ERROR_LIMIT, name


@pytest.mark.parametrize(("name", "source", "receiver"), RAYS[:3], ids=[ray[0] for ray in RAYS[:3]])
def test_low_frequency_limit_matches_the_simplified_formula(name: str, source: Vec3, receiver: Vec3) -> None:
    """控制組（新舊都綠）：低頻極限的能量回到 K₁K₂，斜切投影的面積歸一也對得上。"""
    box = cases.panel((1.2, 0.8))
    top = next(face for face in box.box.faces if face.direction == FaceDirection.TOP)
    _hit, ray, near, far = _top_hit(source, receiver)
    low = (0.5, 1.0)
    expected = np.sqrt(finite_size_energy(low, top, ray, d_inc=near, d_refl=far, c=cases.SPEED))
    assert np.allclose(_amplitude(box, source, receiver, low), expected, rtol=1e-3, atol=0.0), name


def test_half_pressure_on_the_edge_of_a_long_panel() -> None:
    """長條板：鏡面點正在板緣上，高頻剩一半聲壓（約 −6 dB）；前後各挪 0.2 mm 不跳。"""
    source, receiver = (1.0, -1.0, 2.0), (1.0, 1.0, 2.0)
    high = (4000.0, 8000.0, 11000.0)
    on_edge = _amplitude(cases.panel((2.0, 40.0)), source, receiver, high)
    assert np.all(np.abs(on_edge - 0.5) < 0.02)
    step = cases.largest_step(
        lambda x: _amplitude(cases.panel((2.0, 40.0), (x, 0.0)), source, receiver, high), (-2e-4, 2e-4))
    assert step < 0.01


def test_higher_frequency_approaches_zero_or_one() -> None:
    """鏡面點在板內趨近 1、在板外趨近 0：偏離的上緣隨頻率變小，不要求低頻板外回到舊式。"""
    source, receiver = (-0.5, 0.0, 2.0), (0.5, 0.0, 2.0)
    bands = [tuple(np.linspace(low, 2.0 * low, 41).tolist()) for low in (1000.0, 2000.0, 4000.0, 8000.0)]
    for offset, limit in ((0.0, 1.0), (1.5, 0.0)):
        box = cases.panel((2.0, 2.0), (offset, 0.0))
        far_off = [float(np.max(np.abs(_amplitude(box, source, receiver, band) - limit))) for band in bands]
        assert far_off[0] > far_off[-1] > 0.0, (offset, far_off)
        # 8 kHz 時每條邊的漣波約 1/(√2·π·u)、u≈9，四條邊疊起來不超過 0.1。
        assert far_off[-1] < 0.1, (offset, far_off)


def test_factors_stay_real_finite_and_between_zero_and_one() -> None:
    """反射與遮擋倍率落在 0 到 1，而且不是只有 0 與 1 兩種值；掠射、擦稜線、端點與面同高都不出壞值。"""
    partial = 0
    for _name, source, receiver in RAYS:
        for size in ((0.05, 0.05), (1.2, 0.8), (6.0, 6.0)):
            row = _amplitude(cases.panel(size), source, receiver, cases.AXIS)
            assert np.all(np.isfinite(row)) and np.all((row >= 0.0) & (row <= 1.0 + 1e-12))
    scenes = ((cases.desk(1.3),), (cases.sofa(1.8),), (cases.cloud(2.0, tilt=20.0),),
              (cases.desk(1.3), cases.sofa(3.6), cases.cloud(2.0)))
    for items in scenes:
        for wall in ("floor", "ceiling", "x0", "y0"):
            row = cases.wall_factor(items, (wall,))
            assert np.all(np.isfinite(row)) and np.all((row >= 0.0) & (row <= 1.0 + 1e-12)), wall
            partial += int(np.any((row > 0.01) & (row < 0.99)))
    assert partial >= len(scenes)


def _thinned(axis: tuple[float, ...]) -> tuple[float, ...]:
    """密軸每 7 點留一點、再拿掉中間一點：間距不等，一定逐點直算。"""
    kept = axis[::7]
    middle = len(kept) // 2
    return kept[:middle] + kept[middle + 1:]


@pytest.mark.parametrize("which", ("reflection", "sofa", "cloud"))
def test_dense_axis_matches_direct_evaluation(which: str) -> None:
    """0.5 Hz 密軸的補點結果跟逐點直算差在暫定上限內；兩條軸都從產品入口進。"""
    dense, direct = GEOMETRIC_BAND_FREQUENCIES_HZ, _thinned(GEOMETRIC_BAND_FREQUENCIES_HZ)

    def values(axis: tuple[float, ...]) -> cases.FloatArray:
        if which == "reflection":
            return _amplitude(cases.panel((1.2, 0.8)), *RAYS[3][1:], axis)
        items = (cases.sofa(1.8),) if which == "sofa" else (cases.cloud(2.0, tilt=10.0),)
        return cases.wall_factor(items, ("floor" if which == "sofa" else "ceiling",), frequencies=axis)

    at = {frequency: index for index, frequency in enumerate(dense)}
    full, exact = values(dense)[[at[frequency] for frequency in direct]], values(direct)
    assert float(np.ptp(exact)) > 0.05  # 這條真的有隨頻率變，不是拿常數比常數
    assert float(np.max(np.abs(full - exact))) < DENSE_AXIS_ERROR_LIMIT


# ── 密軸補點的界線（PR #2002 第 1 輪審查）：相位轉得快的面改逐點直算，其他頻率軸一律逐點直算 ──

# 審查反例：沙發 +x 面的鏡面點離板 1.3～2.3 m、離聲源 0.1 m，複數 W 隨頻率轉得比 8 Hz 節點快。
FAST_SOFA = cases.item("sofa", (0.45, 1.0, 0.65), (0.675, 3.25, 0.0))
FAST_SOURCE, FAST_RECEIVER = (1.0, 1.4, 1.2), (3.0, 2.0, 1.2)


def _fast_reflection(axis: Sequence[float]) -> cases.FloatArray:
    path = cases.face_path(cases.lane((FAST_SOFA,)).furniture, "sofa", FaceDirection.X_PLUS, FAST_SOURCE, FAST_RECEIVER)
    assert path is not None
    return cases.reflection_amplitude(path, axis)


def _sofa_blocks_x0(front_x: float, axis: tuple[float, ...]) -> cases.FloatArray:
    """同一張小沙發擋 x0 牆的一階反射（反射點 (0,1.55,1.2)）。只算那一條路徑的遮擋倍率，
    不建整份報表：密軸 22,451 點建報表很吃記憶體（路徑表接線另有房間考卷核）。"""
    sofa = cases.item("sofa", (0.45, 1.0, 0.65), (front_x - 0.225, 3.25, 0.0))
    paths = [path for path in image_source_paths(cases.ROOM, cases.SOURCE, cases.RECEIVER, cases.SPEED)
             if path.order == 1 and Wall.X0.wall_name() in path.bounces[0].walls]
    assert len(paths) == 1
    lane = cases.lane((sofa,), (axis[0],))
    rows = room_path_transmission(paths, cases.SOURCE.as_tuple(), cases.RECEIVER.as_tuple(), lane.furniture, axis,
                                  c=cases.SPEED, margin_m=lane.margin_m)
    return np.asarray(rows[0], dtype=np.float64)


def _far_panel_reflection(axis: Sequence[float]) -> cases.FloatArray:
    """壓力案例：1×2 m 板、聲源在板面上方 0.2 m、鏡面點離板心 3 m、接收點遠 3 m。"""
    return cases.reflection_amplitude(
        cases.face_path((cases.panel((1.0, 2.0), (-3.0, 0.0)),), "panel", FaceDirection.TOP,
                        (0.0, 0.0, 1.2), (0.0, 0.3, 4.0)), axis)


@pytest.mark.parametrize("which", ("fast_reflection", "fast_occlusion", "far_panel"))
def test_dense_axis_stays_within_the_limit_when_the_phase_turns_fast(which: str) -> None:
    """審查反例：反射差 0.0148、遮擋差 0.0096、壓力案例差 0.075；修好後密軸對逐點直算都在暫定上限內。"""
    dense, direct = GEOMETRIC_BAND_FREQUENCIES_HZ, _thinned(GEOMETRIC_BAND_FREQUENCIES_HZ)
    at = {frequency: index for index, frequency in enumerate(dense)}
    picks = [at[frequency] for frequency in direct]
    if which == "fast_reflection":
        rows = [(_fast_reflection(dense)[picks], _fast_reflection(direct))]
    elif which == "fast_occlusion":
        rows = [(_sofa_blocks_x0(x, dense)[picks], _sofa_blocks_x0(x, direct)) for x in (0.8, 0.9, 0.95, 0.99)]
    else:
        rows = [(_far_panel_reflection(dense)[picks], _far_panel_reflection(direct))]
    for full, exact in rows:
        assert float(np.ptp(exact)) > 0.005  # 這條真的有隨頻率變
        assert float(np.max(np.abs(full - exact))) < DENSE_AXIS_ERROR_LIMIT, which


@pytest.mark.parametrize("step", (1.0, 2.0))
def test_other_even_axes_are_evaluated_point_by_point(step: float) -> None:
    """只有核准的 0.5 Hz 密軸可以補點：1 Hz、2 Hz 等距軸的每一點都等於單獨算那一點（審查反例差 0.013）。"""
    axis = tuple(np.arange(90.0, 8001.0, step).tolist())
    singles = axis[::97]
    at = {frequency: index for index, frequency in enumerate(axis)}
    reflection = _fast_reflection(axis)
    occlusion = _sofa_blocks_x0(0.9, axis)
    for frequency in singles:
        assert abs(reflection[at[frequency]] - _fast_reflection((frequency,))[0]) < 1e-12, frequency
        assert abs(occlusion[at[frequency]] - _sofa_blocks_x0(0.9, (frequency,))[0]) < 1e-12, frequency
    whole = _fast_reflection(_thinned(axis))
    assert float(np.max(np.abs(reflection[[at[frequency] for frequency in _thinned(axis)]] - whole))) < 1e-12


def test_dense_axis_really_interpolates_on_slow_faces() -> None:
    """控制組（新舊都綠）：溫和的面在密軸上真的走補點（跟逐點直算不逐位相同），不是全部退回直算。"""
    dense, direct = GEOMETRIC_BAND_FREQUENCIES_HZ, _thinned(GEOMETRIC_BAND_FREQUENCIES_HZ)
    at = {frequency: index for index, frequency in enumerate(dense)}
    full = _amplitude(cases.panel((1.2, 0.8)), *RAYS[3][1:], dense)[[at[frequency] for frequency in direct]]
    exact = _amplitude(cases.panel((1.2, 0.8)), *RAYS[3][1:], direct)
    assert 0.0 < float(np.max(np.abs(full - exact))) < DENSE_AXIS_ERROR_LIMIT


def test_frequencies_must_be_positive_and_finite() -> None:
    from aosr.physics.fresnel_edge import transmission_factors

    box = FurnitureBox(kind="desk", width_m=1.0, depth_m=1.0, height_m=0.02, bottom_center_m=(0.0, 0.0, 1.0),
                       margin_m=0.0)
    line = [[(0.0, 0.0, 2.0), (0.1, 0.0, 0.5)]]
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="有限正數"):
            transmission_factors(line, [box], (bad,), c=cases.SPEED, margin_m=0.0)
