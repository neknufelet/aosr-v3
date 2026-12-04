"""密軸早期路陣列版對舊的逐路徑逐頻路：同一題、多組聲源×座位，雙精度只差捨入（老闆 12-04：高頻改整批算）。

同程式考卷的 JAX 雙精度是關的；陣列版自己在 ``runtime.double_precision`` 裡算，所以在這裡直接比也是雙精度——
這正好同時守住「行程沒開雙精度時它照樣算雙精度」。尺沿用 ``geometric_early_jax_vs_python``（同一個陣列核心對同一個舊路）。
"""
from __future__ import annotations

import numpy as np
import pytest

from aosr.physics import geometric_early_dense as dense
from aosr.physics import wall_reflections
from tests.engine._geometric_early_dense_probe import AXIS, C, CASES, OMNI, RECEIVERS, RHO, ROOM, SOURCES, differences
from tests.engine._precision_contracts import contract_value
from tests.engine._zone_reflections_probe import materials


@pytest.mark.parametrize(("kind", "aimed"), CASES)
def test_array_lane_matches_the_scalar_lane_for_every_pair(kind: str, aimed: bool) -> None:
    """抓陣列版接錯面片材料、構造角、分區、指向性或散射縮放，或在單精度行程裡掉成單精度：每一組每一欄都在尺內。"""
    limit = contract_value("geometric_early_jax_vs_python")
    for field, value in differences(kind, aimed).items():
        assert value <= limit, (field, value)


def test_mutant_reflected_energy_beyond_the_ruler_is_red() -> None:
    """尺要咬得到：陣列版反射欄放大一個超過尺的比例，差距就超出。"""
    assert differences("fixed", False, scale=1.0 + 1e-3)["reflected_energy"] > contract_value("geometric_early_jax_vs_python")


@pytest.mark.parametrize("broken", ["impedance", "scattering"])
def test_invalid_flags_from_the_array_core_are_refused(monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    """抓陣列核心回的無效旗標被吞掉：阻抗非有限或散射越界時照舊路丟錯，不讓 NaN 流進能量。

    雙精度下合法材料（正有限阻抗）打不出分母為零，所以直接把交給核心的那一列弄壞。
    """
    if broken == "impedance":
        real = dense._angle_impedances
        monkeypatch.setattr(dense, "_angle_impedances",
                            lambda *a: [np.full_like(row, np.nan) for row in real(*a)])
    else:
        real_s = dense._scattering
        monkeypatch.setattr(dense, "_scattering", lambda *a: real_s(*a) + 2.0)
    sources = wall_reflections.wall_reflection_sources(materials(False), AXIS, density_kg_m3=RHO, sound_speed_m_s=C)
    with pytest.raises(ValueError):
        dense.solve_dense_early_lanes(source_model=OMNI, room=ROOM, sources=SOURCES, receivers=RECEIVERS,
                                      sound_speed_m_s=C, rho_c_pa_s_per_m=RHO * C, reflection_sources=sources,
                                      scattering_by_wall={}, reflection_order_k=3)
