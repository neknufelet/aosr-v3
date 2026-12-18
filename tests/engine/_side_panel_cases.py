"""固定側反射板（#2013）考卷的合成房與手定擺法；答案由各題明寫，不從展開器倒推。

房間、喇叭與座位都是編的（#314 不放客戶資料）：參考房 6×4×3（前牆 x0、聆聽軸 y＝1.9，比房間中線 2.0 偏 0.1 m），
對稱房把寬改成 3.8，聆聽軸剛好在中線上。
"""
from __future__ import annotations

from datetime import date
from typing import cast

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import reference_document

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
TARGETS = config_path("quality_targets.toml")


def panel_pair(**changes: object) -> dict[str, object]:
    """參考房一組側板：前牆 x0、板中心離前牆 2.0 m、離聆聽軸 1.5 m、轉 15 度、仰 5 度的硬木板。"""
    return {"pair_id": "sp", "front_wall": "x0", "axis_m": 1.9, "distance_from_front_wall_m": 2.0,
            "offset_from_axis_m": 1.5, "center_height_m": 1.2, "width_m": 1.0, "height_m": 1.2,
            "thickness_m": 0.05, "yaw_deg": 15.0, "tilt_deg": 5.0, "material": "wood", **changes}


def panel_document(*pairs: dict[str, object], symmetric: bool = False, furniture: list[object] | None = None,
                   low_axis: bool = True) -> dict[str, object]:
    """參考房（或寬 3.8 m 的對稱房）加側板；``low_axis`` 用 48 點低頻軸，注入的有限元素能量短一點。"""
    document = reference_document()
    scene = cast(dict[str, object], document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    if symmetric:
        scene["room_m"] = room | {"Ly": 3.8}
    if low_axis:
        scene["low_frequency_axis"] = LowFrequencyAxis.SEARCH_48.value
    document["furniture"] = furniture
    if pairs:
        document["side_panels"] = list(pairs)
    return document


def panel_scheme(*pairs: dict[str, object], symmetric: bool = False, furniture: list[object] | None = None,
                 low_axis: bool = True) -> Scheme:
    return Scheme.model_validate(panel_document(*pairs, symmetric=symmetric, furniture=furniture, low_axis=low_axis))


def solved(scheme: Scheme) -> SchemeResult:
    """正式單一方案管線；低頻有限元素換成注入的固定能量（側板本來就不進有限元素）。"""
    axis = scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH
    count = len(low_frequency_axis_frequencies(axis)[0])
    energies = {(channel.speaker_id, point.receiver_id): tuple(1e-3 for _ in range(count))
                for channel in scheme.channel_group.channels for point in scheme.receiver_set.points}
    return run_scheme(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY, quality_targets_path=TARGETS,
                      engine_commit="test", program_fingerprint="calc-v1:" + "0" * 64,
                      physics_identity="phys-v1:" + "0" * 64, run_date=date(2026, 12, 18), fem_energies=energies)
