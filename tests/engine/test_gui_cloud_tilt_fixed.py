"""02 天雲「角度固定」那一格跟「程式搜角度」同一個正方向、同一種掛法（Astra 審老闆 12-01 包三＋四第 5 條）：
固定填 +5° 存進方案的天雲，要跟搜尋取 +5° 時引擎（layout.to_scheme）給同一個位置的候選天雲一樣；角度大了最高點留在原高，
不穿出天花板。方案是考卷自編的書架腳架方案（前牆 x0），天雲照 01 同一條路加。"""
from __future__ import annotations

import math
import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.gui.input_setup import InputEdit, InputShapeError, edit_input
from aosr.gui.search_jobs import spoken_cloud_tilt
from aosr.reporting.scheme import RoomPlacement, Scheme, project_facing, speaker_pair_ids
from aosr.search.layout import Placement, to_scheme
from tests.engine._search_speaker_setup_cases import flow_project

Doc = dict[str, object]


def _edit(document: Doc, action: str, value: str) -> Doc:
    request = InputEdit.model_validate({"scheme": document, "action": action, "value": value})
    return edit_input(request, load_capabilities(config_path("capabilities.toml")),
                      load_directivity_defaults(config_path("directivity_defaults.toml")))


def _with_cloud() -> Doc:
    return _edit(flow_project("stand").model_dump(mode="json"), "furniture", "ceiling_cloud")


def _cloud(scheme: Scheme) -> tuple[float, float, float]:
    """(房間座標的本地轉角, 底面中心高, 最高點高)。"""
    cloud, = [item for item in scheme.furniture or () if item.kind.value == "ceiling_cloud"]
    placement = cloud.placement
    assert isinstance(placement, RoomPlacement)
    radians = math.radians(placement.tilt_deg)
    top = placement.bottom_center_m[2] + cloud.depth_m / 2 * abs(math.sin(radians)) + cloud.height_m * math.cos(radians)
    return placement.tilt_deg, placement.bottom_center_m[2], top


def _searched(project: Scheme, tilt_deg: float) -> Scheme:
    """搜尋在現在這個位置取 tilt_deg 的候選（喇叭、座位都不動，只換天雲角度）。"""
    left_id, right_id = speaker_pair_ids(project)
    receivers = tuple((item.receiver_id, Point(*item.position_m)) for item in project.receiver_set.points)
    placement = Placement(Point(*project.speakers[left_id].as_tuple()), Point(*project.speakers[right_id].as_tuple()),
                          Point(*project.receiver_set.primary.position_m), receivers, project_facing(project), tilt_deg)
    return to_scheme(project, placement, "candidate")


@pytest.mark.parametrize("angle", [5.0, -5.0, 15.0])
def test_a_fixed_angle_matches_what_the_search_stores_for_the_same_angle(angle: float) -> None:
    document = _with_cloud()
    fixed = Scheme.model_validate(_edit(document, "cloud_tilt", str(angle)))
    searched = _searched(Scheme.model_validate(document), angle)
    assert _cloud(fixed)[:2] == pytest.approx(_cloud(searched)[:2], abs=1e-12)
    assert _cloud(fixed)[2] == pytest.approx(_cloud(Scheme.model_validate(document))[2], abs=1e-12)  # 最高點留在原高
    assert spoken_cloud_tilt(fixed) == pytest.approx(angle)  # 格子照講法顯示回人填的那個數


def test_a_fixed_angle_needs_a_cloud_and_a_number_inside_ninety() -> None:
    plain = flow_project("stand").model_dump(mode="json")
    with pytest.raises(InputShapeError, match="沒有天雲"):
        _edit(plain, "cloud_tilt", "5")
    for value in ("90", "abc"):
        with pytest.raises(InputShapeError):
            _edit(_with_cloud(), "cloud_tilt", value)
    assert spoken_cloud_tilt(flow_project("stand")) is None
