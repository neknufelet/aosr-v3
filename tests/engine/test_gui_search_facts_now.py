"""02 的範圍從「喇叭和主位現在在哪」往外放（老闆 12-01：喇叭和座位整組搬到 02，範圍從現在位置 ±0.5 m 起算）：
方案事實要帶出現在的三個距離、兩支喇叭的位置與箱體寬深。方案是考卷自編的書架腳架方案（不是老闆的房間）。"""
from __future__ import annotations

import json
from typing import cast

import pytest

from aosr.gui.search_jobs import scheme_facts
from aosr.reporting.scheme import Scheme
from tests.engine._search_speaker_setup_cases import flow_project


def _mirrored(scheme: Scheme) -> Scheme:
    """整間房沿 x 鏡像：喇叭改靠 x 終點牆，三個距離不變。"""
    document = json.loads(scheme.model_dump_json())
    length = document["scene"]["room_m"]["Lx"]
    for point in document["speakers"].values():
        point["x"] = length - point["x"]
    for point in document["receiver_set"]["points"]:
        point["position_m"][0] = length - point["position_m"][0]
    document["furniture"] = None
    return Scheme.model_validate(document)


@pytest.mark.parametrize("mirrored", [False, True])
def test_facts_carry_where_the_speakers_and_seat_are_now(mirrored: bool) -> None:
    scheme = flow_project("stand")
    facts = scheme_facts(_mirrored(scheme) if mirrored else scheme)
    assert facts["front_wall_guess"] == ("xL" if mirrored else "x0")
    now = facts["now"]
    assert isinstance(now, dict)
    assert {key: round(value, 9) for key, value in now.items()} == {
        "front_distance_m": 1.0, "spacing_m": 1.2, "listening_distance_m": 2.2}
    assert len(cast(list[list[float]], facts["speakers_m"])) == 2
    assert facts["speaker_kind"] == "bookshelf" and facts["speaker_mount"] == "stand"
    setup = scheme.speaker_setup
    assert setup is not None
    assert facts["cabinet_m"] == {"width_m": setup.cabinet.width_m, "depth_m": setup.cabinet.depth_m}


def test_facts_carry_the_search_ranges_of_the_work_or_listening_mode() -> None:
    """老闆 12-01：工作模式（喇叭近）與聆聽模式（喇叭遠）各帶一組 02 擺位搜尋的預設範圍；認不出模式就不帶（照現在位置前後放）。
    這份是工作模式（耳高 1.2、書桌）；拿掉書桌就認不出模式。"""
    scheme = flow_project("stand")
    facts = scheme_facts(scheme)
    assert facts["posture"] == "working"
    assert facts["mode_ranges"] == {"front_distance_m": {"low": 0.1, "high": 1.2}, "spacing_m": {"low": 1.0, "high": 2.0},
                                    "listening_distance_m": {"low": 0.9, "high": 1.5},
                                    "base_angle_deg": {"low": 50.0, "high": 70.0}}
    document = json.loads(scheme.model_dump_json())
    document["furniture"] = None
    bare = scheme_facts(Scheme.model_validate(document))
    assert bare["posture"] is None and bare["mode_ranges"] is None
