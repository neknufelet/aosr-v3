"""共用的門窗重切幾何與設定斷言。"""
import json
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M
from aosr.physics.zone_fill import Box, fill_wall

Doc = dict[str, object]


def _box(zone: Doc) -> Box:
    return Box(str(zone["id"]), cast(tuple[float, float], tuple(cast(list[float], zone["u_m"]))),
               cast(tuple[float, float], tuple(cast(list[float], zone["v_m"]))))


def assert_fresh_partition(cut: Doc, settings: Mapping[str, object], *, width: float, height: float) -> None:
    zones = [_box(zone) for zone in cast(list[Doc], cut["zones"])]
    ids = cast(list[str], cut["filled_ids"])
    inherited = cast(dict[str, str], cut["inherited"])
    assert len(zones) == len({zone.id for zone in zones})
    assert len(ids) == len(set(ids))
    fills = [zone for zone in zones if zone.id in ids]
    drawn = [zone for zone in zones if zone.id not in ids]
    assert len(fills) == len(ids)
    area = {}
    for zone in zones:
        (u0, u1), (v0, v1) = zone.u_m, zone.v_m
        assert 0 <= u0 < u1 <= width and 0 <= v0 < v1 <= height
        assert min(u1 - u0, v1 - v0) >= MIN_SIDE_M - EDGE_MERGE_TOL
        area[zone.id] = (u1 - u0) * (v1 - v0)
    for a, b in combinations(zones, 2):
        assert min(a.u_m[1], b.u_m[1]) <= max(a.u_m[0], b.u_m[0]) or min(a.v_m[1], b.v_m[1]) <= max(a.v_m[0], b.v_m[0])
    assert sum(area[zone.id] for zone in fills) == pytest.approx(width * height - sum(area[zone.id] for zone in drawn))
    assert set(ids) <= inherited.keys()
    if settings:
        assert all(inherited[key] in settings for key in ids)
        assert len({json.dumps(settings[inherited[key]], sort_keys=True) for key in ids}) == 1
    fresh = fill_wall("wall", width, height, drawn, min_side_m=0.0)
    assert not fresh.problems
    assert len(fills) == len(fresh.filled_ids)
    assert {(zone.u_m, zone.v_m) for zone in fills} == {
        (zone.u_m, zone.v_m) for zone in fresh.zones if zone.id in fresh.filled_ids
    }


def legacy_right_wall(name: str) -> list[Doc]:
    path = Path(__file__).with_name("data") / "window_recut" / f"legacy-{name}.json"
    return cast(list[Doc], json.loads(path.read_text(encoding="utf-8")))
