"""共用的門窗重切幾何與設定斷言。"""
import json
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M, WHOLE_WALL_KEY
from aosr.geometry.zone_fill import Box, fill_wall, is_fill_id

Doc = dict[str, object]


def _box(zone: Doc) -> Box:
    return Box(str(zone["id"]), cast(tuple[float, float], tuple(cast(list[float], zone["u_m"]))),
               cast(tuple[float, float], tuple(cast(list[float], zone["v_m"]))))


def _assert_inherited(cut: Doc, request: Doc, drawn_ids: set[str], fill_ids: set[str]) -> None:
    wall = str(request["wall"])
    scene = cast(Doc, cast(Doc, request["scheme"])["scene"])
    old = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])[wall]
    inherited = cast(dict[str, str], cut["inherited"])
    assert set(inherited) == drawn_ids | fill_ids
    if not request.get("keep_fill_ids") and len(old) == 1 and old[0]["area"] == "whole_wall":
        # 初次從整面牆放進新框，還沒有門窗或舊補滿區可繼承。
        assert inherited == dict.fromkeys(drawn_ids | fill_ids, WHOLE_WALL_KEY)
        return
    assert all(inherited[key] == key for key in drawn_ids)
    old_fill_ids = {str(zone["id"]) for zone in old if zone["area"] == "rectangle" and is_fill_id(str(zone["id"]))}
    sources = {inherited[key] for key in fill_ids}
    assert sources <= old_fill_ids
    settings = cast(Mapping[str, Mapping[str, object]], request.get("zone_settings") or {}).get(wall, {})
    if old_fill_ids & settings.keys():
        assert sources <= settings.keys()
        assert len({json.dumps(settings[source], sort_keys=True) for source in sources}) == 1


def assert_fresh_partition(cut: Doc, request: Doc, *, width: float, height: float) -> None:
    zones = [_box(zone) for zone in cast(list[Doc], cut["zones"])]
    ids = cast(list[str], cut["filled_ids"])
    requested = [_box(box) for box in cast(list[Doc], request["boxes"])]
    drawn_ids = {box.id for box in requested}
    assert len(zones) == len({zone.id for zone in zones})
    assert len(ids) == len(set(ids))
    drawn = [zone for zone in zones if zone.id in drawn_ids]
    fills = [zone for zone in zones if zone.id not in drawn_ids]
    assert set(drawn) == set(requested)
    assert {zone.id for zone in fills} == set(ids)
    area = {}
    for zone in zones:
        (u0, u1), (v0, v1) = zone.u_m, zone.v_m
        assert 0 <= u0 < u1 <= width and 0 <= v0 < v1 <= height
        assert min(u1 - u0, v1 - v0) >= MIN_SIDE_M - EDGE_MERGE_TOL
        area[zone.id] = (u1 - u0) * (v1 - v0)
    for a, b in combinations(zones, 2):
        assert min(a.u_m[1], b.u_m[1]) <= max(a.u_m[0], b.u_m[0]) or min(a.v_m[1], b.v_m[1]) <= max(a.v_m[0], b.v_m[0])
    assert sum(area[zone.id] for zone in fills) == pytest.approx(width * height - sum(area[zone.id] for zone in drawn))
    _assert_inherited(cut, request, drawn_ids, set(ids))
    fresh = fill_wall(str(request["wall"]), width, height, requested, min_side_m=0.0)
    assert not fresh.problems
    assert len(fills) == len(fresh.filled_ids)
    assert set(fills) == {zone for zone in fresh.zones if zone.id in fresh.filled_ids}


def legacy_right_wall(name: str) -> list[Doc]:
    path = Path(__file__).with_name("data") / "window_recut" / f"legacy-{name}.json"
    return cast(list[Doc], json.loads(path.read_text(encoding="utf-8")))
