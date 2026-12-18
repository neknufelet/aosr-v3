"""有限元素分片鑰匙跟牆面分區寫的先後無關（#1458 回頭審）。

兩份方案只差 ``surface_zones_by_wall`` 裡牆名的先後：方案相等（字典不看順序），鑰匙卻寫成兩份，分片算完回來
``solve_slice`` 與 ``energies_from_shards`` 都拒收。鑰匙一律照固定牆序寫。
"""
from __future__ import annotations

from typing import cast

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.reporting.fem_slices import FemKey, _checked_fem_inputs
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._surface_zone_cases import NEW
from tests.engine.test_plan_zones import _zoned_document
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _with_plan
from aosr.reporting.validation import furniture_gate


def _scheme(reverse: bool) -> Scheme:
    document = _zoned_document()
    scene = cast(dict[str, object], document["scene"])
    zones = cast(dict[str, object], scene[NEW])
    scene[NEW] = dict(reversed(tuple(zones.items()))) if reverse else zones
    corners = {name: {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}
               for name in ("back_left", "back_right")}
    return _with_plan(Scheme.model_validate(document), _plan(back_left=BACK_CUT, back_right=BACK_CUT,
                                                             corner_materials=corners))


def test_fem_key_does_not_follow_the_written_wall_order() -> None:
    """抓：牆名寫的先後反過來，分區界線與逐區阻抗在鑰匙裡跟著反過來。"""
    capabilities = load_capabilities(config_path("capabilities.toml"))
    first, second = _scheme(reverse=False), _scheme(reverse=True)
    assert first == second
    keys = [FemKey.from_inputs(_checked_fem_inputs(item, capabilities=capabilities, furniture_gate=furniture_gate, directivity=DIRECTIVITY)[1])
            for item in (first, second)]
    assert keys[0].partition_hex and keys[0].zone_impedance_hex
    assert keys[0] == keys[1]
    assert keys[0].model_dump_json() == keys[1].model_dump_json()
