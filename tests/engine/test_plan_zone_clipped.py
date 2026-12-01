"""非長方形房間：整塊裁到平面外的分區，材料算不出來時兩條路都點名那一區，跟區的先後無關（#1454 回頭審）。

宣告了的分區照長方體那一路一樣要算得出來（材料錯了就報錯），不因為它在平面外就悄悄略過；以前的毛病是
它排第一時路徑表那一路拿它當整面牆的墊位、報成「y0」，排第二時有限元素那一路報成「floor」，都不是那一區。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.reporting.fem_slices import _checked_fem_inputs
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._surface_zone_cases import NEW, zone_document
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan

# 小松模型流阻 1000 低於手動試算下限（考卷行程沒開雙精度時也一樣算不出來）。
BAD = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "thickness_m": 0.05, "model": "komatsu", "material_class": "fibrous",
     "flow_resistivity_pa_s_m2": 1000.0, "flow_resistivity_source": "density_table"}]}
GOOD = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _scheme(out_first: bool) -> Scheme:
    """左牆（y0）到 x 5.2 就轉成斜牆；寫在 5.3–6.0 的 out 整塊在平面外。"""
    document = zone_document() | {"scheme_id": "clipped-out"}
    zones = cast(dict[str, object], cast(dict[str, object], document["scene"])[NEW])
    cells = [{"area": "rectangle", "id": "out", "u_m": [5.3, 6.0], "v_m": [0.0, 3.0], "material": BAD},
             {"area": "rectangle", "id": "in", "u_m": [0.0, 5.3], "v_m": [0.0, 3.0], "material": GOOD}]
    zones["y0"] = cells if out_first else cells[::-1]
    return _with_plan(Scheme.model_validate(document),
                      _plan(back_left=BACK_CUT, corner_materials={"back_left": {"material": GOOD}}))


@pytest.mark.parametrize("out_first", [True, False])
def test_clipped_zone_with_a_bad_material_is_named_on_both_lanes(capabilities: CapabilityTable, out_first: bool) -> None:
    """抓：錯誤訊息點名整面牆（y0）或別的牆（floor），使用者找不到是哪一區。"""
    scheme = _scheme(out_first)
    with pytest.raises(ValueError, match="^y0 分區 out："):
        _checked_fem_inputs(scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    with pytest.raises(ValueError, match="y0 分區 out："):
        _run(scheme, capabilities)
