"""分區頁的面積照裁過的真面積（逐塊審主線第五步 Astra 高 H3）。

修前 03 結果列與逐區面積照矩形框算：兩側牆前端各內移 0.6 m，前牆 0～0.4 m 那一區整塊在房間外，畫面還報 0.6 m²；
框加寬到 0.8 m 報 1.2 m²、實際只剩 0.3 m²。修後限制檢查順便回每一區裁過的面積（跟結果頁同一份 ``zone_areas``），
頁面有新的判決就照它，沒有才照框算。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_areas import draft_zone_areas, zone_areas
from aosr.gui.zone_limits import zone_limit_routes
from tests.engine.test_result_first_layer import _front_inset_scheme

SCRIPT = Path(__file__).parents[2] / "src/aosr/gui/static/zone_overview.js"


@pytest.mark.parametrize(("cut", "left"), ((0.4, 0.0), (0.8, 0.3)))
def test_the_zone_page_gets_the_area_left_after_the_plan_cut(cut: float, left: float) -> None:
    """抓 03 面積照框算：限制檢查回的面積要等於裁過的面積（整塊在外是 0，不是框的面積）。"""
    scheme = _front_inset_scheme(cut)
    app = Starlette(routes=zone_limit_routes(None))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        reply = client.post("/api/zone-limits", json={"scheme": scheme.model_dump(mode="json"), "design": None}).json()
    areas = reply["areas"]["x0"]
    assert areas["a"] == pytest.approx(left, abs=1e-9)
    assert areas["a"] == pytest.approx(zone_areas(scheme).get(("x0", "a"), 0.0), abs=1e-12)
    assert areas["a"] < cut * 1.5
    script = SCRIPT.read_text(encoding="utf-8")
    assert "area: shellArea(wall, key) ??" in script and "zoneLimits.areas?.[wall]?.[key]" in script


def test_an_unreadable_draft_falls_back_to_the_boxes() -> None:
    """控制組：草稿讀不成方案就不給面積（頁面照框算），不讓限制檢查整個失敗。"""
    assert draft_zone_areas({"scene": "壞的"}) == {}
