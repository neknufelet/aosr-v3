"""材料庫那一筆刪掉以後，已證明換過材料的區照樣講換過（#1468 補審 #1285 第 4 條）。

天花那一區現在是一塊裸構造（考卷自編：布面加 63 mm 空氣層），材料庫裡沒有這一筆（刪掉了）；原方案 ``before`` 的天花
是原本那一份，比得出換過。伺服器照存著的構造判超過 5 公分上限（紅），修前卻因為找不到材料代號就不回這一區的判決，
畫面那一句寫成「沒貼東西（原本的天花…原樣）」。

另一題（#1468 分區線審查 L2）：天花那一區換成固定阻抗（正常選不記選料代號、材料庫裡也沒有），一樣要講換過；判決沒有代號時，
分區圖上寫材料名那一格（fixedLabel）要拿得到名字，不丟錯（修前組合件那一條拿到 label: null 就丟錯）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from playwright.sync_api import Browser

from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _prepare


def _changed_ceiling(tmp_path: Path, material: dict[str, object]) -> None:
    """原方案 ``before`` 是樣本方案原樣；這一份的天花 auto1 換成 ``material``（材料庫裡沒有這一筆），指定材料、上限 5 公分。"""
    design: dict[str, object] = {"scheme_id": SAMPLE, "original_scheme_id": "before",
                                 "zones": {"ceiling": {"auto1": {"mode": "fixed", "max_depth_m": 0.05}}}}
    _prepare(tmp_path, design)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_bytes())
    (path.parent / "before.json").write_text(json.dumps(scheme | {"scheme_id": "before"}))
    ceiling = next(zone for zone in scheme["scene"]["surface_zones_by_wall"]["ceiling"] if zone["id"] == "auto1")
    ceiling["material"] = material
    path.write_text(json.dumps(scheme))


def test_a_proven_change_whose_library_entry_is_gone_is_not_called_untouched(tmp_path: Path, browser: Browser) -> None:
    gone = construction("rigid", id="gone_panel")
    _changed_ceiling(tmp_path, {"kind": "assembly", "layers": gone["layers"], "backing": gone["backing"]})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        in_step(page, "#elevation-wall-ceiling").click()
        page.wait_for_function('() => zoneLimitsFresh() && zoneLimits.zones?.ceiling?.auto1?.some(line => line.code === "depth_over")')
        verdict = page.evaluate('constructionAt("ceiling", "auto1")')
        now = page.evaluate('plainNow(zoneList("ceiling").find(z => z.id === "auto1").material, "ceiling", "auto1")')
    assert verdict is not None and verdict["state"] == "picked", verdict
    assert not now.startswith("沒貼東西") and "63 mm" in now, now


_NAMED = """() => {
  const item = zoneFaceZones("ceiling").find(zone => zone.key === "auto1");
  window.zoneFixedLabel({...item, named: true}, 0, 0, 200, 200);
  return {label: item.construction?.label ?? null, now: plainNow(item.zone.material, "ceiling", "auto1")};
}"""


@pytest.mark.parametrize("kind", ["assembly", "constant_impedance"])
def test_a_proven_change_without_a_library_entry_still_has_a_name_on_the_map(tmp_path: Path, browser: Browser, kind: str) -> None:
    gone = construction("rigid", id="gone_panel")
    material: dict[str, object] = ({"kind": "assembly", "layers": gone["layers"], "backing": gone["backing"]} if kind == "assembly"
                                   else {"kind": "constant_impedance", "impedance_pa_s_m": 800.0})
    _changed_ceiling(tmp_path, material)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        in_step(page, "#elevation-wall-ceiling").click()
        page.wait_for_function('() => zoneLimitsFresh() && zoneLimits.zones?.ceiling?.auto1?.some(line => line.level === "red")')
        seen = page.evaluate(_NAMED)
        assert watched.page_errors == []
    expected = "63 mm" if kind == "assembly" else "800"
    assert seen["now"].startswith("換過") and expected in seen["now"], seen
    assert seen["label"] is not None and expected in seen["label"], seen
