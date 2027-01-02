"""03「改一區」面板的雙線厚度尺與「直接算一次會用」那一句（#2103，整體版面重整第 3 棒）。

純規則（尺上哪幾條線、下面那一句怎麼寫）用 ``node`` 直接叫 ``zone_depth_ruler.js``，不開瀏覽器；接伺服器、畫出來的線、
真的送出去算的材料才用一個共用分頁。上限與生效厚度一律是 ``/api/zone-limits`` 回的那一份：考卷把回覆改成別的數字，尺就要跟著變。
房間從 ``_zone_tally_room`` 的 8 面 34 區改出來，材料都是考卷自編或內建的。"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect
from pydantic import TypeAdapter

from aosr.gui.app import STATIC
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.runtime import child_process_env
from tests.engine._construction_gui_server import _stop_calculations
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_03_polish_room import library_entries
from tests.engine._zone_tally_room import SEARCH, Case, Record, eight_faces, whole_walls
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine.test_gui_zone_frame_browser import _BOOTED, _forget_refusals, _refuse

NAME, PLAIN = "ruler-room", "ruler-plain"
THIN = "ruler_thin_rockwool"
# 自己最多只能 80 mm 的可調材料（考卷自編，不是任何真實產品）。
THIN_ENTRY: Record = {
    "id": THIN, "label": "薄岩棉板（考卷自編）", "provenance": "literature", "source": "考卷自己編的", "kind": "optimizable",
    "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 23500.0, "flow_resistivity_source": "catalog",
               "model": "komatsu", "material_class": "fibrous"},
    "porous_thickness": {"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05},
    "cavity": {"adjustable": True, "range_m": [0.0, 0.03], "initial_m": 0.02}, "max_total_depth_m": 0.08, "suggested_total_depth_m": 0.07}
WOOLS = ["glass_wool_48k", "glass_wool_24k"]


def ruler_room(name: str = NAME) -> Case:
    """A-1、A-2 最深 120 mm 配可到 300 的棉；A-4 最深 120 mm 配只到 80 的薄板；A-5 沒設最深；其餘照原房。預覽也用這一份。"""
    case = eight_faces().named(name)
    zones = deepcopy(case.zones)
    for key in ("z1", "z2"):
        zones["x0"][key] = SEARCH | {"max_depth_m": 0.12}
    zones["x0"]["auto4"] = {"mode": "search", "allowed": [THIN, "none"], "max_depth_m": 0.12}
    zones["y0"]["z1"] = {"mode": "search", "allowed": [THIN, *WOOLS, "none"], "max_depth_m": 0.12}
    return Case(case.document, zones, case.answer)


def plain_room() -> Case:
    """六面都沒切的小房，前牆整面最佳化、最深 120 mm。按「算一次」那題用它：那題只比一區送出去的材料，每按一次伺服器都要把整間房
    重驗、重算判決與平面圖好幾趟，34 區的大房一輪要多花好幾秒（#2103）。"""
    case = whole_walls().named(PLAIN)
    zones = deepcopy(case.zones)
    zones["x0"]["whole_wall"] = SEARCH | {"max_depth_m": 0.12}
    return Case(case.document, zones, case.answer)


def write_room(folder: Path, case: Case) -> None:
    case.write(folder)
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (folder / "materials.json").write_text(dump_user_library((*library_entries(), *adapter.validate_python([THIN_ENTRY]))), encoding="utf-8")


# ---- 純規則：node 直接叫，不開瀏覽器 ----
_NODE = """globalThis.window = globalThis; require(process.argv[1]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(input.map(facts => { const state = window.zoneDepthRuler.read(facts); return {...state, say: window.zoneDepthRuler.words(state)}; })));"""


def _case(name: str, effective: float, own: float | None) -> Record:
    tail = "" if own is None else f"；材料組自己 {own:g} 公尺比較寬"
    return {"target": name, "label": f"{name}（可調）", "usable": True, "effective_m": effective, "blocker": "case",
            "text": f"{name}：生效 {effective:g} 公尺（這一塊的上限擋住{tail}）"}


def _stepped(name: str, reach: float, own: float, cap: float) -> Record:
    """沒有空腔的棉：生效上限是 ``cap``，照現成厚度只做得到 ``reach``、自己最厚 ``own``（#2162 退修第 3 項）。"""
    return _case(name, cap, 0.3) | {"thickest_m": reach, "reach_m": reach, "own_reach_m": own}


def _own(name: str, effective: float, cap: float) -> Record:
    return {"target": name, "label": name, "usable": True, "effective_m": effective, "blocker": "material",
            "text": f"{name}：生效 {effective:g} 公尺（材料組自己的上限擋住；{cap:g} 公尺（這一塊的上限）比較寬）"}


def _too_deep(name: str, depth: float, cap: float) -> Record:
    return {"target": f"fixed:{name}", "label": name, "usable": False, "effective_m": None, "blocker": "case",
            "text": f"{name}：不可用——總深 {depth:g} 公尺超過深度上限 {cap:g} 公尺（這一塊的上限）（個案上限擋住）"}


def _board(name: str, depth: float, cap: float) -> Record:
    return {"target": f"fixed:{name}", "label": name, "usable": True, "effective_m": cap, "blocker": "case",
            "text": f"{name}：總深 {depth:g} 公尺，放得進深度上限 {cap:g} 公尺（這一塊的上限）"}


def _facts(targets: list[Record] | None, cap: float = 0.12, **more: object) -> Record:
    caps: Record = {} if targets is None else {"x0": {"z1": {"value_m": cap, "level": "zone", "targets": targets}}}
    return {"verdict": {"status": "checked", "caps": caps}, "fresh": True, "wall": "x0", "zone": "z1", "asked": targets is not None} | more


RULES: dict[str, tuple[Record, str, float | None, list[tuple[float | None, float | None]], str]] = {
    "上限 120、材料 300": (_facts([_case("棉", 0.12, 0.3)]), "cap", 120, [(120, 300)], "材料自己可到 300，這一塊只留 120。"),
    "兩種都 300": (_facts([_case("棉", 0.12, 0.3), _case("毛", 0.12, 0.3)]), "cap", 120, [(120, 300)] * 2, "材料自己可到 300，這一塊只留 120。"),
    "300 與 180": (_facts([_case("棉", 0.12, 0.3), _case("毛", 0.12, 0.18)]), "cap", 120, [(120, 300), (120, 180)], "材料自己可到 300、180，這一塊只留 120。"),
    "材料只有 80": (_facts([_own("薄板", 0.08, 0.12)]), "cap", 120, [(80, 80)], "材料自己最多 80，用不到 120。"),
    "80 與 300": (_facts([_own("薄板", 0.08, 0.12), _case("棉", 0.12, 0.3)]), "cap", 120, [(80, 80), (120, 300)], "薄板自己最多 80，其他用到 120。"),
    "規格停在 100": (_facts([_stepped("板棉", 0.1, 0.2, 0.12)]), "cap", 120, [(100, 200)], "照現成厚度最多 100，用不到 120。"),
    "規格停在 100、另一種用到": (_facts([_stepped("板棉", 0.1, 0.2, 0.12), _case("棉", 0.12, 0.3)]), "cap", 120, [(100, 200), (120, 300)],
                     "板棉照現成厚度最多 100，其他用到 120。"),
    "規格停在 100、另一種自己只有 80": (_facts([_stepped("板棉", 0.1, 0.2, 0.12), _own("薄板", 0.08, 0.12)]), "cap", 120, [(100, 200), (80, 80)],
                         "薄板自己最多 80、板棉照現成厚度最多 100，用不到 120。"),
    "規格剛好到上限": (_facts([_stepped("板棉", 0.15, 0.2, 0.15)], 0.15), "cap", 150, [(150, 200)], "材料自己可到 200，這一塊只留 150。"),
    "剛好一樣": (_facts([_case("棉", 0.3, None)], 0.3), "cap", 300, [(300, 300)], "材料自己剛好到 300。"),
    "固定成品 50": (_facts([_board("成品", 0.05, 0.12)]), "cap", 120, [(50, 50)], "材料自己最多 50，用不到 120。"),
    "放不下": (_facts([_too_deep("厚板", 0.15, 0.12), _case("棉", 0.12, 0.3)]), "cap", 120, [(None, 150), (120, 300)],
             "材料自己可到 300，這一塊只留 120。有 1 種放不下。"),
    "全部放不下": (_facts([_too_deep("厚板", 0.15, 0.12)]), "cap", 120, [(None, 150)], "只留 120，勾的材料都放不下。"),
    "沒設上限": (_facts(None), "none", None, [], "這一塊沒設最深，每一種照材料自己的上限。"),
    "設了卻算不出來": (_facts(None, asked=True), "unsure", None, [], "算不出這一塊最深能到多少，先看紅字。"),
    "還在檢查": (_facts([_case("棉", 0.12, 0.3)], fresh=False), "waiting", None, [], "還在檢查，不知道這一塊最深能到多少。"),
    "一次都沒回": (_facts(None, verdict=None, fresh=False), "waiting", None, [], "還在檢查，不知道這一塊最深能到多少。"),
    "沒檢查成": (_facts(None, verdict={"status": "error", "caps": {}, "message": "壞了"}), "failed", None, [], "這次沒檢查成，不知道這一塊最深能到多少。"),
    "改過沒套用": (_facts([_case("棉", 0.12, 0.3)], edited=True), "edited", None, [], ""),
}


def test_the_rule_reads_only_the_server_verdict() -> None:
    ruler = STATIC / "zone_depth_ruler.js"
    assert ruler.exists(), "還沒有厚度尺（zone_depth_ruler.js）"
    done = subprocess.run(["node", "-e", _NODE, str(ruler)], input=json.dumps([facts for facts, *_ in RULES.values()]), capture_output=True,
                          text=True, encoding="utf-8", timeout=30, check=False, env=forward_cpu_pins(child_process_env()))
    assert done.returncode == 0, done.stderr
    found: dict[str, object] = {}
    for name, state in zip(RULES, cast(list[dict[str, object]], json.loads(done.stdout)), strict=True):
        rows = [(row["effective"], row["own"]) for row in cast(list[dict[str, object]], state["rows"])]
        found[name] = (state["state"], state.get("cap"), rows, state["say"])
    assert found == {name: tuple(wanted) for name, (_, *wanted) in RULES.items()}
    # 沒設上限跟不知道上限是兩件事，字不能一樣。
    says = {name: say for name, (*_, say) in RULES.items()}
    assert len({says["沒設上限"], says["還在檢查"], says["沒檢查成"], says["設了卻算不出來"]}) == 4


# ---- 接伺服器：一個共用分頁 ----
@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("ruler")


@pytest.fixture(scope="module")
def shared(folder: Path, browser: Browser) -> Iterator[tuple[str, Watched]]:
    plain_room().write(folder)
    write_room(folder, ruler_room())  # 後寫：兩間共用一份材料庫，薄岩棉板在這一份裡
    wait = "import time\ntime.sleep(600)"  # 「算一次」開的是假計算：考的是送出去的材料，不是結果
    with _serve(folder, (sys.executable, "-c", wait)) as base, _open(browser, "about:blank") as watched:
        try:
            yield base, watched
        finally:
            _stop_calculations(folder, base)  # 假計算一支都不留


@contextmanager
def _room(shared: tuple[str, Watched], name: str = NAME, *, settled: bool = True) -> Iterator[Page]:
    base, watched = shared
    page = watched.page
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto(f"{base}/?step=03&scheme={name}")
    # goto 只等到 load；開頁那一串伺服器真的算的請求還在後面，擠的機器會超過 5 秒（#2105）。先等頁面自己說開頁判定完了，
    # expect 只量開好之後看不看得到。
    page.wait_for_function(_BOOTED)
    expect(page.locator("#zone-page")).to_be_visible()
    # 先便宜地核一次厚度尺在不在，舊程式在這裡就紅，不等到逾時。
    assert page.evaluate("typeof window.zoneDepthRuler") == "object"
    page.locator("#zone-tab-flat").click()
    if settled:
        wait_settled(page)
    watched.console_errors.clear()
    watched.page_errors.clear()
    yield page
    assert watched.page_errors == [] and watched.console_errors == []


def _choose(page: Page, wall: str, zone: str) -> None:
    page.locator(f'#zone-map [data-wall="{wall}"][data-zone="{zone}"] .zv-fill').click()
    expect(page.locator("#zone-panel")).to_have_attribute("data-zones", f"{wall}/{zone}")


def _close(page: Page) -> None:
    page.locator("#zone-panel-cancel").click()
    expect(page.locator("#zone-panel")).to_have_count(0)


# 尺上畫的東西換回 mm：牆面是 0，刻度照「上限那條白線＝上限」定，只看線的位置、不看字。
_MARKS = """() => { const ruler = document.getElementById('zone-depth-ruler'), x = node => node.getBoundingClientRect();
    const zero = x(ruler.querySelector('.zr-wall')).right, cap = ruler.querySelector('.zr-cap'), line = x(cap);
    const mm = value => Math.round((value - zero) / ((line.left + line.right) / 2 - zero) * Number(ruler.dataset.cap));
    const rows = [...ruler.querySelectorAll('.zr-row')], first = x(rows[0]), last = x(rows.at(-1));
    return {cap: ruler.querySelector('.zr-cap-word').textContent, crosses: line.top <= first.top + 1 && line.bottom >= last.bottom - 1,
        rows: rows.map(row => { const solid = row.querySelector('.zr-solid'), own = row.querySelector('.zr-own');
            return {id: row.dataset.target, solid: solid && mm(x(solid).right), own: own && mm(x(own).right), said: [...row.querySelectorAll('.zr-num')].map(node => node.textContent),
                    dashed: own ? getComputedStyle(own).strokeDasharray !== 'none' : null}; })}; }"""


def _marks(page: Page) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate(_MARKS))


def _say(page: Page) -> str:
    return page.locator("#zone-depth-words").inner_text()


def _row(target: str, solid: int, own: int | None) -> Record:
    return {"id": target, "solid": pytest.approx(solid, abs=1), "own": None if own is None else pytest.approx(own, abs=2),
            "said": [str(solid)] + ([] if own is None else [str(own)]), "dashed": None if own is None else True}


def test_the_line_cuts_every_material_and_the_numbers_are_the_servers(shared: tuple[str, Watched]) -> None:
    with _room(shared) as page:
        _choose(page, "x0", "z1")
        verdict = cast(dict[str, object], page.evaluate("zoneLimits.caps.x0.z1"))
        assert verdict["value_m"] == 0.12
        assert _marks(page) == {"cap": "最深 120", "crosses": True, "rows": [_row(WOOLS[0], 120, 300), _row(WOOLS[1], 100, 200)]}
        assert _say(page) == "24K 玻璃棉照現成厚度最多 100，其他用到 120。"  # 24K 沒有空腔，120 做不出來（#2162）
        _close(page)
        _choose(page, "x0", "auto4")  # 材料自己只有 80：停在 80，後面沒有虛線
        assert _marks(page) == {"cap": "最深 120", "crosses": True, "rows": [_row(THIN, 80, None)]}
        assert _say(page) == "材料自己最多 80，用不到 120。"
        _close(page)
        _choose(page, "y0", "z1")
        assert cast(list[Record], _marks(page)["rows"]) == [_row(THIN, 80, None), _row(WOOLS[0], 120, 300), _row(WOOLS[1], 100, 200)]
        assert _say(page) == "薄岩棉板自己最多 80、24K 玻璃棉照現成厚度最多 100，其他用到 120。"
        # 兩區一起選、上限與材料一樣：同一把尺；不一樣就不畫一把假的。
        _close(page)
        _choose(page, "x0", "z1")
        page.locator('#zone-map [data-wall="x0"][data-zone="z2"] .zv-fill').click()
        assert _marks(page)["cap"] == "最深 120"
        page.locator('#zone-map [data-wall="x0"][data-zone="auto4"] .zv-fill').click()
        expect(page.locator("#zone-depth-ruler")).to_have_count(0)
        assert _say(page) == "這幾區的最深或材料不一樣，選一區看。"
        _close(page)


def test_changed_numbers_follow_the_reply_and_no_cap_is_not_unknown(shared: tuple[str, Watched], request: pytest.FixtureRequest) -> None:
    page = shared[1].page

    def altered(route: Route) -> None:
        """同一份真的回覆，數字換成別的：前端自己算的話不會跟著變。"""
        answer = route.fetch()
        text = answer.text().replace('"value_m":0.12', '"value_m":0.11').replace('"effective_m":0.12', '"effective_m":0.11').replace("自己 0.3 公尺", "自己 0.25 公尺")
        text = text.replace('"reach_m":0.12', '"reach_m":0.11').replace('"own_reach_m":0.3', '"own_reach_m":0.25').replace('"reach_m":0.1,', '"reach_m":0.09,')
        route.fulfill(response=answer, body=text)

    page.route("**/api/zone-limits", altered)
    request.addfinalizer(lambda: page.unroute("**/api/zone-limits"))
    held: list[Route] = []
    with _room(shared):
        _choose(page, "x0", "z1")
        assert _marks(page) == {"cap": "最深 110", "crosses": True, "rows": [_row(WOOLS[0], 110, 250), _row(WOOLS[1], 90, 200)]}
        assert _say(page) == "24K 玻璃棉照現成厚度最多 90，其他用到 110。"
        _close(page)
        _choose(page, "x0", "auto2")
        expect(page.locator("#zone-depth-ruler")).to_have_count(0)
        assert _say(page) == "這一塊沒設最深，每一種照材料自己的上限。"
        _close(page)
    page.unroute("**/api/zone-limits", altered)
    page.route("**/api/zone-limits", lambda route: held.append(route))
    request.addfinalizer(lambda: _refuse(page, held))
    refused = 0
    with _room(shared, settled=False):
        for word in ("還在檢查，不知道這一塊最深能到多少。", "這次沒檢查成，不知道這一塊最深能到多少。"):
            for zone in ("z1", "auto2"):  # 有設、沒設都一樣：沒有判決就是不知道，不說成沒設
                _choose(page, "x0", zone)
                expect(page.locator("#zone-depth-words")).to_have_text(word)
                assert page.locator("#zone-depth-ruler").count() == 0
                _close(page)
            if held:
                refused = _refuse(page, held)
                page.wait_for_function("zoneLimitsFresh()")
        _forget_refusals(shared[1], refused)


def _stored(folder: Path, wall: str, zone: str) -> Record:
    document = json.loads((folder / "schemes" / f"{PLAIN}.json").read_text(encoding="utf-8"))
    found, = [item for item in document["scene"]["surface_zones_by_wall"][wall] if item.get("id", "whole_wall") == zone]  # 沒切的整面牆不寫 id
    return cast(Record, found["material"])


def _calculate(page: Page, folder: Path, wall: str, zone: str) -> tuple[Record, bool]:
    """按頁底「…算一次」：回真的送出去算的那一份方案裡這一區的材料，與有沒有真的開算；再把假計算停掉。"""
    with page.expect_response(lambda answer: answer.url.endswith("/api/runs") and answer.request.method == "POST") as sent:
        page.locator("#zone-page-calc").click()
    asked = json.loads(cast(str, sent.value.request.post_data))
    assert asked == {"scheme_id": PLAIN}
    material = _stored(folder, wall, zone)
    expect(page.locator("#zone-page-calc")).to_have_text("計算中…")
    page.locator("#top-calc button").click()  # 停止只在頂列
    expect(page.locator("#zone-page-calc")).not_to_have_text("計算中…", timeout=15000)
    return material, sent.value.ok


def test_the_sentence_names_what_a_calculation_really_sends(shared: tuple[str, Watched], folder: Path) -> None:
    line = "#zone-panel-uses"
    with _room(shared, PLAIN) as page:
        bare = _stored(folder, "x0", "whole_wall")
        _choose(page, "x0", "whole_wall")
        assert page.locator(line).inner_text() == "直接算一次會用目前材料：原牆，未貼"
        # 沒貼東西的最佳化區：真的送出去的就是原牆那一筆。
        assert _calculate(page, folder, "x0", "whole_wall") == (bare, True) and bare["kind"] != "mounted_on_wall"
        if page.locator("#zone-panel").count() == 0:
            _choose(page, "x0", "whole_wall")
        page.locator("#zone-panel-mode-fixed").check()
        page.locator("#zone-panel-picker-search").fill("48K")
        chosen = page.locator("#zone-panel-material-glass_wool_48k_50mm")
        chosen.click()
        name = cast(str, chosen.get_attribute("data-material-name"))
        assert page.locator(line).inner_text() == f"套用後直接算一次會用：{name}"
        material, started = _calculate(page, folder, "x0", "whole_wall")  # 頁底先套用再送
        layers = cast(list[Record], material["layers"])
        assert started and material["kind"] == "mounted_on_wall" and [layer["thickness_m"] for layer in layers] == [0.05]
        # 從指定改回最佳化材料：引擎開跑不收「已經貼了一層」的搜尋區，套用時會先拆掉貼的，那一句照實講；沒套用前牆上不動。
        _choose(page, "x0", "whole_wall")
        assert page.locator(line).inner_text() == f"直接算一次會用目前材料：{name}"
        page.locator("#zone-panel-mode-search").check()
        assert page.locator(line).inner_text() == "套用後直接算一次會用：原牆，未貼"
        assert page.evaluate("zoneList('x0').find(zone => zoneKey(zone) === 'whole_wall').material") == material
        assert _calculate(page, folder, "x0", "whole_wall") == (bare, True)
        assert page.evaluate("zoneSetting('x0', 'whole_wall').mode") == "search"
        # 改成初始材質還沒套用：講套用後會用原牆，送出去的也真的是。
        if page.locator("#zone-panel").count() == 0:
            _choose(page, "x0", "whole_wall")
        page.locator("#zone-panel-mode-keep_original").check()
        assert page.locator(line).inner_text() == "套用後直接算一次會用：原牆，未貼"
        assert _calculate(page, folder, "x0", "whole_wall") == (bare, True)


def test_the_panel_offers_three_plain_choices(shared: tuple[str, Watched]) -> None:
    with _room(shared) as page:
        _choose(page, "x0", "z2")
        assert page.locator("#zone-panel .zv-opt-words").all_inner_texts() == ["最佳化材料", "指定", "初始材質"]
        for mode in ("search", "fixed", "keep_original"):
            assert page.locator(f"#zone-panel-mode-{mode}").count() == 1
        # 打了新的最深、還沒套用：不拿舊判決的數字充數，套用後才照新的畫。
        page.locator("#zone-panel-depth").fill("90")
        expect(page.locator("#zone-depth-ruler")).to_have_count(0)
        expect(page.locator("#zone-depth-words")).to_have_text("")  # 沒套用只在底部狀態列講一次（#2296）
        expect(page.locator("#zone-panel-status")).to_contain_text("還沒套用")
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        wait_settled(page)
        _choose(page, "x0", "z2")
        assert _marks(page)["cap"] == "最深 90" and _say(page) == "24K 玻璃棉照現成厚度最多 50，其他用到 90。"
        _close(page)
