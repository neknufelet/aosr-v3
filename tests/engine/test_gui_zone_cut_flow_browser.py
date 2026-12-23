"""03 原地切區（#2112，整體版面重整第 4 棒）：拖完先問這一塊貼什麼，點一種才切下來；框還沒落定，按哪裡都不會弄丟。

跟舊的切區考卷（``test_gui_zone_cut_inplace_browser.py``、``test_gui_zone_cut_link_browser.py``）分開一支：那兩支每一題自己開一台
伺服器、房間是另一套，塞進去單檔會超過一分鐘；這一支整支共用一台伺服器、一個分頁，每一題自己一間考卷自編的房（``_zone_tally_room``）。
框的算術與右欄那幾句是純函式，走 node，不開瀏覽器。"""
from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_tally_room import SEARCH, Case, Record, eight_faces
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine.test_gui_zone_cut_link_browser import _cut_done

FLOW = Path(__file__).resolve().parents[2] / "src/aosr/gui/static/zone_cut_flow.js"
# 考卷房那一間重切成區數最少、又考得到的樣子（區數多，伺服器每一刀後面的檢查就慢）：前牆兩塊要最佳化、中間是初始區（拖框的地方），
# 右牆一扇窗，後牆一扇門加一塊材料，其餘整面一塊。尺寸都是這裡自己編的。
WALLS: dict[WallName, tuple[CutBox, ...]] = {
    "x0": (CutBox(id="z1", u_m=(0.45, 1.5), v_m=(0.0, 2.8)), CutBox(id="z2", u_m=(2.5, 3.55), v_m=(0.0, 2.8))),
    "yL": (CutBox(id="window", u_m=(1.2, 2.8), v_m=(0.6, 2.8)),),
    "xL": (CutBox(id="z1", u_m=(0.0, 1.2), v_m=(0.0, 2.8)), CutBox(id="door", u_m=(2.8, 3.7), v_m=(0.0, 2.1))),
    "y0": (),
}
SEARCHED = {"x0": ("z1", "z2"), "xL": ("z1",)}
KINDS = {"search": "最佳化材料", "fixed": "指定", "keep_original": "初始材質"}
ROOMS = ("kinds", "states", "typed", "split", "held", "finish", "refused", "unsaved", "slanted", "still", "whole", "late")
MIRRORED = ("pair", "one-side")
START = "在虛線初始區上拖出一個框，放開後就能直接選貼什麼"
ASK = "這一塊貼什麼？"
HOLD = "先選這一塊貼什麼，或清掉框。"
_BOOTED = "() => document.body.dataset.inputStart !== 'loading'"
_AT = """([a, b]) => { const frame = document.getElementById('elevation-frame').getBoundingClientRect(),
    [width, height] = elevationGeometry.wallSize(document.getElementById('elevation-svg').dataset.wall);
    return [frame.left + a / width * frame.width, frame.bottom - b / height * frame.height]; }"""
_ZONES = "() => JSON.stringify([scheme.scene.surface_zones_by_wall, scheme.scene.plan?.corner_zones ?? null, zoneDesign?.zones ?? null])"
_BOX = "([wall, id]) => { const zone = zoneList(wall).find(item => item.id === id); return zone ? [...zone.u_m, ...zone.v_m] : null; }"
_AREAS = "wall => Object.values(zoneLimits.areas[wall]).reduce((sum, value) => sum + value, 0)"
_NAMES = "ids => ids.map(id => { const [wall, key] = id.split('/'); return zoneLabels(wall).get(key).numberText; })"
_RECTS = """() => Object.fromEntries(['zone-head', 'zone-keys', 'zone-side', 'zone-mini-plan', 'zone-result', 'zone-page-calc', 'zone-page-search', 'zone-tab-cut']
    .map(id => { const box = document.getElementById(id).getBoundingClientRect(); return [id, [box.x, box.y, box.width, box.height]]; }))"""


# ---- 純邏輯（node） ----
_NODE = """globalThis.window = globalThis; require(process.argv[1]); const flow = window.zoneCutFlow;
const jobs = JSON.parse(require('fs').readFileSync(0, 'utf8')); let n = 0;
console.log(JSON.stringify(jobs.map(([name, ...args]) => name === 'carve' ? flow.carve(...args, () => `new${++n}`) : flow[name](...args))));"""


def _flow(*jobs: list[object]) -> list[Record]:
    done = subprocess.run(["node", "-e", _NODE, str(FLOW)], input=json.dumps(jobs), capture_output=True, text=True, encoding="utf-8",
                          timeout=30, check=False, env=forward_cpu_pins(child_process_env()))
    assert done.returncode == 0, done.stderr[-400:]
    return cast(list[Record], json.loads(done.stdout))


def _rect(name: str, u0: float, u1: float, v0: float, v1: float) -> Record:
    return {"id": name, "u_m": [u0, u1], "v_m": [v0, v1]}


def _area(box: Record) -> float:
    (u0, u1), (v0, v1) = cast(tuple[list[float], list[float]], (box["u_m"], box["v_m"]))
    return (u1 - u0) * (v1 - v0)


def test_cutting_into_a_zone_keeps_every_square_metre() -> None:
    """切開既有的區：碰到的換成剩下的長方形，最大那一塊留原代號；沒碰到的一字不動；加起來跟原本一樣大、彼此不疊。"""
    old, far = _rect("z1", 0, 2, 0, 3), _rect("z2", 3, 4, 0, 3)
    cuts = {"中間": _rect("cut", 0.5, 1.5, 1, 2), "一角": _rect("cut", 1, 2.5, 2, 3), "整塊蓋住": _rect("cut", 0, 2, 0, 3), "旁邊": _rect("cut", 2, 3, 0, 3)}
    pieces = {"中間": 5, "一角": 3, "整塊蓋住": 1, "旁邊": 2}
    for (name, cut), found in zip(cuts.items(), _flow(*[["carve", [old, far], cut] for cut in cuts.values()]), strict=True):
        boxes = cast(list[Record], found["boxes"])
        assert boxes.count(far) == 1 and boxes[-1] == cut, name
        ours = [box for box in boxes if box != far]
        assert len(ours) == pieces[name], name
        assert found["touched"] == ([] if name == "旁邊" else ["z1"]), name
        assert len({box["id"] for box in boxes}) == len(boxes), name
        inside = _area(_rect("", *(1, 2, 2, 3) if name == "一角" else (0, 0, 0, 0)))  # 一角那個框有一半在 z1 外面
        assert sum(map(_area, ours)) == pytest.approx(_area(old) + (_area(cut) - inside if name in ("一角", "旁邊") else 0)), name
        largest = max((box for box in ours if box != cut), key=_area, default=None)
        assert largest is None or largest["id"] == "z1", name
        for index, one in enumerate(boxes):
            for other in boxes[index + 1:]:
                (a0, a1), (b0, b1) = cast(tuple[list[float], list[float]], (one["u_m"], one["v_m"]))
                (c0, c1), (d0, d1) = cast(tuple[list[float], list[float]], (other["u_m"], other["v_m"]))
                assert min(a1, c1) - max(a0, c0) < 1e-9 or min(b1, d1) - max(b0, d0) < 1e-9, name


def test_four_numbers_move_or_resize_and_never_leave_the_wall() -> None:
    edges, wall = [1, 2, 0.5, 1.5], [4, 2.8]
    found = _flow(*[["withNumber", edges, field, value, wall] for field, value in
                    (("left", 1.5), ("left", 3.5), ("floor", 0), ("width", 3), ("height", 2.3), ("width", 3.2), ("height", 2.4), ("left", 4), ("width", 0), ("left", -1))])
    boxes = [cast(list[float] | None, item.get("box")) for item in found]
    assert boxes[:5] == [[1.5, 2.5, 0.5, 1.5], [3.5, 4, 0.5, 1.5], [1, 2, 0, 1], [1, 4, 0.5, 1.5], [1, 2, 0.5, 2.8]]
    assert boxes[5:] == [None] * 5 and all(item["why"] for item in found[5:])
    assert "3 公尺" in cast(str, found[5]["why"]) and "2.3 公尺" in cast(str, found[6]["why"])


def test_the_right_column_says_one_thing_for_each_moment() -> None:
    door, split, gone = {"name": "C-3（門）"}, {"name": "A-1"}, {"name": "A-2"}
    hits = {"doors": [], "split": [], "gone": []}
    said = _flow(["guide", {}], ["guide", {"box": True, "hits": hits}], ["guide", {"box": True, "hits": hits | {"split": [split], "gone": [gone]}}],
                 ["guide", {"box": True, "hits": hits | {"doors": [door], "split": [split]}}], ["guide", {"box": True, "hits": hits, "busy": True}],
                 ["guide", {"landed": [{"name": "A-3"}, {"name": "A-4"}], "changed": True}])
    words = [[button[1] for button in cast(list[list[str]], item["buttons"])] for item in said]
    assert [item["title"] for item in said] == [START, ASK, ASK, ASK, ASK, "切好 2 塊：A-3、A-4"]
    assert words == [["示範切一塊", "取消切區"], *[["先切下來，再切一塊", "清掉框"]] * 4, ["切好了，選貼什麼", "全部取消"]]
    assert [item["kinds"] for item in said] == [False, True, True, True, True, False]
    assert [item["off"] for item in said] == [False, False, False, True, True, False]
    assert said[2]["note"] == "會把 A-1 切開、整塊換掉 A-2。" and "C-3（門）" in cast(str, said[3]["note"])


# ---- 接伺服器：一台伺服器、一個分頁、每一題一間房 ----
@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cut-flow")


def _small_room() -> Case:
    document = deepcopy(eight_faces().document)
    walls = cast(dict[str, dict[str, list[Record]]], document["scene"])["surface_zones_by_wall"]
    plain = walls["floor"][0]["material"]
    for wall, boxes in WALLS.items():
        openings = {zone["id"]: zone["material"] for zone in walls[wall] if zone.get("id") in ("door", "window")}
        walls[wall] = [{"area": "whole_wall", "material": plain}]
        if boxes:
            walls[wall] = cast(list[Record], cut_wall(document, wall, boxes)["zones"])
        for zone in walls[wall]:
            zone["material"] = openings.get(zone.get("id"), zone["material"])
    return Case(document, {wall: {key: SEARCH for key in keys} for wall, keys in SEARCHED.items()}, "")


@pytest.fixture(scope="module")
def shared(folder: Path, browser: Browser) -> Iterator[tuple[str, Watched]]:
    case = _small_room()
    case.named(ROOMS[0]).write(folder)
    for name in (*ROOMS[1:], *MIRRORED):  # 同一間換名字；材料庫寫一次就夠
        named = case.named(name)
        scheme, design = Scheme.model_validate(named.document), named.design()
        (folder / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
        if name in MIRRORED:
            design.pop("left_right_symmetry")  # 網頁預設：兩邊一起畫開著
        write_design(folder, DesignSettings.model_validate(design), scheme)
    with _serve(folder) as base, _open(browser, "about:blank") as watched:
        yield base, watched


def _opened(shared: tuple[str, Watched], name: str) -> Page:
    base, watched = shared
    page = watched.page
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto(f"{base}/?step=03&scheme={name}")
    page.wait_for_function(_BOOTED)
    wait_settled(page)
    watched.console_errors.clear()
    watched.page_errors.clear()
    return page


@contextmanager
def _cutting(shared: tuple[str, Watched], name: str, wall: str = "x0", *, wanted_errors: str = "") -> Iterator[Page]:
    """打開一間房、按「切區」、換到要切的那一面。wanted_errors：這一題自己造的主控台錯誤（狀態碼），別的一條都不准有。"""
    watched = shared[1]
    page = _opened(shared, name)
    page.locator("#zone-tab-cut").click()
    # 先便宜地核一次標題：舊程式在這裡寫的是「切區中」，馬上就紅，不等到逾時。
    assert "正在切 A 前牆" in page.locator("#zone-head").inner_text()
    if wall != "x0":
        page.locator(f"#zone-mini-plan [data-face={wall}]").first.click()
        expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", wall)
    yield page
    assert watched.page_errors == []
    assert [text for text in watched.console_errors if not wanted_errors or wanted_errors not in text] == []


def _drag(page: Page, a0: float, b0: float, a1: float, b1: float, *, drop: bool = True) -> None:
    start, end = page.evaluate(_AT, [a0, b0]), page.evaluate(_AT, [a1, b1])
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=2)
    page.mouse.move(*end, steps=2)
    if drop:
        page.mouse.up()


def _title(page: Page, words: str) -> None:
    expect(page.locator("#cut-title")).to_have_text(words)


def _numbers(page: Page) -> list[float]:
    return [float(page.locator(f"#cut-{field}").input_value()) for field in ("left", "floor", "width", "height")]


def _land(page: Page, landed: int) -> None:
    page.locator("#cut-land").click()
    _cut_done(page)
    expect(page.locator("#cut-title")).to_have_text(re.compile(f"^切好 {landed} 塊："))
    wait_settled(page)


def _selected(page: Page) -> list[str]:
    return cast(str, page.locator("#zone-panel").get_attribute("data-zones")).split()


def _cut_requests(page: Page) -> list[str]:
    sent: list[str] = []
    page.on("request", lambda request: sent.append(request.url) if request.url.endswith("-cut") else None)
    return sent


def _saved(folder: Path, name: str, wall: str) -> list[Record]:
    scene = json.loads((folder / "schemes" / f"{name}.json").read_text(encoding="utf-8"))["scene"]
    return cast(list[Record], scene["surface_zones_by_wall"].get(wall) or scene["plan"]["corner_zones"][wall])


def test_dropping_a_box_asks_first_and_one_click_cuts_selects_and_opens_that_kind(shared: tuple[str, Watched], folder: Path) -> None:
    """三種各點一次（同一間、由下往上三塊）：放開不切；點一種就切下、選中那一塊、面板停在那一種，也已經存進檔案。"""
    with _cutting(shared, "kinds") as page:
        sent = _cut_requests(page)
        for turn, kind in enumerate(KINDS):
            floor, zone, before = [0.0, 1.0, 2.0][turn], f"z{turn + 3}", page.evaluate(_ZONES)
            if turn:
                page.locator("#zone-panel-cancel").click()
                page.locator("#zone-tab-cut").click()
            _drag(page, 1.7, floor + 0.02, 2.3, floor + 0.7)
            _title(page, ASK)
            assert page.locator(".zc-kinds button").all_inner_texts() == list(KINDS.values())
            box = _numbers(page)
            assert box == [1.7, floor, 0.6, 0.7]
            assert len(sent) == turn and page.evaluate(_ZONES) == before  # 放開不切
            page.locator(f"#cut-as-{kind}").click()
            _cut_done(page)
            expect(page.locator(f"#zone-panel-mode-{kind}")).to_be_checked()
            expect(page.locator("#zone-face-map")).to_be_visible()
            assert _selected(page) == [f"x0/{zone}"] and len(sent) == turn + 1
            assert page.evaluate(_BOX, ["x0", zone]) == pytest.approx([1.7, 2.3, floor, floor + 0.7])
            assert [item["u_m"] for item in _saved(folder, "kinds", "x0") if item.get("id") == zone] == [pytest.approx([1.7, 2.3])]


def test_the_right_column_follows_the_box_and_undo_puts_everything_back(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "states") as page:
        corner, foot, before = page.locator("#zone-tab-cut"), page.locator("#zone-result"), page.evaluate(_ZONES)

        def frozen(note: str) -> None:
            expect(page.locator("#zone-foot-head")).to_have_text("切完或取消後即可繼續")
            expect(foot).to_contain_text(note)
            assert page.locator("#zone-page-calc").is_disabled() and page.locator("#zone-page-search").is_disabled()

        _title(page, START)
        expect(corner).to_have_text("取消切區")
        frozen("")
        assert "切區中" not in page.locator("#zone-page").inner_text()
        page.locator("#cut-demo").click()  # 示範：框自己長好，停在「這一塊貼什麼」，還沒切
        _title(page, ASK)
        expect(corner).to_have_text("切好了")
        frozen("還有一個框沒切下來。")
        assert page.evaluate(_ZONES) == before
        page.locator("#cut-clear").click()
        _title(page, START)
        _drag(page, 1.7, 0.6, 2.3, 1.2)
        _land(page, 1)
        first = page.evaluate(_ZONES)
        frozen("切好了")
        _drag(page, 1.7, 1.6, 2.3, 2.2)
        _land(page, 2)
        names = page.evaluate(_NAMES, ["x0/z3", "x0/z4"])
        _title(page, f"切好 2 塊：{'、'.join(sorted(names))}")
        assert [page.locator("#cut-finish").inner_text(), page.locator("#cut-undo-all").inner_text()] == ["切好了，選貼什麼", "全部取消"]
        page.locator("#cut-undo").click()
        _cut_done(page)
        expect(page.locator("#cut-title")).to_have_text(re.compile("^切好 1 塊："))
        assert page.evaluate(_ZONES) == first
        page.locator("#cut-undo-all").click()
        _cut_done(page)
        _title(page, START)
        assert page.evaluate(_ZONES) == before
        expect(corner).to_have_text("取消切區")


def test_numbers_follow_the_drag_and_typing_alone_can_cut(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "typed") as page:
        _drag(page, 1.7, 0.6, 2.3, 1.4, drop=False)
        assert _numbers(page) == [1.7, 0.6, 0.6, 0.8]
        assert page.locator(".zone-held-size").text_content() == "0.60 × 0.80"
        page.keyboard.press("Escape")  # 拖到一半：框收掉，還在切區
        page.mouse.up()
        _title(page, START)
        fold = page.locator("#cut-numbers")
        fold.click()
        expect(page.locator("#cut-left")).to_be_hidden()
        fold.click()
        for field, value in (("left", "1.75"), ("floor", "0.5"), ("width", "0.5"), ("height", "9")):
            page.locator(f"#cut-{field}").fill(value)
            page.locator(f"#cut-{field}").press("Tab")
        expect(page.locator("#cut-why")).to_contain_text("高最多 2.3 公尺")
        page.locator("#cut-height").fill("1.1")
        page.locator("#cut-land").click()  # 游標還停在那一格：按的那一顆自己先收數字
        _cut_done(page)
        expect(page.locator("#cut-title")).to_have_text(re.compile("^切好 1 塊："))
        assert page.evaluate(_BOX, ["x0", "z3"]) == pytest.approx([1.75, 2.25, 0.5, 1.6])


def test_a_box_over_a_treated_zone_warns_and_a_door_stops_it(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "split") as page:
        note, total, before = page.locator("#cut-note"), page.evaluate(_AREAS, "x0"), page.evaluate(_BOX, ["x0", "z1"])
        _drag(page, 0.8, 0.6, 1.2, 1.8)
        expect(note).to_have_text("會把 A-1 切開。")
        _land(page, 1)
        assert page.evaluate(_AREAS, "x0") == pytest.approx(total, abs=1e-6)  # 面積是伺服器回的，加起來還是整面牆
        assert page.evaluate(_BOX, ["x0", "z1"]) != before and page.evaluate(_BOX, ["x0", "z3"]) == pytest.approx([0.8, 1.2, 0.6, 1.8])
        # 切開後每一塊都還是原本那一種（最佳化材料）。
        assert page.evaluate("() => zoneFaceZones('x0').filter(item => item.box[1] <= 1.5 && item.box[0] >= 0.45).every(item => item.shown === 'search')")
        page.locator("#zone-mini-plan [data-face=yL]").first.click()  # 右牆有窗
        sent = _cut_requests(page)
        _drag(page, 1.0, 1.0, 1.8, 1.8)
        expect(note).to_contain_text("（窗），挪開一點才切得下來。")
        for button in page.locator(".zc-kinds button, #cut-land").all():
            assert button.is_disabled()
        page.locator("#zone-tab-cut").click()
        _title(page, ASK)
        assert sent == [] and _numbers(page) == [1.0, 1.0, 0.8, 0.8]


def test_a_box_not_settled_survives_every_way_out(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "held") as page:
        _drag(page, 1.7, 0.6, 2.3, 1.8)
        _title(page, ASK)
        url, box = page.url, _numbers(page)
        doors = (".app-steps a >> nth=0", ".app-steps a >> nth=1", ".app-steps a >> nth=2", ".app-steps a >> nth=3", "#scheme-menu-button", ".app-more a",
                 "#zone-3d-perspective", "#zone-tab-flat", "#zone-mini-plan [data-face=yL] >> nth=0", "#zone-page-close")
        for door in doors:
            page.evaluate("document.getElementById('cut-why').textContent = ''")
            page.locator(door).click()
            expect(page.locator("#cut-why")).to_have_text(HOLD)
            assert (page.url, _numbers(page)) == (url, box), door
            expect(page.locator(".zone-held-box")).to_be_visible()
            expect(page.locator("#zone-head-title")).to_have_text("正在切 A 前牆")
        assert page.locator("#scheme-menu").is_hidden()
        page.keyboard.press("Escape")  # 只清掉框，還在切區
        _title(page, START)
        expect(page.locator(".zone-held-box")).to_have_count(0)
        page.locator("#zone-mini-plan [data-face=yL]").first.click()  # 沒有框就照常換切那一面
        expect(page.locator("#zone-head-title")).to_have_text("正在切 C 右牆")
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-head-title")).to_have_text("C 右牆")


def test_done_cuts_the_box_that_is_still_open_and_selects_everything_cut(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "finish") as page:
        _drag(page, 1.7, 0.6, 2.3, 1.2)
        _land(page, 1)
        _drag(page, 1.7, 1.6, 2.3, 2.2)
        _title(page, ASK)
        page.locator("#zone-tab-cut").click()
        _cut_done(page)
        expect(page.locator("#zone-panel")).to_be_visible()
        assert sorted(_selected(page)) == ["x0/z3", "x0/z4"]
        expect(page.locator("#zone-tab-cut")).to_have_text("切區")


def test_a_refusal_a_slow_reply_and_a_broken_line_keep_the_box(shared: tuple[str, Watched]) -> None:
    pattern, why = "**/api/zone-cut", "#cut-why"
    with _cutting(shared, "refused", wanted_errors="Failed to load resource") as page:
        held: list[Route] = []
        before = page.evaluate(_ZONES)
        page.route(pattern, lambda route: held.append(route))
        _drag(page, 1.7, 0.6, 2.3, 1.8)
        box = _numbers(page)

        def press(selector: str) -> Route:
            with page.expect_request(pattern):
                page.locator(selector).click()
            page.wait_for_function("document.getElementById('cut-land').disabled")
            page.keyboard.press("Escape")  # 送出去了：Esc 不作用
            page.locator(".app-steps a").first.click()
            _title(page, ASK)
            return held.pop()

        def still(words: str) -> None:
            _cut_done(page)
            expect(page.locator(why)).to_contain_text(words)
            expect(page.locator("#cut-land")).to_be_enabled()
            assert _numbers(page) == box and page.evaluate(_ZONES) == before
            expect(page.locator(".zone-held-box")).to_be_visible()

        press("#cut-land").fulfill(status=400, json={"error": "考卷故意不收這一刀", "problems": [], "thin": []})
        still("考卷故意不收這一刀")
        press("#cut-as-search").abort()
        still("沒有切")
        press("#zone-tab-cut").continue_()  # 慢慢才回，最後切成了
        _cut_done(page)
        expect(page.locator("#zone-panel")).to_be_visible()
        assert _selected(page) == ["x0/z3"]
        page.unroute(pattern)


def test_when_the_file_cannot_be_saved_nothing_is_cut_and_the_box_stays(shared: tuple[str, Watched], folder: Path) -> None:
    pattern = "**/api/schemes/unsaved"
    with _cutting(shared, "unsaved", wanted_errors="500") as page:
        before, on_disk = page.evaluate(_ZONES), _saved(folder, "unsaved", "x0")
        page.route(pattern, lambda route: route.fulfill(status=500, json={"error": "考卷故意存不進去"}) if route.request.method == "PUT" else route.fallback())
        _drag(page, 1.7, 0.6, 2.3, 1.8)
        page.locator("#cut-as-fixed").click()
        _cut_done(page)
        expect(page.locator("#cut-why")).to_contain_text("考卷故意存不進去")
        _title(page, ASK)
        assert page.evaluate(_ZONES) == before and _saved(folder, "unsaved", "x0") == on_disk
        assert _numbers(page) == [1.7, 0.6, 0.6, 1.2]
        page.unroute(pattern)
        expect(page.locator("#cut-as-fixed")).to_be_enabled()
        page.locator("#cut-as-fixed").click()  # 存得進去了：同一個框再按一次就好
        _cut_done(page)
        expect(page.locator("#zone-panel-mode-fixed")).to_be_checked()
        assert "z3" in {zone.get("id") for zone in _saved(folder, "unsaved", "x0")}


def test_a_slanted_wall_cuts_upright_and_level(shared: tuple[str, Watched], folder: Path) -> None:
    """切角斜牆：直切左右各剩一條、橫切上下各剩一條，兩次的面積加起來都還是整面牆。"""
    with _cutting(shared, "slanted", "front_right") as page:
        expect(page.locator("#zone-head-title")).to_have_text("正在切 B 右前斜牆")
        total = page.evaluate(_AREAS, "front_right")
        for box in ((0.35, 0.0, 0.85, 2.8), (0.0, 1.0, 1.27, 1.8)):
            _drag(page, *box)
            four = _numbers(page)
            _land(page, 1)
            assert page.evaluate(_AREAS, "front_right") == pytest.approx(total, abs=1e-6)
            zones = _saved(folder, "slanted", "front_right")
            assert len(zones) == 3
            made, = [zone for zone in zones if not cast(str, zone["id"]).startswith("auto")]
            (u0, u1), (v0, v1) = cast(tuple[list[float], list[float]], (made["u_m"], made["v_m"]))
            assert [v0, u1 - u0, v1 - v0] == pytest.approx(four[1:], abs=2e-3)
            page.locator("#cut-undo-all").click()
            _cut_done(page)
        assert u1 - u0 == pytest.approx(0.9 * 2 ** 0.5, abs=1e-3)  # 差幾公釐到牆邊的那一條邊吸過去，整條橫著切


def test_both_sides_cut_together_and_say_why_when_the_other_side_cannot(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "pair") as page:
        tick, why = page.locator("#cut-mirror"), page.locator("#cut-mirror-why")
        expect(tick).to_be_checked()
        _drag(page, 0.9, 0.6, 1.2, 1.8)  # 壓在 A-1 上：另一邊壓到 A-2，兩邊一起切開
        expect(page.locator("#cut-note")).to_have_text("會把 A-1、A-2 切開。")
        expect(page.locator(".zone-held-twin")).to_be_visible()
        _land(page, 2)
        page.locator("#cut-finish").click()
        boxes = [page.evaluate(_BOX, zone.split("/")) for zone in _selected(page)]
        assert sorted(boxes) == [pytest.approx([0.9, 1.2, 0.6, 1.8]), pytest.approx([2.8, 3.1, 0.6, 1.8])]
    with _cutting(shared, "one-side", "y0") as page:  # 左牆：對面同一個位置是窗
        expect(page.locator(".zc-both label")).to_have_text("C 右牆也照樣切")
        _drag(page, 3.0, 1.0, 3.6, 1.6)
        expect(why).to_contain_text("另一邊不會跟著切")
        assert "窗" in why.inner_text()
        right = page.evaluate("() => JSON.stringify(zoneList('yL'))")
        _land(page, 1)
        assert page.evaluate("() => JSON.stringify(zoneList('yL'))") == right
        tick.uncheck()
        expect(why).to_be_hidden()
        assert page.evaluate("window.zoneSymmetry.isOn()") is False


def test_the_whole_wall_goes_back_to_one_and_the_door_stays(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "whole", "xL") as page:
        before, total = page.evaluate(_ZONES), page.evaluate(_AREAS, "xL")
        door = page.evaluate("() => JSON.stringify(zoneList('xL').find(zone => zone.id === 'door'))")
        page.locator("#cut-whole").click()
        _cut_done(page)
        expect(page.locator("#cut-undo")).to_be_enabled()
        wait_settled(page)
        zones = page.evaluate("() => zoneList('xL').map(zone => zone.id)")
        assert "door" in zones and "z1" not in zones and len(zones) == 4
        assert page.evaluate("() => JSON.stringify(zoneList('xL').find(zone => zone.id === 'door'))") == door
        assert page.evaluate("() => zoneFaceZones('xL').filter(item => item.opening).map(item => item.key)") == ["door"]
        assert page.evaluate(_AREAS, "xL") == pytest.approx(total, abs=1e-6)
        page.locator("#cut-undo").click()
        _cut_done(page)
        _title(page, START)
        assert page.evaluate(_ZONES) == before


def test_the_frame_stays_put_while_cutting(shared: tuple[str, Watched]) -> None:
    with _cutting(shared, "still") as page:
        overflow = "() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]"
        found = [page.evaluate(_RECTS)]
        assert page.evaluate(overflow) == [0, 0]
        assert page.evaluate("() => { const box = document.getElementById('elevation-panel'); return [box.scrollWidth - box.clientWidth, box.scrollHeight - box.clientHeight]; }") == [0, 0]
        _drag(page, 1.7, 0.6, 2.3, 1.8)
        _title(page, ASK)
        found.append(page.evaluate(_RECTS))
        _land(page, 1)
        found.append(page.evaluate(_RECTS))
        assert page.evaluate(overflow) == [0, 0]
        page.locator("#zone-3d-perspective").click()  # 沒有框：照常換看法，新切的那一塊選著
        expect(page.locator("#zone-3d")).to_be_visible()
        assert _selected(page) == ["x0/z3"]
        found.append(page.evaluate(_RECTS))
        assert found == [found[0]] * 4


def test_a_late_line_about_preparing_data_waits_until_the_cut_is_over(shared: tuple[str, Watched]) -> None:
    """切區前問的「開始前要不要先建計算資料」晚到：切區中頁底只寫「切完或取消後即可繼續」，離開才補上那一行。"""
    page, where, held = shared[1].page, "**/api/gradient/surrogate-reason", cast(list[Route], [])
    page.goto("about:blank")  # 前一題的頁面可能正要問：先離開，扣住的那一筆才確定是這一頁問的
    page.route(where, lambda route: held.append(route))
    try:
        with page.expect_request(where):
            _opened(shared, "late")
        page.locator("#zone-tab-cut").click()
        _title(page, START)
        with page.expect_response(where):
            held[0].fulfill(json={"state": "new", "line": "考卷自編：開始前要先建計算資料", "known": [], "unsure": [], "next": "建"})
        page.evaluate("() => new Promise(done => setTimeout(done))")  # 回覆收下、輪到畫的那一下過去
        expect(page.locator("#zone-surrogate")).to_have_count(0)
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-result #zone-surrogate")).to_contain_text("考卷自編：開始前要先建計算資料")
    finally:
        for route in held[1:]:
            route.abort()
        page.unroute(where)
