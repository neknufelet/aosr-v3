"""03 原地切區（#2112，整體版面重整第 4 棒）：拖完先問這一塊貼什麼，點一種才切下來；框還沒落定，按哪裡都不會弄丟。

跟舊的切區考卷（``test_gui_zone_cut_inplace_browser.py``、``test_gui_zone_cut_link_browser.py``）分開：那兩支每一題自己開一台伺服器、
房間是另一套，塞進去單檔會超過一分鐘。切不成、斜牆、兩邊一起切在 ``test_gui_zone_cut_refusals_browser.py``；兩支共用
``_zone_cut_flow_room``（一台伺服器、一個分頁、每題一間自編房）。框的算術與右欄那幾句是純函式，走 node，不開瀏覽器。"""
from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect

from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_cut_flow_room import (
    ASK, AREAS, BOX, HOLD, KINDS, NAMES, RECTS, START, ZONES, Shared, cut_requests, cutting, drag, land, numbers, saved, selected, served, title,
)
from tests.engine._zone_tally_room import Record
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_cut_link_browser import _cut_done

FLOW = Path(__file__).resolve().parents[2] / "src/aosr/gui/static/zone_cut_flow.js"


# ---- 純邏輯（node） ----
_NODE = """globalThis.window = globalThis; require(process.argv[1]); const flow = window.zoneCutFlow;
const jobs = JSON.parse(require('fs').readFileSync(0, 'utf8')); let n = 0;
console.log(JSON.stringify(jobs.map(([name, ...args]) => name === 'carve' ? flow.carve(...args, () => `new${++n}`) : flow[name](...args))));"""


def _flow(*jobs: Sequence[object]) -> list[Record]:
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
    hits: Record = {"doors": [], "split": [], "gone": []}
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


@pytest.fixture(scope="module")
def shared(folder: Path, browser: Browser) -> Iterator[Shared]:
    with served(folder, browser, ("kinds", "states", "typed", "held")) as found:
        yield found


def test_dropping_a_box_asks_first_and_one_click_cuts_selects_and_opens_that_kind(shared: Shared, folder: Path) -> None:
    """三種各點一次（同一間、由下往上三塊）：放開不切；點一種就切下、選中那一塊、面板停在那一種，也已經存進檔案。"""
    with cutting(shared, "kinds") as page:
        sent = cut_requests(page)
        for turn, kind in enumerate(KINDS):
            floor, zone, before = [0.0, 0.9, 1.8][turn], f"z{turn + 3}", page.evaluate(ZONES)
            if turn:
                page.locator("#zone-panel-cancel").click()
                page.locator("#zone-tab-cut").click()
            drag(page, 1.7, floor + 0.02, 2.3, floor + 0.6)
            title(page, ASK)
            assert page.locator(".zc-kinds button").all_inner_texts() == list(KINDS.values())
            box = numbers(page)
            assert box == [1.7, floor, 0.6, 0.6]
            assert len(sent) == turn and page.evaluate(ZONES) == before  # 放開不切
            page.locator(f"#cut-as-{kind}").click()
            _cut_done(page)
            expect(page.locator(f"#zone-panel-mode-{kind}")).to_be_checked()
            expect(page.locator("#zone-face-map")).to_be_visible()
            assert selected(page) == [f"x0/{zone}"] and len(sent) == turn + 1
            assert page.evaluate(BOX, ["x0", zone]) == pytest.approx([1.7, 2.3, floor, floor + 0.6])
            assert [item["u_m"] for item in saved(folder, "kinds", "x0") if item.get("id") == zone] == [pytest.approx([1.7, 2.3])]


def test_the_right_column_follows_the_box_until_done_selects_everything_cut(shared: Shared) -> None:
    with cutting(shared, "states") as page:
        corner, foot, before = page.locator("#zone-tab-cut"), page.locator("#zone-result"), page.evaluate(ZONES)

        def frozen(note: str) -> None:
            expect(page.locator("#zone-foot-head")).to_have_text("切完或取消後即可繼續")
            expect(foot).to_contain_text(note)
            assert page.locator("#zone-page-calc").is_disabled() and page.locator("#zone-page-search").is_disabled()

        title(page, START)
        expect(corner).to_have_text("取消切區")
        frozen("")
        assert "切區中" not in page.locator("#zone-page").inner_text()
        page.locator("#cut-demo").click()  # 示範：框自己長好，停在「這一塊貼什麼」，還沒切
        title(page, ASK)
        expect(corner).to_have_text("切好了")
        frozen("還有一個框沒切下來。")
        assert page.evaluate(ZONES) == before
        page.locator("#cut-clear").click()
        title(page, START)
        drag(page, 1.7, 0.6, 2.3, 1.2)
        land(page, 1)
        first = page.evaluate(ZONES)
        frozen("切好了")
        drag(page, 1.7, 1.6, 2.3, 2.2)
        land(page, 2)
        both = sorted(page.evaluate(NAMES, ["x0/z3", "x0/z4"]))
        title(page, f"切好 2 塊：{'、'.join(both)}")
        assert [page.locator("#cut-finish").inner_text(), page.locator("#cut-undo-all").inner_text()] == ["切好了，選貼什麼", "全部取消"]
        page.locator("#cut-undo").click()  # 只退一刀
        _cut_done(page)
        expect(page.locator("#cut-title")).to_have_text(re.compile("^切好 1 塊："))
        assert page.evaluate(ZONES) == first
        drag(page, 1.7, 1.6, 2.3, 2.2)
        title(page, ASK)
        corner.click()  # 還有框：先切下來再走，這次切的兩塊都選著
        _cut_done(page)
        expect(page.locator("#zone-panel")).to_be_visible()
        assert sorted(selected(page)) == ["x0/z3", "x0/z4"]
        expect(page.locator("#zone-tab-cut")).to_have_text("切區")


def test_numbers_cut_alone_and_a_box_over_other_zones_says_so_first(shared: Shared) -> None:
    with cutting(shared, "typed") as page:
        drag(page, 1.7, 0.6, 2.3, 1.4, drop=False)
        assert numbers(page) == [1.7, 0.6, 0.6, 0.8]
        assert page.locator(".zone-held-size").text_content() == "0.60 × 0.80"
        page.keyboard.press("Escape")  # 拖到一半：框收掉，還在切區
        page.mouse.up()
        title(page, START)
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
        assert page.evaluate(BOX, ["x0", "z3"]) == pytest.approx([1.75, 2.25, 0.5, 1.6])
        # 接著切開已經有材料的 A-1，再碰窗。
        note, total, before = page.locator("#cut-note"), page.evaluate(AREAS, "x0"), page.evaluate(BOX, ["x0", "z1"])
        drag(page, 0.8, 0.5, 1.2, 1.8)  # 下緣跟旁邊那一塊齊
        expect(note).to_have_text("會把 A-1 切開。")
        land(page, 2)
        assert page.evaluate(AREAS, "x0") == pytest.approx(total, abs=1e-6)  # 面積是伺服器回的，加起來還是整面牆
        assert page.evaluate(BOX, ["x0", "z1"]) != before and [0.8, 1.2, 0.5, 1.8] in page.evaluate("() => zoneFaceZones('x0').map(item => item.box.map(edge => Number(edge.toFixed(6))))")
        # 切開後每一塊都還是原本那一種（最佳化材料）。
        assert page.evaluate("() => zoneFaceZones('x0').filter(item => item.box[1] <= 1.5 && item.box[0] >= 0.45).every(item => item.shown === 'search')")
        page.locator("#zone-mini-plan [data-face=yL]").first.click()  # 右牆有窗
        sent = cut_requests(page)
        drag(page, 1.0, 1.0, 1.8, 1.8)
        expect(note).to_contain_text("（窗），挪開一點才切得下來。")
        for button in page.locator(".zc-kinds button, #cut-land").all():
            assert button.is_disabled()
        page.locator("#zone-tab-cut").click()
        title(page, ASK)
        assert sent == [] and numbers(page) == [1.0, 1.0, 0.8, 0.8]


def test_a_box_not_settled_survives_every_way_out_and_nothing_jumps(shared: Shared) -> None:
    with cutting(shared, "held") as page:
        overflow = "() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]"
        still = [page.evaluate(RECTS)]
        assert page.evaluate(overflow) == [0, 0]
        assert page.evaluate("() => { const box = document.getElementById('elevation-panel'); return [box.scrollWidth - box.clientWidth, box.scrollHeight - box.clientHeight]; }") == [0, 0]
        drag(page, 1.7, 0.6, 2.3, 1.8)
        title(page, ASK)
        still.append(page.evaluate(RECTS))
        url, box = page.url, numbers(page)
        doors = (".app-steps a >> nth=0", ".app-steps a >> nth=1", ".app-steps a >> nth=2", ".app-steps a >> nth=3", "#scheme-menu-button", ".app-more a",
                 "#zone-3d-perspective", "#zone-tab-flat", "#zone-mini-plan [data-face=yL] >> nth=0", "#zone-page-close")
        for door in doors:
            page.evaluate("document.getElementById('cut-why').textContent = ''")
            page.locator(door).click()
            expect(page.locator("#cut-why")).to_have_text(HOLD)
            assert (page.url, numbers(page)) == (url, box), door
            expect(page.locator(".zone-held-box")).to_be_visible()
            expect(page.locator("#zone-head-title")).to_have_text("正在切 A 前牆")
        assert page.locator("#scheme-menu").is_hidden()
        page.keyboard.press("Escape")  # 只清掉框，還在切區
        title(page, START)
        expect(page.locator(".zone-held-box")).to_have_count(0)
        drag(page, 1.7, 0.6, 2.3, 1.8)
        land(page, 1)
        still.append(page.evaluate(RECTS))
        assert page.evaluate(overflow) == [0, 0]
        page.locator("#zone-3d-perspective").click()  # 沒有框：照常換看法，新切的那一塊選著
        expect(page.locator("#zone-3d")).to_be_visible()
        assert selected(page) == ["x0/z3"]
        still.append(page.evaluate(RECTS))
        assert still == [still[0]] * 4
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-tab-cut").click()
        page.locator("#zone-mini-plan [data-face=yL]").first.click()  # 沒有框就照常換切那一面
        expect(page.locator("#zone-head-title")).to_have_text("正在切 C 右牆")
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-head-title")).to_have_text("C 右牆")
