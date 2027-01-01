"""03 原地切區兩支考卷（``test_gui_zone_cut_flow_browser.py``、``test_gui_zone_cut_refusals_browser.py``，#2112）共用的底座：
區數最少的考卷自編房、一台伺服器一個分頁、開頁進切區、拖框、送一刀。"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_tally_room import SEARCH, Case, Record, eight_faces
from tests.engine.test_gui_browser import Watched, _open, _serve
from tests.engine.test_gui_zone_cut_link_browser import _cut_done

Shared = tuple[str, Watched]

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
START = "在虛線初始區上拖出一個框，放開後就能直接選材料"
ASK = "這一塊用哪種材料？"
HOLD = "先選這一塊的材料，或清掉框。"
BOOTED = "() => document.body.dataset.inputStart !== 'loading'"
AT = """([a, b]) => { const frame = document.getElementById('elevation-frame').getBoundingClientRect(),
    [width, height] = elevationGeometry.wallSize(document.getElementById('elevation-svg').dataset.wall);
    return [frame.left + a / width * frame.width, frame.bottom - b / height * frame.height]; }"""
ZONES = "() => JSON.stringify([scheme.scene.surface_zones_by_wall, scheme.scene.plan?.corner_zones ?? null, zoneDesign?.zones ?? null])"
BOX = "([wall, id]) => { const zone = zoneList(wall).find(item => item.id === id); return zone ? [...zone.u_m, ...zone.v_m] : null; }"
AREAS = "wall => Object.values(zoneLimits.areas[wall]).reduce((sum, value) => sum + value, 0)"
NAMES = "ids => ids.map(id => { const [wall, key] = id.split('/'); return zoneLabels(wall).get(key).numberText; })"
RECTS = """() => Object.fromEntries(['zone-head', 'zone-keys', 'zone-side', 'zone-mini-plan', 'zone-result', 'zone-page-calc', 'zone-page-search', 'zone-tab-cut']
    .map(id => { const box = document.getElementById(id).getBoundingClientRect(); return [id, [box.x, box.y, box.width, box.height]]; }))"""


def small_room() -> Case:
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


@contextmanager
def served(folder: Path, browser: Browser, rooms: tuple[str, ...], mirrored: tuple[str, ...] = ()) -> Iterator[Shared]:
    """同一間房換名字寫進資料夾（材料庫寫一次就夠），開一台伺服器、一個分頁。mirrored：左右對稱照網頁預設（開著）的那幾間。"""
    case = small_room()
    case.named(rooms[0]).write(folder)
    for name in (*rooms[1:], *mirrored):
        named = case.named(name)
        scheme, design = Scheme.model_validate(named.document), named.design()
        (folder / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
        if name in mirrored:
            design.pop("left_right_symmetry")
        write_design(folder, DesignSettings.model_validate(design), scheme)
    with _serve(folder) as base, _open(browser, "about:blank") as watched:
        yield base, watched


def opened(shared: Shared, name: str) -> Page:
    base, watched = shared
    page = watched.page
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto(f"{base}/?step=03&scheme={name}")
    page.wait_for_function(BOOTED)
    wait_settled(page)
    watched.console_errors.clear()
    watched.page_errors.clear()
    return page


@contextmanager
def cutting(shared: Shared, name: str, wall: str = "x0", *, wanted_errors: str = "") -> Iterator[Page]:
    """打開一間房、按「切區」、換到要切的那一面。wanted_errors：這一題自己造的主控台錯誤（狀態碼），別的一條都不准有。"""
    watched = shared[1]
    page = opened(shared, name)
    page.locator("#zone-tab-cut").click()
    # 先便宜地核一次標題：舊程式在這裡寫的是「切區中」，馬上就紅，不等到逾時。
    assert "正在切 A 前牆" in page.locator("#zone-head").inner_text()
    if wall != "x0":
        page.locator(f"#zone-mini-plan [data-face={wall}]").first.click()
        expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", wall)
    yield page
    assert watched.page_errors == []
    assert [text for text in watched.console_errors if not wanted_errors or wanted_errors not in text] == []


def drag(page: Page, a0: float, b0: float, a1: float, b1: float, *, drop: bool = True) -> None:
    start, end = page.evaluate(AT, [a0, b0]), page.evaluate(AT, [a1, b1])
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=2)
    page.mouse.move(*end, steps=2)
    if drop:
        page.mouse.up()


def title(page: Page, words: str) -> None:
    expect(page.locator("#cut-title")).to_have_text(words)


def numbers(page: Page) -> list[float]:
    return [float(page.locator(f"#cut-{field}").input_value()) for field in ("left", "floor", "width", "height")]


def land(page: Page, landed: int) -> None:
    page.locator("#cut-land").click()
    _cut_done(page)
    expect(page.locator("#cut-title")).to_have_text(re.compile(f"^切好 {landed} 塊："))
    wait_settled(page)


def selected(page: Page) -> list[str]:
    return cast(str, page.locator("#zone-panel").get_attribute("data-zones")).split()


def cut_requests(page: Page) -> list[str]:
    sent: list[str] = []
    page.on("request", lambda request: sent.append(request.url) if request.url.endswith("-cut") else None)
    return sent


def saved(folder: Path, name: str, wall: str) -> list[Record]:
    scene = json.loads((folder / "schemes" / f"{name}.json").read_text(encoding="utf-8"))["scene"]
    return cast(list[Record], scene["surface_zones_by_wall"].get(wall) or scene["plan"]["corner_zones"][wall])
