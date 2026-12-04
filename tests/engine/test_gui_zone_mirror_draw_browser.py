"""#1270 左右對稱畫框：真瀏覽器拖曳、選區、存檔；房間取自 zone-naming-sample。"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response, Route, expect

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from aosr.gui.zone_symmetry import Frame, ZoneFrame, symmetry_axis
from aosr.reporting.scheme import Scheme
from tests.engine._zone_material_steps import open_groups
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import press_save, reveal, wait_autosaved
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _cut_by, _drag, _open_scheme, _ready_pixel, _write, _zones
from tests.engine.test_gui_zone_symmetry_browser import _settled
from tests.engine._input_step import in_step

NAME = "zone-naming-sample"
FRONT = "yL"
W, H = 5.2, 3.15
START, END = (0.55, 0.02), (1.35, 1.8)
FIRST = CutBox(id="z1", u_m=(0.55, 1.35), v_m=(0, 1.8))
SECOND = CutBox(id="z2", u_m=(3.55, 4.35), v_m=(0, 1.8))
OTHER = CutBox(id="stay", u_m=(2.0, 2.8), v_m=(2.2, H))
BLOCK = CutBox(id="block", u_m=(3.9, 4.85), v_m=(0, 2.1))
Rect = dict[str, object]

# 錄法（#1270 驗收時在本機重跑過、三組逐字對上）：取 fe5b6bf9 的產品與考卷，從分區頁關閉對稱、存檔重開，照這一題畫、搬、刪三次，
# 原始請求與回覆各取 SHA-256。主線那時沒有鏡像，等同關著。
OFF_DIGESTS = [
    ("068c882e4a5855c5be8920c140d8accafec87b5363c82b33bd5b21af9dc43ef4",
     "be05d91968b98338f1b8afb08f7dc82326651f7f455bed5415a527ef39eaf8d1"),
    ("b0e9f571535e50cd45647b206fd2c244aa3f8cc50bb9db2a45a9528ca4fe185b",
     "beaa9567574f0790c7f80da30aaff6d4758fce4b9921f7151cb40f6f0a009879"),
    ("701ef7e85c5521ad621affdf7cea6bf01dd1cd72825458b87c7f65789b4f2142",
     "f770b00bd34ed3503e9b9116b9e7a388e955243c8e51e882596995c0b7aaa824"),
]


@contextmanager
def _room(tmp_path: Path, browser: Browser, boxes: tuple[CutBox, ...] = (), *, centred: bool = False,
          wall: WallName = "yL", opposite: tuple[CutBox, ...] = (), search_floor: bool = False) -> Iterator[Page]:
    doc = deepcopy(ZONE_NAMING_SCHEME)
    scene = cast(Rect, doc["scene"])
    walls = cast(dict[str, list[Rect]], scene["surface_zones_by_wall"])
    for face in walls:
        walls[face] = [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0}}]
    walls["floor"] = cast(list[Rect], cut_wall(doc, "floor", (OTHER,))["zones"])
    walls["yL"] = cast(list[Rect], cut_wall(doc, "yL", boxes)["zones"])
    if opposite:
        walls["xL"] = cast(list[Rect], cut_wall(doc, "xL", opposite)["zones"])
    if centred:
        speakers = cast(dict[str, dict[str, float]], doc["speakers"])
        speakers["right"]["x"] = 4.1
        for point in cast(dict[str, list[Rect]], doc["receiver_set"])["points"]:
            cast(list[float], point["position_m"])[0] += 0.15
    _write(tmp_path, doc)
    if search_floor:
        (tmp_path / "designs").mkdir(exist_ok=True)
        design = DesignSettings.model_validate({"scheme_id": NAME, "schema_version": "aosr.zone_design.v1",
                                                "zones": {"floor": {"stay": {"mode": "search", "allowed": ["glass_wool_48k", "none"]}}}})
        write_design(tmp_path, design, Scheme.model_validate(doc))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        in_step(page, f"#elevation-wall-{wall}").click()
        _settled(page)
        yield page
        assert not watched.page_errors


def _drawn(page: Page, wall: str = FRONT) -> dict[str, Rect]:
    return {str(z["id"]): z for z in _zones(page, wall) if z["area"] == "rectangle" and not str(z["id"]).startswith("auto")}


def _rect(page: Page, selector: str) -> list[float]:
    return cast(list[float], page.locator(selector).evaluate("r => ['x','y','width','height'].map(k => r[k].baseVal.value)"))


def _shot(page: Page, folder: Path, name: str) -> None:
    in_step(page, "#elevation-panel").screenshot(path=folder / f"{name}.png")


def _optimize(page: Page) -> None:
    in_step(page, "#zone-page-open").click()
    _settled(page)
    page.locator("#zone-map [data-wall=yL][data-zone=z1] .zv-fill").click()
    page.locator("#zone-panel-mode-search").check()
    page.locator("#zone-panel-apply").click()
    _settled(page)
    pairing = page.evaluate("zoneLimits.symmetry")
    assert {frozenset(p.values()) for p in pairing["pairs"]} >= {frozenset(("yL@z1", "yL@z2"))}
    assert not any({"yL@z1", "yL@z2"}.intersection((row["first"], row["second"])) for row in pairing["missed"])


def test_front_preview_and_search_pair(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        preview: list[float] = []

        def during() -> None:
            assert page.locator(".mirror-preview rect").count() == 1
            preview.extend(_rect(page, ".mirror-preview rect"))
            page.screenshot(path=tmp_path / "front-preview.png")

        _drag(page, W, H, START, END, during=during)
        _settled(page)
        first, second = (_drawn(page)[key] for key in ("z1", "z2"))
        _matches_mirror(page, FRONT, first, second)
        assert _rect(page, "#elevation [data-zone-id=z2] > rect") == pytest.approx(preview, rel=0, abs=1e-9)
        expect(page.locator(".mirror-link text")).to_have_text("左右對稱")
        partner = page.evaluate("zoneCalled('yL', 'z2')")
        expect(page.locator(".elevation-pair-status")).to_have_text(f"位置和{partner}左右對稱")
        _shot(page, tmp_path, "front-pair")
        _optimize(page)


def test_move_resize_delete_preserve_other(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND, OTHER)) as page:
        original = _drawn(page)
        _drag(page, W, H, (0.9, 0.75), (1.1, 0.75))
        moved = _drawn(page)
        assert moved["z2"]["u_m"] == pytest.approx([x - 0.2 for x in SECOND.u_m])
        assert moved["z1"]["u_m"] == pytest.approx([x + 0.2 for x in FIRST.u_m])
        in_step(page, "#elevation-width").fill("1.05")
        _cut_by(page, "press:Enter")
        adjusted = _drawn(page)
        assert adjusted["z2"]["u_m"] == pytest.approx([3.1, 4.15])
        assert adjusted["stay"] == moved["stay"] == original["stay"]
        labels = page.evaluate("""['z1','z2'].map(k=>zoneLabels('yL').get(k)).map(l=>l.numberText+'（'+l.name+'）')""")
        _cut_by(page, "#elevation-delete")
        expect(in_step(page, "#elevation-note.ok")).to_have_text(f"刪掉 {labels[0]}，{labels[1]} 因為左右對稱一起刪了")
        assert _drawn(page) == {"stay": original["stay"]}
        _shot(page, tmp_path, "deleted-pair")


def test_blocked_then_repair(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (BLOCK, OTHER)) as page:
        before = _drawn(page)
        _drag(page, W, H, START, END)
        _settled(page)
        found = _drawn(page)
        assert set(found) == {"z1", *before} and all(found[k] == v for k, v in before.items())
        label = page.evaluate("zoneCalled('yL', 'block')")
        expect(in_step(page, "#elevation-note")).to_contain_text(label)
        _cut_by(page, "#elevation-complete")
        _shot(page, tmp_path, "blocked")
        in_step(page, "#elevation [data-zone-id=block] > rect").click()
        in_step(page, "#elevation-height").fill("0.6")
        _cut_by(page, "press:Enter")
        in_step(page, "#elevation-bottom").fill("2.3")
        _cut_by(page, "press:Enter")
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-complete").scroll_into_view_if_needed()
        top = in_step(page, "#elevation-note").evaluate("e=>e.getBoundingClientRect().top")
        _cut_by(page, "#elevation-complete")
        _settled(page)
        label = page.evaluate("() => { const l = zoneLabels('yL').get('z2'); return l.numberText+'（'+l.name+'）'; }")
        assert in_step(page, "#elevation-note").evaluate("e=>e.getBoundingClientRect().top") == pytest.approx(top, abs=1)
        expect(in_step(page, "#elevation-note.ok")).to_have_text(f"補好了：{label}")
        _shot(page, tmp_path, "completed-pair")
        assert _drawn(page)["z2"]["u_m"] == pytest.approx(SECOND.u_m)


def test_outside_mirror(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        _drag(page, W, H, (4.4, 0.02), (5.19, 1.8))
        assert set(_drawn(page)) == {"z1"}
        expect(in_step(page, "#elevation-note")).to_contain_text("超出牆")


@pytest.mark.parametrize("centred", [True, False])
def test_side_walls(tmp_path: Path, browser: Browser, centred: bool) -> None:
    with _room(tmp_path, browser, centred=centred, wall="x0") as page:
        before = _zones(page, "xL")
        def preview() -> None:
            expect(page.locator(".mirror-preview")).to_have_count(0)
            if centred:
                expect(in_step(page, "#elevation-note")).to_have_text("放開後，右牆同一個位置跟著出現")
                # 滑鼠還按著時不能為了截圖捲頁，否則放開的位置會改變。
                clip = in_step(page, "#elevation-panel").evaluate("""e => {const r = e.getBoundingClientRect();
                    return {x: r.x + scrollX, y: r.y + scrollY, width: r.width, height: r.height};}""")
                page.screenshot(path=tmp_path / "opposite-preview.png", full_page=True, clip=clip)

        _drag(page, 5.5, H, START, END, during=preview)
        if centred:
            assert _drawn(page, "xL") == _drawn(page, "x0")
            assert _drawn(page, "x0")["z1"]["v_m"] == pytest.approx(FIRST.v_m)
            _shot(page, tmp_path, "left-wall")
            in_step(page, "#elevation-wall-xL").click()
            _shot(page, tmp_path, "right-wall")
        else:
            assert _zones(page, "xL") == before
            expect(in_step(page, "#elevation-complete")).to_have_count(0)
            expect(in_step(page, "#elevation-axis-words")).to_contain_text("離左牆 2.45 公尺；不在正中")
            expect(in_step(page, "#elevation-banner")).to_have_text("左牆切成 4 區，右牆仍是整面")
            _shot(page, tmp_path, "side-axis-offset")


def test_switch_save_and_single_wall_contract(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (OTHER,)) as page:
        assert set(_drawn(page)) == {"stay"}
        assert in_step(page, "#elevation-symmetry-off").count() == 1
        in_step(page, "#elevation-symmetry-off").click()
        in_step(page, "#zone-page-open").click()
        expect(page.locator("#zone-symmetry-off")).to_have_attribute("aria-pressed", "true")
        wait_autosaved(page)
        page.locator("#zone-page-close").click()
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{NAME}") and r.request.method == "PUT") as response:
            press_save(page)
        assert response.value.ok
        assert "zone_design" in cast(dict[str, object], response.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        page.reload(wait_until="networkidle")
        _open_scheme(page, NAME)
        in_step(page, "#elevation-wall-yL").click()
        expect(in_step(page, "#elevation-symmetry-off")).to_have_attribute("aria-pressed", "true")
        original = _drawn(page)
        calls: list[tuple[dict[str, object], dict[str, object]]] = []
        digests: list[tuple[str, str]] = []

        def record(response: Response) -> None:
            if response.url.endswith("/api/zone-cut"):
                body = response.request.post_data_json
                assert isinstance(body, dict)
                calls.append((body, response.json()))
                raw = response.request.post_data_buffer
                assert raw is not None
                digests.append((sha256(raw).hexdigest(), sha256(response.body()).hexdigest()))

        page.on("response", record)
        _drag(page, W, H, START, END)
        _drag(page, W, H, (0.9, 0.75), (1.1, 0.75))
        _cut_by(page, "#elevation-delete")
        assert digests == OFF_DIGESTS
        assert len(calls) == 3 and _drawn(page) == original
        for request, reply in calls:
            assert set(request) == {"scheme", "wall", "boxes"} and request["wall"] == FRONT
            boxes = [CutBox.model_validate(b) for b in cast(list[Rect], request["boxes"])]
            assert reply == cut_wall(cast(Rect, request["scheme"]), "yL", boxes)


def test_overview_select_and_drop_pair(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#zone-page-open").click()
        _settled(page)
        first = page.locator("#zone-map [data-wall=yL][data-zone=z1] .zv-fill")
        first.click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z1 yL/z2")
        expect(page.locator("#zone-panel h2")).to_contain_text("跟著選")
        page.locator("#zone-panel-zones summary").click()
        page.screenshot(path=tmp_path / "overview-selection.png")
        page.locator("#zone-panel-drop-yL-z2").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        first.click()
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        _settled(page)
        assert page.evaluate("['z1','z2'].map(k=>zoneSetting('yL',k).mode)") == ["search", "search"]


@pytest.mark.parametrize("send", [False, True], ids=["save", "send-to-search"])
def test_delayed_cut_then_save(tmp_path: Path, browser: Browser, send: bool) -> None:
    with _room(tmp_path, browser, centred=True, wall="x0", search_floor=send) as page:
        pending: list[Route] = []
        page.route("**/api/zone-cut", lambda route: pending.append(route))
        pixel = _ready_pixel(page, 5.5, H)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END))
        with page.expect_request("**/api/zone-cut"):
            page.mouse.up()
        assert page.evaluate("inputBusy && document.querySelector('main').inert")
        assert not _drawn(page, "x0") and not _drawn(page, "xL")
        for button, note, refused in (("#calculate", "messages", "沒有開算"), (f'[data-scheme="{NAME}"] .home-open', "open-note", "沒有打開"),
                                      ("#new-scheme-go", "new-scheme-note", "沒有開新的")):
            page.locator(button).dispatch_event("click")
            expect(page.locator(f"#{note}")).to_contain_text(refused)
        if send:
            in_step(page, "#zone-to-search").dispatch_event("click")
        else:
            press_save(page)
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{NAME}") and r.request.method == "PUT", timeout=5000):
            pending[0].continue_()
        if send:
            page.wait_for_url(f"**/gradient?scheme={NAME}")
        stored = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text())
        Scheme.model_validate(stored)
        walls = stored["scene"]["surface_zones_by_wall"]
        assert walls["x0"] == walls["xL"] and walls["x0"][0]["area"] == "rectangle"


def test_corner_drag_resizes_both(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        handle = page.locator(".mirror-resize")
        assert handle.count() == 1
        pixel = _ready_pixel(page, W, H)
        handle.hover()
        page.mouse.down()
        page.mouse.move(*pixel((1.6, 2.0)))
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()
        _settled(page)
        zones = _drawn(page)
        assert zones["z1"]["u_m"] == pytest.approx([0.55, 1.6])
        assert zones["z2"]["u_m"] == pytest.approx([3.3, 4.35])
        assert zones["z1"]["v_m"] == zones["z2"]["v_m"] == [0, 2.0]


@pytest.mark.parametrize(("start", "end", "reason"), [
    ((1.9, 0.02), (3.0, 1.8), ""),
    ((1.9, 0.02), (2.75, 1.8), "跨在對稱軸上但沒有置中"),
    ((2.8, 0.02), (4.8, 1.8), "窄條"),
])
def test_centre_crossing_and_thin_remainder(tmp_path: Path, browser: Browser, start: tuple[float, float],
                                             end: tuple[float, float], reason: str) -> None:
    with _room(tmp_path, browser) as page:
        _drag(page, W, H, start, end)
        _settled(page)
        assert set(_drawn(page)) == {"z1"}
        line = in_step(page, "#elevation-note")
        if reason:
            expect(line).to_contain_text(reason)
            if reason == "跨在對稱軸上但沒有置中":
                # #1274：跨在軸上沒置中，補畫一樣放不下：不出「補畫另一邊」，改寫放不下的原因。
                expect(in_step(page, "#elevation-complete")).to_have_count(0)
                expect(page.get_by_text("這一塊沒有另一邊：跨在對稱軸上但沒有置中")).to_be_visible()
            else:
                expect(in_step(page, "#elevation-complete")).to_be_visible()
        else:
            expect(page.locator(".mirror-axis text")).to_have_text("鏡子：兩支喇叭的中線")
            expect(line).not_to_contain_text("另一邊沒有跟著畫")
            expect(in_step(page, "#elevation-complete")).to_have_count(0)


def test_axis_unavailable_and_existing_boxes_stay_in_place(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        original = _drawn(page)
        reveal(page, "#receiver-main-x").fill("2.8")
        page.locator("#receiver-main-x").press("Tab")
        _settled(page)
        expect(in_step(page, "#elevation-axis-words")).to_contain_text("主位不在兩支喇叭中間")
        assert not page.locator(".mirror-axis").count()
        assert _drawn(page) == original

        def without_preview() -> None:
            assert not page.locator(".mirror-preview").count()

        _drag(page, W, H, (1.8, 2.1), (2.7, 2.8), during=without_preview)
        expect(in_step(page, "#elevation-note")).to_contain_text("定不出對稱軸")
        expect(in_step(page, "#elevation-complete")).to_have_count(0)
        expect(in_step(page, "#elevation-selected")).to_contain_text("定不出對稱軸")
        assert page.evaluate("zoneLimits.symmetry.partners") == {}
        assert set(_drawn(page)) == {"z1", "z2", "z3"}


def test_blocked_side_wall_keeps_every_fill_and_material(tmp_path: Path, browser: Browser) -> None:
    obstacle = CutBox(id="block", u_m=(0.8, 1.6), v_m=(0.5, 1.5))
    with _room(tmp_path, browser, centred=True, wall="x0", opposite=(obstacle, OTHER)) as page:
        old = {wall: _zones(page, wall) for wall in ("xL", "floor", "ceiling", "y0", "yL")}
        _drag(page, 5.5, H, START, END)
        assert set(_drawn(page, "x0")) == {"z1"}
        assert all(_zones(page, wall) == zones for wall, zones in old.items())
        expect(in_step(page, "#elevation-note")).to_contain_text(page.evaluate("zoneCalled('xL','block')"))
        _cut_by(page, "#elevation-complete")
        assert all(_zones(page, wall) == zones for wall, zones in old.items())


def _matches_mirror(page: Page, wall: str, first: Rect, second: Rect) -> None:
    scheme = Scheme.model_validate(page.evaluate("scheme"))
    axis = symmetry_axis(scheme)
    assert not isinstance(axis, str)
    box = CutBox.model_validate({k: first[k] for k in ("id", "u_m", "v_m")})
    target, u, v = Frame(scheme, axis).mirrored(ZoneFrame(box.id, wall, box.u_m, box.v_m))
    assert target == wall
    assert second["u_m"] == pytest.approx(u, abs=1e-9, rel=0)
    assert second["v_m"] == pytest.approx(v, abs=1e-9, rel=0)


@pytest.mark.parametrize(("wall", "height"), [("ceiling", 5.5), ("y0", H)])
def test_other_face_preview_matches_server(tmp_path: Path, browser: Browser, wall: WallName, height: float) -> None:
    with _room(tmp_path, browser, wall=wall) as page:
        preview: list[float] = []
        _drag(page, W, height, START, END, during=lambda: preview.extend(_rect(page, ".mirror-preview rect")))
        zones = _drawn(page, wall)
        _matches_mirror(page, wall, zones["z1"], zones["z2"])
        assert _rect(page, "#elevation [data-zone-id=z2] > rect") == pytest.approx(preview, rel=0, abs=1e-9)


@pytest.mark.parametrize("method", ["move", "number", "corner"])
def test_centring_keeps_the_previous_partner(tmp_path: Path, browser: Browser, method: str) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        old = _drawn(page)
        if method == "move":
            _drag(page, W, H, (0.9, 0.75), (2.4, 0.75))
        else:
            in_step(page, "#elevation [data-zone-id=z1] > rect").click()
            if method == "number":
                in_step(page, "#elevation-left").fill("2.05")
                _cut_by(page, "press:Enter")
            else:
                pixel = _ready_pixel(page, W, H)
                page.locator(".mirror-resize").hover()
                page.mouse.down()
                page.mouse.move(*pixel((4.35, 1.8)))
                with page.expect_response("**/api/zone-cut"):
                    page.mouse.up()
                _settled(page)
                assert _drawn(page) == old
                expect(in_step(page, "#elevation-note")).to_contain_text("重疊")
                return
        zones = _drawn(page)
        assert zones.get("z2") == old["z2"]
        assert zones["z1"]["u_m"] == pytest.approx((2.05, 2.85))
        names = page.evaluate("['z1','z2'].map(k=>zoneLabels('yL').get(k).numberText)")
        expect(in_step(page, "#elevation-note")).to_contain_text(
            f"{names[0]} 現在跨在對稱軸正中，{names[1]} 不再跟著它；要的話自己刪 {names[1]}")
        if method == "move":
            _shot(page, tmp_path, "centred-kept")


@pytest.mark.parametrize("condition", ["side", "axis", "scheme"])
def test_unpaired_edit_stays_green(tmp_path: Path, browser: Browser, condition: str) -> None:
    with _room(tmp_path, browser, (FIRST,)) as page:
        reveal(page, "#receiver-main-x")  # #1265 起座標收在第 1 段「座標輸入」摺疊裡，點框之前先打開
        if condition == "side":
            in_step(page, "#elevation-wall-x0").click()
            _drag(page, 5.5, H, START, END)
        else:
            in_step(page, "#elevation [data-zone-id=z1] > rect").click()
            if condition == "axis":
                reveal(page, "#receiver-main-x").fill("2.8")
                page.locator("#receiver-main-x").press("Tab")
                _settled(page)
            else:
                page.evaluate("scheme.purpose = ''")
        in_step(page, "#elevation-height").fill("1.1")
        _cut_by(page, "press:Enter")
        if condition == "side":
            expect(in_step(page, "#elevation-banner.ok")).to_have_text("左牆切成 4 區，右牆仍是整面")
            expect(in_step(page, "#elevation-note")).to_be_empty()
        else:
            expect(in_step(page, "#elevation-note.ok")).to_contain_text("切成")
        _cut_by(page, "#elevation-delete")
        expect(in_step(page, "#elevation-note.ok")).to_contain_text("回到整面一區")


def test_crossing_mirror_outside_still_cuts_the_source(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        _drag(page, W, H, (1.5, 0.02), (5.19, 1.8))
        assert set(_drawn(page)) == {"z1"}
        expect(in_step(page, "#elevation-note")).to_contain_text("跨在對稱軸上但沒有置中")


def test_existing_exact_mirror_completes_pair_quietly(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (SECOND,)) as page:
        old = _drawn(page)
        _drag(page, W, H, START, END)
        _settled(page)
        assert _drawn(page)["z2"] == old["z2"] and set(_drawn(page)) == {"z1", "z2"}
        assert page.evaluate("zoneLimits.symmetry.partners['yL@z1']") == "yL@z2"
        expect(in_step(page, "#elevation-note.ok")).to_contain_text("切成")


@pytest.mark.parametrize("centred", [True, False])
def test_input_axis_words_and_switch(tmp_path: Path, browser: Browser, centred: bool) -> None:
    with _room(tmp_path, browser, (FIRST,), centred=centred) as page:
        distance = "2.60" if centred else "2.45"
        where = "" if centred else "；不在正中"  # #1265 說明字瘦身：在正中不多講
        expect(in_step(page, "#elevation-axis-words")).to_have_text(f"鏡子：喇叭中線，離左牆 {distance} 公尺{where}")
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        expect(in_step(page, "#elevation-selected")).to_contain_text("這一塊沒有另一邊")
        expect(in_step(page, "#elevation-complete")).to_be_visible()


def test_toggle_only_edits_design_and_shows_both_states(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        page.evaluate("runEdited = false")
        on, off = (in_step(page, f"#elevation-symmetry-{v}") for v in ("on", "off"))
        for pressed, released in ((on, off), (off, on)):
            pressed.click()
            _settled(page)
            expect(pressed).to_have_attribute("aria-pressed", "true")
            expect(released).to_have_attribute("aria-pressed", "false")
            # 深灰（#1342 定稿）：按下的那顆白底深字、左上留一個沒填滿的三角（漸層畫的），沒按的透出切換鈕的底。
            expect(pressed).to_have_css("color", "rgb(47, 49, 53)")  # 色票 --bg
            expect(released).to_have_css("background-color", "rgba(0, 0, 0, 0)")
            expect(pressed).to_have_css("background-image", re.compile(r"linear-gradient\(135deg, rgb\(74, 77, 83\) 0px, rgb\(74, 77, 83\) 8.5px, rgb\(228, 229, 231\) 8.5px"))
        assert not page.evaluate("runEdited")
        in_step(page, "#zone-page-open").click()
        wait_autosaved(page)


def test_positions_off_leave_the_limits_verdict_alone(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#elevation-symmetry-off").click()
        _settled(page)
        # 單元 6 起改了就自動檢查，每一次平面圖檢查都重問限制（#1265 單元 6 第二趟審查第 1 條），所以不再比世代號；
        # 對稱關著時座標跟鏡子無關，要守的是限制的判決與頂條那一句都不因改座標而變。
        verdict = "JSON.stringify([zoneLimits.status, zoneLimits.zones, zoneLimits.refusals])"
        before = page.evaluate(verdict)
        sentence = page.locator("#check-state").text_content()
        for field in ("speaker-left-x", "receiver-main-x"):
            reveal(page, f"#{field}").fill("2.8")
            page.locator(f"#{field}").press("Tab")
            _settled(page)
            assert page.evaluate(verdict) == before
            expect(page.locator("#check-state")).to_have_text(sentence or "")
        in_step(page, "#zone-page-open").click()
        wait_autosaved(page)


def test_opposite_legacy_id_preserves_destination(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, wall="x0", centred=True, opposite=(OTHER,)) as page:
        page.evaluate("scheme.scene.surface_zones_by_wall.xL.find(z=>z.id==='stay').id = 's'.repeat(65)")
        before = _zones(page, "xL")
        _drag(page, 5.5, H, START, END)
        assert set(_drawn(page, "x0")) == {"z1"} and _zones(page, "xL") == before
        expect(in_step(page, "#elevation-note")).to_contain_text("代號")


def test_special_edit_selects_its_group_when_off(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#elevation-symmetry-off").click()
        in_step(page, "#zone-page-open").click()
        open_groups(page)
        _settled(page)
        page.locator("#zone-map [data-wall=yL][data-zone=z1] .zv-fill").click()
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        _settled(page)
        page.locator("#zone-special-edit-0").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z1")


def test_existing_partner_on_protected_wall_needs_no_cut_there(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, wall="x0", centred=True, opposite=(FIRST,)) as page:
        box = FIRST.model_dump(mode="json")
        response = page.request.post(page.url.split("?")[0] + "api/zone-cut", data={
            "scheme": page.evaluate("scheme"), "wall": "x0", "boxes": [box],
            "mirror": {"before": None, "after": box, "protected_walls": ["xL"]}})
        assert response.ok, response.text()
        reply = response.json()
        assert set(reply["walls"]) == {"x0"} and reply["message"] == ""
