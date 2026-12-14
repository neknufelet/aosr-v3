"""真瀏覽器考立面圖（#1091）：站在房間裡看那一面（鏡像對不對用喇叭左右考，不只考自己的翻轉表）、
拖曳畫框貼到不在格點上的牆邊、補滿、存檔再開、改數字、刪框回整面；補出窄條時標紅不換方案；
房間改矮後兩面都對不上，一面一面清還是做得到；畫好的框按住拖著整塊搬（#1168）。房間一律用 109 號房的長寬高。"""
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.physics.zone_fill import Box, fill_wall
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import open_scheme, reveal, set_room, wait_settled
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import ASSEMBLY, NEW, ROOM_109, room109_document, room109_quarters
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_setup_browser import _save_readback
from tests.engine._input_step import in_step, show_step

LX, LY, LZ = ROOM_109["Lx"], ROOM_109["Ly"], ROOM_109["Lz"]


def _write(tmp_path: Path, document: dict[str, object]) -> None:
    (tmp_path / "schemes").mkdir(exist_ok=True)
    name = cast(str, document["scheme_id"])
    (tmp_path / "schemes" / f"{name}.json").write_text(Scheme.model_validate(document).model_dump_json())


def _open_scheme(page: Page, name: str, *, checks_held: bool = False) -> None:
    """打開那一份，等到頁面靜下來才回來（_input_page_steps 的 SETTLED：打開後的限制檢查回來會重畫立面圖與分區頁；
    11-27 雲端在重畫途中量喇叭記號、底列按鈕，量到已拆掉的舊元素、回 None）。
    checks_held：呼叫的人攔著 /api/plan 或 /api/zone-limits（考檢查還在路上的樣子），檢查回不來，只等整頁沒鎖、忙碌旗落下。"""
    open_scheme(page, name)
    page.wait_for_function("name => document.getElementById('save-id').value === name", arg=name)
    if checks_held:
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
    else:
        wait_settled(page)
    # 以前這裡接著展開舊做法表（#1176 第 C 支）；#1265 單元 3 之二第二趟舊做法表拆了，打開方案就是全部。


def _zones(page: Page, wall: str) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], page.evaluate(f"structuredClone(scheme.scene.surface_zones_by_wall.{wall})"))


def _centre_x(page: Page, selector: str) -> float:
    expect(page.locator(selector)).to_be_visible()
    box = page.locator(selector).bounding_box()
    assert box is not None
    return box["x"] + box["width"] / 2


def _centre_y(page: Page, selector: str) -> float:
    expect(page.locator(selector)).to_be_visible()
    box = page.locator(selector).bounding_box()
    assert box is not None
    return box["y"] + box["height"] / 2


def _ready_pixel(page: Page, width: float, height: float) -> Callable[[tuple[float, float]], tuple[float, float]]:
    """等畫面可以拖了，回「畫面座標（公尺）換成視窗像素」的函式。"""
    # 先等最新一次限制判決畫上去（#1111：判決晚到會重畫立面圖，換掉這裡要量的牆框）。
    # 按下滑鼠本來就會讓焦點離開輸入格：先照做，正在打字而延後的判決才會畫。
    page.evaluate("document.activeElement?.blur()")
    page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
    # 滑鼠座標以視窗為準：牆框要先捲進視窗，不然按下去的點落在視窗外，瀏覽器不送事件。
    in_step(page, "#elevation-frame").scroll_into_view_if_needed()
    frame = in_step(page, "#elevation-frame").bounding_box()
    assert frame is not None

    def pixel(point: tuple[float, float]) -> tuple[float, float]:
        return frame["x"] + point[0] / width * frame["width"], frame["y"] + (1 - point[1] / height) * frame["height"]
    return pixel


def _drag(page: Page, width: float, height: float, start: tuple[float, float], end: tuple[float, float], *,
          ok: bool = True, during: Callable[[], None] | None = None) -> None:
    """畫面座標（公尺，從左緣往右、從下緣往上）拖一下（空白處畫框、畫好的框整塊搬）；換算照牆框在畫面上的位置。
    ``during`` 在按著滑鼠、還沒放開時跑。"""
    pixel = _ready_pixel(page, width, height)
    page.mouse.move(*pixel(start))
    page.mouse.down()
    page.mouse.move(*pixel(end), steps=6)
    if during is not None:
        during()
    with page.expect_response("**/api/zone-cut") as response:
        page.mouse.up()
    assert response.value.ok is ok, response.value.text()
    page.wait_for_function("!document.querySelector('main').inert")


def _cut_by(page: Page, action: str, *, ok: bool = True) -> None:
    """按一個鈕（或 ``press:`` 開頭的按鍵）送一次切牆面，等回覆與整頁解鎖。"""
    with page.expect_response("**/api/zone-cut") as response:
        if action.startswith("press:"):
            page.keyboard.press(action.removeprefix("press:"))
        else:
            page.locator(action).click()
    assert response.value.ok is ok, response.value.text()
    page.wait_for_function("!document.querySelector('main').inert")


def _check_orientation_and_markers(page: Page) -> None:
    """站在房裡看那一面：用喇叭左右考鏡像，不只考自己的翻轉表；表單上改座標，記號跟著搬。"""
    # 參考擺位面向 x 起點牆聽：站在房裡看 x 起點牆，左喇叭在左；轉身看 x 終點牆，左喇叭到右邊。
    in_step(page, "#elevation-wall-x0").click()
    assert _centre_x(page, "#elevation-speaker-left") < _centre_x(page, "#elevation-speaker-right")
    expect(in_step(page, "#elevation-edge-left")).to_have_text("左牆")
    expect(in_step(page, "#elevation-edge-right")).to_have_text("右牆")
    in_step(page, "#elevation-wall-xL").click()
    assert _centre_x(page, "#elevation-speaker-left") > _centre_x(page, "#elevation-speaker-right")
    expect(in_step(page, "#elevation-edge-left")).to_have_text("右牆")
    # 地板跟平面圖同向（y 往上）：左喇叭 y 小、畫在右喇叭下面；天花抬頭看，上下對調。喇叭（x＝1）在主位（x＝3.2）左邊。
    in_step(page, "#elevation-wall-floor").click()
    assert _centre_y(page, "#elevation-speaker-left") > _centre_y(page, "#elevation-speaker-right")
    assert _centre_x(page, "#elevation-speaker-left") < _centre_x(page, "#elevation-receiver-main")
    in_step(page, "#elevation-wall-ceiling").click()
    assert _centre_y(page, "#elevation-speaker-left") < _centre_y(page, "#elevation-speaker-right")
    expect(in_step(page, "#elevation-edge-top")).to_have_text("左牆")

    # 表單上改了左喇叭的 y（還沒存），立面圖上的記號跟著搬：x 起點牆上往右移。
    reveal(page, "#speaker-left-y")  # #1265 起座標收在第 1 段「座標輸入」摺疊裡，量之前先打開
    in_step(page, "#elevation-wall-x0").click()
    before = _centre_x(page, "#elevation-speaker-left")
    in_step(page, "#speaker-left-y").fill("2.0")
    show_step(page, "03")  # 座標在 01 房間改（#1342），回 03 看立面圖
    page.wait_for_function("x => { const r = document.querySelector('#elevation-speaker-left rect').getBoundingClientRect();"
                           " return r.x + r.width / 2 > x + 1; }", arg=before)
    in_step(page, "#speaker-left-y").fill("1.3")


def test_elevation_faces_the_wall_draws_fills_saves_edits_and_deletes(tmp_path: Path, browser: Browser) -> None:
    document = room109_document()
    cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])["ceiling"][0]["material"] = ASSEMBLY
    original = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])["xL"][0]["material"]
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _check_orientation_and_markers(page)

        # x 終點牆是鏡像：畫面左下角拖到離左緣 1.0、離下緣 1.2 公尺（都在畫面格點上，留半格餘裕給像素誤差），
        # 存下的 u 在高的那一頭，貼牆那一邊正好等於牆寬（4.41988… 不在 5 公分格上），另一邊離牆寬正好 1 公尺。
        in_step(page, "#elevation-wall-xL").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        zones = {str(zone["id"]): zone for zone in _zones(page, "xL")}
        assert zones["z1"]["u_m"] == [LY - 1.0, LY] and zones["z1"]["v_m"] == [0.0, 1.2]
        assert sorted(zones) == ["auto1", "auto2", "z1"]
        assert all(zone["material"] == original for zone in zones.values())
        expect(in_step(page, "#elevation .zone-drawn")).to_have_count(1)
        expect(in_step(page, "#elevation .zone-auto")).to_have_count(2)
        expect(in_step(page, "#elevation-note")).to_contain_text("切成 3 區")
        in_step(page, "#elevation").screenshot(path=str(tmp_path / "xl-drawn.png"))

        saved = _save_readback(page, "room109-cut")
        assert cast(dict[str, list[object]], cast(dict[str, object], saved["scene"])[NEW])["xL"] == _zones(page, "xL")
        # 重開時第 2 段先換到前牆（#1265 單元 5c），點回 x 終點牆（_save_readback）時選的框已清掉：照使用者會做的再點一下那一框。
        in_step(page, "#elevation [data-zone-id=z1] rect").click()
        expect(in_step(page, "#elevation [data-zone-id=z1]")).to_have_class("zone zone-drawn zone-mode-fixed selected")

        # 改寬：只動「寬」那一格，貼牆那一邊照舊正好等於牆寬。
        in_step(page, "#elevation-width").fill("1.5")
        _cut_by(page, "press:Enter")
        z1 = next(zone for zone in _zones(page, "xL") if zone["id"] == "z1")
        assert z1["u_m"] == [LY - 1.5, LY] and z1["v_m"] == [0.0, 1.2]

        _cut_by(page, "#elevation-delete")
        assert _zones(page, "xL") == [{"area": "whole_wall", "material": original}]
        expect(page.locator("#zoned-xL")).to_have_count(0)

        # 多層構造的牆切了再清回整面：構造表單重新長出來、欄位是方案裡的值，存回去材料一字不差。
        in_step(page, "#elevation-wall-ceiling").click()
        _drag(page, LX, LY, (0.5, 0.5), (2.0, 2.0))
        expect(page.locator("#construction-ceiling")).to_have_count(0)
        _cut_by(page, "#elevation-clear")
        expect(page.locator("#layer-ceiling-1-thickness_m")).to_have_value("0.43")
        saved = _save_readback(page, "room109-ceiling")
        ceiling = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], saved["scene"])[NEW])["ceiling"]
        assert ceiling == [{"area": "whole_wall", "material": ASSEMBLY}]
        assert watched.page_errors == [] and watched.console_errors == []


def _thin_wall_document() -> dict[str, object]:
    """右牆（多層構造）有一框離左牆邊只有 10 公分（檔案裡的方案可以這樣存）；x 兩面各切 2×2，上下分界高於縮小後的牆。"""
    document = room109_document("shrink")
    room109_quarters(document, "x0", (100.0, 200.0, 300.0, 400.0))
    room109_quarters(document, "xL", (500.0, 600.0, 700.0, 800.0))
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    # 縮到 2.5 時，上排整區在牆外，兩面都必須保留原狀才能繼續考逐面清除。
    for wall in ("x0", "xL"):
        for zone in zones[wall]:
            zone["v_m"] = [0.0, 2.65] if cast(str, zone["id"]).endswith("v0") else [2.65, LZ]
    material = ASSEMBLY
    drawn = [Box("z1", (0.1, 2.0), (0.0, LZ)), Box("z2", (3.0, 4.0), (0.0, 1.0))]
    filled = fill_wall("yL", LX, LZ, drawn, min_side_m=0.0)
    zones["yL"] = [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m), "material": material}
                   for box in filled.zones]
    return document


def test_thin_strip_is_marked_red_and_walls_can_be_cleared_one_by_one_after_the_room_shrinks(
        tmp_path: Path, browser: Browser) -> None:
    document = _thin_wall_document()
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "shrink")
        before = _zones(page, "yL")
        in_step(page, "#elevation-wall-yL").click()
        in_step(page, "#elevation [data-zone-id=z2] rect").click()
        in_step(page, "#elevation-height").fill("1.5")
        _cut_by(page, "press:Enter", ok=False)
        expect(in_step(page, "#elevation .zone-thin")).to_have_count(1)
        expect(in_step(page, "#elevation-note")).to_contain_text("窄條")
        assert _zones(page, "yL") == before

        # 房間改矮到 2.5 公尺：x 兩面與 y 終點牆的分區放不進去，整面照比例縮進牆內（KKT 12-01：不再整面擋下、叫人一區一區改）；
        # 縮完一面一面清，每一面都清得掉，多層構造表單照樣長回來、欄位是方案裡的值。
        set_room(page, "Lz", "2.5", leave=False)
        in_step(page, "#elevation-wall-x0").click()
        expect(in_step(page, "#elevation-size")).to_contain_text("分區照比例縮進牆內了")
        assert all(cast(list[float], zone["v_m"])[1] <= 2.5 for zone in _zones(page, "x0"))
        for wall in ("yL", "x0", "xL"):
            in_step(page, f"#elevation-wall-{wall}").click()
            _cut_by(page, "#elevation-clear")
            assert [zone["area"] for zone in _zones(page, wall)] == ["whole_wall"]
            if wall == "yL":
                expect(page.locator("#layer-yL-1-thickness_m")).to_have_value("0.43")
                assert _zones(page, "yL")[0]["material"] == ASSEMBLY
        expect(page.locator("#messages")).to_have_class("ok")
        # 牆中心落在左右兩排的交界、下排裡（上下分界縮完約在 2.10）：照物理查點那一條歸右邊那一排的 u1v0＝300
        # （#1104 r1-3；修前照方案順序取第一區的 100）。
        assert cast(dict[str, object], _zones(page, "x0")[0]["material"])["impedance_pa_s_m"] == 300.0
        saved = _save_readback(page, "shrunk")
        assert cast(dict[str, dict[str, float]], saved["scene"])["room_m"]["Lz"] == 2.5
        assert cast(dict[str, list[dict[str, object]]], cast(dict[str, object], saved["scene"])[NEW])["yL"] == [
            {"area": "whole_wall", "material": ASSEMBLY}]
        in_step(page, "#elevation").screenshot(path=str(tmp_path / "cleared.png"))
        assert watched.page_errors == []


MOVED_MATERIAL: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 900.0}


def _moving_wall_document() -> dict[str, object]:
    """x 終點牆（鏡像）有兩個畫好的框：z1 在畫面左下角、貼牆那一邊在 u＝牆寬（不在 5 公分格上），材料跟整面不同；
    z2 在畫面右邊。其餘自動補滿，材料沿用整面。"""
    document = room109_document("move")
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    wall_material = zones["xL"][0]["material"]
    drawn = [Box("z1", (LY - 1.0, LY), (0.0, 1.2)), Box("z2", (0.5, 1.5), (0.0, 2.0))]
    filled = fill_wall("xL", LY, LZ, drawn, min_side_m=0.0)
    zones["xL"] = [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
                    "material": MOVED_MATERIAL if box.id == "z1" else wall_material} for box in filled.zones]
    return document


def _box(page: Page, wall: str, zone_id: str) -> dict[str, object]:
    return next(zone for zone in _zones(page, wall) if zone["id"] == zone_id)


def test_drawn_box_drags_as_a_whole_snaps_to_the_wall_edge_and_springs_back_on_overlap(
        tmp_path: Path, browser: Browser) -> None:
    """老闆 11-14「框不能移動喔」：按住畫好的框拖＝整塊搬（寬高、代號、材料不變）；點一下沒拖只選取、不送切牆；
    拖到離牆邊不到最小邊就整塊貼過去（貼的那一邊正好等於不在格點上的牆寬）；疊到別框被伺服器拒，框畫回原位。"""
    _write(tmp_path, _moving_wall_document())
    shots = Path(os.environ.get("AOSR_SHOTS") or tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "move")
        in_step(page, "#elevation-wall-xL").click()
        z2 = _box(page, "xL", "z2")
        cuts: list[str] = []
        page.on("request", lambda request: cuts.append(request.url) if "/api/zone-cut" in request.url else None)

        # 點一下：只選取，四格是畫面方向的數字（鏡像牆：貼牆那邊在畫面左緣）。
        in_step(page, "#elevation [data-zone-id=z1] rect").click()
        expect(in_step(page, "#elevation [data-zone-id=z1]")).to_have_class("zone zone-drawn zone-mode-fixed selected")
        expect(in_step(page, "#elevation-left")).to_have_value("0")
        expect(in_step(page, "#elevation-bottom")).to_have_value("0")
        assert cuts == []

        # 按住 z1 正中往右 1 公尺、往上 0.5 公尺：拖的時候框跟著走、限制判決先不重畫、提示列報落點；放開才切。
        def while_dragging() -> None:
            assert page.evaluate("elevationDrawing()") is True
            assert in_step(page, "#elevation [data-zone-id=z1]").get_attribute("transform") is not None
            # 被拖的框畫在其餘分區上面（不然被後畫的「自動」格蓋住，畫面上只剩原位的空洞）。
            assert page.evaluate("[...document.querySelectorAll('#elevation-svg .zone')].at(-1).dataset.zoneId") == "z1"
            expect(in_step(page, "#elevation-note")).to_contain_text("搬到：離左緣 1、離下緣 0.5 公尺")
            assert cuts == []
            # 按著滑鼠時截圖不能捲頁面（捲了放開的點就對到牆上別處）：照立面圖現在的位置裁整個視窗的圖。
            clip = in_step(page, "#elevation").bounding_box()
            assert clip is not None
            page.screenshot(path=str(shots / "1168-dragging.png"), clip=clip)
        _drag(page, LY, LZ, (0.5, 0.6), (1.5, 1.1), during=while_dragging)
        z1 = _box(page, "xL", "z1")
        assert z1["u_m"] == pytest.approx([LY - 2.0, LY - 1.0]) and z1["v_m"] == pytest.approx([0.5, 1.7])
        assert z1["material"] == MOVED_MATERIAL and _box(page, "xL", "z2") == z2
        for field, value in (("left", "1"), ("bottom", "0.5"), ("width", "1"), ("height", "1.2")):
            expect(in_step(page, f"#elevation-{field}")).to_have_value(value)
        assert page.evaluate("elevationDrawing()") is False
        in_step(page, "#elevation").screenshot(path=str(shots / "1168-moved.png"))

        # 拖回離左緣 0.1 公尺：不到最小邊，整塊貼到牆邊，寬不變；貼牆那一邊正好等於牆寬。
        _drag(page, LY, LZ, (1.5, 1.1), (0.6, 1.1))
        z1 = _box(page, "xL", "z1")
        u = cast(list[float], z1["u_m"])
        assert u[1] == LY and u[0] == pytest.approx(LY - 1.0) and z1["v_m"] == pytest.approx([0.5, 1.7])

        # 拖去疊住 z2：伺服器拒、分區不變、框畫回原位。
        before = _zones(page, "xL")
        labels = [in_step(page, f"#wall-zone-name-xL-{key}").inner_text() for key in ("z1", "z2")]
        assert len(set(labels)) == 2 and all(label[0].isupper() and label[1:2] == "-" for label in labels), labels
        _drag(page, LY, LZ, (0.5, 1.1), (2.8, 1.1), ok=False)
        assert _zones(page, "xL") == before
        expect(in_step(page, "#elevation-note")).to_have_text(f"沒有切：{'、'.join(labels)}：矩形重疊")
        assert in_step(page, "#elevation [data-zone-id=z1]").get_attribute("transform") is None
        in_step(page, "#elevation").screenshot(path=str(shots / "1168-overlap.png"))

        saved = _save_readback(page, "moved")
        assert cast(dict[str, list[object]], cast(dict[str, object], saved["scene"])[NEW])["xL"] == _zones(page, "xL")
        # 主控台只准有疊框那一次被拒的 400（瀏覽器自己記的），別的錯一筆都不准。
        assert watched.page_errors == [] and len(watched.console_errors) == 1
        assert "400 (Bad Request)" in watched.console_errors[0]


# 切牆請求在送出那一刻記下（頁面上包一層 fetch）：Playwright 的請求事件晚一拍才到，判「沒送」要當場數。
_COUNT_CUTS = """() => { window.cutsSent = 0; const send = window.fetch;
  window.fetch = (url, init) => { if (String(url).includes('/api/zone-cut')) window.cutsSent += 1; return send(url, init); }; }"""


def _touch_then_cancel(page: Page, pixel: Callable[[tuple[float, float]], tuple[float, float]],
                       start: tuple[float, float], end: tuple[float, float]) -> None:
    """用瀏覽器自己的觸控管道按下、拖，再由瀏覽器取消（沒有放開）：瀏覽器發 pointercancel 與 lostpointercapture。"""
    cdp = page.context.new_cdp_session(page)
    (x0, y0), (x1, y1) = pixel(start), pixel(end)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x0, "y": y0}]})
    for step in range(1, 7):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [
            {"x": x0 + (x1 - x0) * step / 6, "y": y0 + (y1 - y0) * step / 6}]})
    assert page.evaluate("elevationDrawing()") is True
    cdp.send("Input.dispatchTouchEvent", {"type": "touchCancel", "touchPoints": []})
    page.wait_for_function("!elevationDrawing()")
    cdp.detach()


def test_cancelled_or_redrawn_drag_leaves_nothing_behind(tmp_path: Path, browser: Browser) -> None:
    """#1168 審查：瀏覽器沒等放開就收回指標（觸控被取消），拖到半路的框回原位、預覽框拿掉，之後隨手點一下不准照點的位置切牆
    （修之前框被搬走、或畫出一個框）；搬框時連線斷掉，框畫回原位、提示列說沒有切；拖到一半立面圖被重畫
    （焦點留在房高那格時按方向鍵），「正在拖」要放掉、限制判決照常畫上。"""
    _write(tmp_path, _moving_wall_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "move")
        in_step(page, "#elevation-wall-xL").click()
        before = _zones(page, "xL")
        page.evaluate(_COUNT_CUTS)
        z1 = in_step(page, "#elevation [data-zone-id=z1]")

        # 搬框途中被取消：框回原位、不帶拖曳樣式，提示列不停在「搬到」；之後在空白處點一下不送切牆。
        pixel = _ready_pixel(page, LY, LZ)
        _touch_then_cancel(page, pixel, (0.5, 0.6), (1.5, 1.1))
        assert z1.get_attribute("transform") is None and "moving" not in str(z1.get_attribute("class"))
        expect(in_step(page, "#elevation-note")).not_to_contain_text("搬到")
        page.mouse.click(*pixel((2.0, 2.8)))
        assert page.evaluate("window.cutsSent") == 0 and _zones(page, "xL") == before

        # 畫框途中被取消：預覽框拿掉；之後點一下不送切牆。
        _touch_then_cancel(page, pixel, (1.5, 2.0), (2.5, 2.8))
        expect(in_step(page, "#elevation .zone-preview")).to_have_count(0)
        page.mouse.click(*pixel((1.5, 2.5)))
        assert page.evaluate("window.cutsSent") == 0 and _zones(page, "xL") == before

        # 搬框時連線斷掉：框畫回原位、提示列說沒有切。
        page.route("**/api/zone-cut", lambda route: route.abort())
        page.mouse.move(*pixel((0.5, 0.6)))
        page.mouse.down()
        page.mouse.move(*pixel((1.5, 1.1)), steps=6)
        page.mouse.up()
        expect(in_step(page, "#elevation-note")).to_contain_text("沒有切：框放回原位")
        assert z1.get_attribute("transform") is None and _zones(page, "xL") == before
        page.unroute("**/api/zone-cut")
        assert page.evaluate("window.cutsSent") == 1
        page.evaluate("window.cutsSent = 0")

        # 拖到一半房高改了（#1342 起房高住在 01 房間，看不到；照瀏覽器改一格時發的 input、change 送進去）：立面圖重畫、這次拖曳作廢。
        pixel = _ready_pixel(page, LY, LZ)
        page.mouse.move(*pixel((0.5, 0.6)))
        page.mouse.down()
        page.mouse.move(*pixel((1.5, 1.1)), steps=6)
        assert page.evaluate("elevationDrawing()") is True
        page.evaluate("""() => { const box = document.getElementById("room-Lz"); box.value = String(Number(box.value) + 1);
            box.dispatchEvent(new Event('input', {bubbles: true})); box.dispatchEvent(new Event('change', {bubbles: true})); }""")
        assert page.evaluate("elevationDrawing()") is False
        page.mouse.up()
        page.evaluate("document.activeElement?.blur()")
        page.wait_for_function("!pendingRoomResize() && zoneLimitsShown === zoneLimitsGeneration")
        height = float(in_step(page, "#room-Lz").input_value())
        assert height > LZ
        expected = []
        for zone in before:
            low, high = cast(list[float], zone["v_m"])
            expected.append(zone | {"v_m": [low, height if high == LZ else high]})
        assert page.evaluate("window.cutsSent") == 0 and _zones(page, "xL") == expected
        assert watched.page_errors == []


# 109 示範的擺位與切法（#1119；值照示範方案 room109demo-search-c98c50b8 原樣抄，含浮點尾數與補滿的區）：
# y 起點牆兩支喇叭投影在右緣、x 起點牆主位在 z1 正中。
DEMO_SPEAKERS = {"left": {"x": 0.36810808858895405, "y": 0.937648486381631, "z": 1.2},
                 "right": {"x": 0.36810808858895405, "y": 3.4822329683114788, "z": 1.2}}
DEMO_PRIMARY = [2.3865101734352736, 2.209940727346555, 1.2]
DEMO_ZONES = {
    "x0": [("z1", [1.3, 3.1], [0.0, 2.2]), ("auto1", [0.0, 1.3], [0.0, LZ]), ("auto2", [3.1, LY], [0.0, LZ]),
           ("auto3", [1.3, 3.1], [2.2, LZ])],
    "y0": [("z1", [4.88792656080558, 6.087926560805579], [0.0, LZ]),
           ("z2", [2.7879265608055794, 3.9879265608055796], [0.0, LZ]),
           ("auto1", [0.0, 2.7879265608055794], [0.0, LZ]),
           ("auto2", [3.9879265608055796, 4.88792656080558], [0.0, LZ]),
           ("auto3", [6.087926560805579, LX], [0.0, LZ])]}

# 立面圖上每一段字與每一個記號在畫面上的外框（瀏覽器實際排出來的，不是程式估的）。
_BOXES = """() => [...document.querySelectorAll(
  '#elevation-svg text, #elevation-svg .elevation-marker rect, #elevation-svg .elevation-marker circle')].map(el => {
  const r = el.getBoundingClientRect();
  return {text: el.tagName === 'text', what: el.tagName === 'text' ? el.textContent : el.closest('g').id, left: r.left, right: r.right,
          top: r.top, bottom: r.bottom}; })"""


def _demo_document() -> dict[str, object]:
    document = room109_document("room109-labels")
    document["speakers"] = DEMO_SPEAKERS
    points = cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"])
    next(point for point in points if point["role"] == "primary")["position_m"] = DEMO_PRIMARY
    walls = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    for wall, zones in DEMO_ZONES.items():
        material = walls[wall][0]["material"]
        walls[wall] = [{"area": "rectangle", "id": zone_id, "u_m": u, "v_m": v, "material": material}
                       for zone_id, u, v in zones]
    return document


def _clashes(boxes: list[dict[str, object]]) -> list[tuple[object, object]]:
    """字跟字、字跟記號的外框兩兩相交（各邊留半個像素，貼邊不算）；記號跟記號不算——y 兩面牆上兩支喇叭本來就投影在同一點。"""
    def edge(box: dict[str, object], name: str) -> float:
        return cast(float, box[name])
    return [(a["what"], b["what"]) for index, a in enumerate(boxes) for b in boxes[index + 1:]
            if (a["text"] or b["text"]) and edge(a, "left") < edge(b, "right") - 0.5 and edge(b, "left") < edge(a, "right") - 0.5
            and edge(a, "top") < edge(b, "bottom") - 0.5 and edge(b, "top") < edge(a, "bottom") - 0.5]


def test_wall_names_speaker_names_zone_names_and_markers_never_overlap(tmp_path: Path, browser: Browser) -> None:
    """抓 109 示範兩處疊字：y 起點牆右緣直排的「x 起點牆」壓到喇叭名字；x 起點牆的 z1 被主位圓點蓋住。"""
    _write(tmp_path, _demo_document())
    shots = os.environ.get("AOSR_SHOTS")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109-labels")
        found = {}
        for wall in ("y0", "x0"):
            in_step(page, f"#elevation-wall-{wall}").click()
            expect(in_step(page, "#elevation [data-zone-id=z1] .zone-number")).to_have_attribute("data-number", "1")
            boxes = cast(list[dict[str, object]], page.evaluate(_BOXES))
            assert len(boxes) >= 10, boxes
            found[wall] = _clashes(boxes)
            if shots:
                in_step(page, "#elevation").screenshot(path=str(Path(shots) / f"1119-{wall}-labels.png"))
        assert found == {"y0": [], "x0": []}
        assert watched.page_errors + watched.console_errors == []
