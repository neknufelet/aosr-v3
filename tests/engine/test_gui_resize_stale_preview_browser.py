"""調整分區還在路上時，表單預覽須等最後一次尺寸與分區對齊。"""
from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, set_room
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write


def test_preview_waits_for_the_latest_room_resize(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, str(ZONE_NAMING_SCHEME["scheme_id"]))
        no_autosave(page)
        held: list[Route] = []
        failures: list[tuple[int, str]] = []
        page.on("response", lambda r: failures.append((r.status, r.url)) if r.status == 400 else None)
        page.route("**/api/zone-resize", lambda route: held.append(route))
        page.evaluate("""() => {
          window.resizePreviews = [];
          const fetchOriginal = window.fetch;
          window.fetch = (url, options) => {
            if (url === '/api/input-preview') window.resizePreviews.push(JSON.parse(options.body).scene);
            return fetchOriginal(url, options);
          };
        }""")
        with page.expect_request("**/api/zone-resize"):
            set_room(page, "Lz", "3.4")
        page.evaluate("() => { window.firstResize = pendingRoomResize(); }")
        with page.expect_request("**/api/zone-resize"):
            set_room(page, "Lz", "3.6")
        with page.expect_response("**/api/zone-resize"):
            held[0].continue_()
        page.evaluate("() => window.firstResize")
        assert page.evaluate("Boolean(pendingRoomResize())")
        assert page.evaluate("window.resizePreviews") == [], "最後一次分區還在調整，預覽已送出"

        with page.expect_response("**/api/input-preview") as preview:
            held[1].continue_()
        assert preview.value.ok, preview.value.text()
        payload = preview.value.request.post_data_json
        assert payload is not None
        scene = payload["scene"]
        assert scene["room_m"]["Lz"] == 3.6
        assert max(zone["v_m"][1] for zone in scene["surface_zones_by_wall"]["yL"]) == 3.6
        expect(page.locator("#fact-room-text")).to_contain_text("3.6")
        assert failures == []
        assert watched.page_errors == []
        page.screenshot(path=tmp_path / "resize-preview.png", full_page=True)
