"""牆名預覽沒拿到時，欄位不准還掛著舊牆名（Astra 往前補審第九批 #1135 r1-1，2026-12-02）。

前牆是照喇叭離哪一面最近現算的（預覽回的 ``wall_names``）。喇叭換到房間另一頭、那一次預覽失敗（503），
「前牆散射」那一格還寫著前牆，其實已經是後面那一面：照著字填 0.8，值落到另一面牆。預覽失敗就把牆名退回
不靠前牆的中性名字（x 起點牆…），下一次預覽成功再換回來。資料是範本自己的（``open_example_scheme``）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._input_page_steps import open_example_scheme, reveal
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def _label(page, wall: str) -> str:  # type: ignore[no-untyped-def]
    return str(page.evaluate("wall => document.getElementById(`scatter-${wall}`).parentElement.firstChild.textContent", wall))


def test_a_failed_wall_name_preview_does_not_leave_the_old_front_wall_name_on_a_field(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#use-scattering").check()
        front = str(page.evaluate("Object.keys(wallNames).find(wall => wallNames[wall] === '前牆')"))
        assert front in ("x0", "xL", "y0", "yL")
        expect(page.locator(f"#scatter-{front}")).to_be_attached()
        assert _label(page, front) == "前牆散射"
        failed: list[str] = []

        def refuse(route: Route) -> None:
            failed.append(route.request.url)
            route.fulfill(status=503, content_type="application/json", body='{"error": "考題擋下的預覽"}')
        page.route("**/api/input-preview", refuse)
        room = page.evaluate("scheme.scene.room_m")
        axis = "x" if front in ("x0", "xL") else "y"
        far = (room["Lx"] if axis == "x" else room["Ly"]) - 0.4 if front.endswith("0") else 0.4
        for side in ("left", "right"):
            field = reveal(page, f"#speaker-{side}-{axis}")
            field.fill(f"{far:.2f}")
            field.blur()
        page.wait_for_function("() => !inputBusy")
        page.wait_for_timeout(500)
        assert failed, "預覽沒有被叫到，考不到失敗那一條"
        assert _label(page, front) != "前牆散射"
        assert "前牆散射" not in [_label(page, wall) for wall in ("x0", "xL", "y0", "yL")]
        assert watched.page_errors == []
