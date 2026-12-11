"""真瀏覽器重現 #1845：甲分頁按計算存好 3.0 m、還在等方案／結果清單更新時，乙分頁用有效版本把同一方案存成 3.2 m，
甲接著送出的起算請求必須帶上剛存成功的版本，被後端拒絕並請使用者重看，不准用 3.2 m 起算。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, set_room, wait_settled
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import zone_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

NAME = "run-ver"


def _prepare(tmp_path: Path, height: float = 3.0) -> None:
    document = zone_document() | {"scheme_id": NAME}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 6.0, "Ly": 4.0, "Lz": height}
    _write(tmp_path, document)


def _runner_script(tmp_path: Path, marker: Path) -> tuple[str, ...]:
    script = tmp_path / "record_height.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "scheme = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        f"Path({str(marker)!r}).write_text(str(scheme['scene']['room_m']['Lz']), encoding='utf-8')\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "out.write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    return (sys.executable, str(script))


def _save_from_second_tab(page: Page, base: str, height: float) -> None:
    loaded = page.request.get(f"{base}/api/schemes/{NAME}")
    assert loaded.ok, loaded.text()
    payload = cast(dict[str, object], loaded.json())
    scheme = cast(dict[str, object], payload["scheme"])
    version = cast(str, payload["version"])
    cast(dict[str, object], scheme["scene"])["room_m"] = {"Lx": 6.0, "Ly": 4.0, "Lz": height}
    saved = page.request.put(
        f"{base}/api/schemes/{NAME}",
        data=json.dumps(scheme),
        headers={"Content-Type": "application/json", "If-Match": version},
    )
    assert saved.ok, saved.text()


def _wait_for_route(page: Page, held: list[Route]) -> None:
    for _ in range(500):
        if held:
            return
        page.wait_for_timeout(20)
    raise AssertionError("沒有攔到 refreshAfterSave 的 /api/results 請求")


def test_calculate_refuses_to_start_when_another_tab_saves_between_save_and_run(
    tmp_path: Path, browser: Browser,
) -> None:
    marker = tmp_path / "ran-height.txt"
    _prepare(tmp_path, height=3.0)
    with _serve(tmp_path, _runner_script(tmp_path, marker)) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)

        hold_results = {"active": False}
        held_results: list[Route] = []

        def on_results(route: Route) -> None:
            if hold_results["active"] and not held_results:
                held_results.append(route)
            else:
                route.continue_()

        page.route("**/api/results", on_results)

        def on_put(request: Request) -> None:
            if request.method == "PUT" and urlsplit(request.url).path == f"/api/schemes/{NAME}":
                hold_results["active"] = True

        page.on("request", on_put)

        with page.expect_response(
            lambda r: r.request.method == "PUT" and urlsplit(r.url).path == f"/api/schemes/{NAME}",
        ) as put_reply:
            in_step(page, "#calculate").click()
        assert put_reply.value.ok, put_reply.value.text()

        _wait_for_route(page, held_results)
        _save_from_second_tab(page, base, height=3.2)

        with page.expect_response(
            lambda r: r.request.method == "POST" and urlsplit(r.url).path == "/api/runs",
        ) as run_reply:
            held_results[0].continue_()

        assert run_reply.value.status == 409, run_reply.value.text()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        expect(page.locator("#messages")).to_contain_text("改過")
        expect(page.locator("#messages")).to_contain_text("重")
        assert page.locator("#messages").get_attribute("class") == "notice"
        assert not marker.exists(), "乙分頁改存成 3.2 m 後，甲分頁不准開算出 3.2 m 的計算行程"
        expect(in_step(page, "#calculate")).to_be_visible()
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        assert watched.page_errors == [] and watched.console_errors == []


def test_calculate_sends_just_saved_version_and_runs_when_uncontested(
    tmp_path: Path, browser: Browser,
) -> None:
    marker = tmp_path / "ran-height.txt"
    _prepare(tmp_path, height=3.0)
    with _serve(tmp_path, _runner_script(tmp_path, marker)) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        set_room(page, "Lz", "3.1")
        wait_settled(page)

        with (
            page.expect_response(
                lambda r: r.request.method == "PUT" and urlsplit(r.url).path == f"/api/schemes/{NAME}",
            ) as put_reply,
            page.expect_request(
                lambda r: r.method == "POST" and urlsplit(r.url).path == "/api/runs",
            ) as run_request,
            page.expect_response(
                lambda r: r.request.method == "POST" and urlsplit(r.url).path == "/api/runs",
            ) as run_reply,
        ):
            in_step(page, "#calculate").click()

        saved_version = cast(str, put_reply.value.json()["version"])
        assert run_request.value.headers.get("if-match") == saved_version
        assert run_reply.value.status == 200, run_reply.value.text()

        for _ in range(100):
            if marker.is_file():
                break
            page.wait_for_timeout(50)
        assert marker.read_text(encoding="utf-8") == "3.1"
        assert watched.page_errors == [] and watched.console_errors == []


def test_calculate_refuses_to_start_when_save_reply_lacks_version(
    tmp_path: Path, browser: Browser,
) -> None:
    """審查 #1845 發現情境：甲分頁從 3.0 m 改存 3.1 m、成功回覆缺少 version 欄位，且暫扣結果清單回覆；
    乙分頁以有效版號改存成 3.2 m。放行甲分頁後，網頁拿不到可用版號就不准送出起算請求，應停在網頁並提示重看。"""
    marker = tmp_path / "ran-height.txt"
    _prepare(tmp_path, height=3.0)
    with _serve(tmp_path, _runner_script(tmp_path, marker)) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        set_room(page, "Lz", "3.1")
        wait_settled(page)

        hold_results = {"active": False}
        held_results: list[Route] = []
        run_requests: list[Request] = []

        def on_results(route: Route) -> None:
            if hold_results["active"] and not held_results:
                held_results.append(route)
            else:
                route.continue_()

        def on_scheme(route: Route) -> None:
            if route.request.method != "PUT":
                route.continue_()
                return
            hold_results["active"] = True
            fetched = route.fetch()
            body = cast(dict[str, object], fetched.json())
            body.pop("version", None)
            route.fulfill(
                status=fetched.status,
                content_type="application/json",
                body=json.dumps(body, ensure_ascii=False),
            )

        page.route("**/api/results", on_results)
        page.route(f"**/api/schemes/{NAME}", on_scheme)
        page.on("request", lambda r: run_requests.append(r) if r.method == "POST" and urlsplit(r.url).path == "/api/runs" else None)

        with page.expect_response(
            lambda r: r.request.method == "PUT" and urlsplit(r.url).path == f"/api/schemes/{NAME}",
        ) as put_reply:
            in_step(page, "#calculate").click()
        assert put_reply.value.ok, put_reply.value.text()
        assert "version" not in put_reply.value.json()

        _wait_for_route(page, held_results)
        _save_from_second_tab(page, base, height=3.2)

        held_results[0].continue_()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        assert run_requests == [], "存檔回覆缺少 version 時，前端不得送出不帶版號的起算請求"
        expect(page.locator("#messages")).to_contain_text("改過")
        expect(page.locator("#messages")).to_contain_text("重")
        assert page.locator("#messages").get_attribute("class") == "notice"
        assert not marker.exists(), "拿不到可用版號時不准啟動計算行程（不得算出 3.2 m）"
        expect(in_step(page, "#calculate")).to_be_visible()
        assert watched.page_errors == [] and watched.console_errors == []


@pytest.mark.parametrize("bad_version", ["", "   ", None, 123])
def test_calculate_refuses_to_start_when_save_reply_version_is_unusable(
    tmp_path: Path, browser: Browser, bad_version: object,
) -> None:
    """存檔成功回覆帶入空字串、空白、null 或非字串 version 時，網頁同樣不起算並提示重看。"""
    marker = tmp_path / "ran-height.txt"
    _prepare(tmp_path, height=3.0)
    with _serve(tmp_path, _runner_script(tmp_path, marker)) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        set_room(page, "Lz", "3.1")
        wait_settled(page)

        run_requests: list[Request] = []

        def on_scheme(route: Route) -> None:
            if route.request.method != "PUT":
                route.continue_()
                return
            fetched = route.fetch()
            body = cast(dict[str, object], fetched.json())
            body["version"] = bad_version
            route.fulfill(
                status=fetched.status,
                content_type="application/json",
                body=json.dumps(body, ensure_ascii=False),
            )

        page.route(f"**/api/schemes/{NAME}", on_scheme)
        page.on("request", lambda r: run_requests.append(r) if r.method == "POST" and urlsplit(r.url).path == "/api/runs" else None)

        with page.expect_response(
            lambda r: r.request.method == "PUT" and urlsplit(r.url).path == f"/api/schemes/{NAME}",
        ) as put_reply:
            in_step(page, "#calculate").click()
        assert put_reply.value.ok, put_reply.value.text()

        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        assert run_requests == [], f"version={bad_version!r} 不是可用版號，前端不得送出起算請求"
        expect(page.locator("#messages")).to_contain_text("改過")
        expect(page.locator("#messages")).to_contain_text("重")
        assert page.locator("#messages").get_attribute("class") == "notice"
        assert not marker.exists(), "拿不到可用版號時不准啟動計算行程"
        expect(in_step(page, "#calculate")).to_be_visible()
        assert watched.page_errors == [] and watched.console_errors == []
