"""連點只送一次起算；另外送來的同方案起算請求由伺服器拒絕。"""
from pathlib import Path

from playwright.sync_api import Browser

from tests.engine._input_page_steps import open_example_scheme
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_running_jobs_browser import _sleep_runner, _stop_runs


def test_double_click_sends_one_start_request(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path, _sleep_runner(tmp_path)) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        posted: list[str] = []
        url = f"{base}/api/runs"
        page.on("request", lambda request: posted.append(request.url)
                if request.url == url and request.method == "POST" else None)
        try:
            with page.expect_response(lambda response: response.url == url and response.request.method == "POST") as reply:
                in_step(page, "#calculate").dblclick()
            assert reply.value.ok
            page.wait_for_function("() => !document.querySelector('#stop').disabled")
            assert posted == [url]
            assert len(page.request.get(url).json()["running"]) == 1
        finally:
            _stop_runs(page, base, [row["run_id"] for row in page.request.get(url).json()["running"]])


def test_server_refuses_simultaneous_starts_for_one_scheme(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path, _sleep_runner(tmp_path)) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        url = f"{base}/api/runs"
        try:
            replies = page.evaluate("""async (scheme_id) => {
                const start = async () => {
                    const response = await fetch("/api/runs", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({scheme_id}),
                    });
                    return {status: response.status, body: await response.json()};
                };
                return Promise.all([start(), start()]);
            }""", in_step(page, "#save-id").input_value())
            assert sorted(reply["status"] for reply in replies) == [200, 409]
            refused = next(reply["body"] for reply in replies if reply["status"] == 409)
            assert "這份方案正在計算" in refused["error"]
            running = page.request.get(url).json()["running"]
            assert len(running) == 1
            run_id = running[0]["run_id"]
            _stop_runs(page, base, [run_id])
            restarted = page.request.post(url, data={"scheme_id": running[0]["scheme_id"]})
            assert restarted.ok
            assert restarted.json()["run_id"] != run_id
        finally:
            _stop_runs(page, base, [row["run_id"] for row in page.request.get(url).json()["running"]])
