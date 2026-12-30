"""真瀏覽器考 03 貼什麼左欄收乾淨（#1742）：
① 沒有替身時「開始挑材料」可按、小字在、頁面沒有任何路徑字、沒有「原本的房間」與替身大表；
② 按下去按鈕下顯示「先準備中」，房間名旁的小方點與選單第一層講「正在最佳化材料」且連回 /gradient?scheme=<方案>；
③ 準備失敗左欄一句白話、沒有路徑、失敗細節的「輸出最後幾行」預設收起；
④ 有替身時小字不出現。

API 用 page.route 編假資料，伺服器與房間資料皆為考卷自編。"""
from __future__ import annotations

import time

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from playwright.sync_api import Error, Page, Route

from tests.engine.test_gui_browser import Watched
from tests.engine.test_gui_gradient_browser import _clean
from tests.engine._gradient_gui_cases import NAME


PLAN = f"**/api/gradient/schemes/{NAME}/plan"


_Held = Route | tuple[Route, dict[str, object]]


class _Routes:
    """追蹤這一題的攔截，讓 _open 維持 Chromium 攔截用的路由繼續掛著。"""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.registered: list[tuple[str, Callable[[Route], None]]] = []
        self.running = 0
        self.closing = False

    def add(self, pattern: str, handler: Callable[[Route], None], *, times: int | None = None) -> None:
        def counted(route: Route) -> None:
            if self.closing:
                route.fallback()
                return
            self.running += 1
            try:
                handler(route)
            finally:
                self.running -= 1

        self.page.route(pattern, counted, times=times)
        self.registered.append((pattern, counted))

    def release_and_wait(self, held: Sequence[_Held]) -> list[Exception]:
        self.closing = True
        errors: list[Exception] = []
        released = 0
        deadline = time.monotonic() + 10.0
        # 進行中的處理器也可能在等待期間把請求加入 held。
        while released < len(held) or self.running:
            for entry in held[released:]:
                route = entry[0] if isinstance(entry, tuple) else entry
                released += 1
                try:
                    route.continue_()
                except Exception as error:
                    if not (isinstance(error, Error) and "already handled" in str(error)):
                        errors.append(error)
            if self.running:
                try:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"解除攔截前仍有 {self.running} 個處理器在執行")
                    self.page.wait_for_timeout(20)
                except Exception as error:
                    errors.append(error)
                    break
        return errors


@contextmanager
def _closing(watched: Watched, *, held: Sequence[_Held] = (),
             ignore_console: str | None = None) -> Iterator[_Routes]:
    """放行扣住的請求，等處理器完成，再解除這一題的攔截並檢查頁面。"""
    page = watched.page
    routes = _Routes(page)
    body_error: BaseException | None = None
    try:
        yield routes
    except BaseException as error:
        body_error = error
        raise
    finally:
        errors: list[BaseException] = []
        try:
            errors.extend(routes.release_and_wait(held))
        except Exception as error:
            errors.append(error)
        for pattern, handler in routes.registered:
            try:
                page.unroute(pattern, handler)
            except Exception as error:
                errors.append(error)
        console = watched.console_errors if ignore_console is None else [
            error for error in watched.console_errors if ignore_console not in error]
        try:
            _clean(page, watched.page_errors + console)
        except Exception as error:
            errors.append(error)
        if errors:
            if body_error is not None:
                errors.insert(0, body_error)
            raise BaseExceptionGroup("瀏覽器考卷收尾失敗", errors) from None


def test_cleanup_attempts_all_steps_even_when_releasing_a_route_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1746 L6：放行失敗後，仍要放行其餘請求、解除攔截並檢查頁面。"""
    calls: list[str] = []
    page = Mock(spec=Page)
    def unroute(pattern: str, _handler: Callable[[Route], None]) -> None:
        calls.append(f"解除 {pattern}")
        if pattern == PLAN:
            raise Error("解除故意失敗")

    page.unroute.side_effect = unroute
    already_handled = Mock(spec=Route)
    already_handled.continue_.side_effect = Error("Route is already handled!")
    broken = Mock(spec=Route)
    broken.continue_.side_effect = Error("放行故意失敗")
    later = Mock(spec=Route)
    later.continue_.side_effect = lambda: calls.append("放行下一筆")
    monkeypatch.setattr(f"{__name__}._clean", lambda *_args: calls.append("檢查頁面"))

    with pytest.raises(ExceptionGroup) as caught:
        with _closing(Watched(page), held=[already_handled, broken, later]) as routes:
            routes.add(PLAN, lambda route: route.continue_())
            routes.add("**/api/gradient/jobs", lambda route: route.continue_())
            raise AssertionError("考卷故意失敗")

    assert calls == ["放行下一筆", f"解除 {PLAN}", "解除 **/api/gradient/jobs", "檢查頁面"]
    assert [str(error) for error in caught.value.exceptions] == ["考卷故意失敗", "放行故意失敗", "解除故意失敗"]
