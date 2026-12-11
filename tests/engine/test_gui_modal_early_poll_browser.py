"""結果頁模態診斷：第一次進度查詢早於 running 時，停止鈕照樣留著、而且會再查下一次（#1796）。

慢一點的機器上，第一次進度查詢的回覆會在工作進入 running 之前回來。舊的 modal.js 遇到「還沒 running」就把停止鈕藏起來、
也不再發下一次查詢，頁面就這樣卡住。這一題用路由攔截把第一個回覆改成還沒 running 的狀態（工作代號與 can_stop 沿用伺服器
真的那一筆），並且把之後的回應先攔住不放行——「還沒 running」這段就這樣固定住：在這段期間確認停止鈕看得見、而且頁面確實
發出了第二次查詢；確認完才放行，之後回到真的 running 回覆。
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.reporting.modal_diagnosis_model import ModalDiagnosis, ModalDiagnosisState
from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine._modal_cases import runner
from tests.engine._result_more import RESULT_MORE_OPEN
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser
from tests.engine.test_scheme_pipeline import shared_control_result

# 工作已開、還沒進入 running 的狀態字樣；伺服器的工作字典照樣帶著代號與進度字句。
NOT_RUNNING_YET = "starting"


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def test_early_poll_before_running_keeps_stop_and_polls_again(tmp_path: Path, browser: Browser,
                                                               result: SchemeResult) -> None:
    """第一次回覆早到（還沒 running）：停止鈕不准藏、頁面不准停在這裡，要再查下一次；之後回到真的 running 回覆。"""
    _save(tmp_path, result)
    command = runner(tmp_path, ModalDiagnosis(state=ModalDiagnosisState.NOT_COMPUTED), wait=True)
    polls: list[str] = []
    held: list[Route] = []  # 還沒 running 這段期間先不放行的回應
    released = False

    def early_then_live(route: Route) -> None:
        polls.append(route.request.url)
        if len(polls) == 1:
            # 第一筆照樣問真的伺服器（工作真的被開起來），只把回覆裡的狀態改成還沒 running。
            response = route.fetch()
            body = response.json()
            body["job"]["status"] = NOT_RUNNING_YET
            route.fulfill(response=response, json=body)
            return
        if not released:
            held.append(route)  # 攔住：頁面停在「還沒 running」，這樣下面的斷言才驗得到這一段
            return
        route.continue_()

    with _serve(tmp_path, modal_runner=command) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.add_init_script(RESULT_MORE_OPEN)  # 模態區住在「全部明細」裡，先記成打開（同 _open）
            page.route(re.compile(rf"/api/results/{RUN_ID}/modal"), early_then_live)
            page.goto(f"{base}/results/{RUN_ID}")
            # 還沒 running、而且第二筆回應還被攔著：停止鈕這時就要看得見（不是等回到 running 才看得見）。
            expect(page.locator("#modal-stop")).to_be_visible()
            deadline = time.monotonic() + 10
            while len(polls) < 2:
                assert time.monotonic() < deadline, f"還沒 running 的回覆之後沒有再查：{polls}"
                page.wait_for_timeout(100)
            # 第二次查詢真的發出去了，而且回應還沒放行——停止鈕仍舊在。
            assert len(held) == 1, f"第二筆回應應該還被攔著：{polls}"
            expect(page.locator("#modal-stop")).to_be_visible()
            # 放行：之後照常給伺服器，回到真的 running 回覆。
            released = True
            for route in held:
                route.continue_()
            held.clear()
            expect(page.locator("#modal-state")).to_have_text("查快取中")
            expect(page.locator("#modal-stop")).to_be_visible()
        finally:
            (tmp_path / "modal-release").touch()
            page.close()
