"""三步收尾頁底（#2089，finish_steps.js；04 結果與最佳化材料頁共用）：收尾表逐列比句子、三步、右下角那一顆、紅字。

判定是純函式，這裡只開一頁空白頁、載那一支腳本，一次把整張表算完（不開網頁伺服器）。表的依據是老闆 2026-12-22 定稿的
收尾表；能不能接續一律照後端回的 actions，這裡把「後端給／不給」兩種都考。
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import pytest
from playwright.sync_api import Browser, Page

from aosr.gui.app import STATIC
from aosr.gui.gradient_jobs import STATE_TEXTS
from tests.engine.test_gui_browser import browser as browser

Record = dict[str, object]
JOB = "a" * 32
TODO, RUN, DONE, WAIT, STOP = "還沒", "正在做", "好了", "等你按", "停在半路"
RECALC, PUT = "下一步：完整重算", "下一步：放進 04 結果"


@pytest.fixture(scope="module")
def page(browser: Browser) -> Iterator[Page]:
    """一頁空白頁、只有這一支腳本：整張表共用。"""
    opened = browser.new_page()
    opened.set_content('<body class="app"><div id="foot"></div></body>')
    opened.add_script_tag(path=str(STATIC / "finish_steps.js"))
    yield opened
    opened.close()


def _job(state: str, **more: object) -> Record:
    actions: Record = {"stop": state in ("checking", "searching", "stopping", "endpoint_running", "endpoint_stopping"),
                       "resume": state in ("stopped", "interrupted", "failed"),
                       "endpoint": state in ("searched", "endpoint_stopped", "endpoint_interrupted", "endpoint_failed")}
    return {"job_id": JOB, "scheme_id": "demo", "created_at": 10.0, "elapsed_s": 11520, "state": state,
            "state_text": STATE_TEXTS[state], "actions": actions, "progress": None, "steps": []} | more


def _adopted(status: str, error: str | None = None) -> Record:
    return {"adopted": {"scheme_id": "demo-search-aaaaaaaa", "run_id": "b" * 32, "run_status": status, "run_error": error,
                        "result_url": "/results/" + "b" * 32}}


def _judge(page: Page, **facts: object) -> Record:
    base: Record = {"listing": "ok", "job": None, "prepare": None, "detail": None, "detailState": "wait", "busy": False}
    return cast(Record, page.evaluate("facts => window.finishSteps.judge(facts)", base | facts))


def _steps(view: Record) -> list[str] | None:
    steps = cast(list[Record] | None, view["steps"])
    return None if steps is None else [str(step["word"]) for step in steps]


def _button(view: Record) -> tuple[str, str, bool]:
    button = cast(Record, view["button"])
    return str(button["act"]), str(button["text"]), bool(button["disabled"])


# (名字, 事實, 句子, 三步, 右下角（做什麼、字、停用）, 紅字)
Case = tuple[str, Record, str, list[str] | None, tuple[str, str, bool], bool]


def _each(states: tuple[str, ...], head: str, words: list[str], button: tuple[str, str, bool]) -> list[Case]:
    """同一種畫面的幾個後端狀態，各一列。"""
    return [(state, {"job": _job(state)}, head, words, button, False) for state in states]


TABLE: list[Case] = [
    ("沒有紀錄", {"count": 14}, "14 區還沒最佳化過", [TODO] * 3, ("start", "開始最佳化材料", False), False),
    ("先準備資料", {"prepare": {"state": "preparing", "scheme_id": "demo", "created_at": 20.0, "progress_text": ""}},
     "正在最佳化材料", [RUN, TODO, TODO], ("none", RECALC, True), False),
    *_each(("checking", "searching", "stopping"), "正在最佳化材料", [RUN, TODO, TODO], ("none", RECALC, True)),
    ("searched", {"job": _job("searched")}, "最佳化好了，還差 2 步", [DONE, WAIT, TODO], ("endpoint", RECALC, False), False),
    *_each(("endpoint_running", "endpoint_stopping"), "正在完整重算", [DONE, RUN, TODO], ("none", PUT, True)),
    ("重算好還沒放進 04", {"job": _job("done"), "detail": {"adopted": None}, "detailState": "ok"},
     "重算好，還差 1 步", [DONE, DONE, WAIT], ("adopt", PUT, False), False),
    ("一般計算在跑", {"job": _job("done"), "detail": _adopted("running"), "detailState": "ok"},
     "正在整理結果", [DONE, DONE, RUN], ("none", "看結果", True), False),
    ("都做完", {"job": _job("done"), "detail": _adopted("done"), "detailState": "ok"},
     "都做完了", [DONE] * 3, ("result", "看結果", False), False),
    *_each(("stopped", "interrupted"), "最佳化到一半停了", [STOP, TODO, TODO], ("resume", "接著跑", False)),
    *_each(("endpoint_stopped", "endpoint_interrupted"), "重算到一半停了", [DONE, STOP, TODO], ("endpoint", "接著跑", False)),
    ("failed 給接續", {"job": _job("failed")}, "沒算成", [STOP, TODO, TODO], ("resume", "接著跑", False), True),
    ("failed 不給接續", {"job": _job("failed", actions={"stop": False, "resume": False, "endpoint": False})},
     "沒算成", [STOP, TODO, TODO], ("zones", "回去核對分區", False), True),
    ("endpoint_failed", {"job": _job("endpoint_failed")}, "沒算成", [DONE, STOP, TODO], ("endpoint", "接著跑", False), True),
    ("surrogate_refused", {"job": _job("surrogate_refused")}, "沒算成", [STOP, TODO, TODO],
     ("zones", "回去核對分區", False), True),
    ("endpoint_blocked", {"job": _job("endpoint_blocked")}, "沒算成", [DONE, STOP, TODO],
     ("zones", "回去核對分區", False), True),
    ("準備沒成", {"prepare": {"state": "failed", "scheme_id": "demo", "created_at": 20.0, "message": "準備到一半停了"}},
     "沒算成", [STOP, TODO, TODO], ("zones", "回去核對分區", False), True),
    ("一般計算沒算完", {"job": _job("done"), "detail": _adopted("failed", "結果檔寫不出來"), "detailState": "ok"},
     "沒算成", [DONE, DONE, STOP], ("zones", "回去核對分區", False), True),
    ("清單讀不到", {"listing": "failed"}, "還沒取得進度", None, ("reread", "重新讀取", False), False),
    ("進度細節讀不到", {"job": _job("done"), "detailState": "failed"}, "還沒取得進度", None,
     ("reread", "重新讀取", False), False),
    ("那一筆計算的狀態讀不到", {"job": _job("done"), "detail": _adopted("unknown"), "detailState": "ok"},
     "還沒取得進度", None, ("reread", "重新讀取", False), False),
]


def test_the_table_covers_every_state_the_backend_has() -> None:
    """後端多一種狀態而這張表沒列到就紅，不准默默落進別的一列。"""
    seen = {cast(Record, facts["job"])["state"] for _, facts, *_ in TABLE if facts.get("job")}
    assert seen == set(STATE_TEXTS)


def test_every_row_of_the_finish_table(page: Page) -> None:
    wrong = []
    for name, facts, head, steps, button, bad in TABLE:
        view = _judge(page, **facts)
        got = (view["head"], _steps(view), _button(view), view["bad"])
        if got != (head, steps, button, bad):
            wrong.append((name, got, (head, steps, button, bad)))
    assert wrong == []


def test_a_state_this_page_does_not_know_is_not_guessed(page: Page) -> None:
    view = _judge(page, job=_job("searched") | {"state": "something_new"})
    assert view["head"] == "還沒取得進度" and view["steps"] is None and _button(view)[0] == "reread"


def test_not_read_yet_is_not_nothing_there(page: Page) -> None:
    """還在讀跟「沒有紀錄」「讀不到」是三件事：讀到以前不寫還沒最佳化過、也沒有可以按的下一步。"""
    for facts in ({"listing": "wait"}, {"job": _job("done"), "detailState": "wait"}):
        view = _judge(page, **facts)
        assert view["head"] == "讀取中…" and view["steps"] is None and view["button"] is None and view["kind"] == "reading"


def test_reasons_are_plain_words(page: Page) -> None:
    """沒算成的原因直接寫；命令列的例外名、檔名與不准再用的詞（替身、終點）不上畫面。"""
    line = "梯度搜尋接續失敗：MaterialsRefused：材料庫被改過，拒收"
    view = _judge(page, job=_job("failed", steps=[{"error": None, "log_tail": ["Traceback", line]}]))
    assert str(view["note"]).startswith("材料庫被改過，拒收")
    for state in ("surrogate_refused", "endpoint_blocked", "endpoint_failed", "failed"):
        note = str(_judge(page, job=_job(state))["note"])
        assert note and not any(word in note for word in ("替身", "終點", ".json")), (state, note)
    error = _judge(page, job=_job("failed", steps=[{"error": "開服務逾時", "log_tail": []}]))
    assert str(error["note"]).startswith("開服務逾時")


def test_another_job_running_blocks_the_next_step_but_not_putting_it_in(page: Page) -> None:
    """整台機器同時只跑一件：別的在跑時接續、完整重算停用並講原因；放進 04 不佔那一格，照樣能按。"""
    for state in ("searched", "stopped", "endpoint_failed"):
        view = _judge(page, job=_job(state), busy=True)
        assert _button(view)[2] is True and "等正在跑的那一次做完，才能接這一次。" in str(view["note"])
    put = _judge(page, job=_job("done"), detail={"adopted": None}, detailState="ok", busy=True)
    assert _button(put) == ("adopt", PUT, False)


def test_the_newer_of_prepare_and_job_wins(page: Page) -> None:
    """先準備資料那一段比這一間最近一次最佳化材料舊，就不拿它的失敗蓋掉後來做完的那一次。"""
    old = {"state": "failed", "scheme_id": "demo", "created_at": 5.0, "message": "舊的"}
    assert _judge(page, job=_job("searched"), prepare=old)["head"] == "最佳化好了，還差 2 步"
    new = old | {"created_at": 50.0, "message": "新的這次"}
    assert "新的這次" in str(_judge(page, job=_job("searched"), prepare=new)["note"])


def test_a_put_away_scheme_does_not_keep_the_foot(page: Page) -> None:
    """放進 04 的那一份後來刪掉了：這一間算收尾完，不永遠停在「還沒取得進度」。"""
    view = _judge(page, job=_job("done"), detail=_adopted("unknown"), detailState="ok", gone=True)
    assert view["kind"] == "done" and view["pending"] is False


def test_the_short_words_beside_other_rooms(page: Page) -> None:
    """「切換別間」每一列那一句短的：後端每一種狀態都有交代；沒算成就寫沒算成，不說成還沒算過（#2093 預覽後）。"""
    said = {"checking": "正在最佳化材料", "searching": "正在最佳化材料", "stopping": "正在最佳化材料", "searched": "等你收尾",
            "endpoint_running": "正在最佳化材料", "endpoint_stopping": "正在最佳化材料", "done": "",
            "stopped": "停在半路", "interrupted": "停在半路", "endpoint_stopped": "停在半路", "endpoint_interrupted": "停在半路",
            "failed": "沒算成", "surrogate_refused": "沒算成", "endpoint_failed": "沒算成", "endpoint_blocked": "沒算成"}
    assert set(said) == set(STATE_TEXTS)
    ask = "data => { window.finishSteps.listed(data, window.finishSteps.ticket()); return window.finishSteps.brief('demo'); }"
    got = {state: page.evaluate(ask, {"jobs": [_job(state)], "prepare": None, "busy": None}) for state in said}
    assert got == said
    prepare = {"state": "failed", "scheme_id": "demo", "created_at": 20.0, "message": "準備到一半停了"}
    assert page.evaluate(ask, {"jobs": [], "prepare": prepare, "busy": None}) == "沒算成"
    assert page.evaluate(ask, {"jobs": [], "prepare": None, "busy": None}) == ""


def test_the_04_foot_priority(page: Page) -> None:
    """04 頁底一次只有一顆橘色：讀取失敗 > 待收尾 > 勾兩份 > 看最新 > 空白。"""
    def foot(finish: Record, **more: object) -> Record:
        base: Record = {"finish": finish, "results": "ok", "latest": None, "picks": None, "opened": True}
        return cast(Record, page.evaluate("facts => window.finishSteps.resultFoot(facts)", base | more))
    nothing = _judge(page)
    waiting = _judge(page, job=_job("searched"))
    unread = _judge(page, listing="failed")
    latest = {"label": "挑材料後計算", "when": "2026-12-22 10:00", "href": "/results/x"}
    picks = {"href": "/compare/a/b"}
    assert foot(unread, latest=latest, picks=picks)["head"] == "還沒取得進度"
    assert foot(waiting, results="failed")["head"] == "還沒取得結果清單"
    assert _button(foot(waiting, results="failed"))[1] == "重新讀取"
    both = foot(waiting, latest=latest, picks=picks)
    assert _button(both)[1] == RECALC and both["compareAside"] is True
    two = foot(nothing, latest=latest, picks=picks)
    assert (two["head"], _button(two)[1]) == ("勾了 2 份", "比較這 2 份") and not two["compareAside"]
    one = foot(nothing, latest=latest)
    assert (one["head"], one["note"], _button(one)[1]) == ("最新一份：挑材料後計算", "2026-12-22 10:00", "看最新結果")
    blank = foot(nothing)
    assert (blank["head"], blank["note"], _button(blank)[1]) == ("先決定貼什麼", "算完就會出現在這裡。", "前往 03 貼什麼")
    assert foot(nothing, results="wait")["button"] is None
    assert _button(foot(nothing, opened=False))[1] == "開新房間"


def test_the_foot_looks_like_the_agreed_drawing(page: Page) -> None:
    """頁底高 76、右下角 208×44、直角；整條只有一顆橘色；紅字只有沒算成。"""
    draw = "facts => window.finishSteps.renderFoot(document.getElementById('foot'), window.finishSteps.judge(facts))"
    base: Record = {"listing": "ok", "prepare": None, "detail": None, "detailState": "wait", "busy": False}
    for state, orange, red in (("searched", 1, False), ("searching", 0, False), ("failed", 1, True)):
        page.evaluate(draw, base | {"job": _job(state)})
        seen = page.evaluate("""() => {
            const foot = document.querySelector('.finish-foot'), go = foot.querySelector('.finish-go');
            const all = [...foot.querySelectorAll('*')], style = node => getComputedStyle(node);
            return {foot: foot.getBoundingClientRect().height, w: go.getBoundingClientRect().width,
                    h: go.getBoundingClientRect().height, round: [foot, ...all].filter(n => style(n).borderTopLeftRadius !== '0px').length,
                    orange: all.filter(n => style(n).backgroundColor === 'rgb(243, 154, 91)').length,
                    head: style(foot.querySelector('.finish-say b')).color, cross: foot.querySelectorAll('.finish-cross').length};
        }""")
        assert (seen["foot"], seen["w"], seen["h"], seen["round"], seen["orange"]) == (76, 208, 44, 0, orange), (state, seen)
        assert (seen["head"] == "rgb(232, 143, 134)", seen["cross"]) == (red, int(red)), (state, seen)
