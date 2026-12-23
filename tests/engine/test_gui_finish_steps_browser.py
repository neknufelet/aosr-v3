"""三步收尾頁底（#2089，finish_steps.js；04 結果與最佳化材料頁共用）：收尾表逐列比句子、三步、右下角那一顆、紅字。

判定是純函式，用 node 載那一支腳本一次算完，不開瀏覽器也不開網頁伺服器；只有量排版那一題開一頁空白頁。表的依據是老闆 2026-12-22 定稿的
收尾表；能不能接續一律照後端回的 actions，這裡把「後端給／不給」兩種都考。
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from typing import cast

import pytest
from playwright.sync_api import Browser

from aosr.gradient.folder_files import ENDPOINT_PHASE_TEXTS
from aosr.gui.app import STATIC
from aosr.gui.gradient_jobs import STATE_TEXTS
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_gui_browser import browser as browser

Record = dict[str, object]
JOB = "a" * 32
TODO, RUN, DONE, WAIT, STOP = "還沒", "正在做", "好了", "等你按", "停在半路"
RECALC, PUT = "下一步：計算完整數據", "下一步：放進 04 結果"


# 不開瀏覽器：把那一支腳本載進 node，一行問一次、一行答一次；一支考卷共用同一個行程（判定是純函式，不碰畫面）。
_LOGIC = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
globalThis.finishSource = fs.readFileSync(process.argv[1], "utf8");
vm.runInThisContext(finishSource);
require("node:readline").createInterface({input: process.stdin}).on("line", async line => {
  const [code, facts] = JSON.parse(line);
  let answer;
  try { answer = {value: (await vm.runInThisContext(`(${code})`)(facts)) ?? null}; } catch (error) { answer = {error: String(error)}; }
  process.stdout.write(JSON.stringify(answer) + "\n");
});
"""


class Logic:
    """跟瀏覽器頁同一種問法：``evaluate(函式, 參數)``。"""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process

    def evaluate(self, code: str, facts: object) -> object:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps([code, facts]) + "\n")
        self.process.stdin.flush()
        answer = cast(Record, json.loads(self.process.stdout.readline()))
        assert "error" not in answer, answer
        return answer["value"]


@pytest.fixture(scope="module")
def page() -> Iterator[Logic]:
    with subprocess.Popen(["node", "-e", _LOGIC, str(STATIC / "finish_steps.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env())) as process:
        yield Logic(process)


def _job(state: str, **more: object) -> Record:
    actions: Record = {"stop": state in ("checking", "searching", "stopping", "endpoint_running", "endpoint_stopping"),
                       "resume": state in ("stopped", "interrupted", "failed"),
                       "endpoint": state in ("searched", "endpoint_stopped", "endpoint_interrupted", "endpoint_failed")}
    return {"job_id": JOB, "scheme_id": "demo", "created_at": 10.0, "elapsed_s": 11520, "state": state,
            "state_text": STATE_TEXTS[state], "actions": actions, "progress": None, "steps": []} | more


CANNOT, ANEW = "程式更新過，這一次接不下去，要另開一次", "另開一次最佳化材料"


def _dead(state: str, **more: object) -> Record:
    """伺服器說接不起來的那一次（#2132）。"""
    return _job(state, actions={"stop": False, "resume": False, "endpoint": False}, cannot_resume=CANNOT) | more


UNSURE = "完成狀態一時核不出來，說不定已經算完了；程式更新過，先不給接著跑"


def _unsure(state: str, **more: object) -> Record:
    """接不起來、可是結果檔已經在，伺服器一時核不出算完了沒。"""
    return _dead(state, cannot_resume=UNSURE, completion_unknown=True) | more


def _adopted(status: str, error: str | None = None) -> Record:
    return {"adopted": {"scheme_id": "demo-search-aaaaaaaa", "run_id": "b" * 32, "run_status": status, "run_error": error,
                        "result_url": "/results/" + "b" * 32}}


def _judge(page: Logic, **facts: object) -> Record:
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
    *_each(("endpoint_running", "endpoint_stopping"), "正在計算完整數據", [DONE, RUN, TODO], ("none", PUT, True)),
    ("重算好還沒放進 04", {"job": _job("done"), "detail": {"adopted": None}, "detailState": "ok"},
     "完整數據算好了，還差 1 步", [DONE, DONE, WAIT], ("adopt", PUT, False), False),
    ("一般計算在跑", {"job": _job("done"), "detail": _adopted("running"), "detailState": "ok"},
     "正在整理結果", [DONE, DONE, RUN], ("none", "看結果", True), False),
    ("都做完", {"job": _job("done"), "detail": _adopted("done"), "detailState": "ok"},
     "都做完了", [DONE] * 3, ("result", "看結果", False), False),
    *_each(("stopped", "interrupted"), "最佳化到一半停了", [STOP, TODO, TODO], ("resume", "接著跑", False)),
    *_each(("endpoint_stopped", "endpoint_interrupted"), "完整數據算到一半停了", [DONE, STOP, TODO], ("endpoint", "接著跑", False)),
    ("failed 給接續", {"job": _job("failed")}, "沒算成", [STOP, TODO, TODO], ("resume", "接著跑", False), True),
    ("failed 不給接續", {"job": _job("failed", actions={"stop": False, "resume": False, "endpoint": False})},
     "沒算成", [STOP, TODO, TODO], ("zones", "回去核對分區", False), True),
    ("stopped 接不起來", {"job": _dead("stopped")}, "最佳化到一半停了", [STOP, TODO, TODO], ("again", ANEW, False), False),
    ("interrupted 接不起來", {"job": _dead("interrupted")}, "最佳化到一半停了", [STOP, TODO, TODO], ("again", ANEW, False), False),
    ("failed 接不起來", {"job": _dead("failed")}, "沒算成", [STOP, TODO, TODO], ("again", ANEW, False), True),
    ("endpoint_failed", {"job": _job("endpoint_failed")}, "沒算成", [DONE, STOP, TODO], ("endpoint", "接著跑", False), True),
    ("surrogate_refused", {"job": _job("surrogate_refused")}, "沒算成", [STOP, TODO, TODO],
     ("zones", "回去核對分區", False), True),
    ("endpoint_blocked", {"job": _job("endpoint_blocked")}, "沒算成", [DONE, STOP, TODO],
     ("zones", "回去核對分區", False), True),
    ("準備沒成", {"prepare": {"state": "failed", "scheme_id": "demo", "created_at": 20.0, "message": "準備到一半停了"}},
     "沒算成", [STOP, TODO, TODO], ("zones", "回去核對分區", False), True),
    ("一般計算沒算完", {"job": _job("done"), "detail": _adopted("failed", "結果檔寫不出來"), "detailState": "ok"},
     "沒算成", [DONE, DONE, STOP], ("zones", "回去核對分區", False), True),
    ("這一跑一時查不到", {"job": _job("unknown")}, "還沒取得進度", None, ("reread", "重新讀取", False), False),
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


def test_every_row_of_the_finish_table(page: Logic) -> None:
    wrong = []
    for name, facts, head, steps, button, bad in TABLE:
        view = _judge(page, **facts)
        got = (view["head"], _steps(view), _button(view), view["bad"])
        if got != (head, steps, button, bad):
            wrong.append((name, got, (head, steps, button, bad)))
    assert wrong == []


def test_a_state_this_page_does_not_know_is_not_guessed(page: Logic) -> None:
    view = _judge(page, job=_job("searched") | {"state": "something_new"})
    assert view["head"] == "還沒取得進度" and view["steps"] is None and _button(view)[0] == "reread"


def test_not_read_yet_is_not_nothing_there(page: Logic) -> None:
    """還在讀跟「沒有紀錄」「讀不到」是三件事：讀到以前不寫還沒最佳化過、也沒有可以按的下一步。"""
    for facts in ({"listing": "wait"}, {"job": _job("done"), "detailState": "wait"}):
        view = _judge(page, **facts)
        assert view["head"] == "讀取中…" and view["steps"] is None and view["button"] is None and view["kind"] == "reading"


def test_reasons_are_plain_words(page: Logic) -> None:
    """沒算成的原因直接寫；命令列的例外名、檔名與不准再用的詞（替身、終點）不上畫面。"""
    line = "梯度搜尋接續失敗：MaterialsRefused：材料庫被改過，拒收"
    view = _judge(page, job=_job("failed", steps=[{"error": None, "log_tail": ["Traceback", line]}]))
    assert str(view["note"]).startswith("材料庫被改過，拒收")
    for state in ("surrogate_refused", "endpoint_blocked", "endpoint_failed", "failed"):
        note = str(_judge(page, job=_job(state))["note"])
        assert note and not any(word in note for word in ("替身", "終點", ".json")), (state, note)
    error = _judge(page, job=_job("failed", steps=[{"error": "開服務逾時", "log_tail": []}]))
    assert str(error["note"]).startswith("開服務逾時")


def test_another_job_running_blocks_the_next_step_but_not_putting_it_in(page: Logic) -> None:
    """整台機器同時只跑一件：別的在跑時接續、完整重算停用並講原因；放進 04 不佔那一格，照樣能按。"""
    for state in ("searched", "stopped", "endpoint_failed"):
        view = _judge(page, job=_job(state), busy=True)
        assert _button(view)[2] is True and "等正在跑的那一次做完，才能接這一次。" in str(view["note"])
    put = _judge(page, job=_job("done"), detail={"adopted": None}, detailState="ok", busy=True)
    assert _button(put) == ("adopt", PUT, False)


def test_a_run_that_cannot_go_on_says_why_and_opens_a_new_one(page: Logic) -> None:
    """接不起來的那一次（#2132）：說明就是伺服器那一句，出錯紀錄的長代碼不上來；別的在跑時也按得到（只是回到開始前）。
    選單那一句照舊，房名旁不亮著叫人收尾；04、別頁按了去最佳化材料頁開新的一次，不送接續。"""
    log = [{"error": None, "log_tail": ["物理身分跟開始時不同（現在 phys-v1:41，開始時 phys-v1:87），不接續"]}]
    for state in ("stopped", "interrupted", "failed"):
        for busy in (False, True):
            view = _judge(page, job=_dead(state, steps=log), busy=busy)
            assert view["note"] == CANNOT and _button(view) == ("again", ANEW, False)
        assert page.evaluate("seen => window.finishSteps.needsYou(seen)", view) is False
    went = page.evaluate("""data => { const gone = [], sent = [], kept = globalThis.fetch;
        window.aosrGo = href => gone.push(href); globalThis.fetch = path => { sent.push(path); return Promise.reject(new Error("不准送")); };
        const steps = window.finishSteps; steps.listed(data, steps.ticket());
        steps.press(steps.view("demo")); globalThis.fetch = kept; delete window.aosrGo; return [gone, sent]; }""",
                         {"jobs": [_dead("failed")], "prepare": None, "busy": None})
    assert went == [["/gradient?scheme=demo&again=1"], []]


def test_of_two_together_the_one_that_can_go_on_is_followed(page: Logic) -> None:
    """同一次開的兩份，最近那一份接不起來、另一份還接得起來：這一間的下一步是接那一份，不叫人整次重開。"""
    ask = "data => { const steps = window.finishSteps; steps.listed(data, steps.ticket()); const {job, button} = steps.view('demo'); return [job, button.act]; }"
    other: Record = {"job_id": "e" * 32, "created_at": 9.0, "group": "g"}
    dead = _dead("stopped", group="g")
    for jobs, wanted in (([dead, _job("stopped") | other], ["e" * 32, "resume"]), ([dead, _dead("failed") | other], [JOB, "again"]),
                         ([dead, _job("stopped") | other | {"group": "別次"}], [JOB, "again"])):
        assert page.evaluate(ask, {"jobs": jobs, "prepare": None, "busy": None}) == wanted


def test_a_run_that_may_be_finished_is_not_pushed_to_start_over(page: Logic) -> None:
    """接不起來、算完了沒又一時核不出來：不寫沒算成、不給橘色的另開一次（說不定早就算完了），也不亮著叫人收尾。
    同一次的另一份接不起來時也先跟這一份，不叫人整次重開。"""
    for state in ("stopped", "interrupted", "failed"):
        view = _judge(page, job=_unsure(state))
        assert (view["head"], view["note"], view["button"], view["bad"], view["steps"]) == ("還不確定算完了沒", UNSURE, None, False, None)
        assert page.evaluate("seen => window.finishSteps.needsYou(seen)", view) is False
    ask = "data => { const steps = window.finishSteps; steps.listed(data, steps.ticket()); const {job, button} = steps.view('demo'); return [job, button]; }"
    other = _unsure("failed", job_id="e" * 32, created_at=9.0, group="g")
    assert page.evaluate(ask, {"jobs": [_dead("stopped", group="g"), other], "prepare": None, "busy": None}) == ["e" * 32, None]


def test_a_press_refused_because_the_list_was_old_turns_into_a_new_start(page: Logic) -> None:
    """清單還是程式更新前問的，按「接著跑」被擋（#2132）：頁底當場換成另開一次、講原因，不接「可以再按一次」；別種被擋的照舊可以再按。"""
    press = """async ([data, reply]) => { const steps = window.finishSteps, kept = globalThis.fetch;
        steps.listed(data, steps.ticket());
        globalThis.fetch = async () => ({ok: false, status: 409, json: async () => reply});
        await steps.press(steps.view('demo')); globalThis.fetch = kept;
        const {note, button, trouble} = steps.view('demo'); return [note, button.act, trouble]; }"""
    data: Record = {"jobs": [_job("failed", job_id="c" * 32)], "prepare": None, "busy": None}
    assert page.evaluate(press, [data, {"error": "一時開不了"}]) == ["一時開不了　可以再按一次。", "resume", True]
    look = "data => { const steps = window.finishSteps; steps.listed(data, steps.ticket()); const {note, button} = steps.view('demo'); return [note, button.act]; }"
    later: Record = {"jobs": [_dead("failed", job_id="c" * 32)], "prepare": None, "busy": None}
    assert page.evaluate(look, later) == [CANNOT, "again"]  # 上一次沒送成的話不留在接不起來的那一句後面
    assert page.evaluate(press, [data, {"error": CANNOT, "cannot_resume": CANNOT}]) == [CANNOT, "again", False]


def test_the_newer_of_prepare_and_job_wins(page: Logic) -> None:
    """先準備資料那一段比這一間最近一次最佳化材料舊，就不拿它的失敗蓋掉後來做完的那一次。"""
    old = {"state": "failed", "scheme_id": "demo", "created_at": 5.0, "message": "舊的"}
    assert _judge(page, job=_job("searched"), prepare=old)["head"] == "最佳化好了，還差 2 步"
    new = old | {"created_at": 50.0, "message": "新的這次"}
    assert "新的這次" in str(_judge(page, job=_job("searched"), prepare=new)["note"])


def test_the_server_words_become_words_people_read(page: Logic) -> None:
    """伺服器說的「終點」「完整模型重算」在畫面上都叫「完整數據」：每一種狀態、每一段進度、拒絕的原因逐句核，換完要是通順的一句。"""
    said = {
        STATE_TEXTS["searched"]: "搜尋做完了，可以計算完整數據",
        STATE_TEXTS["endpoint_running"]: "計算完整數據中",
        STATE_TEXTS["endpoint_stopping"]: "正在停止計算完整數據",
        STATE_TEXTS["endpoint_stopped"]: "完整數據算到一半停了，可以再算一次",
        STATE_TEXTS["endpoint_interrupted"]: "計算完整數據的服務不見了、沒留下離開碼，可以再算一次",
        STATE_TEXTS["endpoint_failed"]: "完整數據沒算成，可以再算一次",
        STATE_TEXTS["endpoint_blocked"]: "已有完整數據檔但核對不過；請將 endpoint.json 與 scheme-endpoint.json 改名保留後再算一次",
        STATE_TEXTS["done"]: "完整數據算好了",
        f"終點計算中（{ENDPOINT_PHASE_TEXTS['endpoint']}）": "計算完整數據中（完整模型：改後）",
        f"終點計算中（{ENDPOINT_PHASE_TEXTS['baseline']}）": "計算完整數據中（完整模型：原牆）",
        "搜尋做完了，正在自動接著跑終點": "搜尋做完了，正在自動接著計算完整數據",
        "現在是「搜尋做完了」：終點做完、方案匯出之後才能拿去算結果頁": "現在是「搜尋做完了」：完整數據算好、方案匯出之後才能拿去算結果頁",
        "舊版或壞掉的終點檔：重跑終點再拿去算結果頁": "舊版或壞掉的完整數據檔：再算一次完整數據再拿去算結果頁",
        "喇叭 1 算不出分數，這一次終點不寫": "喇叭 1 算不出分數，這一次完整數據不寫",
        "梯度搜尋終點失敗：RuntimeError：記憶體不夠": "完整數據沒算成：RuntimeError：記憶體不夠",
        "終點被中斷": "完整數據算到一半停了",
    }
    turn = "texts => texts.map(text => window.finishSteps.stepWords(text))"
    assert dict(zip(said, cast(list[str], page.evaluate(turn, list(said))), strict=True)) == said
    left = [text for text in (*STATE_TEXTS.values(), *ENDPOINT_PHASE_TEXTS.values()) if text not in said]
    assert [text for text in cast(list[str], page.evaluate(turn, left)) if "重算" in text or "終點" in text] == []


def test_a_put_away_scheme_does_not_keep_the_foot(page: Logic) -> None:
    """放進 04 的那一份後來刪掉了：這一間算收尾完，不永遠停在「還沒取得進度」。"""
    view = _judge(page, job=_job("done"), detail=_adopted("unknown"), detailState="ok", gone=True)
    assert view["kind"] == "done" and view["pending"] is False


def test_the_short_words_beside_other_rooms(page: Logic) -> None:
    """「切換別間」每一列那一句短的：後端每一種狀態都有交代。細節、清單還沒讀到只說還沒讀到，不說成還沒算過；沒算成是紅字。"""
    said = {"checking": "正在最佳化材料", "searching": "正在最佳化材料", "stopping": "正在最佳化材料", "searched": "等你收尾",
            "endpoint_running": "正在最佳化材料", "endpoint_stopping": "正在最佳化材料", "done": "讀取中…",
            "stopped": "停在半路", "interrupted": "停在半路", "endpoint_stopped": "停在半路", "endpoint_interrupted": "停在半路",
            "failed": "沒算成", "surrogate_refused": "沒算成", "endpoint_failed": "沒算成", "endpoint_blocked": "沒算成",
            "unknown": "還沒取得進度"}
    assert set(said) == set(STATE_TEXTS)
    ask = """([data, known]) => { window.finishSteps.listed(data, window.finishSteps.ticket());
        const {text, bad} = window.finishSteps.brief('demo', known); return [text, bad]; }"""

    def brief(jobs: list[Record], prepare: Record | None = None, **known: object) -> list[object]:
        data = {"jobs": jobs, "prepare": prepare, "busy": None}
        return cast(list[object], page.evaluate(ask, [data, {"finished": False} | known]))
    assert {state: brief([_job(state)]) for state in said} == {state: [text, text == "沒算成"] for state, text in said.items()}
    prepare: Record = {"state": "failed", "scheme_id": "demo", "created_at": 20.0, "message": "準備到一半停了"}
    assert brief([], prepare) == ["沒算成", True]
    assert brief([]) == ["還沒算過", False]
    assert brief([], finished=True) == ["算過", False] and brief([], running=True) == ["正在算", False]
    assert brief([], finished=None) == ["還沒取得結果", False]


def test_progress_never_read_is_not_never_calculated(page: Logic) -> None:
    """整份進度清單還沒讀到、或讀不到：別間那一句照實寫，不說成還沒算過；已經知道算過的照樣寫算過。"""
    fresh = """([misses, known]) => { const kept = window.finishSteps;
        (0, eval)(window.finishSource); const steps = window.finishSteps;
        window.finishSteps = kept;
        for (let index = 0; index < misses; index += 1) steps.listed(null, steps.ticket());
        return steps.brief('demo', known).text; }"""
    assert page.evaluate(fresh, [0, {"finished": False}]) == "讀取中…"
    assert page.evaluate(fresh, [2, {"finished": False}]) == "還沒取得進度"
    assert page.evaluate(fresh, [2, {"finished": True}]) == "算過"


def test_the_04_foot_priority(page: Logic) -> None:
    """04 頁底一次只有一顆橘色：讀取失敗 > 待收尾 > 勾兩份 > 看最新 > 空白。"""
    def foot(finish: Record, **more: object) -> Record:
        base: Record = {"finish": finish, "results": "ok", "latest": None, "picks": None, "opened": True}
        return cast(Record, page.evaluate("facts => window.finishSteps.resultFoot(facts)", base | more))
    nothing = _judge(page)
    waiting = _judge(page, job=_job("searched"))
    unread = _judge(page, listing="failed")
    latest = {"label": "最佳化材料後計算", "when": "2026-12-22 10:00", "href": "/results/x"}
    picks = {"href": "/compare/a/b"}
    assert foot(unread, latest=latest, picks=picks)["head"] == "還沒取得進度"
    assert foot(waiting, results="failed")["head"] == "還沒取得結果清單"
    assert _button(foot(waiting, results="failed"))[1] == "重新讀取"
    both = foot(waiting, latest=latest, picks=picks)
    assert _button(both)[1] == RECALC and both["compareAside"] is True
    two = foot(nothing, latest=latest, picks=picks)
    assert (two["head"], _button(two)[1]) == ("勾了 2 份", "比較這 2 份") and not two["compareAside"]
    one = foot(nothing, latest=latest)
    assert (one["head"], one["note"], _button(one)[1]) == ("最新一份：最佳化材料後計算", "2026-12-22 10:00", "看最新結果")
    blank = foot(nothing)
    assert (blank["head"], blank["note"], _button(blank)[1]) == ("先決定貼什麼", "算完就會出現在這裡。", "前往 03 材料")
    assert foot(nothing, results="wait")["button"] is None
    assert _button(foot(nothing, opened=False))[1] == "開新房間"


def test_the_foot_looks_like_the_agreed_drawing(browser: Browser) -> None:
    """頁底高 76、右下角 208×44、直角；整條只有一顆橘色；紅字只有沒算成。只有這一題要量排版，才開瀏覽器。"""
    page = browser.new_page()
    page.set_content('<body class="app"><div id="foot"></div></body>')
    page.add_script_tag(path=str(STATIC / "finish_steps.js"))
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
    page.close()
