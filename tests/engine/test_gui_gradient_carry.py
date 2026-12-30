"""最佳化材料做完自動接著做：完整重算、放進 04 結果（#2114、#1382），伺服器端。

開服務那一層是假的（:class:`Chain`）：考卷說某一步做完，它就照命令列裡 ``--then`` 那一段真的叫接續那一支（``gradient_carry_run.main``），
跟真的服務一樣——紀錄先寫好、服務還在、接續跑完服務才不見。整段沒有網頁在跑；要看畫面會拿到什麼才另外開一個網頁來問。
房間全是考卷自己編的，不開瀏覽器、不碰顯卡、不真的跑搜尋。真的執行入口（``gradient_exec --then``）用幾支一行的 Python 考。
兩張卡各一份的題在 ``test_gui_direct_carry_and_pair.py``（#2127）。
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui import gradient_exec
from aosr.gui.app import STATIC
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("等待逾時")


# ---- 畫面怎麼寫（不開瀏覽器） ----


def test_a_pair_going_on_by_itself_is_not_listed_as_waiting_for_you() -> None:
    """紀錄分組：接下去的那一份放進 04 了，沒接的另一份就不把整次拉進「等你收尾」；還沒放進去之前（在跑、沒算成），
    先留著的那一份仍要人按，照 12-27 定案的先後排在等你收尾（#2208）。"""
    passed = (_one(8, "wait", "最佳化好了，先留著", 1)[0], {"kind": "wait", "head": "最佳化好了，先留著", "passed": True})
    groups = [_found(_one(8, kind, "考卷", 0), passed) for kind in ("running", "done", "bad", "wait")]
    done = subprocess.run(["node", "-e", _ARRANGE, str(STATIC / "gradient_pair.js")], input=json.dumps([[one] for one in groups]),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert [arranged[0][0] for arranged in json.loads(done.stdout)] == ["等你收尾", "已進 04", "等你收尾", "等你收尾"]


# ---- 接線與執行入口 ----


def _exec(tmp_path: Path, command: str) -> tuple[list[str], Path]:
    mark = tmp_path / "carried"
    return [sys.executable, "-m", "aosr.gui.gradient_exec", str(tmp_path / "0.exit.json"), str(tmp_path / "0.log"), "--then",
            sys.executable, "-c", f"import json,pathlib; pathlib.Path({str(mark)!r}).write_text(pathlib.Path({str(tmp_path / '0.exit.json')!r}).read_text())",
            "--", sys.executable, "-c", command], mark


@pytest.mark.parametrize("code", [0, EXIT_STOPPED])
def test_the_real_wrapper_calls_the_next_one_after_the_record_is_written(tmp_path: Path, code: int) -> None:
    """真的執行入口：這一步的離開碼先寫好才叫接續那一支；回「已停止」就不叫。這一步自己的紀錄跟沒接續時一樣。"""
    argv, mark = _exec(tmp_path, f"raise SystemExit({code})")
    subprocess.run(argv, check=True, env=forward_cpu_pins(child_process_env()), timeout=60)
    record = gradient_exec.StepExit.model_validate_json((tmp_path / "0.exit.json").read_text(encoding="utf-8"))
    assert record.exit_code == code and mark.is_file() is (code == 0)
    if code == 0:
        assert gradient_exec.StepExit.model_validate_json(mark.read_text(encoding="utf-8")) == record


def test_the_real_wrapper_told_to_stop_does_not_go_on(tmp_path: Path) -> None:
    """跑到一半收到停止、命令列卻剛好自己成功結束：還是不叫接續那一支。"""
    ready = tmp_path / "ready"
    argv, mark = _exec(tmp_path, "import pathlib,signal,sys,time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
                                 f"pathlib.Path({str(ready)!r}).touch(); time.sleep(60)")
    process = subprocess.Popen(argv, env=forward_cpu_pins(child_process_env()))
    _wait_until(ready.is_file)
    process.send_signal(signal.SIGTERM)
    process.wait(timeout=60)
    record = gradient_exec.StepExit.model_validate_json((tmp_path / "0.exit.json").read_text(encoding="utf-8"))
    assert record.exit_code == 0 and record.signals and not mark.exists()


# ---- 紀錄分組（#2110；原 test_gui_gradient_frame_browser） ----


Record = dict[str, object]


# ---- 紀錄怎麼分組：純邏輯 ----

_ARRANGE = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
window.durationWords = seconds => `${Math.round(seconds / 60)} 分`;
globalThis.dayWords = value => `第 ${value} 秒`;
globalThis.document = {getElementById: () => null, addEventListener() {}, body: null};
vm.runInThisContext(fs.readFileSync(process.argv[1], "utf8"));
globalThis.cases = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(vm.runInThisContext(`cases.map(found => arrangeRecords(found).map(({title, rows}) =>
  [title, rows.map(row => [row.words.map(({text, bad}) => [text, bad]), row.spent])]))`)));
"""


def _one(at: int, kind: str, head: str, card: int = 0, seconds: float = 120, **more: object) -> tuple[Record, Record]:
    job: Record = {"job_id": f"{at:032x}", "created_at": at, "card": card,
                   "steps": [{"launched_at": 0, "finished_at": seconds}]}
    return job | more, {"kind": kind, "head": head}


def _found(*members: tuple[Record, Record]) -> Record:
    return {"members": [job for job, _ in members], "seen": [seen for _, seen in members]}


def test_records_arrange_by_state_newest_first_and_a_pair_is_one_line() -> None:
    wait, bad, running = _one(5, "wait", "還差 2 步"), _one(9, "bad", "沒算成", seconds=20), _one(7, "running", "正在跑")
    pair = _found(_one(8, "bad", "沒算成", 1), _one(8, "wait", "還差 2 步", 0, 600))  # 一份好了、一份沒算成：還有事要做，排在等你收尾
    lone = _found(_one(6, "wait", "還差 2 步", 0, not_opened={"card": 1, "start_from": {}, "detail": "考卷說的"}))
    done = subprocess.run(["node", "-e", _ARRANGE, str(STATIC / "gradient_pair.js")],
                          input=json.dumps([[_found(wait), _found(bad), _found(running), pair, lone], []]),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert json.loads(done.stdout) == [[
        ["等你收尾", [[[["卡 1：還差 2 步", False], ["卡 2：沒算成", True]], "10 分"],
                      [[["卡 1：還差 2 步", False], ["卡 2：沒開起來", True]], "2 分"],
                      [[["還差 2 步", False]], "2 分"]]],
        ["正在跑", [[[["正在跑", False]], "2 分"]]],
        ["沒算成", [[[["沒算成", True]], "不到 1 分"]]]], []]
