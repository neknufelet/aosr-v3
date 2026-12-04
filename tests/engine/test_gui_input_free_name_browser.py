"""自動取名（app.js 的 nextFreeName，自動存檔存成新的一份、「複製這一間」都叫它）碰到最大安全整數的尾碼。

審查 #1443 第 8 條、#1456 第 7 條：尾碼走到 9007199254740992 之後加一不會變，迴圈一直查同一個名字、整頁卡死。
卡死的那一支不能在頁面上直接叫（頁面就跟著卡住、考卷等不回來）：把頁面上的那一支原文抄進一個背景執行緒
（Web Worker，瀏覽器的另一條執行緒）跑，等一下沒回就算卡死，收掉那條執行緒再判紅。
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import open_example_scheme
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

# 頁面上那一支的原文搬進背景執行緒：清單上有的名字照給，算過的沒有；等不到回覆就回 null（卡死）。
IN_WORKER = """async ([taken, asked]) => {
  const source = `const schemeNames = ${JSON.stringify(taken)}; const finishedNames = new Set();
    ${nextFreeName.toString()}
    onmessage = event => postMessage(event.data.map(name => nextFreeName(name)));`;
  const worker = new Worker(URL.createObjectURL(new Blob([source], {type: "text/javascript"})));
  try {
    return await new Promise(done => {
      worker.onmessage = event => done(event.data);
      worker.onerror = event => done(String(event.message));
      setTimeout(() => done(null), 3000);
      worker.postMessage(asked);
    });
  } finally { worker.terminate(); }
}"""


def test_free_name_moves_on_past_the_largest_safe_suffix(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """自動存檔（算過的 study-9007199254740990 改了）與「複製這一間」（r-9007199254740990）各一個：
    後面兩個尾碼都被用掉時，要換成還沒用過的小尾碼，不能卡死。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        taken = [f"{stem}-{number}" for stem in ("study", "r") for number in (9007199254740991, 9007199254740992)]
        asked = ["study-9007199254740990", "r-9007199254740990"]
        assert page.evaluate(IN_WORKER, [taken, asked]) == ["study-2", "r-2"]
        _assert_quiet(watched)
