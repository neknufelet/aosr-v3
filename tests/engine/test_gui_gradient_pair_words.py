"""#2208：同一次的兩份沒分出高下時，並排那一塊講的是哪一句、沒有一份被標「較好」。

只考字與標記，不為它開瀏覽器（#2072）：清單從正式路由拿，頁面自己的 ``pageJob`` 與 ``showPair`` 用 Node 跑，畫到最小的假畫面上。
分得出高下時的字級、排法與重新整理，在 ``test_gui_gradient_direct_browser`` 的真瀏覽器題裡。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from aosr.runtime import child_process_env
from tests.engine import _direct_page_case as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_direct import JOBS, VIEW, _served

STATIC = Path(__file__).resolve().parents[2] / "src" / "aosr" / "gui" / "static"
_SHOW = r"""
const fs = require("node:fs"), vm = require("node:vm"), read = name => fs.readFileSync(`${process.argv[1]}/${name}`, "utf8");
globalThis.window = globalThis;
const node = (tag, given = {}, ...children) => ({tag, ...given, children: children.flat().filter(Boolean), dataset: {}, textContent: "",
  replaceChildren(...next) { this.children = next; }, querySelector: () => null, querySelectorAll: () => []});
const nodes = {};
Object.assign(globalThis, {el: node, byId: id => nodes[id] ??= node("div"), say() {}, jobLost: () => false, brief: String, plainWords: String,
  durationWords: seconds => `${seconds} 秒`, document: {activeElement: null, body: null, addEventListener() {}}});
vm.runInThisContext(new RegExp("^function pageJob.*$", "m").exec(read("gradient.js"))[0]);
globalThis.given = JSON.parse(fs.readFileSync(0, "utf8"));
vm.runInThisContext("var knownJobs = given.jobs.map(pageJob), selectedJob = given.jobs[0].job_id, look = {runs: false};");
vm.runInThisContext(read("gradient_pair.js"));
vm.runInThisContext("showPair()");
const all = item => [item, ...(item.children || []).flatMap(all)], cards = nodes["pair-cards"].children;
const has = (item, name) => String(item.class ?? "").split(/\s+/).includes(name), better = items => items.filter(item => has(item, "pair-better")).map(item => item.text);
process.stdout.write(JSON.stringify({verdict: nodes["pair-verdict"].textContent, better: better(Object.values(nodes).flatMap(all)), cards: cards.map(card => ({
  job: card["data-job"], marked: has(card, "better"), better: better(all(card)), total: all(card).find(item => item.tag === "b").text}))}));
"""


def _shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, totals: tuple[float, float], state: str) -> tuple[str, list[dict[str, object]]]:
    """兩份都算完 04、伺服器判成 ``state``：並排那一塊寫的那一句，與每一份標了什麼。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, ids = case.both_recalculated(data_dir, launcher, (2.0, 3.0))
    case.judge_by(monkeypatch, dict(zip(ids, totals, strict=True)), state=state)
    with _served(data_dir, launcher) as page:
        listed = page.client.get(JOBS, headers=VIEW).json()
    done = subprocess.run(["node", "-e", _SHOW, str(STATIC)], input=json.dumps(listed), capture_output=True, text=True, encoding="utf-8",
                          env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    found = json.loads(done.stdout)
    assert [card["job"] for card in found["cards"]] == ids
    assert found["better"] == [text for card in found["cards"] for text in card["better"]]  # 卡片外面也不准有
    return found["verdict"], found["cards"]


@pytest.mark.parametrize(("state", "said"), [
    ("tied", "兩份的 04 總分一樣。"), ("same_spec", "兩份挑出同一套材料，結果一樣。"),
    ("not_comparable", "兩份的計算條件不同，不能比。"), ("unranked", "兩份都沒過 04 的底線，不比哪份好。")])
def test_no_run_is_called_better_without_a_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, said: str) -> None:
    verdict, cards = _shown(tmp_path, monkeypatch, (12.0, 12.0), state)
    assert verdict == said and [(card["marked"], card["better"], card["total"]) for card in cards] == [(False, [], "12.00")] * 2


def test_the_lower_total_is_the_one_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """對照：真的分得出高下時，同一條路標得出來，而且只標總分較低的那一份——上面四題的「沒有標」不是因為看不到標記。"""
    verdict, cards = _shown(tmp_path, monkeypatch, (12.5, 11.5), "decided")
    assert verdict == "用 04 總分比，搜尋分數只供參考。"
    assert [(card["marked"], card["better"], card["total"]) for card in cards] == [(False, [], "12.50"), (True, ["較好（總分較低）"], "11.50")]
