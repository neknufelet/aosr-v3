"""#2208 C3 接 C2：畫面上「兩份比哪份好」真的讀兩份搜尋資料夾裡的正式 04 來判，不是考卷給的總分。

兩份搜尋資料夾是手寫目標真的跑完的（真的帳本、結果檔、方案、終點紀錄），04 的報告照方案檔重組，只有低頻聲壓是公式；開服務是假的。
判定規則自己的題在 ``test_direct_endpoint_04``，這裡只考畫面讀到的跟判定說的一樣。資料全部自己編。
"""
from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import jax
import pytest

from aosr.gradient import formal_04
from tests.engine import _direct_page_case as page_case
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._formal_case import StageFour
from tests.engine._old_job_case import Record, nothing_written

BEST = (16000.0, 12000.0)  # 第一份、第二份選定的流阻率


@pytest.fixture(autouse=True, scope="module")
def _shared() -> Iterator[None]:
    from tests.engine._direct_search_case import one_plan
    from tests.engine._formal_case import one_version

    with jax.enable_x64(), one_plan(), one_version():
        yield


@pytest.fixture(scope="module")
def searches(tmp_path_factory: pytest.TempPathFactory) -> dict[float, Path]:
    from tests.engine._direct_search_case import searched

    root = tmp_path_factory.mktemp("searches")
    return {best: searched(root / f"{best:g}", best) for best in BEST}


def _bumpy(speaker: str, frequency_hz: float) -> float:
    """低頻起伏大得多：正式總分比較差。"""
    return 1.0 + 0.6 * math.cos(frequency_hz / 3.0)


def _uneven(speaker: str, frequency_hz: float) -> float:
    """左右聲道差六倍：踩到硬底線，沒有名次。"""
    return 6.0 if speaker == "left" else 1.0


class Pair:
    """同一次開的兩份，兩個搜尋都做完；04 由 :meth:`recalculates` 真的寫終點。"""

    def __init__(self, tmp_path: Path, searches: dict[float, Path], best: tuple[float, float]) -> None:
        from aosr.gradient.result_documents import read_direct_project

        self.launcher, self.data_dir = FakeLauncher(), page_case.one_room(tmp_path)
        self.jobs, ids = page_case.pair(self.data_dir, self.launcher)
        self.first, self.second = ids
        self.store, self.folders = formal_04.FormalStore(tmp_path / "shared"), dict[str, Path]()
        for job_id, chosen in zip(ids, best, strict=True):
            name = read_direct_project(searches[chosen]).gradient_id
            self.folders[job_id] = Path(shutil.copytree(searches[chosen], self.data_dir / "gradient" / job_id / "root" / name))
            page_case.ended(self.data_dir, self.launcher, job_id)

    def recalculates(self, job_id: str, run: StageFour) -> None:
        from aosr.gradient.direct_finish import run_direct_endpoint

        self.jobs.endpoint(job_id)
        run_direct_endpoint(self.folders[job_id], store=self.store, run=run)
        page_case.ended(self.data_dir, self.launcher, job_id)

    def seen(self) -> tuple[Record, list[Record]]:
        """列表上兩份各自的比較（要一樣）與分數。讀的不准寫任何檔。"""
        with nothing_written(self.data_dir):
            listed = cast(list[Record], self.jobs.page_listing()["jobs"])
        views = {str(item["job_id"]): item for item in listed}
        one, two = [cast(Record, views[job_id]["comparison"]) for job_id in (self.first, self.second)]
        assert one == two
        return one, [cast(Record, views[job_id]["scores"]) for job_id in (self.first, self.second)]


def test_the_page_names_the_one_with_the_lower_formal_total(tmp_path: Path, searches: dict[float, Path]) -> None:
    """兩份都算完：04 總分低的那一份標較好，畫面上兩個總分與原牆的總分就是終點紀錄裡那幾個數字。只算完一份時不說哪份好。"""
    from aosr.gradient.result_documents import read_direct_endpoint

    pair = Pair(tmp_path, searches, BEST)
    pair.recalculates(pair.second, StageFour())
    compared, (waiting, done) = pair.seen()
    assert compared == {"state": "incomplete", "winner": None} and waiting["stage_four"] is None and done["stage_four"] is not None
    pair.recalculates(pair.first, StageFour(sounds=_bumpy))
    compared, scores = pair.seen()
    records = [read_direct_endpoint(pair.folders[job_id]) for job_id in (pair.first, pair.second)]
    totals = [[None if run.scores is None else run.scores.total for run in (record.chosen, record.original)] for record in records]
    assert compared == {"state": "decided", "winner": pair.second}
    assert [[row["stage_four"], row["original"]] for row in scores] == totals
    assert cast(float, scores[0]["stage_four"]) > cast(float, scores[1]["stage_four"])


def test_ties_and_the_same_pick_have_no_winner(tmp_path: Path, searches: dict[float, Path]) -> None:
    """總分一樣是平手；兩份選到同一份規格就說同一份。"""
    for name, best, state in (("tied", BEST, "tied"), ("same", (16000.0, 16000.0), "same_spec")):
        pair = Pair(tmp_path / name, searches, best)
        for job_id in (pair.first, pair.second):
            pair.recalculates(job_id, StageFour())
        assert pair.seen()[0] == {"state": state, "winner": None}


def test_floors_and_another_version_have_no_winner(tmp_path: Path, searches: dict[float, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份都踩到硬底線就沒有名次；兩份之間計算程式更新過，04 不是同一版，不能比。"""
    pair = Pair(tmp_path / "floor", searches, BEST)
    for job_id in (pair.first, pair.second):
        pair.recalculates(job_id, StageFour(sounds=_uneven))
    assert pair.seen()[0] == {"state": "unranked", "winner": None}
    pair = Pair(tmp_path / "version", searches, BEST)
    pair.recalculates(pair.first, StageFour())
    now, newer = formal_04.formal_version, "calc-v1:" + "0" * 64
    monkeypatch.setattr(formal_04, "formal_version", lambda purpose, **given: now(purpose, **given).model_copy(update={"program_fingerprint": newer}))
    pair.recalculates(pair.second, StageFour(program_fingerprint=newer))
    assert pair.seen()[0] == {"state": "not_comparable", "winner": None}


def test_a_stopped_or_failed_one_and_a_changed_report_have_no_winner(tmp_path: Path, searches: dict[float, Path]) -> None:
    """有一份算 04 時被停、沒算成，或算完之後報告被改過：都不說哪份好。"""
    from aosr.gradient.cli import EXIT_STOPPED

    for name, code, state in (("stopped", EXIT_STOPPED, "stopped"), ("failed", 1, "failed")):
        pair = Pair(tmp_path / name, searches, BEST)
        pair.recalculates(pair.first, StageFour())
        pair.jobs.endpoint(pair.second)
        page_case.ended(pair.data_dir, pair.launcher, pair.second, code)
        assert pair.seen()[0] == {"state": state, "winner": None}
    pair = Pair(tmp_path / "changed", searches, BEST)
    for job_id in (pair.first, pair.second):
        pair.recalculates(job_id, StageFour(sounds=_bumpy) if job_id == pair.first else StageFour())
    assert pair.seen()[0]["state"] == "decided"
    report = pair.folders[pair.first] / "stage-four-chosen.json"
    report.write_text(json.dumps(json.loads(report.read_bytes()) | {"tampered": True}), encoding="utf-8")
    assert pair.seen()[0]["winner"] is None and pair.seen()[0]["state"] != "decided"


def test_one_press_on_the_real_page_ends_with_the_better_one_in_04(tmp_path: Path, searches: dict[float, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """從頭走到尾，沒有一處替工作補「同一次」的代號：真的預覽 → 按一次開始 → 兩個搜尋做完 → 自動一份一份算正式 04 → 比出較好的那一份、放進 04。
    兩張卡是考卷說的、開服務是假的；搜尋資料夾是手寫目標真的跑完的。真的兩張顯卡另外驗（#2083）。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import read_direct_endpoint, read_direct_project
    from tests.engine.test_gui_gradient_direct import _items, _placed, _served

    chain, store = page_case.Chain(monkeypatch), formal_04.FormalStore(tmp_path / "shared")
    with _served(page_case.one_room(tmp_path), chain, cards=2) as page:
        assert page.start(page.shown(), parameters={"carry_on": True}).status_code == 200
        ids = [unit.split("-")[2] for unit, *_ in chain.launched]
        assert len(set(ids)) == 2 and len({str(item["group"]) for item in page.client.get("/api/gradient/jobs").json()["jobs"]}) == 1
        folders = {}
        for job_id, best in zip(ids, BEST, strict=True):
            name = read_direct_project(searches[best]).gradient_id
            folders[job_id] = Path(shutil.copytree(searches[best], page.data_dir / "gradient" / job_id / "root" / name))
            assert _items(page)[job_id]["comparison"] == {"state": "incomplete", "winner": None}
            chain.ends(job_id)
        for job_id, run in zip(ids, (StageFour(sounds=_bumpy), StageFour()), strict=True):
            assert chain.opened()[-1] == f"{job_id}-1" and _placed(page.data_dir) == []  # 04 一份一份自動接著算
            run_direct_endpoint(folders[job_id], store=store, run=run)
            chain.ends(job_id)
        items = _items(page)
        totals = [read_direct_endpoint(folders[job_id]).chosen.scores for job_id in ids]
        assert all(total is not None for total in totals) and len(chain.launched) == 4
        assert [cast(Record, items[job_id]["scores"])["stage_four"] for job_id in ids] == [total.total for total in totals if total is not None]
        assert [items[job_id]["comparison"] for job_id in ids] == [{"state": "decided", "winner": ids[1]}] * 2
        assert _placed(page.data_dir) == [ids[1]]


@pytest.mark.parametrize("mixed", (False, True))
def test_a_read_only_job_claiming_the_batch_takes_nothing_from_the_pair(tmp_path: Path, searches: dict[float, Path], monkeypatch: pytest.MonkeyPatch,
                                                                        mixed: bool) -> None:
    """磁碟上多一份只准看的、自稱跟這兩份同一次：比完的兩份逐欄不變，較好的還是那一份、還在 04；舊的那一份不寫一個字、自己也不算哪一次的。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import read_direct_project
    from tests.engine.test_gui_gradient_direct import OLD, _items, _placed, _served

    chain, store = page_case.Chain(monkeypatch), formal_04.FormalStore(tmp_path / "shared")
    with _served(page_case.one_room(tmp_path), chain, cards=2) as page:
        assert page.start(page.shown(), parameters={"carry_on": True}).status_code == 200
        ids, folders = [unit.split("-")[2] for unit, *_ in chain.launched], {}
        for job_id, best in zip(ids, BEST, strict=True):
            name = read_direct_project(searches[best]).gradient_id
            folders[job_id] = Path(shutil.copytree(searches[best], page.data_dir / "gradient" / job_id / "root" / name))
            chain.ends(job_id)
        for job_id, run in zip(ids, (StageFour(sounds=_bumpy), StageFour()), strict=True):
            run_direct_endpoint(folders[job_id], store=store, run=run)
            chain.ends(job_id)

        def seen() -> dict[str, Record]:
            items = _items(page)
            for item in items.values():
                cast(Record, item["run"]).pop("elapsed_s")  # 只有「到現在幾秒」會自己變
            return items
        before = seen()
        assert [before[job_id]["comparison"] for job_id in ids] == [{"state": "decided", "winner": ids[1]}] * 2
        page_case.read_only_claim(page.data_dir, OLD, ids[0], mixed=mixed)
        with nothing_written(page.data_dir):
            after = seen()
        old = after.pop(OLD)
        assert after == before and _placed(page.data_dir) == [ids[1]]
        assert old["read_only"] is True and "comparison" not in old and "group" not in cast(Record, old["run"])
