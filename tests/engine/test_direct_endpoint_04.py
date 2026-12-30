"""#2208 C2：直接求解的終點。選定規格與原牆各跑一次未注入的正式 04，兩份規格只照正式 04 分高下。

這裡的題共用一份 04：同一條正式管線，只把解聲壓那一步換成自由場公式（:func:`tests.engine._formal_case.unsolved`），不必每題真解一次；
真的解的在 ``test_formal_04_real_report``，搜尋資料夾那一側的核對在 ``test_direct_finish``。資料全部自己編，沒有客戶的房間。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import cast

import jax
import numpy as np
import pytest

from aosr.gradient import folder_files, formal_04, formal_verdict
from aosr.gradient.direct_finish import run_direct_endpoint
from aosr.gradient.direct_report import endpoint_lines, report_text
from aosr.gradient.formal_records import FORMAL_CATEGORIES
from aosr.gradient.legacy_documents import read_legacy_endpoint
from aosr.gradient.result_documents import DirectEndpointRecord, endpoint_stale_reasons, read_direct_endpoint
from aosr.gui.zone_design import write_design
from aosr.physics import fem_batch
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON
from tests.engine._formal_case import (
    OTHER_SPEC, SIX, SPEC, StageFour, as_scheme, changed_pressure, context, one_version, room, unsolved, wall_result,
)
from tests.engine._gradient_gui_cases import NAME, SEARCH, _design, _scheme
from tests.engine._old_job_case import Record, compact, nothing_written, write_job, write_search


@pytest.fixture(autouse=True, scope="module")
def _shared() -> Iterator[None]:
    from tests.engine._direct_search_case import one_plan

    with jax.enable_x64(), one_plan(), one_version():
        yield


@pytest.fixture(scope="module")
def wall() -> SchemeResult:
    """切角小房原牆的一份 04（自由場聲壓）；下面的題拿它換材料、換代號。"""
    return wall_result()


@pytest.fixture(scope="module")
def rough() -> SchemeResult:
    """同一間房、低頻起伏大得多的一份：正式總分比 ``wall`` 高（比較差），其他條件全同。"""
    return unsolved(lambda speaker, frequency: 1.0 + 0.6 * float(np.cos(frequency / 3.0)))


@pytest.fixture(scope="module")
def uneven() -> SchemeResult:
    """左聲道大六倍的一份：左右聲道差踩到正式評分的硬底線，淘汰、沒有總分。"""
    return unsolved(lambda speaker, frequency: 6.0 if speaker == "left" else 1.0)


class Counter:
    """頂替真的去算的那一步：記每一次算的是哪一份方案。``fail`` 點名的方案丟錯。"""

    def __init__(self, base: SchemeResult) -> None:
        self.base, self.calls = base, []  # type: tuple[SchemeResult, list[Scheme]]
        self.fail: Callable[[Scheme], bool] = lambda scheme: False
        self.slow = threading.Event()
        self.slow.set()

    def __call__(self, scheme: Scheme, wanted: formal_04.FormalContext) -> SchemeResult:
        self.calls.append(scheme)
        self.slow.wait(20)
        if self.fail(scheme):
            raise RuntimeError("網格切不出來")
        return as_scheme(self.base, scheme)

    def original(self) -> int:
        return sum("mounted_on_wall" not in scheme.model_dump_json() for scheme in self.calls)


@pytest.fixture
def counted(wall: SchemeResult) -> Counter:
    return Counter(wall)


# ---- 一、不收任何搜尋算出來的能量或聲壓 ----

def test_given_energies_are_refused_before_anything_is_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    """純能量、帶聲壓的能量、空的對照表：給了就當場丟錯，一次 04 都不算。"""
    called: list[object] = []
    monkeypatch.setattr(formal_04, "run_scheme", lambda *given, **rest: called.append(given))
    energies = {("left", "main"): (1.0, 2.0)}
    carried = {("left", "main"): fem_batch.FemEnergyValues((1.0, 4.0), (1.0 + 0j, 2.0 + 0j))}
    for given in (energies, carried, {}):
        with pytest.raises(formal_04.InjectedFem):
            formal_04.formal_04(room("a"), context(), fem_energies=given)
    assert called == []


INJECTED: dict[str, tuple[Callable[[float, complex], tuple[float | None, float | None]], bool]] = {
    "energy-only": (lambda frequency, value: (None, None), False),
    "partly-missing": (lambda frequency, value: (None, None) if frequency < 30.0 else (value.real, value.imag), False),
    "square-root": (lambda frequency, value: (abs(value), 0.0), True),
    "one-phase": (lambda frequency, value: (abs(value) * float(np.cos(0.7)), abs(value) * float(np.sin(0.7))), True),
    "other-pressure": (lambda frequency, value: (2.0 * value.real, value.imag), False)}


@pytest.mark.parametrize("shape", INJECTED)
def test_injected_low_frequency_is_caught_wherever_it_comes_in(wall: SchemeResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              shape: str) -> None:
    """管線被人塞了能量、或拿能量開根號頂替複數聲壓：算完、沿用、寫進共用夾、比高下，每一關都認得出。
    開根號那兩種的能量也照新的聲壓走，只剩相位認得出來。"""
    change, follows = INJECTED[shape]
    scheme, bad = room("wall"), changed_pressure(wall, change, energy_follows=follows)
    key = formal_04.formal_key(scheme, formal_04.result_version(wall))
    monkeypatch.setattr(formal_04, "run_scheme", lambda scheme, **rest: as_scheme(bad, scheme))
    store = formal_04.FormalStore(tmp_path / "shared")
    candidates = (formal_verdict.FormalCandidate("甲", bad, wall), formal_verdict.FormalCandidate("乙", wall, wall))
    for attempt in (lambda: formal_04.formal_04(scheme, context()), lambda: store.write(key, bad),
                    lambda: formal_04.run_formal((scheme,), context(), store=store),
                    lambda: formal_04.run_formal((scheme,), context(), store=store, reuse=lambda scheme, version: bad),
                    lambda: formal_verdict.formal_verdict(candidates)):
        with pytest.raises(formal_04.InjectedFem):
            attempt()
    assert store.read(key) is None and formal_04.refuse_injected(wall).pressure.shape == (94, 2, 7)


# ---- 二、從搜尋資料夾到終點 ----

@pytest.fixture(scope="module")
def searches(tmp_path_factory: pytest.TempPathFactory) -> dict[float, Path]:
    from tests.engine._direct_search_case import searched

    root = tmp_path_factory.mktemp("searches")
    return {best: searched(root / f"{best:g}", best) for best in (12000.0, 16000.0)}


@pytest.fixture
def folders(searches: dict[float, Path], tmp_path: Path) -> dict[float, Path]:
    """兩場搜尋選了兩個不同的規格，原牆是同一份；每題各拿一份抄本。"""
    return {best: Path(shutil.copytree(folder, tmp_path / folder.name)) for best, folder in searches.items()}


def test_search_pressure_is_only_listed_next_to_the_formal_one(folders: dict[float, Path], tmp_path: Path) -> None:
    """搜尋交來的複數聲壓只拿來列差多少：整份大 0.5 dB 就列 0.5 dB，04 的命令列一格都沒多。喇叭順序不同，照代號對。"""
    folder, plain, louder_run = folders[16000.0], StageFour(), StageFour()
    before = run_direct_endpoint(Path(shutil.copytree(folder, tmp_path / "plain")), run=plain)
    formal = formal_04.refuse_injected(SchemeResult.model_validate_json((tmp_path / "plain" / before.chosen.report_file).read_bytes()))
    louder = formal._replace(pressure=formal.pressure[:, ::-1] * 10 ** (0.5 / 20), speaker_ids=formal.speaker_ids[::-1])
    record = run_direct_endpoint(folder, search_pressure=louder, run=louder_run)
    assert before.pressure_gap is None and [[Path(item).name for item in asked] for asked in louder_run.asked] == [
        [Path(item).name for item in asked] for asked in plain.asked]
    gap = record.pressure_gap
    assert gap is not None and gap.points == formal.pressure.size and gap.max_below_100_hz_db is not None
    assert (gap.mean_db, gap.max_db, gap.max_below_100_hz_db) == pytest.approx((0.5, 0.5, 0.5), abs=1e-9)
    assert "平均差 0.5 dB" in report_text(folder)
    for wrong in (louder._replace(frequencies_hz=louder.frequencies_hz[:-1]), louder._replace(receiver_ids=("x",) * len(louder.receiver_ids))):
        with pytest.raises(ValueError, match="不能逐頻比"):
            formal_04.pressure_gap(wrong, formal)


def test_two_searches_sharing_one_wall_cost_two_plus_one(folders: dict[float, Path], tmp_path: Path) -> None:
    """冷機兩份不同規格、同一份原牆：2＋1 次；全部再來一遍 0 次。兩份終點記的原牆是同一把鑰匙，比較身分整份相等，
    沿用的那一份在自己的資料夾裡也有方案檔與報告檔，照樣判得出高下。"""
    store, run = formal_04.FormalStore(tmp_path / "shared"), StageFour()
    records = [run_direct_endpoint(folder, store=store, run=run) for folder in folders.values()]
    assert [Path(asked[1]).name for asked in run.asked] == ["scheme-endpoint.json", "scheme-original.json", "scheme-endpoint.json"]
    assert [(record.chosen.reused, record.original.reused) for record in records] == [(False, False), (False, True)]
    assert records[0].comparison == records[1].comparison and records[0].comparison is not None
    assert records[0].chosen.key != records[1].chosen.key and records[0].original.key == records[1].original.key
    found = [formal_verdict.formal_candidate(folder, name) for folder, name in zip(folders.values(), "甲乙", strict=True)]
    assert [item.error for item in found] == [None, None] and formal_verdict.formal_verdict(found).state == "tied"  # 兩份的數字本來就同一份
    for folder in folders.values():
        (folder / "endpoint.json").unlink()
        again = run_direct_endpoint(folder, store=store, run=run)
        assert (again.chosen.reused, again.original.reused) == (True, True) and "沿用同一版" in report_text(folder)
    assert len(run.asked) == 3


def test_the_same_spec_twice_is_computed_once_and_agrees_everywhere(folders: dict[float, Path], tmp_path: Path) -> None:
    """兩次搜尋選到同一份規格：1＋1 次，鑰匙、分數、身分全部相等，判成同一份規格、沒有勝者。"""
    store, run = formal_04.FormalStore(tmp_path / "shared"), StageFour()
    twins = [folders[16000.0], Path(shutil.copytree(folders[16000.0], tmp_path / "twin"))]
    one, two = [run_direct_endpoint(folder, store=store, run=run) for folder in twins]
    assert len(run.asked) == 2
    assert (one.chosen.key, one.chosen.scores, one.original.key, one.original.scores, one.comparison) == (
        two.chosen.key, two.chosen.scores, two.original.key, two.original.scores, two.comparison)
    verdict = formal_verdict.formal_verdict([formal_verdict.formal_candidate(folder, name) for folder, name in zip(twins, "甲乙", strict=True)])
    assert (verdict.state, verdict.winner) == ("same_spec", None)


def test_a_result_from_another_device_is_not_handed_over(folders: dict[float, Path], tmp_path: Path) -> None:
    """共用夾裡那一份是用處理器算的，這一次要用顯卡：不拿來頂替，照樣各算一次。"""
    store = formal_04.FormalStore(tmp_path / "shared")
    run_direct_endpoint(folders[12000.0], store=store, run=StageFour())
    run = StageFour(fem_device="gpu")
    record = run_direct_endpoint(folders[16000.0], device="gpu", store=store, run=run)
    assert len(run.asked) == 2 and (record.device, record.original.reused) == ("gpu", False)


def test_a_failed_wall_writes_no_endpoint_and_the_retry_keeps_the_finished_half(folders: dict[float, Path]) -> None:
    """原牆那一份失敗：不寫 endpoint.json、階段檔拿掉、比較時算沒算完；重試只補原牆，選定規格不重算。"""
    folder, good, bad = folders[16000.0], StageFour(), StageFour(code=1)

    def half(arguments: Sequence[str]) -> tuple[int, str]:
        return (bad if "original" in Path(arguments[1]).name else good)(arguments)
    with pytest.raises(formal_04.FormalRunFailed, match="它印的最後一句"):
        run_direct_endpoint(folder, run=half)
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}
    assert formal_verdict.formal_candidate(folder, "甲") == formal_verdict.FormalCandidate("甲")
    again = StageFour()
    record = run_direct_endpoint(folder, run=again)
    assert [Path(asked[1]).name for asked in again.asked] == ["scheme-original.json"]
    assert (record.chosen.reused, record.original.reused) == (True, False)


@pytest.fixture(scope="module")
def finished(searches: dict[float, Path], tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, DirectEndpointRecord]:
    folder = Path(shutil.copytree(searches[16000.0], tmp_path_factory.mktemp("finished") / "search"))
    return folder, run_direct_endpoint(folder, run=StageFour())


@pytest.mark.parametrize("name", ("ledger.jsonl", "templates.jsonl", "result.json", "scheme-endpoint.json", "scheme-original.json",
                                  "stage-four-chosen.json", "stage-four-original.json"))
def test_a_changed_file_makes_the_endpoint_stale(finished: tuple[Path, DirectEndpointRecord], tmp_path: Path, name: str) -> None:
    """終點綁的七份檔改一份就過期：比較算失敗、報告印過期；沒改的時候都算數。"""
    folder, record = Path(shutil.copytree(finished[0], tmp_path / "search")), finished[1]
    assert endpoint_stale_reasons(folder, record.gradient_id, record) == [] and "過期" not in report_text(folder)
    with (folder / name).open("ab") as stream:
        stream.write(b" \n")
    assert len(endpoint_stale_reasons(folder, record.gradient_id, record)) == 1
    assert formal_verdict.formal_candidate(folder, "甲").error
    if name not in ("ledger.jsonl", "templates.jsonl"):  # 帳本改過的，結果那一段就先講了
        assert "已經過期" in report_text(folder)


def test_the_new_section_shows_six_scores_validity_and_both_gaps(finished: tuple[Path, DirectEndpointRecord]) -> None:
    """新的一節：六類各一列、有沒有評出來、比原牆改善、搜尋減正式；沒有替身的字。"""
    folder, record = finished
    assert read_direct_endpoint(folder) == record
    assert record.chosen.scores is not None and record.search_total is not None and record.chosen.scores.total is not None
    lines = endpoint_lines(record)
    for label in ("音色平衡", "聆聽區穩定性", "反射與回聲", "殘響", "聲道匹配", "低頻頻響"):
        assert sum(line.startswith(f"    {label}｜") for line in lines) == 1, label
    whole = report_text(folder)
    assert "\n".join(lines) in whole and not any(word in whole for word in ("替身", "reduced", "surrogate"))
    assert f"搜尋減正式 {record.search_total - record.chosen.scores.total:+.12g}" in whole and "以正式 04 為準" in whole
    assert (record.exported_scheme, record.exported_scheme_sha256) == (record.chosen.scheme_file, record.chosen.scheme_sha256)


# ---- 三、恰好算幾次，誰是誰 ----

def test_one_call_with_both_specs_also_costs_two_plus_one(counted: Counter) -> None:
    """不經共用夾、一次交四份方案（各帶自己的原牆）也只算三份；方案代號不同不算不同內容。"""
    schemes = [room(name, spec=spec) for name, spec in (("a", SPEC), ("a-wall", None), ("b", OTHER_SPEC), ("b-wall", None))]
    outcomes = formal_04.run_formal(schemes, context(), compute=counted)
    assert (len(counted.calls), counted.original(), {item.state for item in outcomes.values()}) == (3, 1, {"done"})


def test_two_workers_at_the_same_time_share_one_wall(counted: Counter, tmp_path: Path) -> None:
    """兩個同時要同一份原牆：一個算、一個等，還是只算一次。"""
    counted.slow.clear()
    results: list[formal_04.FormalOutcome] = []

    def work(name: str) -> None:
        store = formal_04.FormalStore(tmp_path / "shared")
        results.extend(formal_04.run_formal((room(name),), context(), compute=counted, store=store).values())
    threads = [threading.Thread(target=work, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(0.5)
    counted.slow.set()
    for thread in threads:
        thread.join(60)
    assert len(counted.calls) == 1 and sorted(item.reused for item in results) == [False, True]


def test_stopping_opens_no_new_run(counted: Counter) -> None:
    """收到停止之後不再開新的；已經算好的留著。失敗的那一份記原因，其他份照算。"""
    schemes = (room("a", spec=SPEC), room("w"))
    outcomes = formal_04.run_formal(schemes, context(), compute=counted, should_stop=lambda: len(counted.calls) >= 1)
    assert [item.state for item in outcomes.values()] == ["done", "stopped"] and len(counted.calls) == 1
    counted.fail = lambda scheme: "mounted_on_wall" in scheme.model_dump_json()
    broken, fine = formal_04.run_formal(schemes, context(), compute=counted).values()
    assert (broken.state, broken.error, fine.state) == ("failed", "RuntimeError：網格切不出來", "done")


def test_another_identity_can_not_stand_in(counted: Counter, wall: SchemeResult, tmp_path: Path) -> None:
    """換材料、換評分設定、換程式版本、被改過的檔：都不准拿來頂替，要自己重算。"""
    scheme, version = room("a"), context().version
    key = formal_04.formal_key(scheme, version)
    same = as_scheme(wall, scheme)
    older = same.model_copy(update={"program_fingerprint": "calc-v1:" + "0" * 64})
    other = as_scheme(wall, room("a", back=70.0))
    for given, computed in ((same, 0), (older, 1), (other, 1)):
        counted.calls.clear()
        handed = {"a": given}
        (outcome,) = formal_04.run_formal((scheme,), context(), compute=counted,
                                          reuse=lambda wanted, version: handed[wanted.scheme_id]).values()
        assert (len(counted.calls), outcome.reused, outcome.state) == (computed, computed == 0, "done"), given.program_fingerprint
    for change in ({"program_fingerprint": "calc-v1:" + "0" * 64}, {"physics_identity": "phys-v1:" + "0" * 64},
                   {"purpose_settings_fingerprint": "0" * 64}):
        assert formal_04.formal_key(scheme, version.model_copy(update=change)) != key
    with pytest.raises(ValueError, match="不是同一份內容"):
        formal_04.relabelled(other, scheme)

    store = formal_04.FormalStore(tmp_path / "shared")
    with store.holding(key):
        store.write(key, same)
    assert store.read(key) == same
    receipt = store.path(key).with_name(f"{key}.receipt.json")
    fake = other.model_dump_json()
    store.path(key).write_text(fake, encoding="utf-8")
    assert store.read(key) is None  # 結果檔被換掉
    receipt.write_text(compact(json.loads(receipt.read_bytes()) | {"result_sha256": hashlib.sha256(fake.encode()).hexdigest()}), encoding="utf-8")
    assert store.read(key) is None  # 連收據一起改，內容還是別份的
    receipt.unlink()
    assert store.read(key) is None  # 寫到一半


# ---- 四、哪一份比較好 ----

@pytest.fixture
def specs(wall: SchemeResult, rough: SchemeResult) -> tuple[SchemeResult, SchemeResult, SchemeResult]:
    """兩份不同規格與它們共同的原牆；甲的正式總分比乙低。"""
    return as_scheme(wall, room("a", spec=SPEC)), as_scheme(rough, room("b", spec=OTHER_SPEC)), wall


def test_formal_04_beats_the_search_scores(specs: tuple[SchemeResult, SchemeResult, SchemeResult]) -> None:
    """搜尋說乙好、正式 04 說甲好：勝者是甲，先後順序不影響；搜尋分數只列出來。"""
    better, worse, base = specs
    pair = (formal_verdict.FormalCandidate("甲", better, base, search_total=9.0), formal_verdict.FormalCandidate("乙", worse, base, search_total=1.0))
    for given in (pair, pair[::-1]):
        verdict = formal_verdict.formal_verdict(given)
        assert (verdict.state, verdict.winner) == ("decided", "甲") and verdict.identity is not None
        rows = {row.name: row for row in verdict.rows}
        assert rows["乙"].scores is not None and rows["乙"].search_gap == 1.0 - cast(float, rows["乙"].scores.total)
        assert rows["甲"].improvement == 0.0 and cast(float, rows["乙"].improvement) < 0.0


def test_no_winner_unless_both_are_finished_and_comparable(specs: tuple[SchemeResult, SchemeResult, SchemeResult],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """平手、有一份失敗、沒算完、被停、只有一份、版本不同、原牆不同、用途設定改過：一律沒有勝者，每一種講得出原因。"""
    better, worse, base = specs
    make = formal_verdict.FormalCandidate
    first = make("甲", better, base, search_total=1.0)
    older = {"program_fingerprint": "calc-v1:" + "0" * 64}
    other_wall = as_scheme(base, room("w", back=70.0))
    moved = room("b", spec=OTHER_SPEC)
    speakers = {name: point.model_copy(update={"z": point.z + 0.1}) if hasattr(point, "model_copy") else type(point)(point.x, point.y, point.z + 0.1)
                for name, point in moved.speakers.items()}
    elsewhere = [Scheme.model_validate(scheme.model_copy(update={"speakers": speakers}).model_dump()) for scheme in (moved, base.scheme)]
    # 位置不同的兩份只改方案那一格：比較身分只看方案，不看裡面的數字。
    far = make("乙", worse.model_copy(update={"scheme": elsewhere[0]}), base.model_copy(update={"scheme": elsewhere[1]}))
    cases: list[tuple[str, Sequence[formal_verdict.FormalCandidate], bool, str]] = [
        ("tied", (first, make("乙", as_scheme(base, worse.scheme), base)), False, "總分相同"),
        ("failed", (first, make("乙", error="網格切不出來")), False, "乙"),
        ("failed", (first, make("乙", worse, None, error="原牆沒算成")), False, "乙"),
        ("incomplete", (first, make("乙")), False, "還沒"),
        ("incomplete", (first, make("乙", worse, None)), False, "還沒"),
        ("incomplete", (first,), False, "還沒"),
        ("stopped", (first, make("乙", worse, base)), True, "停"),
        ("stopped", (first, make("乙", worse, base, stopped=True)), False, "停"),
        ("not_comparable", (first, make("乙", worse.model_copy(update=older), base.model_copy(update=older))), False, "同一版"),
        ("not_comparable", (first, make("乙", worse, base.model_copy(update=older))), False, "同一版"),
        ("not_comparable", (first, make("乙", worse, other_wall)), False, "原牆"),
        ("not_comparable", (first, far), False, "不"),
        ("same_spec", (first, make("乙", better, base)), False, "同一份規格"),
    ]
    for state, given, stopped, words in cases:
        verdict = formal_verdict.formal_verdict(given, stopped=stopped)
        assert (verdict.state, verdict.winner) == (state, None) and words in verdict.reason, (state, verdict.reason)
    with pytest.raises(ValueError, match="分出高下才有勝者"):
        formal_verdict.FormalVerdict(state="tied", reason="x", winner="甲", rows=())


def test_an_unfinished_category_or_a_floor_never_wins(specs: tuple[SchemeResult, SchemeResult, SchemeResult], uneven: SchemeResult) -> None:
    """乙少了必評的一類（音色）：排不進同一張表，沒有勝者。踩到硬底線的照正式排名淘汰：跟沒踩到的比，勝者是沒踩到的；兩份都踩到就沒有。"""
    better, worse, base = specs
    out = [as_scheme(uneven, room(name, spec=spec)) for name, spec in (("c", (0.05, 0.02)), ("d", (0.05, 0.03)))]
    scores = formal_04.formal_scores(out[0])
    assert (scores.status, scores.total) == ("eliminated", None) and len(scores.floor_breaches) >= 1
    assert scores.categories[SIX[4]] is not None and scores.categories[SIX[2]] is None
    evaluations = tuple(item for item in worse.candidate.evaluations if item.category.value != SIX[0])
    short = worse.model_copy(update={"candidate": worse.candidate.model_copy(update={"evaluations": evaluations})})
    make = formal_verdict.FormalCandidate
    verdict = formal_verdict.formal_verdict((make("甲", better, base), make("乙", short, base)))
    assert verdict.winner is None and verdict.state in ("incomplete", "not_comparable"), verdict
    one = formal_verdict.formal_verdict((make("乙", worse, base), make("丙", out[0], base)))
    assert (one.state, one.winner) == ("decided", "乙") and "丙 踩到硬底線" in one.reason
    both = formal_verdict.formal_verdict((make("丙", out[0], base), make("丁", out[1], base)))
    assert (both.state, both.winner) == ("unranked", None)


def test_the_comparison_identity_binds_everything_but_the_wall_materials() -> None:
    """換構造不影響身分；換原牆、喇叭、座位、用途設定、程式版本任何一樣就是另一個身分；選定與原牆不只差材料就不給身分。"""
    version = context().version
    base, spec = room("w"), room("a", spec=SPEC)
    first = formal_04.formal_comparison_identity(spec, base, version)
    assert first == formal_04.formal_comparison_identity(room("b", spec=OTHER_SPEC), base, version)
    others = [formal_04.formal_comparison_identity(spec, room("w", back=70.0), version),
              formal_04.formal_comparison_identity(room("a", cut=False, spec=SPEC), room("w", cut=False), version),
              formal_04.formal_comparison_identity(spec, base, version.model_copy(update={"program_fingerprint": "calc-v1:" + "0" * 64}))]
    assert len({item.digest for item in (first, *others)}) == 4
    with pytest.raises(ValueError, match="不只差牆面材料"):
        formal_04.formal_comparison_identity(spec, room("w", cut=False), version)


# ---- 五、舊的只讀，新的寫 v7 ----

def _data(tmp_path: Path) -> Path:
    """網頁資料夾：一間分區的房與它的設計；舊工作的外殼抄這兩份。"""
    data_dir, scheme = tmp_path / "data", _scheme()
    for name in ("schemes", "designs"):
        (data_dir / name).mkdir(parents=True)
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, _design(SEARCH), scheme)
    return data_dir


def _old_six(version: int) -> Record:
    """v5、v6 才有的六類那一格（數字自己編）：v5 照舊的那一組分數、沒有實作差的最後一類；v6 記低頻三軸。"""
    axes: Record = ({"low_frequency_objective": 9.0, "proxy_db": 1.0} if version == 5 else {"low_frequency_axes": [1.0, 4.5, 2.5]})
    scores: Record = {"categories": [3.0, 1.0, 0.5, 0.25, 0.75, 8.0], "objective_total": 12.0, "product_total": 12.0} | axes
    compared: Record = {
        "reduced": scores, "full": scores, "surrogate_difference": 0.0, "numpy_categories": [2.5, 1.0, 0.5, 0.5, 0.75, 41.0],
        "numpy_total": 20.0, "numpy_unavailable_reason": None, "implementation_difference": 0.4375 if version == 5 else -8.0,
        "implementation_categories": [0.5, 0.0, 0.0, -0.25, 0.0, None if version == 5 else -33.0]}
    return {"search_range_hz": [30.0, 300.0], "product_range_hz": [20.0, 300.0], "endpoint": compared, "baseline": compared}


def test_an_old_folder_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    """舊流程、混版的資料夾：直解終點在寫任何檔、算任何 04 之前就拒絕；共用夾也不准開在舊資料夾裡。"""
    data_dir, run = _data(tmp_path), StageFour()
    old = write_search(write_job(data_dir, "1" * 32, NAME))
    mixed = write_search(write_job(data_dir, "2" * 32, NAME))
    (mixed / "result.json").write_text(compact({"format_version": "aosr.material_gradient_result.v11"}), encoding="utf-8")
    with nothing_written(data_dir):
        for folder in (old, mixed):
            with pytest.raises(folder_files.ReadOnlyFolder):
                run_direct_endpoint(folder, run=run)
            with pytest.raises(folder_files.ReadOnlyFolder), formal_04.FormalStore(folder / "formal-04").holding("0" * 64):
                raise AssertionError("在舊資料夾裡開了共用夾")
            with pytest.raises(folder_files.ReadOnlyFolder):
                read_direct_endpoint(folder)
    assert run.asked == []


@pytest.mark.parametrize("version", (6, 5, 4, 3, 2))
def test_old_endpoints_are_still_read_and_shown(tmp_path: Path, version: int) -> None:
    """v2～v6 的舊終點照舊讀得回（匯出的是哪一份方案、核的是哪一份結果），報告照舊認得出這是舊流程、講得出哪天算完；
    讀的過程不寫檔，直解的讀者不收。當年逐頻比替身那幾行，現行報告不再印。"""
    document = json.loads(SNAPSHOT_JSON)["record"]
    if version >= 5:
        document["six_category"] = _old_six(version)
    if version <= 3:
        for part in ("report", "baseline", "improvement"):
            del document[part]["below_scoring"]
    if version == 2:
        for part in ("report", "baseline", "improvement"):
            for name in [name for name in document[part] if "proxy" in name or "objective_total" in name or "interior_max" in name]:
                del document[part][name]
    folder = write_search(write_job(_data(tmp_path), "1" * 32, NAME))
    without = report_text(folder).splitlines()
    written = document | {"format_version": f"aosr.material_gradient_endpoint.v{version}"}
    (folder / "endpoint.json").write_text(compact(written), encoding="utf-8")
    with nothing_written(tmp_path):
        read = read_legacy_endpoint(folder)
        shown = report_text(folder).splitlines()
        with pytest.raises(folder_files.ReadOnlyFolder, match=folder_files.LEGACY_TEXT):
            read_direct_endpoint(folder)
    assert read.model_dump() == {name: written[name] for name in type(read).model_fields}
    assert read.format_version.endswith(f".v{version}") and read.exported_scheme == "scheme-endpoint.json"
    assert "舊流程，只能看" in shown[0] and shown[:-1] == without[:-1]
    assert shown[-1].startswith(f"終點 {document['finished_at']}：") and str(document["finished_at"]) not in "".join(without)


# ---- 六、誰載入誰 ----

def test_the_page_can_judge_without_the_solver() -> None:
    """網頁行程要用的比較那一支不載入 JAX，也碰不到舊替身、搜尋本體與命令列。"""
    done = subprocess.run([sys.executable, "-c", "import sys, aosr.gradient.formal_verdict; print('\\n'.join(sorted(sys.modules)))"],
                          capture_output=True, text=True, check=True, env=dict(os.environ))
    old = {"jax", "aosr.physics.fem_reduced", "aosr.reporting.fem_reduced_scheme", "aosr.gradient.search_steps", "aosr.gradient.cli",
           "aosr.gradient.frequency_batch", "aosr.gradient.direct_start"}
    assert not old & set(done.stdout.split())


def test_the_six_names_are_the_registered_ones() -> None:
    from aosr.scoring.six_category_jax import CATEGORY_NAMES

    assert set(FORMAL_CATEGORIES) == set(CATEGORY_NAMES) == set(SIX) and len(FORMAL_CATEGORIES) == 6
