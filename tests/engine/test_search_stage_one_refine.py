"""細算保存、接續、單獨比較身分與命令列；全部用替身。最後一段是決賽各間分頭送算（#2235）。"""
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from datetime import date
from functools import cache
from pathlib import Path
import json
import os
import shutil
import sys
import time
from typing import cast

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.reporting.stage_one_result import StageOneResult, load_stage_one_result, stage_one_comparison_identity
from aosr.runtime import FemCompute
from aosr.search.run import IdentityProbe, CandidateJob, ComputeFailed, IdentityChanged, SearchStatus, UserStopped
from aosr.search.stage_one_worker import StageOneComputed, StageOneCompute, StageOneComputeFunction
from aosr.search.stage_one_refine_record import StageOneRefineStatus
from aosr.search.store import SearchIdentity, SearchStore, refine_scheme_id
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from aosr.search.stage_one_pareto import stage_one_axes
from tests.engine.test_stage_one_pareto import _peeled
from tests.engine._search_store_cases import settings_document
from tests.engine._stage_one_refine_cases import pool, snapshot

ROWS = [(8, 1., 5., .5), (2, 2., 8., .6), (1, 3., 4., .7), (5, 4., 7., .8)]


@cache
def _run_date() -> date:
    """固定的那一天；每次都要連品質目標整份重讀才拿得到，所以只讀一次。"""
    return stage.run_kwargs()["run_date"]


def refine(store: SearchStore, compute: StageOneComputeFunction, probe: IdentityProbe | None = None) -> StageOneRefineStatus:
    from aosr.search.stage_one_refine import refine_stage_one_search
    return refine_stage_one_search(store, compute=compute, probe=probe or (lambda: store.identity),
        registry_path=config_path("quality_targets.toml"), run_date=_run_date(),
        engine_version=store.identity.program_fingerprint)


@pytest.fixture(scope="module")
def refined_rows(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``ROWS`` 那一場用替身細算完的資料夾；要從「已經算完一次」開始的題各拿一份副本，不各算一遍。"""
    with pytest.MonkeyPatch.context() as patch:
        store = pool(tmp_path_factory.mktemp("refined"), patch, ROWS)
        assert refine(store, search.FakeCompute(store, patch)).state == "done"
    return store.path


def _copy_of(done: Path, tmp_path: Path) -> SearchStore:
    path = tmp_path / "searches" / done.name
    shutil.copytree(done, path)
    return SearchStore.open(path)


def _saved_status(store: SearchStore) -> StageOneRefineStatus:
    return StageOneRefineStatus.model_validate_json((store.path / "stage_one_refine.json").read_bytes())


def test_selection_saved_before_compute_and_top_only_rerank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    before = snapshot(store)
    fake = search.FakeCompute(store, monkeypatch)
    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        doc = json.loads((store.path / "stage_one_refine.json").read_bytes())
        assert doc["state"] == "selected"
        assert {seat["trial_number"] for seat in doc["selection"]["candidates"]} == {n for n, _, _, _ in ROWS}
        for job in jobs:
            assert job.scheme.scene.low_frequency_axis == LowFrequencyAxis.VERIFICATION
            assert job.scheme.scheme_id == refine_scheme_id(store.search_id, job.trial_number)
            assert job.result_path.parent == store.refine_dir
        yield from fake(jobs, workers)
    status = refine(store, compute)
    assert status.state == "done"
    assert status.comparison_trial == min(n for n, _, _, _ in ROWS)
    saved_axes = {n: stage_one_axes(load_stage_one_result(store.refine_result_path(n))) for n in (8, 2)}
    assert {s.trial_number: (s.axis_low, s.axis_mid, s.axis_seat) for s in status.results if s.refine_rank} == saved_axes
    assert sorted(s.refine_rank for s in status.results if s.refine_rank) == [1, 2] and all(s.score is None for s in status.results)
    assert all(s.refine_rank is None for s in status.results if s.trial_number in (1, 5))
    assert all(s.seconds == .25 for s in status.results)
    after = snapshot(store)
    assert {p: after[p] for p in before} == before
    saved = type(status).model_validate_json((store.path / "stage_one_refine.json").read_bytes())
    assert saved == status
    assert "入選後檢查見下一段" in status.message


def test_different_comparison_identity_excluded_from_rerank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch, different=frozenset({2})))
    bad = next(s for s in status.results if s.trial_number == 2)
    assert status.comparison_trial == 1
    assert bad.state == "incomparable" and bad.refine_rank is None
    assert "合分設定指紋" in bad.reason
    assert next(s for s in status.results if s.trial_number == 8).refine_rank == 1
    assert status.comparison_identity == stage_one_comparison_identity(load_stage_one_result(store.refine_result_path(1)))


def test_unassessed_result_has_no_refine_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    status = refine(store, search.FakeCompute(store, monkeypatch, unavailable=frozenset({8})))
    bad = next(s for s in status.results if s.trial_number == 8)
    assert bad.state == "unassessed" and bad.score is None and bad.refine_rank is None
    assert bad.reason


def test_interrupt_resume_reuses_checked_results_and_matches_uninterrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    fake = search.FakeCompute(store, monkeypatch)
    def cut(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        iterator = fake(jobs, workers)
        yield next(iterator)
        raise KeyboardInterrupt
    stopped = refine(store, cut)
    assert stopped.state == "interrupted"
    first = fake.calls[0]
    assert store.refine_result_path(first).is_file()
    resumed = search.FakeCompute(store, monkeypatch)
    status = refine(store, resumed)
    assert first not in resumed.calls
    assert set(fake.calls + resumed.calls) == {n for n, _, _, _ in ROWS}
    # 同一資料夾清掉自建細算結果，再一次跑完：摘要每一位相同（沒有時計時間戳）。
    for path in store.refine_dir.iterdir():
        path.unlink()
    (store.path / "stage_one_refine.json").unlink()
    complete = refine(store, search.FakeCompute(store, monkeypatch))
    assert status.model_dump_json() == complete.model_dump_json()


def test_changed_selection_rejected_without_writes(tmp_path: Path, refined_rows: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _copy_of(refined_rows, tmp_path)
    lines = store.ledger_path.read_text().splitlines()
    doc = json.loads(lines[1]); doc["scores"][0] += .1; lines[1] = json.dumps(doc)
    store.ledger_path.write_text("\n".join(lines) + "\n")
    before = snapshot(store)
    with pytest.raises(ValueError, match="挑席跟上次不同，搜尋帳本或設定被改過"):
        refine(store, search.FakeCompute(store, monkeypatch))
    assert snapshot(store) == before


@pytest.mark.parametrize("state", ["running", "interrupted", "failed", "user_stopped"])
def test_unfinished_search_rejected_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    store.status_path.write_text(SearchStatus.model_validate({"state": state}).model_dump_json())
    before = snapshot(store)
    with pytest.raises(ValueError, match="先把搜尋跑完"):
        refine(store, search.FakeCompute(store, monkeypatch))
    assert snapshot(store) == before


def test_missing_settings_cli_rejected_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    from aosr.search.cli import main
    store = pool(tmp_path, monkeypatch, ROWS, enabled=False)
    before = snapshot(store)
    with pytest.raises(ValueError, match="這個第一階段搜尋沒有設定細算（stage_one_refine），不能細算"):
        refine(store, search.FakeCompute(store, monkeypatch))
    code = main(["refine", str(store.path), "--engine-commit", "test", "--modal-cache-dir", str(tmp_path / "cache")])
    assert code == 1
    assert "這個第一階段搜尋沒有設定細算（stage_one_refine），不能細算" in capsys.readouterr().err
    assert snapshot(store) == before


@pytest.mark.parametrize("error,state", [(KeyboardInterrupt(), "interrupted"), (IdentityChanged("changed"), "interrupted"),
    (ComputeFailed("bad compute"), "failed"), (RuntimeError("other"), "failed")])
def test_error_states_and_stale_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, state: str) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    store.refine_stop_path.touch()
    def failing(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        raise error
        yield
    status = refine(store, failing)
    assert status.state == state
    assert "已刪除殘留的細算停止記號" in status.message
    assert not store.refine_stop_path.exists()
    assert str(error) in status.message


def test_stale_stop_runs_to_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    store.refine_stop_path.touch()
    status = refine(store, search.FakeCompute(store, monkeypatch))
    assert status.state == "done" and "已刪除殘留的細算停止記號" in status.message
    assert not store.refine_stop_path.exists()


def test_probe_change_opens_no_compute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS)
    fake = search.FakeCompute(store, monkeypatch)
    changed = SearchIdentity(store.identity.physics_identity, "different-program", store.identity.purpose_settings)
    status = refine(store, fake, lambda: changed)
    assert status.state == "interrupted" and "program_fingerprint" in status.message
    assert not fake.calls and not store.refine_dir.exists()


def test_atomic_write_failure_keeps_original(tmp_path: Path, refined_rows: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_refine_record import save_stage_one_refine
    store = _copy_of(refined_rows, tmp_path)
    status = _saved_status(store)
    path = store.path / "stage_one_refine.json"
    before = path.read_bytes()
    import os
    original = os.fdopen
    class Broken:
        def __init__(self, descriptor: int) -> None:
            self.handle = original(descriptor, "w", encoding="utf-8")
        def __enter__(self) -> "Broken":
            return self
        def __exit__(self, *args: object) -> None:
            self.handle.close()
        def write(self, text: str) -> None:
            self.handle.write(text[:len(text) // 2])
            raise OSError("partial write")
    monkeypatch.setattr("aosr.search.stage_one_refine_record.os.fdopen", lambda descriptor, *a, **k: Broken(descriptor))
    with pytest.raises(OSError, match="partial write"):
        save_stage_one_refine(store, status)
    assert path.read_bytes() == before
    assert not list(store.path.glob(".stage_one_refine.json.*"))


def test_two_wave_subcommands_and_verification_schemes(tmp_path: Path, refined_rows: Path) -> None:
    from tests.engine.test_search_stage_one_worker import SCRIPT
    store = _copy_of(refined_rows, tmp_path)
    # 替身算好的驗證軸結果供子行程複製，之後刪掉這份副本裡的細算檔。
    prepared = _saved_status(store)
    root = tmp_path / "commands"; root.mkdir()
    for entry in prepared.results:
        (root / f"template-{entry.trial_number}").write_bytes(store.refine_result_path(entry.trial_number).read_bytes())
    for path in store.refine_dir.iterdir():
        path.unlink()
    (store.path / "stage_one_refine.json").unlink()
    script = root / "child.py"; script.write_text(SCRIPT)
    worker = StageOneCompute(capabilities_path=root, engine_commit="test", search_id=store.search_id,
        fem_root=store.fem_path, identity=store.identity, runner=(sys.executable, str(script), "stage-one"),
        slice_runner=(sys.executable, str(script), "fem-slice"), poll_s=.01)
    status = refine(store, worker)
    assert status.state == "done"
    assert list(root.glob("fem-slice-*"))
    for entry in status.results:
        argv = json.loads((root / f"stage-one-trial-{entry.trial_number:06d}").read_bytes())
        assert "--fem-parts" in argv and "run" not in argv
        scheme_path = Path(argv[0])
        assert scheme_path.parent == store.refine_dir
        scheme = json.loads(scheme_path.read_bytes())
        assert scheme["scene"]["low_frequency_axis"] == "verification_linear_1hz"
        assert scheme["scheme_id"] == refine_scheme_id(store.search_id, entry.trial_number)


def test_cli_refine_dispatch_and_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search import cli
    from tests.engine._modal_cases import runner
    from aosr.reporting.modal_diagnosis_model import ModalDiagnosis, ModalDiagnosisState
    store = pool(tmp_path, monkeypatch, ROWS)
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    assert not cli.main(["refine", str(store.path), "--engine-commit", "test", "--modal-cache-dir", str(tmp_path / "cache")],
        compute_factory=lambda *a: search.FakeCompute(store, monkeypatch),
        modal_runner=runner(tmp_path / "modal", ModalDiagnosis(state=ModalDiagnosisState.NOT_COMPUTED)))
    assert json.loads((store.path / "stage_one_refine.json").read_bytes())["state"] == "done"


@pytest.mark.parametrize("error,expected", [(KeyboardInterrupt(), 3), (ComputeFailed("failure"), 1)])
def test_cli_error_exit_preserves_search_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              error: BaseException, expected: int) -> None:
    from aosr.search import cli
    store = pool(tmp_path, monkeypatch, ROWS)
    before = snapshot(store)
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        raise error
        yield
    code = cli.main(["refine", str(store.path), "--engine-commit", "test", "--modal-cache-dir", str(tmp_path / "cache")],
                    compute_factory=lambda *a: compute)
    assert code == expected
    after = snapshot(store)
    assert {p: after[p] for p in before} == before


@pytest.mark.parametrize("damage", ["missing", "wrong_origin", "changed_identity", "search_axis", "bad_peak_index",
    "bad_peak_index_after_unmeasured"])
def test_resume_recomputes_bad_saved_verification(tmp_path: Path, refined_rows: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    store = _copy_of(refined_rows, tmp_path)
    target = store.refine_result_path(8)
    if damage == "missing":
        target.unlink()
    elif damage == "search_axis":
        # 搜尋軸那份改成細算代號：出處、代號、身分都對得上，只有軸與方案不同，接續必須重算、不准沿用。
        document = json.loads(store.candidate_path(8).read_bytes())
        renamed = refine_scheme_id(store.search_id, 8)
        stage.rename_candidate(document, renamed)
        target.write_text(json.dumps(document))
        assert load_stage_one_result(target).low_frequency_axis != LowFrequencyAxis.VERIFICATION
    elif damage in ("bad_peak_index", "bad_peak_index_after_unmeasured"):
        document = json.loads(target.read_bytes())
        speakers = document["evaluation"]["speakers"]
        if damage == "bad_peak_index":
            speakers[0]["payload"]["features"] = []
        else:  # 第一支量不到、第二支索引壞：不准因為先看到量不到就放過
            speakers[0]["payload"]["strongest_peak_index"] = None
            speakers[1]["payload"]["features"] = []
        target.write_text(json.dumps(document))
        load_stage_one_result(target)  # 模型讀得回；要靠細算自己的讀回核對抓到峰谷摘要壞了
    else:
        document = json.loads(target.read_bytes())
        if damage == "wrong_origin":
            document["origin"]["trial_number"] = 999
        else:
            document["program_fingerprint"] = "calc-v1:" + "a" * 64
        target.write_text(json.dumps(document))
    fake = search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    assert status.state == "done"
    assert fake.calls == [8]


def test_rerank_follows_1hz_axes_not_number_or_search_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [(8, 1., 5., .5), (2, 2., 8., .6), (12, 3., 4.5, .7), (5, 4., 7., .8), (3, 5., 6., .4)]
    store = pool(tmp_path, monkeypatch, rows, top_n=4)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    top = [8, 2, 12, 5]
    axes = {n: stage_one_axes(load_stage_one_result(store.refine_result_path(n))) for n in top}
    points = {n: value for n, value in axes.items() if value is not None}
    layers = _peeled(points)
    ranked = [s.trial_number for s in sorted(status.results, key=lambda s: s.refine_rank or 99) if s.refine_rank is not None]
    # 前提：替身真的分得出，而且答案跟「照編號」「照搜尋名次」都不同，排錯才會紅。
    assert len(set(points.values())) == len(top) == len(ranked) and ranked not in (sorted(top), top)
    assert [layers[n] for n in ranked] == sorted(layers.values())
    assert ranked[0] == min((n for n in top if layers[n] == 1), key=lambda n: points[n])  # 前緣先放超低頻最好的


def test_killed_after_result_saved_lists_untimed_seat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_refine_report import stage_one_refine_lines
    store = pool(tmp_path, monkeypatch, ROWS)
    fake = search.FakeCompute(store, monkeypatch)
    def killed(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        next(fake(jobs, workers))  # 結果檔已存好，計算器還沒交回、摘要還沒記到秒數就被砍
        raise KeyboardInterrupt
        yield
    assert refine(store, killed).state == "interrupted"
    status = refine(store, search.FakeCompute(store, monkeypatch))
    assert status.state == "done"
    assert next(s for s in status.results if s.trial_number == fake.calls[0]).seconds is None
    text = "\n".join(stage_one_refine_lines(store))
    assert f"總秒數：{.25 * (len(ROWS) - 1):.6f} 秒" in text and "另有 1 份沒有計時紀錄" in text


# ---- 決賽各間分頭送算（#2235）：正式的計算器＋替身子行程，不碰顯卡 ----

FINAL_ROWS = [(3, 1., 5., .5), (4, 2., 5., .5), (6, 3., 5., .5), (7, 4., 5., .5), (9, 5., 5., .5)]
FINALISTS = [number for number, _, _, _ in FINAL_ROWS]
CARD_LIMIT = 3  # 規定表 room_search_fem 准同時幾支上卡
WORKERS = 6

# 第一次跑時分片先等同一段有三片一起開始才往下走（等不到就照走，讓考卷用紀錄判）；照 plan.json 指定哪一間出什麼事。
ROOM_CHILD = '''
import json, os, re, sys, time
from pathlib import Path
phase, args = sys.argv[1], sys.argv[2:]
out = Path(args[args.index("--out") + 1])
root = Path(args[args.index("--capabilities") + 1])
plan = json.loads((root / "plan.json").read_text())
schemes = args[:args.index("--slice")] if phase == "fem-slice" else args[:1]
name = Path(schemes[0]).name
part = "real" if name.startswith("refined-real-walls-") else "nearby"
number = int(re.search(r"trial-(\\d+)", name).group(1))
row = {"phase": phase, "part": part, "number": number, "schemes": schemes, "pid": os.getpid(), "start": time.monotonic()}
log = root / f"{phase}-{part}-{os.getpid()}.json"

def write():
    log.with_suffix(".tmp").write_text(json.dumps(row))
    log.with_suffix(".tmp").replace(log)

def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        time.sleep(.01)

write()
if phase == "fem-slice":
    until(lambda: len(list(root.glob(f"fem-slice-{part}-*.json"))) >= plan["together"], 6)
    row["together"] = len(list(root.glob(f"fem-slice-{part}-*.json")))
    write()
    what = plan["trouble"].get(str(number)) if plan["part"] == part else None
    if what == "fail":
        sys.stderr.write("made-up failure")
        sys.exit(7)
    if what in ("changed", "stop"):
        status, field = Path(plan["status"]), "real_walls" if part == "real" else "nearby_placements"
        def first_saved():
            seats = json.loads(status.read_text())["results"]
            return next(seat for seat in seats if seat["trial_number"] == plan["first"])[field]["state"] != "pending"
        until(first_saved, 30)
        if what == "changed":
            sys.stderr.write("AOSR_IDENTITY_CHANGED\\n")
            sys.exit(3)
        Path(plan["stop"]).touch()
    if what in ("stop", "hold"):
        time.sleep(60)
    out.write_text("{}")
else:
    time.sleep(plan["scoring_s"])
    out.write_bytes((root / "ready" / out.name).read_bytes())
row["end"] = time.monotonic()
write()
'''


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """五間決賽都用替身算完的一場，各題各拿一份副本；五間同一個房間，場景逐字相同。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("tests.engine._stage_one_refine_cases.settings_document", lambda: settings_document() | {"max_workers": WORKERS})
        store = pool(tmp_path_factory.mktemp("finished"), patch, FINAL_ROWS, top_n=5)
        status = refine(store, search.FakeCompute(store, patch))
    assert status.state == "done" and [seat.trial_number for seat in status.results if seat.refine_rank] == FINALISTS
    return store.path


class Finals:
    """一場只差決賽那兩段附件的資料夾；``run`` 用正式計算器跑，子行程換成替身，答案照抄 ``finished``。

    ``only`` 是這一題要考的那一段：另一段留著算好的存檔，不重算一遍。"""

    def __init__(self, tmp_path: Path, finished: Path, only: str = "") -> None:
        self.path = tmp_path / "searches" / finished.name
        self.control = StageOneRefineStatus.model_validate_json((finished / "stage_one_refine.json").read_bytes())
        shutil.copytree(finished, self.path)
        self.store, self.tmp_path, self.runs = SearchStore.open(self.path), tmp_path, 0
        self.root = tmp_path
        self.ready = finished / "verification"
        (self.path / "stage_one_refine.json").unlink()
        for part, files in (("real", "refined-real-walls-*"), ("nearby", "refined-nearby-*")):
            for path in self.store.refine_dir.glob(files) if only in ("", part) else ():
                path.unlink()

    def run(self, part: str = "", trouble: dict[int, str] | None = None, *,
            fem: FemCompute = FemCompute("gpu", WORKERS), scoring_s: float = 0.) -> StageOneRefineStatus:
        self.runs += 1
        self.root = self.tmp_path / f"run-{self.runs}"
        self.root.mkdir()
        (self.root / "ready").symlink_to(self.ready)
        script = self.root / "child.py"
        script.write_text(ROOM_CHILD)
        (self.root / "plan.json").write_text(json.dumps({"part": part, "trouble": trouble or {}, "first": FINALISTS[0],
            "together": CARD_LIMIT if self.runs == 1 else 1, "scoring_s": scoring_s,
            "status": str(self.path / "stage_one_refine.json"), "stop": str(self.store.refine_stop_path)}))
        return refine(self.store, StageOneCompute(capabilities_path=self.root, engine_commit="test", search_id=self.store.search_id,
            fem_root=self.store.fem_path, identity=self.store.identity, runner=(sys.executable, str(script), "stage-one"),
            slice_runner=(sys.executable, str(script), "fem-slice"), poll_s=.05, fem=fem,
            should_stop=self.store.refine_stop_path.exists))

    def children(self, phase: str, part: str) -> list[dict[str, object]]:
        rows = [json.loads(path.read_text()) for path in self.root.glob(f"{phase}-{part}-*.json")]
        return sorted(rows, key=lambda row: float(row["start"]))

    def attached(self, status: StageOneRefineStatus, part: str) -> dict[int, dict[str, object]]:
        """那一段每一間的附件，去掉秒數（真的牆鐘，跟替身不會一樣）。"""
        found = {}
        for seat in status.results:
            item = seat.real_walls if part == "real" else seat.nearby_placements
            assert item is not None
            found[seat.trial_number] = cast(dict[str, object], _timeless(item.model_dump(mode="json")))
        return found


def _timeless(value: object) -> object:
    if isinstance(value, dict):
        return {key: _timeless(item) for key, item in value.items() if key != "seconds"}
    return [_timeless(item) for item in value] if isinstance(value, list) else value


def _most_at_once(rows: Sequence[dict[str, object]]) -> int:
    spans = [(float(cast(float, row["start"])), float(cast(float, row["end"]))) for row in rows]
    return max(sum(start <= moment < end for start, end in spans) for moment, _ in spans)


def _numbers(rows: Sequence[dict[str, object]]) -> list[int]:
    return sorted(cast(int, row["number"]) for row in rows)


def _card_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """這一次記下的「實際用什麼算」，照先後。"""
    return [line.removeprefix("room_search_fem 實際：") for line in capsys.readouterr().err.splitlines() if "實際：" in line]


def _one_direction_blocked(monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """那一間的「喇叭間距」擺不了，另外兩組照舊。"""
    from aosr.search.stage_one_nearby_plan import NearbyAttempt, NearbyPlan, nearby_plan

    def planned(store: SearchStore, asked: int) -> NearbyPlan:
        plan = nearby_plan(store, asked)
        if asked != number:
            return plan
        return replace(plan, placements=tuple(item if item.name != "spacing" else replace(item, scheme=None, step_m=None,
            attempts=(NearbyAttempt(.2, ("made_up_rule",), "編的規則"),)) for item in plan.placements))
    monkeypatch.setattr("aosr.search.stage_one_nearby.nearby_plan", planned)


def test_finalists_are_computed_side_by_side_without_mixing_rooms(
        tmp_path: Path, finished: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """真牆、附近擺位各自最多三間同時上卡；每一片只有自己那一間、自己那幾組，結果跟一間一間算的一樣。"""
    from aosr.search.stage_one_real_walls import real_walls_job
    finals = Finals(tmp_path, finished)
    blocked = FINALISTS[1]
    _one_direction_blocked(monkeypatch, blocked)
    scenes = {real_walls_job(finals.store, number).scheme.scene.model_dump_json() for number in FINALISTS}
    assert len(scenes) == 1  # 前提：場景逐字相同，照場景分組的話會併成一大片
    status = finals.run(scoring_s=.2)  # 合分留一段時間，合起來開幾支才看得出來
    assert status.state == "done"
    assert _card_lines(capsys) == ["顯卡 1 張", "顯卡，同時 2 個工作", "顯卡，同時 3 個工作"] * 2  # 兩段各照真的開到幾片記
    for part, sizes in (("real", dict.fromkeys(FINALISTS, 1)), ("nearby", dict.fromkeys(FINALISTS, 3) | {blocked: 2})):
        slices, scored = finals.children("fem-slice", part), finals.children("stage-one", part)
        assert _most_at_once(slices) == CARD_LIMIT, part
        assert _most_at_once([*slices, *scored]) <= WORKERS, part
        assert _numbers(slices) == FINALISTS  # 一間一片，不拆也不併
        for row in slices:
            schemes = cast(list[str], row["schemes"])
            assert len(schemes) == sizes[cast(int, row["number"])] == len(set(schemes))
            assert all(f"trial-{row['number']:06d}" in Path(scheme).name for scheme in schemes)
    assert finals.attached(status, "real") == finals.attached(finals.control, "real")
    found, control = finals.attached(status, "nearby"), finals.attached(finals.control, "nearby")
    partial = next(seat.nearby_placements for seat in status.results if seat.trial_number == blocked)
    assert partial is not None and partial.state == "partial"
    assert [point.state for point in partial.points] == ["scored", "illegal", "scored"]
    whole = next(seat.nearby_placements for seat in finals.control.results if seat.trial_number == blocked)
    assert whole is not None and [point.axes for point in partial.points[::2]] == [point.axes for point in whole.points[::2]]
    assert found.pop(blocked) != control.pop(blocked) and found == control
    assert [(seat.trial_number, seat.axes, seat.refine_rank, seat.pareto_layer) for seat in status.results] == [
        (seat.trial_number, seat.axes, seat.refine_rank, seat.pareto_layer) for seat in finals.control.results]


@pytest.mark.parametrize("part", ["real", "nearby"])
def test_one_failed_room_leaves_the_rooms_beside_it_alone(tmp_path: Path, finished: Path, part: str,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    """三間同時在算時其中一間壞掉：只有它記沒算成，另外四間照常存好；再跑一次只補它，顯卡紀錄也只有那一片。"""
    finals = Finals(tmp_path, finished, only=part)
    bad = FINALISTS[1]
    status = finals.run(part, {bad: "fail"})
    failed = next(row for row in finals.children("fem-slice", part) if row["number"] == bad)
    assert cast(int, failed["together"]) >= CARD_LIMIT  # 前提：壞掉的時候旁邊真的有別間在算
    assert status.state == "done" and "有 1 間沒算成，不影響入選" in status.message
    found, control = finals.attached(status, part), finals.attached(finals.control, part)
    broken = found.pop(bad)
    control.pop(bad)
    assert broken["state"] == "failed" and "made-up failure" in json.dumps(broken, ensure_ascii=False)
    assert found == control
    capsys.readouterr()
    again = finals.run()
    assert _numbers(finals.children("fem-slice", part)) == [bad]
    assert again.state == "done" and finals.attached(again, part) == finals.attached(finals.control, part)
    assert _card_lines(capsys) == ["顯卡 1 張"]
    assert finals.run().state == "done" and _card_lines(capsys) == []  # 全部沿用：一片都沒開，就沒有紀錄


@pytest.mark.parametrize("part,trouble", [("real", "changed"), ("nearby", "stop")])  # 兩段走同一支 run_rooms，一段配一種原因
def test_stop_beside_running_rooms_keeps_the_finished_one_and_resumes(tmp_path: Path, finished: Path, part: str,
                                                                      trouble: str) -> None:
    """第一間存好、別間還在算時按停止或程式換過：旁邊那幾間當場停掉、不記成沒算成，再跑一次只補沒算完的。"""
    finals = Finals(tmp_path, finished, only=part)
    first, bad, *beside = FINALISTS
    status = finals.run(part, {bad: trouble} | dict.fromkeys(beside, "hold"))
    slices = {cast(int, row["number"]): row for row in finals.children("fem-slice", part)}
    assert beside[0] in slices and "end" in slices[first]  # 前提：出事時第一間算完了、第三間還在算
    for number, row in slices.items():
        if number != first:
            assert "end" not in row
            with pytest.raises(ProcessLookupError):
                os.kill(cast(int, row["pid"]), 0)
    assert status.state == "interrupted"
    assert ("AOSR_IDENTITY_CHANGED" if trouble == "changed" else "使用者停止") in status.message
    found, control = finals.attached(status, part), finals.attached(finals.control, part)
    assert found.pop(first) == control.pop(first)
    assert {item["state"] for item in found.values()} == {"pending"}
    again = finals.run()
    assert _numbers(finals.children("fem-slice", part)) == FINALISTS[1:]
    assert again.state == "done" and finals.attached(again, part) == finals.attached(finals.control, part)


def test_real_walls_result_linked_to_a_neighbours_error_log_is_not_reused(tmp_path: Path, finished: Path) -> None:
    """第二間的真牆結果是連結，連到第一間的錯誤紀錄、內容核對得過：第一間一開算就會清空它，所以不沿用也不送算。"""
    from aosr.search.stage_one_real_walls import real_walls_result_path, run_real_walls
    store = Finals(tmp_path, finished, only="real").store
    first, second = FINALISTS[:2]
    result, log = real_walls_result_path(store, second), store.stderr_path_for(real_walls_result_path(store, first))
    shell = load_stage_one_result(store.refine_result_path(second))

    def not_called(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        raise AssertionError("連結不該送算")

    log.write_bytes((finished / "verification" / result.name).read_bytes())
    result.symlink_to(log.name)
    with pytest.raises(ComputeFailed, match=f"{result.name}.*是連結"):
        run_real_walls(store, second, not_called, .25, shell)
    result.unlink()
    log.replace(result)  # 對照：同一份內容放回一般檔，照舊沿用
    assert run_real_walls(store, second, not_called, .25, shell).state == "scored"


def _link_right_before_reading(monkeypatch: pytest.MonkeyPatch, victim: Path, log: Path, *, after: int = 0) -> list[Path]:
    """第 ``after`` 次之後，正要讀 ``victim`` 的那一刻把它換成連到 ``log`` 的連結；讀檔照舊走原函式。回換過的檔。"""
    planted, seen = list[Path](), list[Path]()

    def planting(original: Callable[..., object]) -> Callable[..., object]:
        def read(path: Path, *args: object, **kwargs: object) -> object:
            if path == victim and not planted:
                seen.append(path)
                if len(seen) > after:
                    victim.unlink(missing_ok=True)
                    victim.symlink_to(log)
                    planted.append(victim)
            return original(path, *args, **kwargs)
        return read

    monkeypatch.setattr(Path, "read_text", planting(Path.read_text))
    monkeypatch.setattr(Path, "read_bytes", planting(Path.read_bytes))
    return planted


@pytest.mark.parametrize("moment", ["reuse", "readback"])
def test_link_slipped_in_right_before_the_real_walls_read_is_refused(tmp_path: Path, finished: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     moment: str) -> None:
    """沿用前、算完核檔前，結果檔在「看完、還沒讀」的那一刻變成連到第一間錯誤紀錄的連結：一個字都不讀，記沒算成。"""
    from aosr.search.stage_one_real_walls import real_walls_result_path, run_real_walls
    store = Finals(tmp_path, finished, only="real").store
    first, second = FINALISTS[:2]
    result, log = real_walls_result_path(store, second), store.stderr_path_for(real_walls_result_path(store, first))
    shell, ready = load_stage_one_result(store.refine_result_path(second)), finished / "verification" / result.name
    answer = load_stage_one_result(ready)
    log.write_bytes(ready.read_bytes())
    asked = list[CandidateJob]()

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        asked.extend(jobs)
        shutil.copyfile(ready, result)
        yield StageOneComputed(jobs[0], answer, .25)

    planted = _link_right_before_reading(monkeypatch, result, log, after=int(moment == "readback"))
    with pytest.raises(ComputeFailed, match=f"{result.name}.*是連結"):
        run_real_walls(store, second, compute, .25, shell)
    assert planted == [result] and len(asked) == (moment == "readback")


def test_link_slipped_in_right_before_the_other_reads_is_refused(tmp_path: Path, finished: Path) -> None:
    """同一個時間差，換附近擺位與空殼：沿用那一組改成重算、換掉的是連結自己；顯示與空殼讀回照實說讀不回。"""
    from aosr.search.stage_one_nearby import nearby_record_path, nearby_result_path, run_nearby, shown_nearby
    from aosr.search.stage_one_refine_record import read_stage_one_refined_result
    finals = Finals(tmp_path, finished, only="none")
    store, number = finals.store, FINALISTS[1]
    seat = next(item for item in finals.control.results if item.trial_number == number)
    assert seat.nearby_placements is not None
    shell, log = load_stage_one_result(store.refine_result_path(number)), store.refine_dir / "neighbour.stderr"
    point = nearby_result_path(store, number, seat.nearby_placements.points[0].name)
    asked = list[Path]()

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        for job in jobs:
            asked.append(job.result_path)
            fresh = job.result_path.with_name("fresh")
            shutil.copyfile(finals.ready / job.result_path.name, fresh)
            fresh.replace(job.result_path)
            yield StageOneComputed(job, load_stage_one_result(job.result_path), .25)

    shutil.copyfile(point, log)
    with pytest.MonkeyPatch.context() as patch:
        planted = _link_right_before_reading(patch, point, log)
        record = run_nearby(store, number, compute, shell=shell, real=seat.real_walls, previous=None)
    assert planted == asked == [point] and not point.is_symlink() and record.state == "done"
    for victim in (point, nearby_record_path(store, number)):
        shutil.copyfile(victim, log)
        with pytest.MonkeyPatch.context() as patch:
            planted = _link_right_before_reading(patch, victim, log)
            shown = shown_nearby(store, number, record, seat.real_walls)
        assert planted == [victim] and shown is not None and shown.state == "failed" and "讀不回" in shown.reason
        log.replace(victim)
        assert shown_nearby(store, number, record, seat.real_walls) == record  # 對照：放回一般檔就讀得回
    saved = store.refine_result_path(number)
    shutil.copyfile(saved, log)
    with pytest.MonkeyPatch.context() as patch:
        planted = _link_right_before_reading(patch, saved, log)
        with pytest.raises(OSError, match=saved.name):
            read_stage_one_refined_result(store, number)
    assert planted == [saved]


def test_processor_fallback_still_takes_one_room_at_a_time(tmp_path: Path, finished: Path) -> None:
    """對照組：退回處理器時一間就用滿規定的核數，再分頭開會超過規定，照舊一間一間來。"""
    finals = Finals(tmp_path, finished)
    status = finals.run(fem=FemCompute("cpu", WORKERS))
    assert status.state == "done"
    for part in ("real", "nearby"):
        slices = finals.children("fem-slice", part)
        assert len(slices) == WORKERS * len(FINALISTS) and _most_at_once(slices) <= WORKERS
        spans = {number: [row for row in slices if row["number"] == number] for number in FINALISTS}
        ends = {number: max(cast(float, row["end"]) for row in rows) for number, rows in spans.items()}
        starts = {number: min(cast(float, row["start"]) for row in rows) for number, rows in spans.items()}
        assert all(ends[before] <= starts[after] for before, after in zip(FINALISTS, FINALISTS[1:], strict=False)), part
        assert finals.attached(status, part) == finals.attached(finals.control, part)


class _Together:
    """只說同時幾間、收得到停止訊號的計算器替身；什麼都不算。"""

    def __init__(self, at_once: int) -> None:
        self.at_once = at_once
        self.stop: Callable[[], bool] = lambda: False

    def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        assert workers == WORKERS // self.at_once  # 原本准 6 支，幾間平分
        yield from ()

    def rooms_at_once(self, rooms: int, max_workers: int) -> int:
        return self.at_once

    def stopping_on(self, stop: Callable[[], bool]) -> StageOneComputeFunction:
        self.stop = stop
        return self

    def stopped_within(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while not self.stop() and time.monotonic() < end:
            time.sleep(.005)
        return self.stop()


@pytest.mark.parametrize("error", [IdentityChanged("程式換過"), UserStopped(), KeyboardInterrupt()])
def test_room_finishing_while_the_others_are_stopped_is_still_handed_back(error: BaseException) -> None:
    """一間要全部停下時，旁邊那間收到停止訊號、但自己剛好算完：成果照樣交回去存，往上丟的是原來那個錯，沒開的不再開。"""
    from threading import Barrier
    from aosr.search.stage_one_rooms import run_rooms
    together, started, handed = Barrier(2, timeout=10), list[int](), list[tuple[int, object]]()
    compute = _Together(2)

    def run(number: int, each: StageOneComputeFunction) -> str:
        started.append(number)
        list(each((), WORKERS))
        together.wait()
        if number == 1:
            raise error
        if compute.stopped_within(10):
            return "算完"
        raise ComputeFailed("沒有收到停止")

    with pytest.raises(type(error)) as caught:
        run_rooms((1, 2, 3), run, lambda number, found: handed.append((number, found)), compute=compute,
                  max_workers=WORKERS, check_stop=lambda: None)
    assert caught.value is error and handed == [(2, "算完")] and sorted(started) == [1, 2]


@pytest.mark.parametrize("rooms,error", [((1, 2, 3, 4, 5), IdentityChanged("程式換過")), ((1, 2, 3), IdentityChanged("程式換過")),
                                         ((1, 2, 3, 4, 5), UserStopped())])
def test_halt_reaches_the_other_rooms_while_the_main_thread_is_still_saving(rooms: tuple[int, ...], error: Exception) -> None:
    """第一間正在存檔時第三間要全部停下：第二間當場收到、存完不再開新的，往上丟的是第三間那個，不是第二間被連帶停下的。"""
    from threading import Event
    from aosr.search.stage_one_rooms import run_rooms
    compute, saving, noticed = _Together(3), Event(), list[bool]()
    started, handed = list[int](), list[tuple[int, object]]()

    def run(number: int, each: StageOneComputeFunction) -> str:
        started.append(number)
        if number == 1:
            return "算完"
        assert saving.wait(10)
        if number == 3:
            raise error
        compute.stopped_within(10)
        raise UserStopped()

    def settle(number: int, found: object) -> None:
        handed.append((number, found))
        saving.set()
        noticed.append(compute.stopped_within(3))
        time.sleep(.05)  # 讓第二間也停完：兩間都有錯可讀時，仍要認得哪個是原因

    with pytest.raises(type(error)) as caught:
        run_rooms(rooms, run, settle, compute=compute, max_workers=WORKERS, check_stop=lambda: None)
    assert noticed == [True] and sorted(started) == [1, 2, 3]
    assert caught.value is error and handed == [(1, "算完")]


class _ChangedOnDisk(_Together):
    """答案照抄 ``finished`` 的三間並行替身；有 ``victim`` 時，那一份交回來的是對的，硬碟上的卻是另一版程式的。"""

    def __init__(self, ready: Path, victim: Path | None) -> None:
        from threading import Barrier
        super().__init__(CARD_LIMIT)
        self.ready, self.victim, self.asked = ready, victim, list[tuple[int, int]]()
        self.together = Barrier(CARD_LIMIT, timeout=10)

    def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        number = jobs[0].trial_number
        assert number is not None
        self.asked.append((number, len(jobs)))
        if self.victim is not None and number in FINALISTS[:CARD_LIMIT]:
            self.together.wait()  # 出事的時候旁邊兩間真的還在算
            if number != FINALISTS[0] and self.stopped_within(3):
                raise UserStopped()
        for job in jobs:
            text = (self.ready / job.result_path.name).read_text(encoding="utf-8")
            answer = StageOneResult.model_validate_json(text)
            if job.result_path == self.victim:
                text = json.dumps(json.loads(text) | {"program_fingerprint": "calc-v1:" + "a" * 64})
            job.result_path.write_text(text, encoding="utf-8")
            yield StageOneComputed(job, answer, .25)


def test_identity_change_found_in_a_fresh_nearby_result_stops_every_room(tmp_path: Path, finished: Path) -> None:
    """剛算完、回頭核存檔時才發現是另一版程式算的：整段中斷，旁邊的收掉、後面的不開；再跑一次，那一份舊的重算、缺的補齊。"""
    from aosr.search.stage_one_nearby import nearby_result_path
    finals = Finals(tmp_path, finished, only="nearby")
    first, *others = FINALISTS
    compute = _ChangedOnDisk(finals.ready, nearby_result_path(finals.store, first, "front_distance"))
    status = refine(finals.store, compute)
    assert status.state == "interrupted" and "程式指紋跟搜尋快照不同" in status.message
    assert sorted(number for number, _ in compute.asked) == FINALISTS[:CARD_LIMIT]
    assert {item["state"] for item in finals.attached(status, "nearby").values()} == {"pending"}
    resumed = _ChangedOnDisk(finals.ready, None)
    again = refine(finals.store, resumed)
    assert sorted(resumed.asked) == [(first, 1), *((number, 3) for number in others)]  # 對得上的沿用，對不上的那一份重算
    assert again.state == "done" and finals.attached(again, "nearby") == finals.attached(finals.control, "nearby")


def test_identity_change_found_in_a_fresh_real_walls_result_is_not_a_failed_room(tmp_path: Path, finished: Path) -> None:
    """真牆那一段同一件事：剛算完的核對不過是程式換過，照舊往外丟；上次留下的對不上，還是重算。"""
    from aosr.search.stage_one_real_walls import real_walls_result_path, run_real_walls
    store = Finals(tmp_path, finished, only="real").store
    number = FINALISTS[-1]
    shell, victim = load_stage_one_result(store.refine_result_path(number)), real_walls_result_path(store, number)
    with pytest.raises(IdentityChanged, match="程式指紋跟搜尋快照不同"):
        run_real_walls(store, number, _ChangedOnDisk(finished / "verification", victim), .25, shell)
    again = _ChangedOnDisk(finished / "verification", None)
    assert run_real_walls(store, number, again, .25, shell).state == "scored" and again.asked == [(number, 1)]
