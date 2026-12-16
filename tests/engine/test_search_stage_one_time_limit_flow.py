"""單題超時跳過、舊暫停資料夾拒絕接續、命令列與只讀投影；計算替身不求解。"""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.search import ledger
from aosr.search.run import CandidateJob
from aosr.search.stage_one_worker import StageOneComputed, StageOneComputeFunction, StageOneTimedOut
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as cases


class TimingOutCompute:
    """真算替身；``slow`` 裡的試算編號改成交回「超時」（服務 601 秒），其他照算。"""

    def __init__(self, store: SearchStore, monkeypatch: pytest.MonkeyPatch, *, slow: frozenset[int]) -> None:
        self.fake = search.FakeCompute(store, monkeypatch)
        self.slow = slow
        self.asked: list[int] = []

    def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed | StageOneTimedOut]:
        self.asked.extend(job.trial_number for job in jobs if job.trial_number is not None)
        yield from (StageOneTimedOut(job, 601.) for job in jobs if job.trial_number in self.slow)
        yield from self.fake([job for job in jobs if job.trial_number not in self.slow], workers)


def _start(store: SearchStore, compute: StageOneComputeFunction) -> SearchStatus:
    from aosr.search.stage_one_run import start_stage_one_search
    return start_stage_one_search(store, compute=compute, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=cases.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)


# 每一組抽到的題固定：哪一題擺不下、為什麼，逐題釘住；多拒一題或換了原因都要紅（#1989 第 1 輪審查 F3）。
@pytest.mark.parametrize("slow,illegal", [(frozenset({1}), {8: "cabinet_outside_room"}), (frozenset({0, 4}), {})])
def test_timed_out_trials_are_marked_skipped_and_the_search_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   slow: frozenset[int], illegal: dict[int, str]) -> None:
    """#1646 老闆 12-04「標示說這張超時，然後就跳過」：超時那一題記成超時（秒數照記、沒有候選檔、不列入排名），
    取樣器收到「失敗」，搜尋照常算到預算；第一題就超時時，比較身分由下一個算完的題釘。"""
    from aosr.search.sampler import Outcome, SamplerAdapter, TimedOut
    from collections.abc import Mapping
    store = search.make_store(tmp_path, workers=2)
    told: dict[int, Outcome] = {}
    tell = SamplerAdapter.tell_batch

    def capture(self: SamplerAdapter, outcomes: Mapping[int, Outcome]) -> None:
        told.update(outcomes)
        tell(self, outcomes)

    monkeypatch.setattr(SamplerAdapter, "tell_batch", capture)
    compute = TimingOutCompute(store, monkeypatch, slow=slow)
    status = _start(store, compute)
    assert status.state == "budget_exhausted" and status.asked == 9
    rows = {row.trial_number: row for row in ledger.read_for(store).rows}
    assert len(rows) == 9 and status.timed_out == tuple(sorted(slow))
    for number in slow:
        row = rows[number]
        assert (row.outcome, row.seconds, row.score, row.reason, row.result_file) == ("timed_out", 601., None, None, None)
        assert isinstance(told[number], TimedOut)
        assert not store.candidate_path(number).exists()
    assert {number: row.reason for number, row in rows.items() if row.outcome == "illegal"} == illegal
    assert sorted(compute.asked) == [number for number in range(9) if number not in illegal]  # 擺得下的每一題都送算、只送一次
    assert {number for number, row in rows.items() if row.outcome == "scored"} == set(compute.asked) - slow
    assert status.illegal == len(illegal) and status.illegal_reasons == {reason: 1 for reason in illegal.values()}
    assert status.computed == 9 - len(slow) - len(illegal) and status.comparison_trial not in slow
    from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
    report = build_stage_one_report(store)
    assert all(item.trial_number not in slow for item in (*report.ranked, *report.excluded))
    text = render_stage_one_text(report)
    assert f"超時跳過 {len(slow)} 題" in text and "、".join(map(str, sorted(slow))) + " 號" in text


def test_old_paused_search_is_not_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1646 起單題超時不再整場暫停；舊的「因單題時間上限暫停」不接續（換了程式本來就過不了身分守門），請重開一場。"""
    from aosr.search.stage_one_run import resume_stage_one_search
    store = search.make_store(tmp_path, workers=2)
    with pytest.raises(search.Killed):
        search.run(store, search.FakeCompute(store, monkeypatch, kill_after=4))
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    store.status_path.write_text(status.model_copy(update={"state": "paused_time_limit"}).model_dump_json(),
                                 encoding="utf-8")
    with pytest.raises(ValueError, match="paused_time_limit"):
        resume_stage_one_search(store, compute=TimingOutCompute(store, monkeypatch, slow=frozenset()),
            probe=lambda: store.identity, registry_path=config_path("quality_targets.toml"),
            run_date=cases.run_kwargs()["run_date"], engine_version=store.identity.program_fingerprint)
    # 自動外圈（網頁接續走的那一條）也不接：直接下「單題超時暫停」的結論，不開細算。
    from aosr.search import stage_one_refine
    from aosr.search.stage_one_outer import auto_stage_one_search

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("舊暫停不准接著跑細算")

    monkeypatch.setattr(stage_one_refine, "refine_stage_one_search", forbidden)
    concluded = auto_stage_one_search(store, compute=TimingOutCompute(store, monkeypatch, slow=frozenset()),
        refine_compute=TimingOutCompute(store, monkeypatch, slow=frozenset()), probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=cases.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)
    assert concluded.state == "paused_time_limit" and concluded.outer.conclusion == "search_paused_time_limit"
    assert "程式已更新，請重開一場搜尋" in concluded.outer.message


def test_report_snapshot_and_web_stopping_phase(tmp_path: Path) -> None:
    from aosr.search.run import SearchStatus
    from aosr.search.stage_one_time_limit import StageOneTimeLimit, save_time_limit
    from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
    from aosr.gui.search_view import build_search_view
    store = search.make_store(tmp_path)
    ledger.create_for(store)
    store.status_path.write_text(SearchStatus(state="paused_time_limit", message="單題搜尋成本超限").model_dump_json())
    record = StageOneTimeLimit.model_validate({"cap_s": 600., "phase": "candidates", "batch": 2,
        "candidates": [
            {"trial_number": 5, "state": "超限", "slice_s": 100., "candidate_s": 501., "service_s": 601.},
            {"trial_number": 6, "state": "一起停下", "slice_s": 100., "candidate_s": 2., "service_s": 102.},
            {"trial_number": 7, "state": "沒開始", "slice_s": 100., "service_s": 100.}],
        "groups": [{"trial_numbers": [5, 6, 7], "slices": 2, "completed_slices": 2,
            "longest_slice_s": 100., "window_s": 110., "queue_s": 10.}]})
    before = render_stage_one_text(build_stage_one_report(store))
    save_time_limit(store, record)
    text = render_stage_one_text(build_stage_one_report(store))
    assert "單題搜尋成本上限：600.0 秒" in text
    assert "試算 5：超限；服務 601.0 秒（分片 100.0 秒／自己 501.0 秒）" in text
    assert "試算 6：一起停下" in text and "試算 7：沒開始" in text
    assert "分片組 5,6,7：排隊 10.0 秒" in text
    (store.path / "stage_one_time_limit.json").unlink()
    assert render_stage_one_text(build_stage_one_report(store)) == before
    view = build_search_view(store.path, server_physics=store.identity.physics_identity,
        server_program=store.identity.program_fingerprint)
    reasons = next(block for block in view.blocks if block.key == "reasons")
    assert "停止段落：搜尋因單題時間上限暫停" in reasons.lines


def test_broken_pause_record_only_breaks_its_own_section(tmp_path: Path) -> None:
    from aosr.search.run import SearchStatus
    from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
    store = search.make_store(tmp_path)
    ledger.create_for(store)
    store.status_path.write_text(SearchStatus(state="paused_time_limit", message="單題搜尋成本超限").model_dump_json())
    before = render_stage_one_text(build_stage_one_report(store))
    (store.path / "stage_one_time_limit.json").write_text("{")
    text = render_stage_one_text(build_stage_one_report(store))
    lines, expected = text.splitlines(), before.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("單題搜尋成本上限紀錄讀不回："))
    # 錯誤原文可能跨好幾行；拿掉那一段之後，其餘逐行等於沒有紀錄時的報告。
    end = start + len(lines) - len(expected)
    assert end > start and lines[:start] + lines[end:] == expected


def test_empty_report_without_record_stays_byte_identical() -> None:
    from aosr.search.run import SearchStatus
    from aosr.search.stage_one_report import StageOneSearchReport, render_stage_one_text
    report = StageOneSearchReport("牆面假設", SearchStatus(), (), ())
    assert render_stage_one_text(report) == (
        "牆面假設\n未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同\n低頻拖尾不進自動排名，入選後要另外檢查\n"
        "停止原因：進行中；搜尋進行中\n外圈結論：未判定\n"
        "問過 0；算完 0；不合法 0（各原因：沒有）；不可估 0；不能同表 0\n"
        "名次｜試算編號｜離前牆／喇叭間距／聆聽距離（公尺）｜超低頻／中低頻／座位穩定度（越小越好、並排不打總分）｜帕累托\n"
        "每支喇叭：主項／穩健性；最強峰／最深谷（頻率 Hz、高度 dB 對自己那條直線、寬度八度）\n"
        "不可排名候選（不給名次）\n300 Hz 交接敏感度（不改名次）\n"
        "範圍外：第一階段只算有限元素（20～300 Hz），沒有 300 Hz 交接，這一項不適用\n"
        "擺位穩定性（±2 公分，不改名次）\n"
        "範圍外：擺位穩定性是第二階段的檢查；第一階段自己就量座位穩定度（主位前後左右上下六點）\n")


def test_second_stage_report_accepts_paused_state(tmp_path: Path) -> None:
    from aosr.search.run import SearchStatus
    from aosr.search.report import build_report, render_text
    from tests.engine._search_run_cases import make_store, RUN_DATE
    store, registry = make_store(tmp_path)
    ledger.create_for(store)
    store.status_path.write_text(SearchStatus(state="paused_time_limit").model_dump_json())
    assert "因單題時間上限暫停" in render_text(build_report(store, quality_targets_path=registry, run_date=RUN_DATE))


# 搜尋那一個帶設定檔的單題上限（#902：沒寫照老闆 10-22 的 600 秒），細算那一個不帶。
@pytest.mark.parametrize("configured", [None, 420.])
@pytest.mark.parametrize("command,expected_caps", [
    ("start", ["search"]), ("resume", ["search"]), ("refine", [None]), ("auto", ["search", None])])
def test_cli_constructs_distinct_search_and_refine_computes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str,
                                                          expected_caps: list[str | None], configured: float | None) -> None:
    from types import SimpleNamespace
    from aosr.search import cli, stage_one_worker, stage_one_refine, stage_one_outer, stage_one_run
    from aosr.search.run import SearchStatus
    from aosr.search.stage_one_worker import StageOneComputeFunction
    store = search.make_store(tmp_path)
    from aosr.search.settings import SearchSettings
    store = SearchStore.create(tmp_path / "configured", project=store.project,
        settings=SearchSettings.model_validate(store.settings.model_dump(mode="json") | {
            "stage_one_refine": {"top_n": 2, "far_control_min_front_distance_m": .8}}
            | ({} if configured is None else {"stage_one_candidate_cap_s": configured})),
        identity=store.identity, versions={"python": "test", "numpy": "test", "optuna": "test"})
    constructed: list[RecordingCompute] = []
    used: list[StageOneComputeFunction] = []
    class RecordingCompute:
        def __init__(self, *, search_cap_s: float | None, **kwargs: object) -> None:
            self.cap = search_cap_s
            constructed.append(self)
        def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
            pytest.fail("入口替身應接走計算")
            yield
    def search_entry(opened: SearchStore, *, compute: StageOneComputeFunction, **kwargs: object) -> SearchStatus:
        used.append(compute)
        return SearchStatus(state="paused_time_limit")
    def refine_entry(opened: SearchStore, *, compute: StageOneComputeFunction, **kwargs: object) -> SimpleNamespace:
        used.append(compute)
        return SimpleNamespace(state="interrupted")
    def auto_entry(opened: SearchStore, *, compute: StageOneComputeFunction,
                   refine_compute: StageOneComputeFunction, **kwargs: object) -> SearchStatus:
        used.extend((compute, refine_compute))
        return SearchStatus.model_validate({"outer": {"conclusion": "search_paused_time_limit"}})
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    monkeypatch.setattr(cli, "_create", lambda *a: store)
    monkeypatch.setattr(stage_one_worker, "StageOneCompute", RecordingCompute)
    for name in ("start_stage_one_search", "resume_stage_one_search"):
        monkeypatch.setattr(stage_one_run, name, search_entry)
    monkeypatch.setattr(stage_one_refine, "refine_stage_one_search", refine_entry)
    monkeypatch.setattr(stage_one_outer, "auto_stage_one_search", auto_entry)
    target = ["--project", str(tmp_path / "project"), "--settings", str(tmp_path / "settings"),
        "--root", str(tmp_path / "searches")] if command == "start" else [str(store.path)]
    extra = ["--modal-cache-dir", str(tmp_path / "cache")] if command in ("refine", "auto") else []
    code = cli.main([command, *target, "--engine-commit", "test", *extra])
    assert code == (3 if command == "refine" else 4)
    search_cap = 600. if configured is None else configured
    assert [compute.cap for compute in constructed] == [search_cap if cap == "search" else None for cap in expected_caps]
    assert used == constructed


def test_injected_factory_called_once_and_shared_by_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search import cli, stage_one_outer
    from aosr.search.run import SearchStatus
    from aosr.search.stage_one_worker import StageOneComputeFunction
    store = search.make_store(tmp_path)
    fake = search.FakeCompute(store, monkeypatch)
    factory_calls: list[tuple[SearchStore, Path, str]] = []
    routed: list[StageOneComputeFunction] = []
    def factory(opened: SearchStore, capabilities: Path, commit: str) -> StageOneComputeFunction:
        factory_calls.append((opened, capabilities, commit))
        return fake
    def entry(opened: SearchStore, *, compute: StageOneComputeFunction,
              refine_compute: StageOneComputeFunction, **kwargs: object) -> SearchStatus:
        routed.extend((compute, refine_compute))
        return SearchStatus.model_validate({"outer": {"conclusion": "search_paused_time_limit"}})
    monkeypatch.setattr(stage_one_outer, "auto_stage_one_search", entry)
    capabilities = tmp_path / "capabilities"
    code = cli.main(["auto", str(store.path), "--engine-commit", "test", "--capabilities", str(capabilities),
        "--modal-cache-dir", str(tmp_path / "cache")], compute_factory=factory)
    assert code == 4
    assert [(opened.path, cap, commit) for opened, cap, commit in factory_calls] == [(store.path, capabilities, "test")]
    assert routed == [fake, fake]


def test_auto_routes_refine_to_separate_uncapped_compute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_outer import auto_stage_one_search
    from tests.engine._stage_one_auto_cases import running
    store = running(tmp_path, monkeypatch)
    fake = search.FakeCompute(store, monkeypatch)
    searched: list[int | None] = []
    refined: list[int | None] = []
    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        assert all(job.result_path.parent == store.candidate_path(0).parent for job in jobs)
        searched.extend(job.trial_number for job in jobs)
        yield from fake(jobs, workers)
    def refine(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        assert all(job.result_path.parent == store.refine_dir for job in jobs)
        refined.extend(job.trial_number for job in jobs)
        yield from fake(jobs, workers)
    status = auto_stage_one_search(store, compute=compute, refine_compute=refine, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=cases.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)
    assert status.outer.conclusion == "complete" and searched and refined


def test_first_batch_all_timed_out_then_killed_still_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 #1646 高 4：第一批全部超時、比較身分還沒釘就被砍；接續時重推比較身分不准去讀超時題（它們沒有結果檔）。"""
    from aosr.search.stage_one_run import resume_stage_one_search
    store = search.make_store(tmp_path, workers=2)
    size = store.settings.batch_size

    class FirstBatchSlowThenKilled(TimingOutCompute):
        def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed | StageOneTimedOut]:
            if any(job.trial_number is not None and job.trial_number >= size for job in jobs):
                raise search.Killed()
            yield from super().__call__(jobs, workers)

    with pytest.raises(search.Killed):
        _start(store, FirstBatchSlowThenKilled(store, monkeypatch, slow=frozenset(range(size))))
    assert {row.outcome for row in ledger.read_for(store).rows} == {"timed_out"}
    resumed = resume_stage_one_search(store, compute=TimingOutCompute(store, monkeypatch, slow=frozenset()),
        probe=lambda: store.identity, registry_path=config_path("quality_targets.toml"),
        run_date=cases.run_kwargs()["run_date"], engine_version=store.identity.program_fingerprint)
    assert resumed.state == "budget_exhausted" and resumed.timed_out == tuple(range(size))
    assert resumed.comparison_trial is not None and resumed.comparison_trial >= size
