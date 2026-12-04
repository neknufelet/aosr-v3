"""固定房間或每題一間房的第一階段搜尋；只按候選合分排名，首批依編號釘比較身分。"""
from __future__ import annotations

import math
from itertools import chain
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import (
    StageOneComparisonIdentity, StageOneResult, load_stage_one_result, stage_one_comparison_identity,
)
from aosr.reporting.stage_one_walls import refit_walls
from aosr.search.sampler import RankingZone
from aosr.search import constraints, layout, ledger
from aosr.search.run import (
    CandidateJob, ComputedCandidate, IdentityChanged, IdentityProbe, SearchStatus, _Runner, _adapter,
    _has_candidate_rows, _resume_inputs,
)
from aosr.search.sampler import Excluded, Outcome, Proposal, ReplayMismatch, Scored, TimedOut
from aosr.search.stage_one_worker import (
    StageOneComputed, StageOneComputeFunction, StageOneTimedOut, check_stage_one_result,
)
from aosr.search.stage_one_time_limit import paused_timed_out
from aosr.search.store import SearchStore, candidate_name, check_search_axis
from aosr.search.timings import WallClock


@dataclass
class _StageOneRunner(_Runner):
    """只替換候選準備與篩選；預算、停止、重播、計時及保存沿用共用迴圈。"""

    stage_compute: StageOneComputeFunction | None = None
    comparison: StageOneComparisonIdentity | None = None
    batch_index: int | None = None
    # 從舊的「因單題時間上限暫停」接續時（#1646）：那一批紀錄上超過上限的題（試算編號 → 服務秒數），記成超時、不重算。
    paused_over_cap: dict[int, float] | None = None

    def baseline(self, *, resume: bool) -> bool:
        self.status = self.status.model_copy(update={"baseline_outcome": "not_computed"})
        if resume:
            if self.status.comparison_trial is None:
                self.restore_missing_comparison()
            else:
                self.restore_comparison()
        self.adapter, enqueued = _adapter(self.store)
        self.status = self.status.model_copy(update={"start_enqueued": enqueued})
        self.save()
        return True

    def _read_comparison(self, number: int, *, label: str | None = None) -> StageOneResult:
        label = label or f"釘住比較身分的試算 {number}"
        try:
            path = self.store.candidate_path(number)
            scheme = Scheme.model_validate_json(self.store.scheme_path_for(path).read_bytes())
            if scheme.scheme_id != f"{self.store.search_id}-trial-{number:06d}":
                raise ValueError("候選代號與釘住的試算編號不同")
            result = load_stage_one_result(path)
            check_stage_one_result(result, CandidateJob(number, scheme, path), self.store.search_id, self.store.identity)
            return result
        except Exception as error:
            raise IdentityChanged(f"{label} 讀回失敗：{error}") from error

    def restore_comparison(self) -> None:
        number = self.status.comparison_trial
        assert number is not None
        self.comparison = stage_one_comparison_identity(self._read_comparison(number))

    def restore_missing_comparison(self) -> None:
        for row in sorted(ledger.read_for(self.store).rows, key=lambda item: item.trial_number):
            if row.outcome != "illegal":
                result = self._read_comparison(row.trial_number, label=f"重推比較身分時讀到的試算 {row.trial_number}")
                self.comparison = stage_one_comparison_identity(result)
                self.status = self.status.model_copy(update={"comparison_trial": row.trial_number})
                return

    def _prepare(self, proposals: Sequence[Proposal], saved: Sequence[ledger.LedgerRow]
                 ) -> tuple[dict[int, Outcome], dict[int, CandidateJob], dict[int, dict[str, float]]]:
        outcomes = {row.trial_number: ledger.row_outcome(row) for row in saved}
        jobs: dict[int, CandidateJob] = {}
        meters: dict[int, dict[str, float]] = {}
        for proposal in proposals:
            number = proposal.trial_number
            if number in outcomes:
                continue
            params = layout.params_from_unit(proposal.params, self.store.settings.layout, project=self.store.project)
            project = self.store.project
            short = 0.0
            if self.store.settings.layout.room_range is None:
                meters[number] = layout.params_to_meters(params)
            else:
                chosen = self.store.settings.layout
                room = layout.room_from_unit(proposal.params, chosen, project)
                plan = layout.plan_from_unit(proposal.params, chosen, project)
                # 房間尺寸換了，門窗跟著挪、空出來的地方補回那一面的初始材質（老闆 12-04：第一階段用自己的牆）；
                # 門窗照原大小放不進去就是這一題不合法，跟其他硬限制一起記。
                project, short = refit_walls(layout.project_in(project, room, plan, replace_plan=True))
                meters[number] = layout.params_to_meters(params, room, plan=plan,
                                                         plan_recorded=chosen.room_range is not None and chosen.room_range.plan is not None)
            placement = layout.place(project, self.store.settings.layout, params)
            violations = constraints.check(project, self.store.settings.layout, placement, shell_clearance=False)
            if short > 0:
                violations = (*violations, constraints.Violation(constraints.Reason.OPENINGS_DO_NOT_FIT, short))
            if violations:
                outcomes[number] = constraints.to_illegal(violations)
            else:
                scheme = layout.to_scheme(project, placement, f"{self.store.search_id}-trial-{number:06d}")
                jobs[number] = CandidateJob(number, scheme, self.store.candidate_path(number))
        return outcomes, jobs, meters

    def _accept(self, result: StageOneComputed, expected: CandidateJob) -> Outcome:
        if result.job != expected:
            raise ValueError("計算交回的工作跟要算的方案不同")
        if not math.isfinite(result.seconds) or result.seconds < 0:
            raise ValueError("計算耗時必須有限且非負")
        if not expected.result_path.is_file():
            raise ValueError("計算沒有保存候選結果檔")
        check_stage_one_result(result.result, expected, self.store.search_id, self.store.identity)
        identity = stage_one_comparison_identity(result.result)
        if self.comparison is None:
            self.comparison = identity
            self.status = self.status.model_copy(update={"comparison_trial": expected.trial_number})
            self.save()  # 先保存釘住的編號再落帳；重播只讀這一份，禁止換人。
        if identity != self.comparison:
            return Excluded(RankingZone.INCOMPARABLE)
        score = result.result.score
        if score.state != "scored":
            return Excluded(RankingZone.UNASSESSED)
        assert score.screening_total is not None
        return Scored(score.screening_total)

    def _settled(self, result: StageOneComputed | StageOneTimedOut,
                 expected: CandidateJob) -> tuple[Outcome, float, str | None]:
        """交回的一題 → (取樣器回報, 帳本秒數, 候選檔)；超時的沒有分數與候選檔，秒數照記。"""
        if isinstance(result, StageOneTimedOut):
            if result.job != expected:
                raise ValueError("計算交回的工作跟要算的方案不同")
            return TimedOut(), result.seconds, None
        number = expected.trial_number
        assert number is not None
        return self._accept(result, expected), result.seconds, candidate_name(number)

    def _carried_timeouts(self, jobs: dict[int, CandidateJob]) -> dict[int, StageOneTimedOut]:
        """舊的暫停紀錄裡超過上限的題，接續時直接記成超時（只用一次：用過就清掉）。"""
        listed, self.paused_over_cap = self.paused_over_cap or {}, None
        return {number: StageOneTimedOut(job, listed[number]) for number, job in jobs.items() if number in listed}

    def batch(self, index: int, proposals: Sequence[Proposal], saved: Sequence[ledger.LedgerRow]) -> None:
        self.batch_index = index
        outcomes, jobs, meters = self._prepare(proposals, saved)
        reused = {row.trial_number for row in saved}
        by_number = {p.trial_number: p for p in proposals}
        unpinned = self.comparison is None
        for number, outcome in outcomes.items():
            if not unpinned and number not in reused:
                self.record(index, by_number[number], meters[number], outcome, 0., None)
        pending = dict(jobs)
        completed: dict[int, StageOneComputed | StageOneTimedOut] = {}
        assert self.stage_compute is not None
        carried = self._carried_timeouts(jobs)
        to_compute = tuple(job for number, job in jobs.items() if number not in carried)
        computed = self.stage_compute(to_compute, self.store.settings.max_workers) if to_compute else iter(())
        # 一題交回就落帳一列（逐題串著讀，不先收齊）：中途被砍時已交回的照樣留得住。
        for result in chain(carried.values(), computed):
            returned = result.job.trial_number
            if returned is None or returned not in pending:
                raise ValueError("計算交回重複或未要求的試算編號")
            number = returned
            pending.pop(number)
            if unpinned:
                completed[number] = result
            else:
                outcome, seconds, result_file = self._settled(result, jobs[number])
                self.record(index, by_number[number], meters[number], outcome, seconds, result_file)
                outcomes[number] = outcome
        if pending:
            raise ValueError("計算沒有交回整批候選")
        if unpinned:
            for number in sorted(by_number.keys() - reused):
                if number in completed:
                    outcomes[number], seconds, result_file = self._settled(completed[number], jobs[number])
                    self.record(index, by_number[number], meters[number], outcomes[number], seconds, result_file)
                else:
                    self.record(index, by_number[number], meters[number], outcomes[number], 0., None)
        self.adapter.tell_batch(outcomes)
        self.refresh()
        self.save()


def _runner(store: SearchStore, compute: StageOneComputeFunction, probe: IdentityProbe, registry_path: Path,
            run_date: date, engine_version: str, book: ledger.Ledger, clock: WallClock) -> _StageOneRunner:
    # 基類持有第二階段計算欄；第一階段覆寫 batch 後不會呼叫它，明確拒用而非塞假候選。
    def unused(jobs: Sequence[CandidateJob], workers: int) -> Iterator[ComputedCandidate]:
        raise RuntimeError("第一階段不能呼叫第二階段計算")
    return _StageOneRunner(store, unused, probe, load_quality_targets(registry_path),
        run_date, engine_version, book, SearchStatus(baseline_outcome="not_computed", timed_from_start=True),
        clock, stage_compute=compute)


def _execute(runner: _StageOneRunner, recorded: ledger.LedgerRead | None = None) -> SearchStatus:
    try:
        runner.baseline(resume=recorded is not None)
        index, partial = (0, ()) if recorded is None else runner.replay(recorded)
        return runner.loop(index, partial)
    except (IdentityChanged, ReplayMismatch) as error:
        runner.refresh()
        return runner.save(state="interrupted", message=f"搜尋中斷：{error}")
    except Exception as error:
        runner.refresh()
        runner.save(state="failed", message=f"搜尋失敗：{error}")
        raise


def _require_stage_one(store: SearchStore) -> None:
    """第二階段的資料夾（可以帶牆面分區、沒走第一階段的建檔檢查）不准交給第一階段跑。"""
    if store.settings.stage is None:
        raise ValueError("這個搜尋資料夾是第二階段的，不能用第一階段的流程跑")


def start_stage_one_search(store: SearchStore, *, compute: StageOneComputeFunction, probe: IdentityProbe,
                           registry_path: Path, run_date: date, engine_version: str) -> SearchStatus:
    """建立候選帳本，排入取樣起點；不做額外求解。"""
    _require_stage_one(store)
    runner = _runner(store, compute, probe, registry_path, run_date, engine_version, ledger.create_for(store), WallClock())
    runner.save()
    return _execute(runner)


def resume_stage_one_search(store: SearchStore, *, compute: StageOneComputeFunction, probe: IdentityProbe,
                            registry_path: Path, run_date: date, engine_version: str) -> SearchStatus:
    """接續先核快照與帳本，再讀釘住的結果；缺檔與身分不合一律中斷。"""
    _require_stage_one(store)
    try:
        previous = SearchStatus.model_validate_json(store.status_path.read_bytes())
    except FileNotFoundError:
        previous = SearchStatus(timed_from_start=not _has_candidate_rows(store))
    except (OSError, ValueError) as error:
        raise ValueError(f"狀態檔讀不回來（{error}），不能判斷這次搜尋停了沒，拒絕接續") from error
    if previous.state not in ("running", "paused_time_limit"):
        raise ValueError(f"搜尋已停止（{previous.state}），不能接續")
    if store.settings.search_time_budget_s is not None and not previous.timed_from_start:
        # 狀態檔遺失後重建的秒數是空的：先前花掉多少追不回來，不把不知道的成本當零再跑一整份預算（審查）。
        raise ValueError("設了搜尋時間預算，但狀態檔不是從開搜尋起就有計時（遺失後重建），先前用掉的搜尋時間追不回來，拒絕接續")
    runner = _runner(store, compute, probe, registry_path, run_date, engine_version, ledger.Ledger(store.ledger_path), WallClock())
    runner.status = previous.model_copy(update={"baseline_outcome": "not_computed"})
    if previous.state == "paused_time_limit":
        # #1646 以前，單題超過上限會整場暫停；現在接得下去：紀錄上超過上限的題記成超時、不重算，其餘照算。
        try:
            runner.paused_over_cap = paused_timed_out(store)
        except (OSError, ValueError) as error:
            return runner.save(state="interrupted", message=f"單題時間上限的暫停紀錄讀不回：{error}")
        runner.status = runner.status.model_copy(update={"state": "running", "message": "搜尋進行中"})
    try:
        recorded = _resume_inputs(store)
        check_search_axis(store.project)
    except (OSError, ValueError) as error:
        return runner.save(state="interrupted", message=f"快照或帳本讀回失敗：{error}")
    return _execute(runner, recorded)
