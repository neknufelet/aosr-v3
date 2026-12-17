"""固定房間或每題一間房的第一階段搜尋；三項低頻尺並排、不打總分，首批依編號釘比較身分。

每一題先用使用者自己的牆擺好、檢查門窗放不放得下，再換成統一吸音空殼送算（#1966）；專案快照不改。
"""
from __future__ import annotations

import math
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import (
    StageOneComparisonIdentity, StageOneResult, identity_differences, load_stage_one_result,
    stage_one_comparison_identity,
)
from aosr.reporting.stage_one_walls import uniform_absorption_shell_scheme
from aosr.search.sampler import RankingZone
from aosr.search import ledger
from aosr.search.run import (
    CandidateJob, ComputedCandidate, IdentityChanged, IdentityProbe, SearchStatus, UserStopped, _Runner, _adapter,
    _has_candidate_rows, _resume_inputs, _time_budget_message,
)
from aosr.search.sampler import Excluded, Outcome, Proposal, ReplayMismatch, Scored, TimedOut
from aosr.search.stage_one_pareto import AXIS_COUNT, pareto_progress, stage_one_axes
from aosr.search.stage_one_trial import prepare_trial, reject_single_score, single_score_folder
from aosr.search.stage_one_worker import (
    StageOneComputed, StageOneComputeFunction, StageOneTimedOut, check_stage_one_result,
)
from aosr.search.store import SearchStore, candidate_name, check_search_axis
from aosr.search.timings import WallClock


@dataclass
class _StageOneRunner(_Runner):
    """只替換候選準備與篩選；預算、停止、重播、計時及保存沿用共用迴圈。"""

    stage_compute: StageOneComputeFunction | None = None
    comparison: StageOneComparisonIdentity | None = None
    batch_index: int | None = None

    def baseline(self, *, resume: bool) -> bool:
        self.status = self.status.model_copy(update={"baseline_outcome": "not_computed"})
        if resume:
            if self.status.comparison_trial is None:
                self.restore_missing_comparison()
            else:
                self.restore_comparison()
        self.adapter, enqueued = _adapter(self.store, n_objectives=AXIS_COUNT)
        self.status = self.status.model_copy(update={"start_enqueued": enqueued})
        self.save()
        return True

    def progress(self, status: SearchStatus, rows: Sequence[ledger.LedgerRow]) -> SearchStatus:
        return pareto_progress(status, rows)

    def has_ranked(self) -> bool:
        return bool(self.status.pareto_front)

    def stop_message(self) -> str:
        return (f"達到停止條件：連續 {self.store.settings.convergence_run} 個候選沒有新的一間進帕累托前緣"
                "（暫行的工程停止設定，不代表找到全域最佳）")

    def budget_message(self) -> str:
        return ("因預算停止（帕累托前緣是本次預算內試過的裡面，不代表找到全域最佳）" if self.has_ranked()
                else "因預算停止（沒有任何候選拿到三項分數）")

    def time_budget_message(self, budget_s: float, used_s: float) -> str:
        head = _time_budget_message(budget_s, used_s, False).partition("；沒有任何候選")[0]
        return head + ("；帕累托前緣是本次預算內試過的裡面，不代表已收斂，也不代表找到全域最佳" if self.has_ranked()
                       else "；沒有任何候選拿到三項分數")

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
            # 不合法與超時都沒有結果檔：跳過，從第一個真的算完的題重推（審查 #1646 高 4）。
            if row.outcome not in ("illegal", "timed_out"):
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
            prepared = prepare_trial(self.store, number, proposal.params)
            meters[number] = prepared.meters
            if prepared.illegal is not None:
                outcomes[number] = prepared.illegal
            else:
                assert prepared.real_walls is not None
                jobs[number] = CandidateJob(number, uniform_absorption_shell_scheme(prepared.real_walls),
                                            self.store.candidate_path(number))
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
        if identity_differences(identity, self.comparison):
            return Excluded(RankingZone.INCOMPARABLE)
        axes = stage_one_axes(result.result)
        return Excluded(RankingZone.UNASSESSED) if axes is None else Scored(axes)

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
        if jobs:
            if self.store.stop_path.exists():
                raise UserStopped()
            # 一題交回就落帳一列（逐題串著讀，不先收齊）：中途被砍時已交回的照樣留得住。
            results = self.stage_compute(tuple(jobs.values()), self.store.settings.max_workers)
            try:
                for result in results:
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
                    if self.store.stop_path.exists():
                        raise UserStopped()
            finally:
                if isinstance(results, Generator):
                    results.close()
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
    except UserStopped:
        runner.refresh()
        return runner.save(state="user_stopped", message="使用者停止")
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
    store.settings.require_execution()


def _reject_old_ledger(store: SearchStore) -> None:
    """表頭是舊制或沒標明三項就在動手前拒絕，不管有沒有計分列；標明是新制但後面讀不回的照舊交給下面那一道標中斷，計分列跟表頭不同制的直接報錯。"""
    reject_single_score(store)
    try:
        book = ledger.read_for(store)
    except (OSError, ValueError):
        return
    single_score_folder(book)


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
    if previous.state != "running":
        raise ValueError(f"搜尋已停止（{previous.state}），不能接續")
    _reject_old_ledger(store)
    if store.settings.search_time_budget_s is not None and not previous.timed_from_start:
        # 狀態檔遺失後重建的秒數是空的：先前花掉多少追不回來，不把不知道的成本當零再跑一整份預算（審查）。
        raise ValueError("設了搜尋時間預算，但狀態檔不是從開搜尋起就有計時（遺失後重建），先前用掉的搜尋時間追不回來，拒絕接續")
    runner = _runner(store, compute, probe, registry_path, run_date, engine_version, ledger.Ledger(store.ledger_path), WallClock())
    runner.status = previous.model_copy(update={"baseline_outcome": "not_computed"})
    try:
        recorded = _resume_inputs(store)
        check_search_axis(store.project)
    except (OSError, ValueError) as error:
        return runner.save(state="interrupted", message=f"快照或帳本讀回失敗：{error}")
    return _execute(runner, recorded)
