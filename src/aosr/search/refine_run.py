"""停下的搜尋用驗證軸細算與重排；只更新細算進度，回饋與外圈另支施工。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import groupby
from pathlib import Path
from typing import Literal

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.quality_targets import QualityTargets, load_quality_targets
from aosr.reporting.scheme import Scheme, has_room_objects
from aosr.scoring.contract import CandidateEvaluation
from aosr.scoring.ranking import ComparisonIdentity, RankingContext, comparison_identity_of, rank_candidates
from aosr.search import constraints, furniture_prefilter, layout, ledger
from aosr.search.labels import BASELINE_BLOCKED
from aosr.search.placement_distance import is_distinct, placement_cm
from aosr.search.refine import REFINE_LEDGER_VERSION, RefineHeader, RefineLedger, RefineRow, refine_order
from aosr.search.run import (
    CandidateJob, Compute, ComputedCandidate, IdentityChanged, IdentityProbe, RefineState,
    RefineStatus, RefineStopReason, SearchStatus, _check_computed, _check_identity,
    _resume_inputs, _saved_baseline, _write_status,
)
from aosr.search.sampler import Excluded, RankingZone, Scored
from aosr.search.scoring import screening_outcome
from aosr.search.store import SearchStore, check_project_furniture_layout, refine_result_name, refine_scheme_id, reject_stage_one
from aosr.search.timings import WallClock


class _BaselineUnavailable(ValueError):
    """原方案缺類，細算不能釘住比較身分。"""


def refinement_status(store: SearchStore) -> SearchStatus:
    """先拒跑再寫入；拒絕時搜尋狀態與細算目錄逐位不動。"""
    status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    if status.state not in ("converged", "budget_exhausted"):
        raise ValueError(f"搜尋狀態是 {status.state}，只准在 converged 或 budget_exhausted 時細算")
    if store.settings.refine is None:
        raise ValueError("搜尋設定沒有 refine（細算設定），拒絕細算")
    if status.refine.state == "stopped":
        if status.round <= status.refine.round:
            raise ValueError("細算狀態是 stopped：這一輪已細算完；下一步看報告的外圈結論（auto 會自己判要不要回饋），"
                             "預算用完、沒開回饋、第一名是原方案或沒換時這一輪就到此為止")
        return status.model_copy(update={"refine": status.refine.model_copy(update={
            "state": "running", "round": status.round, "stop_reason": None,
            "refined": 0, "streak": 0, "message": f"第 {status.round} 輪細算進行中",
        })})
    if status.refine.state not in ("not_started", "running"):
        raise ValueError(f"細算狀態是 {status.refine.state}，不能接續")
    return status


def header_for(store: SearchStore) -> RefineHeader:
    """指紋沿用搜尋表頭的快照來源；只有細算帳版號不同。"""
    snapshot = ledger.header_for(store)
    fields = {name: getattr(snapshot, name) for name in RefineHeader.model_fields if name != "ledger_version"}
    return RefineHeader.model_validate(fields | {"ledger_version": REFINE_LEDGER_VERSION})


def _candidate_scheme(store: SearchStore, number: int, *, readback: bool = False) -> Scheme:
    from aosr.search.stage_one_nearby import own_path  # 那一支要用這裡的讀回核對，只能用到時才取

    project = Scheme.model_validate_json(own_path(store.path, store.scheme_path_for(store.candidate_path(number))).read_bytes())
    if not readback:
        expected = f"{store.search_id}-trial-{number:06d}"
        if project.scheme_id != expected:
            raise ValueError(f"候選方案代號不同：預期 {expected}，讀到 {project.scheme_id}")
    return project


def _job(store: SearchStore, number: int | None, *, readback: bool = False) -> CandidateJob:
    """新計算先核候選代號；唯讀重建工作後，由讀取端核已存結果的出處、方案與軸。

    結果檔是連結就不給工作：讀的人不收外面那一份，重算的人也不會順著連結寫出去。整個細算資料夾搬到別處再連過來的
    （#1991 准細算照常做完）這裡不擋，給網頁看的那一層自己擋。"""
    from aosr.search.stage_one_nearby import own_path  # 同上

    project = store.project if number is None else _candidate_scheme(store, number, readback=readback)
    scene = project.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION})
    scheme = Scheme.model_validate(project.model_dump() | {
        "scene": scene.model_dump(), "scheme_id": refine_scheme_id(store.search_id, number),
    })
    return CandidateJob(number, scheme, own_path(store.refine_dir, store.refine_result_path(number)))


def _progress(rows: Sequence[RefineRow], current_round: int) -> RefineStatus:
    best: int | Literal["baseline"] | None = None
    cost: float | None = None
    streak, refined = 0, 0
    for row in rows:
        if row.trial_number is not None and row.round == current_round:
            refined += 1
        if row.total_cost is not None and (cost is None or row.total_cost < cost):
            best = "baseline" if row.trial_number is None else row.trial_number
            cost, streak = row.total_cost, 0
        elif row.trial_number is not None and row.round == current_round:
            streak += 1
    return RefineStatus(state="running", round=current_round, refined=refined,
                        best=best, best_total_cost=cost, streak=streak)


def _round_order(store: SearchStore, rows: Sequence[ledger.LedgerRow], status: SearchStatus, round_number: int,
                 earlier: set[int]) -> tuple[int, ...]:
    """用已保存的搜尋停止邊界還原當輪帳本；後來插隊的新候選不改舊輪的順序。"""
    end = next((record.asked for record in status.rounds if record.round == round_number), status.asked)
    available = tuple(row for row in rows if row.trial_number < end)
    locked = store.settings.layout.seat_locked
    selected = [placement_cm(_candidate_scheme(store, number), seat_locked=locked) for number in sorted(earlier)]
    settings = store.settings.refine
    assert settings is not None
    order = []
    for number in refine_order(available):
        if number in earlier:
            continue
        points = placement_cm(_candidate_scheme(store, number), seat_locked=locked)
        if is_distinct(points, selected):
            selected.append(points)
            order.append(number)
            if len(order) == settings.budget:
                break
    return tuple(order)


def _stop_reason(store: SearchStore, status: RefineStatus, order: Sequence[int]) -> RefineStopReason | None:
    settings = store.settings.refine
    assert settings is not None
    # 沒有可排名的第一名就談不上穩（照搜尋那邊判停都要求有第一名）。
    if status.best is not None and status.streak >= settings.convergence_run:
        return "stable"
    if status.refined >= settings.budget:
        return "refine_budget"
    if status.refined >= len(order):
        return "candidates_exhausted"
    return None


def _stop_message(status: RefineStatus, reason: RefineStopReason) -> str:
    """第 2 輪以後寫明第幾輪、連續數只算本輪；細算這一步停了不等於細算完成，完成與否由外圈結論判（第 5 支）。"""
    best = "原方案" if status.best == "baseline" else "沒有可排名的方案" if status.best is None else f"{status.best} 號"
    later = status.round > 1
    run = f"本輪連續 {status.streak} 個" if later else f"連續 {status.streak} 個"
    reasons = {"stable": f"細算第一名 {best} {run}沒被換掉",
               "refine_budget": "用完細算上限", "candidates_exhausted": "沒有候選可以再細算",
               "user_stopped": "使用者停止"}
    provisional = "暫行設定，" if reason in ("stable", "refine_budget") else ""
    prefix = f"第 {status.round} 輪，" if later else ""
    return f"細算已停：{prefix}{reasons[reason]}（{provisional}不代表細算完成——完成與否看外圈結論）"


@dataclass
class _Refiner:
    store: SearchStore
    compute: Compute
    probe: IdentityProbe
    registry: QualityTargets
    run_date: date
    engine_version: str
    status: SearchStatus
    clock: WallClock
    order: tuple[int, ...] = ()
    rows: list[RefineRow] = field(default_factory=list)
    book: RefineLedger | None = None
    pinned: tuple[ComparisonIdentity, ...] | None = None
    note: str = ""
    loaded: bool = False
    baseline_blocked: bool = False
    # 換一面前牆（面向跟原方案不同）：原方案照算、照記，但跟候選不同表，主表由第一個候選釘（第六步 6b-01）。
    turned: bool = False

    def check_baseline(self) -> None:
        """以純預篩重判原方案，不信手改狀態；擺放錯仍是輸入錯。"""
        project = self.store.project
        self.turned = layout.turns_project(project, self.store.settings.layout)
        if has_room_objects(project):
            check_project_furniture_layout(project)
            violations = furniture_prefilter.check(project, contact_rel=furniture_contact_rel(default_precision_contracts_path()))
            self.baseline_blocked = any(item.reason == constraints.Reason.DIRECT_PATH_BLOCKED for item in violations)
        if self.baseline_blocked != (self.status.baseline_outcome == BASELINE_BLOCKED):
            raise IdentityChanged("原方案家具預篩與 baseline_outcome 不一致")

    def save(self, *, state: RefineState = "running", message: str | None = None,
             reason: RefineStopReason | None = None) -> SearchStatus:
        current_round = self.status.refine.round
        if message is None:
            message = "細算進行中" if current_round == 1 else f"第 {current_round} 輪細算進行中"
        progress = (_progress(self.rows, current_round) if self.loaded else self.status.refine).model_copy(update={
            "state": state, "stop_reason": reason, "message": message + self.note,
            "seconds": self.status.refine.seconds,
        })
        self.status = self.status.model_copy(update={"refine": progress})
        self.status = self.clock.record(self.status, "refine")
        return _write_status(self.store, self.status)

    def identity(self) -> None:
        _check_identity(self.probe(), self.store.identity, "當前身分")
        try:
            _resume_inputs(self.store)
        except (OSError, ValueError) as error:
            raise IdentityChanged(f"搜尋快照或帳本不同：{error}") from error

    def check_order(self, search_rows: Sequence[ledger.LedgerRow]) -> None:
        """整本帳核編號與每輪前段；原方案只准在第一輪第一列。"""
        if self.baseline_blocked and any(row.trial_number is None for row in self.rows):
            raise ValueError("原方案不符合擺位要求，細算帳不准有原方案列")
        if not self.baseline_blocked and self.rows and (self.rows[0].trial_number is not None or self.rows[0].round != 1):
            raise ValueError("細算帳原方案不在第 1 輪第一列")
        scored = set(refine_order(search_rows))
        if any(row.trial_number is not None and row.trial_number not in scored for row in self.rows):
            raise ValueError("細算帳編號不在搜尋帳本有分數的試算裡")
        earlier: set[int] = set()
        for round_number, group in groupby(self.rows, key=lambda row: row.round):
            if round_number > self.status.refine.round:
                raise ValueError("細算帳輪次超過目前細算輪次")
            rows = tuple(group)
            numbers = tuple(row.trial_number for row in rows if row.trial_number is not None)
            order = _round_order(self.store, search_rows, self.status, round_number, earlier)
            if numbers != order[:len(numbers)]:
                raise ValueError(f"細算帳第 {round_number} 輪不是剩下細算順序的前段")
            earlier.update(numbers)

    def open_book(self, search_rows: Sequence[ledger.LedgerRow]) -> None:
        expected = header_for(self.store)
        if self.store.refine_ledger_path.exists():
            try:
                recorded = RefineLedger.read_status(self.store.refine_ledger_path)
                if recorded.header != expected:
                    different = [name for name in RefineHeader.model_fields
                                 if getattr(recorded.header, name) != getattr(expected, name)]
                    raise ValueError(f"細算帳表頭跟搜尋快照不同：{different}")
                self.rows = list(recorded.rows)
                self.check_order(search_rows)
            except (OSError, ValueError) as error:
                raise IdentityChanged(f"細算帳讀回失敗：{error}") from error
            self.book = RefineLedger(self.store.refine_ledger_path)
        else:
            self.book = RefineLedger.create(self.store.refine_ledger_path, expected)
        earlier = {row.trial_number for row in self.rows
                   if row.trial_number is not None and row.round < self.status.refine.round}
        self.order = _round_order(self.store, search_rows, self.status, self.status.refine.round, earlier)
        self.loaded = True

    def screen(self, candidate: CandidateEvaluation, job: CandidateJob, seconds: float,
               saved: RefineRow | None = None) -> RefineRow:
        # 換牆時原方案跟本場候選本來就不能同表（空的身分不會等於任何一個），不讓它跟候選比總分、搶第一名。
        pinned = () if self.turned and job.trial_number is None else self.pinned
        outcome, _ = screening_outcome(candidate, job.scheme, registry=self.registry, run_date=self.run_date,
                                        engine_version=self.engine_version, pinned=pinned)
        labels = {RankingZone.ELIMINATED: "excluded", RankingZone.UNASSESSED: "not_evaluated",
                  RankingZone.INCOMPARABLE: "not_comparable"}
        label = "scored" if isinstance(outcome, Scored) else labels[outcome.zone] if isinstance(outcome, Excluded) else "not_evaluated"
        return RefineRow.model_validate({
            "round": saved.round if saved is not None else self.status.refine.round,
            "trial_number": job.trial_number, "result_file": refine_result_name(job.trial_number),
            "outcome": label, "total_cost": outcome.single if isinstance(outcome, Scored) else None, "seconds": seconds,
        })

    def pin(self, candidate: CandidateEvaluation, scheme: Scheme) -> None:
        context = RankingContext(purpose=scheme.purpose, receiver_set_fingerprint=scheme.receiver_set.fingerprint,
                                 channel_group_fingerprint=scheme.channel_group.fingerprint,
                                 run_date=self.run_date, engine_version=self.engine_version)
        self.pinned = comparison_identity_of(candidate, self.registry, context)
        if self.pinned is None and not self.baseline_blocked and not self.turned:
            ranking = rank_candidates([candidate], self.registry, context)
            missing = (tuple(item for row in ranking.eliminated for item in row.missing)
                       + tuple(item for row in ranking.not_evaluated for item in row.missing))
            details = "、".join(f"{item.category.value}（{','.join((item.reason.value, *(code.value for code in item.evaluator_reason_codes)))}）"
                               for item in missing)
            raise _BaselineUnavailable(f"原方案缺類：{details}，所以定不出比較身分")

    def record(self, row: RefineRow, saved: RefineRow | None) -> None:
        if saved is not None:
            if row.model_dump(exclude={"seconds"}) != saved.model_dump(exclude={"seconds"}):
                raise IdentityChanged("重算結果跟細算帳對不上")
            return
        assert self.book is not None
        self.book.append(row)
        self.rows.append(row)

    def batch(self, jobs: Sequence[CandidateJob], saved: dict[int | None, RefineRow]) -> None:
        """核每個交回結果，按細算次序寫完整前段；不讓工作完成先後改變同分與接續。"""
        expected = {job.trial_number: job for job in jobs}
        pending: dict[int | None, ComputedCandidate] = {}
        seen: set[int | None] = set()
        cursor = 0
        for result in self.compute(jobs, self.store.settings.max_workers):
            number = result.job.trial_number
            if number not in expected or number in seen:
                raise ValueError("計算交回重複或未要求的細算編號")
            _check_computed(result, expected[number], self.store.identity)
            seen.add(number)
            pending[number] = result
            while cursor < len(jobs) and jobs[cursor].trial_number in pending:
                item = pending.pop(jobs[cursor].trial_number)
                if (item.job.trial_number is None and not self.turned) or (
                        (self.baseline_blocked or self.turned) and self.pinned is None and item.job.trial_number is not None):
                    self.pin(item.candidate, item.job.scheme)
                previous = saved.get(item.job.trial_number)
                self.record(self.screen(item.candidate, item.job, item.seconds, previous), previous)
                cursor += 1
        if cursor != len(jobs):
            raise ValueError("計算沒有交回整批細算候選")

    def baseline(self, cached: CandidateEvaluation | None) -> None:
        if self.baseline_blocked:
            return
        job = _job(self.store, None)
        saved = {row.trial_number: row for row in self.rows}
        if cached is None:
            if self.status.refine.round > 1:
                raise IdentityChanged("細算原方案結果讀不回，後續輪次不能重算原方案")
            self.identity()
            self.store.ensure_refine_dir()
            self.batch((job,), saved)
        else:
            if not self.turned:
                self.pin(cached, job.scheme)
            self.record(self.screen(cached, job, saved[None].seconds, saved[None]), saved[None])

    def restore(self) -> dict[int | None, CandidateEvaluation | None]:
        """先核完所有已落帳的快取，才重算讀不回的結果；身分失配不寫新列。"""
        return {row.trial_number: self.read_saved(row.trial_number) for row in self.rows}

    def read_saved(self, number: int | None) -> CandidateEvaluation | None:
        """沿用搜尋的快取核身分；錯誤點名這份細算結果，不把候選誤稱原方案。"""
        try:
            return _saved_baseline(_job(self.store, number, readback=True), self.store.identity)
        except IdentityChanged as error:
            label = "細算原方案" if number is None else f"細算 {number} 號"
            raise IdentityChanged(str(error).replace("原方案", label, 1)) from error

    def restore_candidates(self, cached: dict[int | None, CandidateEvaluation | None]) -> None:
        for row in tuple(self.rows):
            if row.trial_number is None:
                continue
            candidate = cached[row.trial_number]
            job = _job(self.store, row.trial_number, readback=candidate is not None)
            if candidate is None:
                self.identity()
                self.store.ensure_refine_dir()
                self.batch((job,), {row.trial_number: row})
            else:
                if (self.baseline_blocked or self.turned) and self.pinned is None:
                    self.pin(candidate, job.scheme)
                self.record(self.screen(candidate, job, row.seconds, row), row)

    def stop(self, reason: RefineStopReason) -> SearchStatus:
        progress = _progress(self.rows, self.status.refine.round)
        return self.save(state="stopped", reason=reason, message=_stop_message(progress, reason))

    def loop(self) -> SearchStatus:
        settings = self.store.settings
        assert settings.refine is not None
        while True:
            progress = _progress(self.rows, self.status.refine.round)
            # 半批接續必須補回原批，不在半批上判停止，亦不重新組成 K 個新候選。
            complete = progress.refined % settings.batch_size == 0 or progress.refined >= min(len(self.order), settings.refine.budget)
            reason = _stop_reason(self.store, progress, self.order) if complete else None
            if reason is not None:
                return self.stop(reason)
            self.identity()
            if self.store.refine_stop_path.exists():
                return self.stop("user_stopped")
            start = progress.refined
            end = min((start // settings.batch_size + 1) * settings.batch_size, settings.refine.budget, len(self.order))
            jobs = tuple(_job(self.store, number) for number in self.order[start:end])
            self.store.ensure_refine_dir()
            self.batch(jobs, {})
            self.save()


def refine_search(store: SearchStore, *, compute: Compute, probe: IdentityProbe,
                  registry_path: Path, run_date: date, engine_version: str,
                  keep_stop_marker: bool = False) -> SearchStatus:
    """只接停下的搜尋；拒跑不寫狀態，執行例外只改 refine（細算）子物件。

    keep_stop_marker：自動外圈呼叫時為真——開頭看到的記號可能是使用者剛放的，不當殘留刪，照停止處理。
    """
    reject_stage_one(store, "細算")
    clock = WallClock()
    previous = refinement_status(store)
    runner = _Refiner(store, compute, probe, load_quality_targets(registry_path), run_date, engine_version, previous, clock)
    try:
        runner.identity()
        runner.check_baseline()
        runner.open_book(ledger.read_for(store).rows)
        if store.refine_stop_path.exists() and not keep_stop_marker:
            store.refine_stop_path.unlink()
            runner.note = "；已刪除殘留的細算停止記號"
        runner.save()
        cached = runner.restore()
        runner.baseline(cached.get(None))
        runner.restore_candidates(cached)
        runner.save()
        return runner.loop()
    except IdentityChanged as error:
        return runner.save(state="interrupted", message=f"細算中斷：{error}")
    except _BaselineUnavailable as error:
        return runner.save(state="failed", message=f"細算失敗：{error}")
    except Exception as error:
        runner.save(state="failed", message=f"細算失敗：{error}")
        raise
