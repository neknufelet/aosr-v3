"""第一階段搜尋考卷：只造有限元素能量，保存完整合法結果。"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from dataclasses import replace

import pytest

from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.reporting.result import ResultOrigin
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import StageOneResult, run_stage_one, save_stage_one_result
from aosr.search.run import CandidateJob, SearchStatus
from aosr.search.stage_one_worker import StageOneComputed
from aosr.search.layout_settings import LayoutSettings
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine import _stage_one_cases as cases
from tests.engine._search_store_cases import settings_document, purpose_settings
from tests.engine._fem_cli_cases import fake_slices


def placed_slices(*, room: Room, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
                  wall_impedances: Mapping[Wall, float], frequencies_hz: tuple[float, ...],
                  density_kg_m3: float, sound_speed_m_s: float, frequency_indices: Sequence[int],
                  partitions: object = None, zone_impedances: object = None,
                  ) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """替身能量跟著喇叭到座位的距離變：不同擺位分數不同，排序與逐候選傳分的考卷才分得出。

    牆也要分得出：統一空殼（約 71.5 ρc）照舊；其他牆（分了區、或別的阻抗）多疊一層大起伏，真牆對照的數字一定跟空殼不同。"""
    energies = fake_slices(room=room, candidates=candidates, wall_impedances=wall_impedances,
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        frequency_indices=frequency_indices)
    shell = partitions is None and all(abs(value / (density_kg_m3 * sound_speed_m_s) - 71.5) < .1 for value in wall_impedances.values())
    return {name: {(speaker, seat): tuple(
        value * (1.5 + math.sin(frequencies_hz[index] * math.dist(sources[speaker].as_tuple(), receivers[seat].as_tuple()) / 30.))
        * (1. if shell else 10. ** (2. * math.sin(frequencies_hz[index] / 9.)))
        for value, index in zip(values, frequency_indices, strict=True))
        for (speaker, seat), values in energies[name].items()}
        for name, (sources, receivers) in candidates.items()}


def make_store(tmp_path: Path, *, workers: int = 1, budget: int = 9, layout: LayoutSettings | None = None) -> SearchStore:
    item = cases.scheme()
    settings = SearchSettings.model_validate(settings_document() | {
        "purpose": item.purpose, "stage": "stage_one_fem_only", "max_workers": workers,
        "budget": budget, "convergence_run": 100} | ({} if layout is None else {"layout": layout}))
    kwargs = cases.run_kwargs()
    return SearchStore.create(tmp_path / "searches", project=item, settings=settings,
        identity=SearchIdentity(kwargs["physics_identity"], kwargs["program_fingerprint"], purpose_settings(item.purpose)),
        versions={"python": "test", "numpy": "test", "optuna": "test"})


def old_header_line(store: SearchStore) -> bytes:
    """#1966 以前第一階段帳本的第一行：逐格照當時的寫法手寫（固定房間第一版、房間也搜第二版），不經過現在的表頭程式。"""
    from aosr.search.layout import meter_quantities_for, space_for
    settings, identity = store.settings, store.identity
    project = store.project.model_dump(mode="json")
    if project["furniture"] is None:
        project.pop("furniture")
    rooms = settings.layout.room_range is not None
    sampler = settings.sampler_settings()
    document = {"ledger_version": f"aosr.search_ledger.v{2 if rooms else 1}", "search_id": store.search_id,
        "settings_fingerprint": settings.fingerprint,
        "project_fingerprint": hashlib.sha256(json.dumps(project, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "sampler": {"seed": sampler.seed, "n_startup_trials": sampler.n_startup_trials, "constant_liar": sampler.constant_liar},
        "batch_size": settings.batch_size, "search_space": {name: list(edges) for name, edges in space_for(settings.layout).items()},
        "physics_identity": identity.physics_identity, "program_fingerprint": identity.program_fingerprint,
        "purpose_fingerprint": identity.purpose_settings.fingerprint,
        **({"meter_quantities": list(meter_quantities_for(settings.layout))} if rooms else {})}
    return (json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n").encode()


def make_old_ledger(store: SearchStore) -> None:
    """把帳本第一行換成（或新寫成）舊制表頭；後面的列一個位元都不動。"""
    rows = store.ledger_path.read_bytes().splitlines(keepends=True)[1:] if store.ledger_path.exists() else []
    store.ledger_path.write_bytes(b"".join([old_header_line(store), *rows]))


class Killed(BaseException):
    """模擬沒有執行錯誤出口的強制結束。"""


def is_real_walls(job: CandidateJob) -> bool:
    """決賽換回真牆重算的那一份（結果檔自己一個名字），不是空殼那一份。"""
    return job.result_path.name.startswith("refined-real-walls-")


def nearby_name(job: CandidateJob) -> str | None:
    """決賽附近擺位（#1991）那幾份的方向名；不是那幾份就是 None。"""
    stem = job.result_path.stem
    return stem.rsplit("-", 1)[1] if stem.startswith("refined-nearby-") else None


def unavailable_result(result: StageOneResult) -> StageOneResult:
    """把一份結果改成不可估：舊的兩項與三項低頻尺都沒有量測、帶同一個原因。"""
    from aosr.scoring.low_frequency_three_axis import score_three_axis
    from aosr.scoring.low_frequency_three_axis_contract import ThreeAxisReasonCode, ThreeAxisUnavailable
    from aosr.scoring.stage_one_low_frequency_contract import StageOneReasonCode
    from aosr.scoring.stage_one_score import score_stage_one
    evaluation = result.evaluation.model_copy(update={"speakers": tuple(item.model_copy(update={
        "state": "unavailable", "payload": None, "reason_codes": (StageOneReasonCode.NON_POSITIVE_ENERGY,)})
        for item in result.evaluation.speakers)})
    assert result.three_axis_evaluation is not None and result.three_axis_settings is not None
    measured = result.three_axis_evaluation.model_copy(update={"state": "unavailable", "payload": None,
        "unavailable": tuple(ThreeAxisUnavailable(speaker_id=item.speaker_id, reason_code=ThreeAxisReasonCode.NON_POSITIVE_ENERGY)
                             for item in result.evaluation.speakers)})
    return result.model_copy(update={"evaluation": evaluation, "score": score_stage_one(evaluation, result.score_settings),
        "three_axis_evaluation": measured, "three_axis": score_three_axis(measured, result.three_axis_settings)})


def other_ruler_result(result: StageOneResult) -> StageOneResult:
    """同一份量測換一份三項尺設定（只有指紋不同）：數字一樣，也不准放進同一張表。"""
    from aosr.scoring.low_frequency_three_axis import score_three_axis
    assert result.three_axis_settings is not None and result.three_axis_evaluation is not None
    settings = replace(result.three_axis_settings, fingerprint="b" * 64)
    return result.model_copy(update={"three_axis_settings": settings,
                                     "three_axis": score_three_axis(result.three_axis_evaluation, settings)})


class FakeCompute:
    """空殼題號記在 calls；決賽真牆重算另記在 real_calls，兩邊各自指定哪幾題不可估或算失敗。

    附近擺位（#1991）一次呼叫記一筆在 nearby_calls：（試算編號、這一批送了哪幾個方向），照（編號、方向）指定哪一組出事。"""

    def __init__(self, store: SearchStore, monkeypatch: pytest.MonkeyPatch, *,
                 unavailable: frozenset[int] = frozenset(), different: frozenset[int] = frozenset(),
                 other_ruler: frozenset[int] = frozenset(), kill_after: int | None = None,
                 real_unavailable: frozenset[int] = frozenset(), real_error: Mapping[int, BaseException] | None = None,
                 real_other_ruler: frozenset[int] = frozenset(),
                 nearby_unavailable: frozenset[tuple[int, str]] = frozenset(),
                 nearby_error: Mapping[tuple[int, str], BaseException] | None = None,
                 nearby_other_ruler: frozenset[tuple[int, str]] = frozenset()) -> None:
        self.store, self.monkeypatch = store, monkeypatch
        self.unavailable, self.different, self.other_ruler = unavailable, different, other_ruler
        self.real_unavailable, self.real_error, self.real_other_ruler = real_unavailable, dict(real_error or {}), real_other_ruler
        self.nearby_unavailable, self.nearby_error, self.nearby_other_ruler = nearby_unavailable, dict(nearby_error or {}), nearby_other_ruler
        self.kill_after = kill_after
        self.calls: list[int] = []
        self.real_calls: list[int] = []
        self.nearby_calls: list[tuple[int, tuple[str, ...]]] = []
        self.schemes: dict[str, Scheme] = {}

    def __call__(self, jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        from aosr.search.stage_one_worker import StageOneComputed
        names = tuple(name for job in jobs if (name := nearby_name(job)) is not None)
        if names:
            assert len(names) == len(jobs) and jobs[0].trial_number is not None
            self.nearby_calls.append((jobs[0].trial_number, names))
        for job in (reversed(jobs) if workers > 1 else jobs):
            number, real, near = job.trial_number, is_real_walls(job), nearby_name(job)
            assert number is not None
            if near is None and not real and self.kill_after is not None and len(self.calls) >= self.kill_after:
                raise Killed()
            if near is None:
                (self.real_calls if real else self.calls).append(number)
            self.schemes[job.result_path.name] = job.scheme
            if real and number in self.real_error:
                raise self.real_error[number]
            if near is not None and (number, near) in self.nearby_error:
                raise self.nearby_error[number, near]
            parts = cases.shards(self.monkeypatch, job.scheme, solver=placed_slices)
            result = run_stage_one(job.scheme, origin=ResultOrigin(kind="search_candidate", search_id=self.store.search_id,
                trial_number=number), shards=parts, **cases.run_kwargs())
            shell = near is None and not real
            if (number, near) in self.nearby_unavailable or (near is None and number in (self.real_unavailable if real else self.unavailable)):
                result = unavailable_result(result)
            if shell and number in self.different:
                from aosr.scoring.stage_one_score import score_stage_one
                settings = replace(result.score_settings, fingerprint="a" * 64)
                result = result.model_copy(update={"score_settings": settings, "score": score_stage_one(result.evaluation, settings)})
            if (number, near) in self.nearby_other_ruler or (near is None and number in (self.real_other_ruler if real else self.other_ruler)):
                result = other_ruler_result(result)
            SearchStore.scheme_path_for(job.result_path).write_text(job.scheme.model_dump_json())
            save_stage_one_result(result, job.result_path)
            yield StageOneComputed(job, result, .25)


def run(store: SearchStore, compute: FakeCompute) -> SearchStatus:
    from aosr.search.stage_one_run import start_stage_one_search
    return start_stage_one_search(store, compute=compute, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=cases.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)
