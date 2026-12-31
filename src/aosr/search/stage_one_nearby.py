"""決賽那幾間在原擺位附近多算 3 組，看低頻三項會差多少（#1991）：只提醒、不計分、不淘汰。

**一次分解。** 同一間房擺得了的那幾組（最多 3 組）一次交給計算器：房間、牆、頻率軸逐字相同，既有的分片機制就把它們
排進同一組，每個頻率的房間矩陣只分解一次、三組擺位共用。續算只送缺的那幾組，照樣一次。

**跟真牆對照同樣嚴。** 每一組自己一份結果檔；沿用、新算、顯示都要核對方案、程式與物理身分、驗證軸，以及三項低頻尺的
設定指紋跟這一席的空殼驗證結果同一把。某一組沒算成只記在那一組；停止與程式換過照舊往外丟。

**只在自己的資料夾裡讀寫。** 讀、掃、送算、寫之前先過 :func:`own_path`：細算資料夾或目標檔是連結、或解析後落在外面，
整份附件記成沒算成，外面一個位元組都不寫。早反射與 02 的交接側檔也用這一支，寫給人看的原因一律過 :func:`plain_reason`。
"""
from __future__ import annotations

import re
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from aosr.reporting.stage_one_result import StageOneResult
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged, UserStopped
from aosr.search.stage_one_nearby_plan import NearbyPlacement, NearbyPlan, nearby_plan
from aosr.search.stage_one_nearby_record import (
    NOTICE, POINT_COUNT, NearbyDirection, NearbyPlacements, NearbyPoint, ThreeAxes, state_of, summarize,
    total_seconds,
)
from aosr.search.stage_one_pareto import AXES_TEXT, stage_one_axes
from aosr.search.stage_one_real_walls import RealWallsCheck, read_verified, ruler_of
from aosr.search.stage_one_refine_record import read_stage_one_refined_result, write_atomic
from aosr.search.stage_one_worker import StageOneComputed, StageOneComputeFunction, StageOneTimedOut
from aosr.search.store import SearchStore
from aosr.search.worker import OwnFile

PREFIX = "refined-nearby-"
NO_BASELINE = "同一間原擺位換回真牆沒有三項數字，不算差值"
# 斜線前面只排除英數字（1/2/3、a/b/c）：中文緊貼著路徑（讀不到/tmp/…）也要清掉。
_PATH = re.compile(r"(?<![A-Za-z0-9_.])/(?:[^\s/'\"，；：。、（）]+/)+[^\s/'\"，；：。、（）]*")


class OutsideFolder(ValueError):
    """要讀寫的位置是連結、或落在自己的資料夾外面；一律不碰。"""


def own_path(root: Path, path: Path) -> Path:
    """``path`` 要真的在 ``root`` 底下：``root`` 以下每一層都不是連結，解析後也還在裡面；不是就丟 :class:`OutsideFolder`。

    ``root`` 自己可以是使用者放的連結，只管它裡面有沒有往外連。還不存在的檔也核得了，寫之前就用這一支。
    交回的是 :class:`OwnFile`：核完之後那個檔名才被換成連結，打開時照樣由系統擋下。"""
    if not path.is_relative_to(root) or ".." in path.parts:
        raise OutsideFolder("要讀寫的位置不在自己的資料夾裡，不讀也不寫")
    here = root
    for part in path.relative_to(root).parts:
        here = here / part
        if here.is_symlink():
            raise OutsideFolder(f"「{part}」是連結，可能連到別處，不讀也不寫")
    if not path.resolve().is_relative_to(root.resolve()):
        raise OutsideFolder("要讀寫的位置解析後落在自己的資料夾外面，不讀也不寫")
    return OwnFile(path)


def without_paths(text: str) -> str:
    """寫給人看的一行：不帶這台機器的完整路徑。"""
    return _PATH.sub("（路徑略）", "；".join(text.splitlines()))


def plain_reason(error: Exception) -> str:
    """錯誤換成一句白話：讀寫錯誤與格式錯誤的原文會帶路徑與檔案內容，只講是哪一種。"""
    if isinstance(error, FileNotFoundError):
        return "檔案不見了"
    if isinstance(error, OSError):
        return "檔案讀寫不了"
    if isinstance(error, ValidationError):
        return f"內容格式不對（{error.error_count()} 處）"
    if isinstance(error, UnicodeError):
        return "內容不是文字檔"
    return without_paths(str(error) or type(error).__name__)


@dataclass(frozen=True)
class _Outcome:
    """送算過的一組：有結果，或寫明沒算成的原因。"""

    result: StageOneResult | None = None
    problem: str = ""
    seconds: float | None = None


def nearby_record_path(store: SearchStore, number: int) -> Path:
    """整份附件的存檔；跟空殼、真牆的結果檔不同名。"""
    return store.refine_dir / f"{PREFIX}{store.refine_result_path(number).name}"


def nearby_result_path(store: SearchStore, number: int, name: NearbyDirection) -> Path:
    """某一組自己的驗證軸結果檔。"""
    record = nearby_record_path(store, number)
    return record.with_name(f"{record.stem}-{name}{record.suffix}")


def _own_files(store: SearchStore, number: int) -> None:
    """這一席附近擺位會讀會寫的每一個檔（存檔、各組結果、子行程的方案檔與錯誤輸出）都要在自己的細算資料夾裡。"""
    own_path(store.path, nearby_record_path(store, number))
    for name in get_args(NearbyDirection):
        result = nearby_result_path(store, number, name)
        for path in (result, store.scheme_path_for(result), store.stderr_path_for(result)):
            own_path(store.path, path)


def _relative(store: SearchStore, path: Path) -> str:
    return path.relative_to(store.path).as_posix()


def pending_nearby(store: SearchStore, number: int) -> NearbyPlacements:
    return NearbyPlacements(trial_number=number, record_file=_relative(store, nearby_record_path(store, number)))


def failed_nearby(store: SearchStore, number: int, reason: str) -> NearbyPlacements:
    """整件沒算成：只有原因；那一席照樣留在決賽名單。"""
    return NearbyPlacements(trial_number=number, record_file=_relative(store, nearby_record_path(store, number)),
                            state="failed", reason=f"附近擺位沒算成：{without_paths(reason)}")


def _jobs(store: SearchStore, number: int, plan: NearbyPlan) -> dict[NearbyDirection, CandidateJob]:
    """擺得了的那幾組各一件工作；試算編號同一個，靠方案代號與結果檔名分。"""
    return {item.name: CandidateJob(number, item.scheme, nearby_result_path(store, number, item.name))
            for item in plan.placements if item.scheme is not None}


def _usable(result: StageOneResult) -> StageOneResult:
    stage_one_axes(result)  # 沒有三項尺的結果不能用
    return result


def _reusable(store: SearchStore, number: int, jobs: dict[NearbyDirection, CandidateJob], shell: StageOneResult,
              previous: NearbyPlacements | None) -> dict[NearbyDirection, _Outcome]:
    """核對得過的存檔直接用；秒數照上次記的（摘要還沒記到就看附件自己的存檔，兩邊都沒有就是查不回來）。"""
    timed = {point.name: point.seconds for record in (_saved_record(store, number), previous) if record is not None
             for point in record.points if point.seconds is not None}
    found: dict[NearbyDirection, _Outcome] = {}
    for name, job in jobs.items():
        try:
            found[name] = _Outcome(_usable(read_verified(store, job, shell)), seconds=timed.get(name))
        except (OSError, ValueError, ComputeFailed, IdentityChanged):
            continue
    return found


def _solve(store: SearchStore, jobs: Sequence[CandidateJob], compute: StageOneComputeFunction,
           returned: dict[str, StageOneComputed | StageOneTimedOut]) -> None:
    """一次交出去、逐件收進 ``returned``（中途壞掉時已收的還在）；重複或不是這一批的直接報錯。"""
    expected = {job.scheme.scheme_id: job for job in jobs}
    results = compute(tuple(jobs), store.settings.max_workers)
    try:
        for item in results:
            name = item.job.scheme.scheme_id
            if name in returned or expected.get(name) != item.job:
                raise ComputeFailed("附近擺位交回重複或不是這一批的工作")
            returned[name] = item
    finally:
        if isinstance(results, Generator):
            results.close()


def _after_batch(store: SearchStore, jobs: dict[NearbyDirection, CandidateJob], compute: StageOneComputeFunction,
                 shell: StageOneResult) -> dict[NearbyDirection, _Outcome]:
    """這一批中途壞掉時，壞掉以前已經存好、核對得過的照樣收；其餘記原因。停止與程式換過不吞。"""
    broken = ""
    returned: dict[str, StageOneComputed | StageOneTimedOut] = {}
    try:
        _solve(store, tuple(jobs.values()), compute, returned)
    except (UserStopped, IdentityChanged):
        raise
    except Exception as error:
        broken = f"這一批沒算完：{error or type(error).__name__}"
    outcomes: dict[NearbyDirection, _Outcome] = {}
    for name, job in jobs.items():
        item = returned.get(job.scheme.scheme_id)
        if isinstance(item, StageOneTimedOut):
            outcomes[name] = _Outcome(problem="超過單題時間上限，停掉了", seconds=item.seconds)
        elif item is None:
            outcomes[name] = _Outcome(problem=broken or "計算沒有交回這一組")
        else:
            outcomes[name] = _received(store, job, shell, item)
    return outcomes


def _received(store: SearchStore, job: CandidateJob, shell: StageOneResult, item: StageOneComputed) -> _Outcome:
    """交回來的要跟存檔一字不差、核對得過；換了一把尺、存檔壞了只壞這一組，程式換過照舊往外丟。"""
    try:
        saved = _usable(read_verified(store, job, shell))
        if saved != item.result:
            raise ComputeFailed("交回結果與存檔不同")
    except IdentityChanged:  # 它也是一種 ComputeFailed，要先放行，別間才停得下來
        raise
    except (OSError, ValueError, ComputeFailed) as error:
        return _Outcome(problem=f"結果不能用：{error}", seconds=item.seconds)
    return _Outcome(saved, seconds=item.seconds)


def _point(store: SearchStore, number: int, item: NearbyPlacement, outcome: _Outcome | None,
           baseline: ThreeAxes | None) -> NearbyPoint:
    blank: dict[str, object] = {"name": item.name, "label": item.label, "offset_m": item.step_m, "offset_text": item.offset_text,
             "outside_search": item.outside_search, "result_file": None}
    if item.scheme is None:
        return NearbyPoint.model_validate(blank | {"state": "illegal", "reason_codes": item.codes, "reason": item.reason})
    blank["result_file"] = _relative(store, nearby_result_path(store, number, item.name))
    if outcome is None or outcome.result is None:
        problem = "還沒算" if outcome is None else outcome.problem
        return NearbyPoint.model_validate(blank | {"state": "failed", "reason": without_paths(problem),
                                                   "seconds": None if outcome is None else outcome.seconds})
    values, blank["seconds"] = stage_one_axes(outcome.result), outcome.seconds
    if values is None:
        assert outcome.result.three_axis is not None
        codes = tuple(code.value for code in outcome.result.three_axis.reason_codes)
        return NearbyPoint.model_validate(blank | {"state": "unassessed", "reason_codes": codes,
                                                   "reason": f"不可估：{'、'.join(codes)}"})
    axes = ThreeAxes.of(values)
    return NearbyPoint.model_validate(blank | {"state": "scored", "axis_low": axes.low, "axis_mid": axes.mid,
        "axis_seat": axes.seat, "change": None if baseline is None else axes.minus(baseline)})


def _record(store: SearchStore, number: int, plan: NearbyPlan, outcomes: dict[NearbyDirection, _Outcome],
            real: RealWallsCheck | None, shell: StageOneResult) -> NearbyPlacements:
    baseline = None if real is None or real.axes is None else ThreeAxes.of(real.axes)
    points = tuple(_point(store, number, item, outcomes.get(item.name), baseline) for item in plan.placements)
    state = state_of(points)
    return NearbyPlacements(trial_number=number, state=state, record_file=_relative(store, nearby_record_path(store, number)),
        seat_locked=plan.seat_locked, physics_identity=store.identity.physics_identity,
        program_fingerprint=store.identity.program_fingerprint, ruler_fingerprint=ruler_of(shell), baseline=baseline,
        baseline_reason="" if baseline is not None else NO_BASELINE, points=points, summary=summarize(points),
        reason="附近三組都沒有三項數字，原因見各組" if state == "failed" else "", seconds=total_seconds(points))


def _saved_record(store: SearchStore, number: int) -> NearbyPlacements | None:
    try:
        return NearbyPlacements.model_validate_json(OwnFile(nearby_record_path(store, number)).read_bytes())
    except (OSError, ValueError):
        return None


def run_nearby(store: SearchStore, number: int, compute: StageOneComputeFunction, *, shell: StageOneResult,
               real: RealWallsCheck | None, previous: NearbyPlacements | None) -> NearbyPlacements:
    """核對得過的組直接沿用，缺的一次送算；``previous`` 是上次的摘要，只拿來沿用秒數。連到外面的一組都不送、一個檔都不寫。"""
    try:
        _own_files(store, number)
    except OutsideFolder as error:
        return failed_nearby(store, number, str(error))
    plan = nearby_plan(store, number)
    jobs = _jobs(store, number, plan)
    outcomes = _reusable(store, number, jobs, shell, previous)
    missing = {name: job for name, job in jobs.items() if name not in outcomes}
    store.refine_dir.mkdir(exist_ok=True)
    if missing:
        outcomes |= _after_batch(store, missing, compute, shell)
    record = _record(store, number, plan, outcomes, real, shell)
    write_atomic(own_path(store.path, nearby_record_path(store, number)), record.model_dump_json())
    return record


def shown_nearby(store: SearchStore, number: int, recorded: NearbyPlacements | None,
                 real: RealWallsCheck | None) -> NearbyPlacements | None:
    """要給人看之前重讀每一份存檔、照現在的核對重組一遍；跟記的不同就照實說讀不回。``real`` 是已重新核對的真牆對照。"""
    if recorded is None or not recorded.points:
        return recorded
    try:
        _own_files(store, number)
        saved = NearbyPlacements.model_validate_json(OwnFile(nearby_record_path(store, number)).read_bytes())
        if saved != recorded:
            raise ValueError("附件存檔跟細算摘要記的不同（細算後被換過），要重跑細算")
        shell, plan = read_stage_one_refined_result(store, number), nearby_plan(store, number)
        jobs = _jobs(store, number, plan)
        outcomes = {point.name: _Outcome(problem=point.reason, seconds=point.seconds) if point.state == "failed"
                    else _Outcome(read_verified(store, jobs[point.name], shell), seconds=point.seconds)
                    for point in recorded.points if point.state != "illegal"}
        if _record(store, number, plan, outcomes, real, shell) != recorded:
            raise ValueError("三組擺位、三項數字或原擺位的基準跟細算摘要記的不同，要重跑細算")
    except (OSError, ValueError, KeyError, ComputeFailed, IdentityChanged) as error:
        return failed_nearby(store, number, f"存檔讀不回：{plain_reason(error)}")
    return recorded


def _signed(values: ThreeAxes | None) -> str:
    return "無" if values is None else "／".join(f"{value:+.6f}" for value in values.values())


def nearby_text(recorded: NearbyPlacements | None) -> str:
    """報告與清單同一句：可估幾組、三項各自最多變差多少、哪幾組沒有數字。"""
    head = f"附近 {POINT_COUNT} 組擺位（{NOTICE}）"
    if recorded is None:
        return f"{head}：沒有這份附件"
    if recorded.state == "pending":
        return f"{head}：尚未完成"
    if recorded.summary is None:
        return f"{head}：{recorded.reason}"
    summary = recorded.summary
    text = f"{head}：可估 {summary.assessed_count}/{POINT_COUNT}"
    if summary.worst_change is not None:
        text += f"；比原擺位最多變差（{AXES_TEXT}，負的是變好）{_signed(summary.worst_change)}"
    elif summary.assessed_count:
        text += f"；{recorded.baseline_reason}"
    blank = [f"{point.label}：{point.reason}" for point in recorded.points if point.state != "scored"]
    outside = [point.offset_text for point in recorded.points if point.outside_search]
    return (text + (f"；沒有數字的：{'｜'.join(blank)}" if blank else "")
            + (f"；在這次搜尋範圍外：{'、'.join(outside)}" if outside else ""))
