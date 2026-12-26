"""直接造帳本與結果；不用搜尋輸出決定選席答案。"""
import json
from pathlib import Path
from collections.abc import Mapping, Sequence

import pytest
from pydantic import TypeAdapter

from aosr.reporting.result import ResultOrigin
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import (
    StageOneComparisonIdentity, StageOneResult, run_stage_one, save_stage_one_result, wall_assumption_text,
)
from aosr.scoring.contract import Feature
from aosr.scoring.receiver_set import primary_cross
from aosr.scoring.stage_one_low_frequency_contract import StageOneReasonCode
from aosr.scoring.stage_one_score import score_stage_one
from aosr.search import ledger
from aosr.search.run import SearchStatus
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine import _stage_one_cases as stage
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._search_store_cases import settings_document, purpose_settings


def unit_params(number: int, *, rooms: bool) -> dict[str, float]:
    """每個試算自己的間距：細算替身的能量跟著喇叭到座位的距離變，1 Hz 分數才會各不相同。"""
    return {"front_distance": .5, "spacing": .3 + .05 * (number % 11), "listening_distance": .5,
            **(dict.fromkeys(("room_Lx", "room_Ly", "room_Lz"), .5) if rooms else {})}


def _candidate_scheme(store: SearchStore, number: int, unit: dict[str, float]) -> Scheme:
    """候選檔跟真的搜尋同一份：照帳本的參數擺好、換成統一空殼（決賽要從帳本重建真牆，兩邊對不上就不算）。"""
    from aosr.reporting.stage_one_walls import uniform_absorption_shell_scheme
    from aosr.search.stage_one_trial import prepare_trial
    prepared = prepare_trial(store, number, unit)
    assert prepared.real_walls is not None, prepared.illegal
    return uniform_absorption_shell_scheme(prepared.real_walls)


def pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
         rows: Sequence[tuple[int, float | tuple[float, float, float], float | None, float]], *,
         top_n: int = 2, missing_payload: bool = False, enabled: bool = True,
         rooms: Mapping[int, tuple[float, float]] | None = None, area: tuple[float, float] | None = None,
         legacy: bool = False, project: Scheme | None = None) -> SearchStore:
    """rooms 給了就換成房間搜尋：帳本每題記自己的長寬（高固定 3 m），挑席的面積照帳本算。

    第二格是三項分數；只寫一個數字就是三項都是它——數字小的三項都贏，帕累托順序剛好就是由小到大。
    ``legacy`` 寫成 #1966 以前的樣子：舊制表頭、一個合分、用原牆算，給「舊資料夾讀得回來」的考卷。"""
    project = stage.scheme() if project is None else project
    thresholds = {} if area is None else {"area_control_max_spread": area[0], "area_control_min_difference": area[1]}
    settings = SearchSettings.model_validate(settings_document() | {"purpose": project.purpose,
        "stage": "stage_one_fem_only", **({"stage_one_refine": {"top_n": top_n,
        "far_control_min_front_distance_m": .8, **thresholds}} if enabled else {}),
        **({} if rooms is None else {"layout": layout_for().model_dump(mode="json")})})
    kwargs = stage.run_kwargs()
    store = SearchStore.create(tmp_path / "searches", project=project, settings=settings,
        identity=SearchIdentity(kwargs["physics_identity"], kwargs["program_fingerprint"], purpose_settings(project.purpose)),
        versions={"python": "test", "numpy": "test", "optuna": "test"})
    from tests.engine._search_stage_one_cases import make_old_ledger, placed_slices
    if legacy:
        make_old_ledger(store)
    book = ledger.Ledger(store.ledger_path) if legacy else ledger.create_for(store)
    x, y, z = project.receiver_set.primary.position_m
    template = None
    for number, score, peak, distance in rows:
        unit = unit_params(number, rooms=rooms is not None)
        # 舊樣子：每個試算的主位往旁邊挪一點，理由同 unit_params。
        scheme = project.model_copy(update={"scheme_id": f"{store.search_id}-trial-{number:06d}",
            "receiver_set": primary_cross(primary_position_m=(x + .03 * (number % 11), y, z), offset_m=.1)}) if legacy \
            else _candidate_scheme(store, number, unit)
        if template is None:
            template = run_stage_one(scheme, shards=stage.shards(monkeypatch, scheme, solver=placed_slices), **kwargs)
        speakers = []
        for index, speaker in enumerate(template.evaluation.speakers):
            assert speaker.payload is not None
            payload = speaker.payload.model_copy(update={"features": (Feature(kind="peak", center_frequency_hz=50.,
                depth_db=(peak or 1.) - (2. if index == 0 else 0.), width_octave=.2, flags=()),),
                "strongest_peak_index": None if peak is None and index == 0 else 0, "deepest_dip_index": None})
            changed = speaker.model_copy(update={"payload": payload})
            if missing_payload and peak is None and index == 0:
                changed = speaker.model_copy(update={"payload": None, "state": "unavailable",
                    "reason_codes": (StageOneReasonCode.NON_POSITIVE_ENERGY,)})
            speakers.append(changed)
        evaluation = template.evaluation.model_copy(update={"candidate_id": scheme.scheme_id, "speakers": tuple(speakers)})
        # 三項低頻尺的量測與分數也記著候選代號，換了方案要跟著換，不然存下的是別的候選的尺（#1982 起讀回會拒收）。
        rulers = {name: part.model_copy(update={"candidate_id": scheme.scheme_id}) for name, part in (
            ("three_axis_evaluation", template.three_axis_evaluation), ("three_axis", template.three_axis)) if part is not None}
        result = template.model_copy(update={**rulers, "scheme": scheme, "evaluation": evaluation,
            "wall_assumption_text": wall_assumption_text(scheme),
            "score": score_stage_one(evaluation, template.score_settings), "origin": ResultOrigin(
                kind="search_candidate", search_id=store.search_id, trial_number=number)})
        SearchStore.scheme_path_for(store.candidate_path(number)).write_text(scheme.model_dump_json())
        save_stage_one_result(result, store.candidate_path(number))
        room = {} if rooms is None else dict(zip(("room_Lx", "room_Ly", "room_Lz"), (*rooms[number], 3.), strict=True))
        book.append((ledger.LedgerRow if rooms is None else ledger.LedgerRowV2)(batch_index=0, trial_number=number,
            unit_params_hex={key: value.hex() for key, value in unit.items()},
            params_m={"front_distance": distance, "spacing": 1., "listening_distance": 2., **room}, outcome="scored",
            score=score if legacy and not isinstance(score, tuple) else None, scores=None if legacy else _axes(score), reason=None, violation_m=None, seconds=.25, result_file=f"candidates/trial-{number:06d}.json"))
    store.status_path.write_text(SearchStatus(state="budget_exhausted").model_dump_json())
    return store


def _axes(value: float | tuple[float, float, float]) -> tuple[float, float, float]:
    return value if isinstance(value, tuple) else (value, value, value)


def snapshot(store: SearchStore) -> dict[str, bytes]:
    return {p.relative_to(store.path).as_posix(): p.read_bytes() for p in store.path.rglob("*") if p.is_file()}


DOOR = {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}


def doored_project(*, door_height: float = 2.1) -> Scheme:
    """造數方案的 y0 牆開一扇門（0.9 m 寬、落地），其餘整面初始材質；門窗與材料都是編的。"""
    project = stage.scheme()
    walls, room = project.scene.impedance_pa_s_per_m_by_wall, project.scene.room_m
    assert walls is not None
    base = {"kind": "constant_impedance", "impedance_pa_s_m": next(iter(walls.values()))}
    zones: dict[str, list[dict[str, object]]] = {wall: [{"area": "whole_wall", "material": base}] for wall in walls}
    zones["y0"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": v, "material": material} for name, u, v, material in (
        ("door", [1.0, 1.9], [0.0, door_height], DOOR), ("auto1", [0.0, 1.0], [0.0, room.Lz], base),
        ("auto2", [1.0, 1.9], [door_height, room.Lz], base), ("auto3", [1.9, room.Lx], [0.0, room.Lz], base))]
    document = project.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    document["scene"]["surface_zones_by_wall"] = zones
    return Scheme.model_validate(document)


def with_pair(result: StageOneResult, principal: float, robustness: float) -> StageOneResult:
    """把兩支喇叭的主項與座位穩健性換成明造的數字，合分照原設定重算。"""
    speakers = []
    for speaker in result.evaluation.speakers:
        assert speaker.payload is not None
        speakers.append(speaker.model_copy(update={"payload": speaker.payload.model_copy(update={
            "own_line_ripple_rms_db": principal, "seat_robustness_rms_db": robustness})}))
    evaluation = result.evaluation.model_copy(update={"speakers": tuple(speakers)})
    return result.model_copy(update={"evaluation": evaluation, "score": score_stage_one(evaluation, result.score_settings)})


def legacy_refined(store: SearchStore, monkeypatch: pytest.MonkeyPatch, rows: Sequence[tuple[int, float, float | None, float]],
                   *, top_n: int | None = None, pairs: Mapping[int, tuple[float, float]] | None = None) -> None:
    """照 #1966 以前的格式手寫細算摘要與結果檔（單一合分、沒有三軸與真牆那幾格），不經過現在的挑席與細算。

    ``top_n`` 以外的那幾席當較遠對照；``pairs`` 是明造的（主項、座位穩健性），用來讓兩種排法不同。"""
    from aosr.reporting.stage_one_result import stage_one_comparison_identity
    from aosr.search.refine_run import _job
    from aosr.search.stage_one_selection_contract import big_peak
    from tests.engine._search_stage_one_cases import placed_slices
    results: list[dict[str, object]] = []
    seats: list[dict[str, object]] = []
    totals: dict[int, StageOneResult] = {}
    count = len(rows) if top_n is None else top_n
    assert len(rows) - count in (0, 1)
    store.refine_dir.mkdir()
    for rank, (number, score, peak, distance) in enumerate(sorted(rows, key=lambda row: (row[1], row[0])), 1):
        job = _job(store, number)
        result = run_stage_one(job.scheme, origin=ResultOrigin(kind="search_candidate", search_id=store.search_id, trial_number=number),
                               shards=stage.shards(monkeypatch, job.scheme, solver=placed_slices), **stage.run_kwargs())
        if pairs is not None:
            result = with_pair(result, *pairs[number])
        SearchStore.scheme_path_for(job.result_path).write_text(job.scheme.model_dump_json())
        save_stage_one_result(result, job.result_path)
        totals[number] = result
        seats.append({"trial_number": number, "roles": ["top_n"] if rank <= count else ["far_control"], "search_rank": rank, "search_score": score, "big_peak_db": peak,
                      "peak_reason": None, "params_m": {"front_distance": distance, "spacing": 1., "listening_distance": 2.},
                      "error": None})
    finalists = {number for number, seat in zip(totals, seats, strict=True) if seat["roles"] == ["top_n"]}
    order = sorted(finalists, key=lambda n: (totals[n].score.screening_total or 0., n))
    for number, result in totals.items():
        results.append({"trial_number": number, "result_file": store.refine_result_path(number).relative_to(store.path).as_posix(),
            "state": "scored", "reason": "", "score": result.score.screening_total,
            "big_peak_db": big_peak(result),
            "seconds": .25, "refine_rank": order.index(number) + 1 if number in finalists else None})
    pinned = TypeAdapter(StageOneComparisonIdentity).dump_python(stage_one_comparison_identity(totals[min(totals)]), mode="json")
    for name in [name for name in pinned if name.startswith("three_axis")]:
        del pinned[name]
    selection = {"top_n": count, "actual_top_n": count, "far_control_min_front_distance_m": .8,
                 "big_peak_control_margin_db": 1., "big_peak_threshold_db": None, "candidates": seats,
                 "missing": {"big_peak_control": "前 N 名以外沒有大峰低過門檻的候選",
                             **({} if count < len(rows) else {"far_control": "本次未取得較遠對照"})}, "unreadable": {}}
    (store.path / "stage_one_refine.json").write_text(json.dumps({"selection": selection, "results": results,
        "comparison_trial": min(totals), "comparison_identity": pinned, "state": "done", "message": "細算完成"}))
