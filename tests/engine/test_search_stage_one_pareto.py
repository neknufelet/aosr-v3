"""#1966 端到端：搜尋期統一空殼、三項並排落帳、帕累托挑席、決賽換回真牆對照、舊資料夾照樣讀得回。

房間、門窗、材料全是編的；求解用造數替身（能量跟擺位、也跟牆變）。答案由考卷從存檔自己算，不拿受測的中間值。
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from uuid import UUID

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.materials.catalog_absorption import normalized_impedance_from_random_incidence_absorption
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import (
    identity_differences, load_stage_one_result, stage_one_comparison_identity,
)
from aosr.search import ledger
from aosr.search.layout_settings import LayoutSettings
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged, SearchStatus, UserStopped
from aosr.search.settings import SearchSettings
from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
from aosr.search.stage_one_selection_contract import StageOneSelection
from aosr.search.stage_one_worker import StageOneComputed
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._search_store_cases import purpose_settings, settings_document
from tests.engine._stage_one_refine_cases import doored_project, legacy_refined, pool, snapshot
from tests.engine.test_search_stage_one_refine import refine
from tests.engine.test_stage_one_pareto import _peeled

Axes = tuple[float, float, float]
# 五間在前緣（各有各的好）、兩間被支配；編號、落帳先後、三項和的大小順序都跟答案不同。
POOL: list[tuple[int, float | Axes, float | None, float]] = [
    (6, (9., 9., 9.), 5., .5), (4, (1., 8., 8.), 6., .5), (9, (8., 1., 8.), 7., .5), (2, (8., 8., 1.), 8., .5),
    (7, (4., 4., 4.), 5., .5), (3, (3., 5., 6.), 4., .5), (5, (9., 2., 9.), 3., .9)]
LEGACY = [(8, 1., 5., .5), (2, 2., 8., .6), (5, 4., 7., .8)]


def make_store(tmp_path: Path, project: Scheme, *, layout: LayoutSettings | None = None, budget: int = 9,
               convergence: int = 100, top_n: int | None = None) -> SearchStore:
    settings = SearchSettings.model_validate(settings_document() | {"purpose": project.purpose, "stage": "stage_one_fem_only",
        "budget": budget, "convergence_run": convergence} | ({} if layout is None else {"layout": layout.model_dump(mode="json")})
        | ({} if top_n is None else {"stage_one_refine": {"top_n": top_n, "far_control_min_front_distance_m": .8}}))
    kwargs = stage.run_kwargs()
    return SearchStore.create(tmp_path / "searches", project=project, settings=settings,
        identity=SearchIdentity(kwargs["physics_identity"], kwargs["program_fingerprint"], purpose_settings(project.purpose)),
        versions={"python": "test", "numpy": "test", "optuna": "test"})


def saved_axes(path: Path) -> Axes:
    part = json.loads(path.read_bytes())["three_axis"]
    return part["axis_low"], part["axis_mid"], part["axis_seat"]


def status_document(store: SearchStore) -> dict[str, object]:
    document = json.loads(store.status_path.read_bytes())
    assert isinstance(document, dict)
    return document


# ---- 搜尋期：空殼與三項 ----

def test_every_trial_is_sent_in_the_shell_and_the_users_room_is_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = doored_project()
    store = make_store(tmp_path, project, layout=layout_for())
    before = store.project.model_dump_json()
    fake = search.FakeCompute(store, monkeypatch)
    search.run(store, fake)
    assert store.project.model_dump_json() == before and store.project.scene.surface_zones_by_wall is not None
    air = project.scene.density_kg_m3 * project.scene.sound_speed_m_s
    shell = normalized_impedance_from_random_incidence_absorption(.1) * air
    assert shell / air == pytest.approx(71.5, abs=.1)
    assert fake.schemes and len({item.scene.room_m for item in fake.schemes.values()}) > 1
    for item in fake.schemes.values():
        assert item.scene.surface_zones_by_wall is None
        assert item.scene.impedance_pa_s_per_m_by_wall == {wall.wall_name(): shell for wall in Wall.all()}
    rows = ledger.read_for(store).rows
    assert any(row.outcome == "scored" for row in rows) and not any(row.outcome == "excluded" for row in rows)


def test_room_too_low_for_the_door_is_still_illegal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """空殼沒有門；門放不放得進去仍用原本的牆判，放不下不送去算。"""
    project = doored_project(door_height=2.6)
    layout = layout_for(room_range={"Lz": {"low": 2.2, "high": 3.0}})
    store = make_store(tmp_path, project, layout=layout, budget=12)
    fake = search.FakeCompute(store, monkeypatch)
    status = search.run(store, fake)
    rows = ledger.read_for(store).rows
    low = {row.trial_number for row in rows if row.params_m["room_Lz"] < 2.6}
    assert low and any(row.outcome == "scored" for row in rows)
    for row in rows:
        if row.trial_number in low:
            assert row.outcome == "illegal" and row.reason is not None and "openings_do_not_fit" in row.reason.split("+")
    assert not low & set(fake.calls) and status.illegal_reasons["openings_do_not_fit"] == len(low)


@pytest.mark.parametrize("corners", [False, True], ids=["no-picked-corner", "picked-corner"])
def test_uncut_trials_all_take_the_rectangle_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corners: bool) -> None:
    """全零平面的策略：沒切到角、沒內推的候選，空殼跟原牆走同一條長方形的路；不因為使用者挑過斜牆材質就換一路解。"""
    from aosr.reporting.scheme import plan_room
    from aosr.search.stage_one_trial import prepare_trial
    project = stage.scheme()
    if corners:
        none, flat = {"along_end_m": 0., "along_side_m": 0.}, {"front_inset_m": 0., "back_inset_m": 0.}
        document = project.model_dump(mode="json")
        document["scene"]["plan"] = {"front_wall": "x0", "left": flat, "right": flat, "front_left": none, "front_right": none,
            "back_left": none, "back_right": none, "corner_materials": {name: {"material": {"kind": "constant_impedance",
            "impedance_pa_s_m": 1500.}} for name in ("front_left", "front_right")}}
        project = Scheme.model_validate(document)
    # 切角範圍從 0 開始：擺位那幾格取中間、切角取 0 就是沒切。
    plan = {name: {"low": 0., "high": .5} for name in ("front_corner_end_m", "front_corner_side_m")}
    layout = layout_for(room_range={"Lx": {"low": 5., "high": 8.}, "plan": plan})
    store = make_store(tmp_path, project, layout=layout)
    from aosr.search.layout import space_for
    unit = {name: 0. if name.startswith("plan_") else .5 for name in space_for(store.settings.layout)}
    flat_trial = prepare_trial(store, 0, unit)
    cut_trial = prepare_trial(store, 1, {name: .8 if name.startswith("plan_") else .5 for name in unit})
    assert flat_trial.real_walls is not None and cut_trial.real_walls is not None, (flat_trial.illegal, cut_trial.illegal)
    from aosr.reporting.stage_one_walls import uniform_absorption_shell_scheme
    for trial, cut in ((flat_trial, False), (cut_trial, True)):
        assert trial.real_walls is not None
        assert plan_room(trial.real_walls.scene) is cut
        assert plan_room(uniform_absorption_shell_scheme(trial.real_walls).scene) is cut


def test_ledger_and_sampler_get_the_three_saved_axes_and_no_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.sampler import Outcome, SamplerAdapter, Scored
    received: dict[int, Outcome] = {}
    tell = SamplerAdapter.tell_batch

    def capture(self: SamplerAdapter, outcomes: dict[int, Outcome]) -> None:
        received.update(outcomes)
        tell(self, outcomes)
    monkeypatch.setattr(SamplerAdapter, "tell_batch", capture)
    store = make_store(tmp_path, stage.scheme())
    search.run(store, search.FakeCompute(store, monkeypatch))
    scored = [row for row in ledger.read_for(store).rows if row.outcome == "scored"]
    assert len(scored) > 3
    points: dict[int, Axes] = {}
    for row in scored:
        points[row.trial_number] = saved_axes(store.candidate_path(row.trial_number))
        assert row.scores == points[row.trial_number] and row.score is None
        assert received[row.trial_number] == Scored(points[row.trial_number])
    assert len(set(points.values())) == len(points)
    document = status_document(store)
    front = document["pareto_front"]
    assert isinstance(front, list) and set(front) == {n for n, depth in _peeled(points).items() if depth == 1}
    assert document["best_score"] is None and document["best_trial"] in front
    assert "第一名" not in str(document["message"])


@pytest.mark.parametrize("kill_after", [1, 4, 7])
def test_killed_search_resumes_to_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_after: int) -> None:
    from aosr.search.stage_one_run import resume_stage_one_search
    monkeypatch.setattr("uuid.uuid4", lambda: UUID(int=1966))
    monkeypatch.setattr("aosr.search.timings._now", lambda: 0.)
    whole, cut = (make_store(tmp_path / name, doored_project(), layout=layout_for(), budget=12) for name in ("whole", "cut"))
    search.run(whole, search.FakeCompute(whole, monkeypatch))
    with pytest.raises(search.Killed):
        search.run(cut, search.FakeCompute(cut, monkeypatch, kill_after=kill_after))
    resume_stage_one_search(cut, compute=search.FakeCompute(cut, monkeypatch), probe=lambda: cut.identity,
        registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
        engine_version=cut.identity.program_fingerprint)
    assert status_document(whole)["pareto_front"]
    assert whole.ledger_path.read_bytes() == cut.ledger_path.read_bytes()
    assert whole.status_path.read_bytes() == cut.status_path.read_bytes()


def test_search_stops_when_nothing_new_reaches_the_front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """連續 N 筆完算題沒有新候選進前緣就停；答案由考卷照帳本編號順序自己數。"""
    store = make_store(tmp_path, stage.scheme(), budget=60, convergence=3)
    status = search.run(store, search.FakeCompute(store, monkeypatch))
    rows = sorted(ledger.read_for(store).rows, key=lambda row: row.trial_number)
    seen: dict[int, Axes] = {}
    streaks = [0]
    for row in rows:
        if row.outcome == "illegal":
            continue
        assert row.scores is not None
        mine = (row.scores[0], row.scores[1], row.scores[2])
        new = mine not in seen.values() and _peeled(seen | {row.trial_number: mine})[row.trial_number] == 1
        seen[row.trial_number] = mine
        streaks.append(0 if new else streaks[-1] + 1)
    assert status.state == "converged" and status.asked < 60
    assert status.streak == streaks[-1] >= 3
    size = store.settings.batch_size
    done = [row for row in rows if row.trial_number < status.asked - size and row.outcome != "illegal"]
    assert streaks[len(done)] < 3  # 上一批還沒到，不是多跑
    assert "前緣" in status.message and "不代表" in status.message


def test_other_ruler_settings_never_share_the_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = make_store(tmp_path, stage.scheme())
    search.run(store, search.FakeCompute(store, monkeypatch, other_ruler=frozenset({1})))
    row = next(row for row in ledger.read_for(store).rows if row.trial_number == 1)
    assert (row.outcome, row.reason, row.scores) == ("excluded", "incomparable", None)
    ours, other = (stage_one_comparison_identity(load_stage_one_result(store.candidate_path(n))) for n in (0, 1))
    assert identity_differences(ours, other) == ("三項低頻尺設定指紋",)
    # 還沒有三項尺的舊結果：那一格是空的，也不准同表。
    old = load_stage_one_result(store.candidate_path(0)).model_copy(update={"three_axis": None, "three_axis_evaluation": None,
        "three_axis_settings": None})
    assert "三項低頻尺設定指紋" in identity_differences(ours, stage_one_comparison_identity(old))


# ---- 挑席 ----

def select(store: SearchStore) -> StageOneSelection:
    from aosr.search.stage_one_selection import select_stage_one_candidates
    return select_stage_one_candidates(store, registry_path=config_path("quality_targets.toml"))


def test_top_five_hold_the_front_and_its_three_best(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chosen = select(pool(tmp_path, monkeypatch, POOL, top_n=5))
    top = [seat for seat in chosen.candidates if "top_n" in seat.roles]
    # 前緣剛好五間：超低頻、中低頻、座位最好的三間打頭；另外兩間看誰離鄰居遠。被支配的 5、6 不准擠進來。
    assert [seat.trial_number for seat in top[:3]] == [4, 9, 2] and {seat.trial_number for seat in top[3:]} == {3, 7}
    layers = _peeled({number: axes for number, axes, _, _ in POOL if isinstance(axes, tuple)})
    for seat in chosen.candidates:
        axes = next(item[1] for item in POOL if item[0] == seat.trial_number)
        assert (seat.axis_low, seat.axis_mid, seat.axis_seat) == axes
        assert seat.pareto_layer == layers[seat.trial_number] and seat.pareto_front is (seat.pareto_layer == 1)
    document = json.loads(chosen.model_dump_json())
    assert all("search_score" not in seat for seat in document["candidates"])  # 沒有單一總分
    assert StageOneSelection.model_validate(document) == chosen
    # 對照照舊從前 N 以外挑，順序用同一條帕累托順序：5 號（第 2 層、離前牆 0.9 m）是較遠對照。
    assert next(seat.trial_number for seat in chosen.candidates if "far_control" in seat.roles) == 5


@pytest.mark.parametrize("change", [{"pareto_layer": None}, {"pareto_front": False}, {"axis_mid": None}, {"search_score": 1.0}])
def test_half_filled_seat_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]) -> None:
    from aosr.search.stage_one_selection_contract import SelectionSeat
    seat = select(pool(tmp_path, monkeypatch, POOL, top_n=5)).candidates[0]
    with pytest.raises(ValueError):
        SelectionSeat.model_validate(seat.model_dump() | change)


def test_report_lists_layers_and_three_axes_without_a_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, POOL, top_n=5)
    text = render_stage_one_text(build_stage_one_report(store))
    body = text.split("不可排名候選")[0]
    assert "合分" not in body
    for number, axes, _, _ in POOL:
        assert isinstance(axes, tuple)
        line = next(line for line in body.splitlines() if f"｜試算 {number}｜" in line)
        assert "／".join(f"{value:.6f}" for value in axes) in line
        assert ("前緣" in line) is (number not in (5, 6))
    assert "71.5 ρc" in text  # 牆面那一句講搜尋真的用的牆，不是使用者的原牆


# ---- 決賽：空殼驗證軸＋真牆對照 ----

def refined_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SearchStore:
    return pool(tmp_path, monkeypatch, POOL, top_n=5, project=doored_project())


def test_finalists_are_recomputed_with_their_real_walls_next_to_the_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = refined_store(tmp_path, monkeypatch)
    fake = search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    top = {seat.trial_number for seat in status.selection.candidates if "top_n" in seat.roles}
    assert status.state == "done" and len(top) == 5 and sorted(fake.real_calls) == sorted(top)
    assert top < set(fake.calls)  # 對照照舊只算空殼
    shell_axes = {number: saved_axes(store.refine_result_path(number)) for number in top}
    layers = _peeled(shell_axes)
    for seat in status.results:
        if seat.trial_number not in top:
            assert seat.real_walls is None
            continue
        assert (seat.axis_low, seat.axis_mid, seat.axis_seat) == shell_axes[seat.trial_number]
        assert seat.pareto_layer == layers[seat.trial_number] and seat.pareto_front is (seat.pareto_layer == 1)
        assert seat.score is None
        real = seat.real_walls
        assert real is not None and real.state == "scored" and real.seconds == .25
        name = f"refined-real-walls-trial-{seat.trial_number:06d}.json"
        assert real.result_file == f"verification/{name}"
        assert (real.axis_low, real.axis_mid, real.axis_seat) == saved_axes(store.path / real.result_file)
        scheme, shell = fake.schemes[name], fake.schemes[f"trial-{seat.trial_number:06d}.json"]
        assert scheme.scene.low_frequency_axis == shell.scene.low_frequency_axis == LowFrequencyAxis.VERIFICATION
        assert shell.scene.surface_zones_by_wall is None and scheme.scene.surface_zones_by_wall is not None
        door = next(zone for zone in scheme.scene.surface_zones_by_wall["y0"] if isinstance(zone, RectangleZone) and zone.id == "door")
        assert (door.u_m, door.v_m) == ((1.0, 1.9), (0.0, 2.1))
        assert (scheme.speakers, scheme.receiver_set, scheme.scene.room_m) == (shell.speakers, shell.receiver_set, shell.scene.room_m)
    ranked = sorted((seat for seat in status.results if seat.refine_rank is not None), key=lambda seat: seat.refine_rank or 0)
    assert {seat.trial_number for seat in ranked} == top
    depths = [seat.pareto_layer or 0 for seat in ranked]
    assert depths == sorted(depths)


def test_real_walls_follow_the_room_of_each_finalist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """房間也在搜：真牆那一份是候選那一間的尺寸、門大小不變；空殼那一份同房同擺位。"""
    store = make_store(tmp_path, doored_project(), layout=layout_for(), top_n=3)
    search.run(store, search.FakeCompute(store, monkeypatch))
    fake = search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    real = {name: item for name, item in fake.schemes.items() if name.startswith("refined-real-walls-")}
    assert len(real) == 3 == len({item.scene.room_m for item in real.values()})
    for name, item in real.items():
        shell = fake.schemes[name.removeprefix("refined-real-walls-")]
        assert (item.scene.room_m, item.speakers, item.receiver_set) == (shell.scene.room_m, shell.speakers, shell.receiver_set)
        assert item.scene.surface_zones_by_wall is not None
        door = next(zone for zone in item.scene.surface_zones_by_wall["y0"] if isinstance(zone, RectangleZone) and zone.id == "door")
        assert door.u_m[1] - door.u_m[0] == pytest.approx(.9, abs=1e-12) and door.v_m == (0., 2.1)
    assert all(seat.real_walls is not None and seat.real_walls.state == "scored" for seat in status.results if seat.refine_rank)


@pytest.mark.parametrize("trouble", ["worse", "unavailable", "compute", "value", "tampered"])
def test_bad_real_walls_never_remove_a_finalist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trouble: str) -> None:
    """真牆最差、不可估、算失敗、對不回帳本：席次、名次、前緣跟一切順利那一場完全相同，只有那一席的真牆欄照實寫。"""
    from aosr.search.stage_one_shortlist import stage_one_shortlist, stage_one_shortlist_lines
    control_store = refined_store(tmp_path / "control", monkeypatch)
    control = refine(control_store, search.FakeCompute(control_store, monkeypatch))
    store = refined_store(tmp_path / "case", monkeypatch)
    target = next(seat.trial_number for seat in control.results if seat.refine_rank == 1)
    errors: dict[str, BaseException] = {"compute": ComputeFailed("分片 2 失敗：記憶體不足"), "value": ValueError("門窗分區驗不過")}
    if trouble == "tampered":
        # 候選檔的房間跟帳本重建的對不上：不准拿別間房的真牆來對照。
        path = store.scheme_path_for(store.candidate_path(target))
        document = json.loads(path.read_bytes())
        name = next(iter(document["speakers"]))
        document["speakers"][name]["x"] += .01
        path.write_text(json.dumps(document))
    status = refine(store, search.FakeCompute(store, monkeypatch,
        real_unavailable=frozenset({target}) if trouble == "unavailable" else frozenset(),
        real_error={target: errors[trouble]} if trouble in errors else {}))
    assert status.state == "done" and status.selection.actual_top_n == 5
    if trouble != "tampered":
        assert [(s.trial_number, s.state, s.refine_rank, s.pareto_layer) for s in status.results] == [
            (s.trial_number, s.state, s.refine_rank, s.pareto_layer) for s in control.results]
    seat = next(seat for seat in status.results if seat.trial_number == target)
    assert seat.refine_rank is not None and seat.real_walls is not None
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    row = next(row for row in shortlist.rows if row.trial_number == target)
    line = next(line for line in stage_one_shortlist_lines(store) if line.startswith(f"試算 {target}｜"))
    assert row.is_top_n and row.values is not None and row.real_walls is not None
    if trouble == "worse":
        assert seat.real_walls.axis_low is not None and seat.axis_low is not None
        assert seat.real_walls.axis_low > seat.axis_low  # 替身的真牆起伏大很多
        assert row.real_walls.axis_low == seat.real_walls.axis_low and f"{seat.real_walls.axis_low:.6f}" in line
        return
    assert seat.real_walls.axis_low is None and seat.real_walls.reason
    assert seat.real_walls.state == ("unassessed" if trouble == "unavailable" else "failed")
    expected = {"compute": "記憶體不足", "value": "門窗分區驗不過", "tampered": "帳本", "unavailable": "不可估"}[trouble]
    assert expected in seat.real_walls.reason and expected in line
    others = [seat.real_walls for seat in status.results if seat.real_walls is not None and seat.trial_number != target]
    assert len(others) == 4 and all(item.state == "scored" for item in others)  # 一席出事不拖累別席


def test_finished_real_walls_are_reused_and_only_the_missing_one_is_computed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = refined_store(tmp_path, monkeypatch)
    first = search.FakeCompute(store, monkeypatch)
    done = refine(store, first)
    victim = first.real_calls[2]
    (store.refine_dir / f"refined-real-walls-trial-{victim:06d}.json").unlink()
    again = search.FakeCompute(store, monkeypatch)
    assert refine(store, again).model_dump_json() == done.model_dump_json()
    assert again.calls == [] and again.real_calls == [victim]


def test_real_walls_file_linked_to_a_neighbour_is_not_computed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真牆要寫的檔名連到旁邊那一間的結果：這一間記沒算成、不送算，旁邊那份一個位元組都不動；拿掉連結就補得回來。"""
    store = refined_store(tmp_path, monkeypatch)
    first = search.FakeCompute(store, monkeypatch)
    done = refine(store, first)
    beside, target = first.real_calls[:2]
    saved, own = (store.refine_dir / f"refined-real-walls-trial-{number:06d}.json" for number in (beside, target))
    before = saved.read_bytes()
    for linked in (own, store.scheme_path_for(own), store.stderr_path_for(own)):
        own.unlink(missing_ok=True)
        linked.unlink(missing_ok=True)
        linked.symlink_to(saved.name)
        fake = search.FakeCompute(store, monkeypatch)
        real = {seat.trial_number: seat.real_walls for seat in refine(store, fake).results}
        check = real[target]
        assert check is not None and check.state == "failed" and "連結" in check.reason
        assert fake.real_calls == [] and saved.read_bytes() == before
        assert all(item is None or item.state == "scored" for number, item in real.items() if number != target)
        linked.unlink()
    retry = search.FakeCompute(store, monkeypatch)
    again = {seat.trial_number: seat.real_walls for seat in refine(store, retry).results}
    assert retry.real_calls == [target] and again == {seat.trial_number: seat.real_walls for seat in done.results}


@pytest.mark.parametrize("error,state", [(IdentityChanged("程式換過了"), "interrupted"), (KeyboardInterrupt(), "interrupted"),
                                         (UserStopped(), "interrupted")])
def test_stop_and_changed_program_still_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  error: BaseException, state: str) -> None:
    """「真牆算失敗不淘汰」不包含使用者停止與程式身分改變：那兩種照舊整場中斷、可以接續。"""
    store = refined_store(tmp_path, monkeypatch)
    status = refine(store, search.FakeCompute(store, monkeypatch, real_error={9: error}))
    assert status.state == state
    again = search.FakeCompute(store, monkeypatch)
    assert refine(store, again).state == "done" and again.calls == [] and 9 in again.real_calls


def test_stop_marker_between_real_walls_stops_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = refined_store(tmp_path, monkeypatch)
    fake = search.FakeCompute(store, monkeypatch)

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        for item in fake(jobs, workers):
            if search.is_real_walls(item.job):
                store.refine_stop_path.touch()
            yield item
    assert refine(store, compute).state == "interrupted" and len(fake.real_calls) == 1


def test_swapped_real_walls_file_is_not_shown_with_the_old_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.search.stage_one_shortlist import stage_one_shortlist
    store = refined_store(tmp_path, monkeypatch)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    number = next(seat.trial_number for seat in status.results if seat.refine_rank == 2)
    (store.refine_dir / f"refined-real-walls-trial-{number:06d}.json").write_text("broken")
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    row = next(row for row in shortlist.rows if row.trial_number == number)
    assert row.values is not None and row.real_walls is not None
    assert row.real_walls.state == "failed" and row.real_walls.axis_low is None and "讀不回" in row.real_walls.reason


# ---- 01 的後端資料 ----

def test_room_rows_carry_three_axes_real_walls_and_the_users_openings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import best_curve, room_rows
    store = make_store(tmp_path, doored_project(), layout=layout_for(), top_n=3)
    search.run(store, search.FakeCompute(store, monkeypatch))
    status = refine(store, search.FakeCompute(store, monkeypatch, real_error={
        select(store).candidates[1].trial_number: ComputeFailed("沒算成")}))
    shown = room_rows(store.path)
    rows = shown["rooms"]
    assert isinstance(rows, list) and len(rows) == 3
    seats = {seat.trial_number: seat for seat in status.results}
    assert [row["rank"] for row in rows] == [1, 2, 3]
    for row in rows:
        seat = seats[row["trial"]]
        assert row["axes"] == {"low": seat.axis_low, "mid": seat.axis_mid, "seat": seat.axis_seat}
        assert row["pareto"] == {"front": seat.pareto_front, "layer": seat.pareto_layer}
        assert seat.real_walls is not None and row["real_walls"]["state"] == seat.real_walls.state
        assert row["real_walls"]["axes"] == (None if seat.real_walls.axis_low is None else {"low": seat.real_walls.axis_low,
            "mid": seat.real_walls.axis_mid, "seat": seat.real_walls.axis_seat})
        assert isinstance(row["principal_db"], float) and math.isfinite(row["principal_db"])  # 01 現在的畫面直接拿這個數字印
        # 3D 與採用看到的是使用者自己的牆與門窗，不是空殼。
        assert any(zone["id"] == "door" for zone in row["placed"]["surface_zones_by_wall"]["y0"])
    assert {row["real_walls"]["state"] for row in rows} == {"scored", "failed"}
    best = shown["best"]
    assert isinstance(best, dict) and any(zone["id"] == "door" for zone in best["surface_zones_by_wall"]["y0"])
    json.dumps(shown, allow_nan=False)
    trial = shown["best_trial"]
    assert isinstance(trial, int)
    live = best_curve(store.path, trial)
    assert live["gain"] is None and isinstance(live["axes"], dict) and live["axes"]["low"] == saved_axes(store.candidate_path(trial))[0]


def test_adopting_a_finalist_uses_the_users_walls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """採用的來源是重建的真牆方案，真牆重算失敗也照樣能採用；拿空殼當來源會被「材料跟搜尋算分不同」擋掉。"""
    from aosr.gui.room_search import adopt_room
    from aosr.search.stage_one_trial import adoption_scheme
    project = doored_project()
    store = make_store(tmp_path, project, layout=layout_for(), top_n=3)
    search.run(store, search.FakeCompute(store, monkeypatch))
    number = select(store).candidates[0].trial_number
    refine(store, search.FakeCompute(store, monkeypatch, real_error={number: ComputeFailed("沒算成")}))
    adopted = adopt_room(project, adoption_scheme(store, number))
    shell = Scheme.model_validate_json(store.scheme_path_for(store.candidate_path(number)).read_bytes())
    assert (adopted.scene.room_m, adopted.speakers) == (shell.scene.room_m, shell.speakers)
    assert adopted.scene.surface_zones_by_wall is not None


def test_search_page_shows_the_three_axes_not_a_missing_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.search_view import _best, _read
    store = make_store(tmp_path, stage.scheme())
    status = search.run(store, search.FakeCompute(store, monkeypatch))
    block = _best(_read(lambda: status), _read(lambda: ledger.read_for(store)))
    assert status.best_trial is not None and not block.warning
    text = "\n".join(block.lines)
    for value in saved_axes(store.candidate_path(status.best_trial)):
        assert f"{value:.4f}" in text
    assert "讀不到" not in text and "第一名" not in text


# ---- 舊資料夾 ----

def test_old_single_score_folder_still_reads_everywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import best_curve, room_rows
    from aosr.search.stage_one_shortlist import stage_one_shortlist
    from aosr.search.stage_one_trial import adoption_scheme
    store = pool(tmp_path, monkeypatch, [(n, s, p, d) for n, s, p, d in LEGACY], legacy=True, project=doored_project())
    legacy_refined(store, monkeypatch, LEGACY)
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=8, best_score=1.).model_dump_json())
    before = snapshot(store)
    text = render_stage_one_text(build_stage_one_report(store))
    order = [line.split("｜")[1] for line in text.splitlines() if line[:2] in ("1｜", "2｜", "3｜")][:3]
    assert order == ["試算 8", "試算 2", "試算 5"] and "合分" in text and "讀不回" not in text and "不同（細算後" not in text
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None and len(shortlist.rows) == 3
    assert all(row.values is not None and row.real_walls is None for row in shortlist.rows)
    shown = room_rows(store.path)
    rows = shown["rooms"]
    assert isinstance(rows, list) and [row["rank"] for row in rows] == [1, 2, 3]
    assert all(row["axes"] is None and row["pareto"] is None and row["real_walls"] is None for row in rows)
    assert all(isinstance(row["principal_db"], float) for row in rows)
    gain = best_curve(store.path, 8)["gain"]
    assert gain == pytest.approx(.5)  # 2 號 2 分 → 8 號 1 分，舊資料夾照舊比合分
    assert adoption_scheme(store, 8) == load_stage_one_result(store.refine_result_path(8)).scheme
    assert snapshot(store) == before


def test_old_single_score_folder_is_not_continued_under_the_new_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """舊資料夾只讀：接著搜或細算會把兩把尺混進同一張表，動手前就講明拒絕，一個位元都不寫。"""
    from aosr.search.stage_one_run import resume_stage_one_search
    store = pool(tmp_path, monkeypatch, [(n, s, p, d) for n, s, p, d in LEGACY], legacy=True)
    before = snapshot(store)
    with pytest.raises(ValueError, match="單一合分"):
        refine(store, search.FakeCompute(store, monkeypatch))
    assert snapshot(store) == before
    store.status_path.write_text(SearchStatus().model_dump_json())
    before = snapshot(store)
    with pytest.raises(ValueError, match="單一合分"):
        resume_stage_one_search(store, compute=search.FakeCompute(store, monkeypatch), probe=lambda: store.identity,
            registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
            engine_version=store.identity.program_fingerprint)
    assert snapshot(store) == before
