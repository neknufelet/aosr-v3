"""搜尋範圍（房型與切角）必須接上同一份房型輸入界線（#1933，沿用 #1848 的 1–100 m）。

先在開跑前的所有入口（搜尋設定模型、建資料夾、命令列 start、網頁 preview／start／room-search）
就擋掉超出界線的搜尋範圍，不讓搜尋先開跑、抽到越界尺寸時才整場失敗。
"""
from __future__ import annotations

import datetime
import json
import math
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn, cast

import httpx
import pytest
from pydantic import ValidationError

from aosr import runtime
from aosr.config.paths import config_path
from aosr.config.room_plan import RoomInputBounds, room_input_bounds
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.room_search import RoomSearchRefused, room_search_settings
from aosr.gui.search_jobs import SearchJobs, SettingsRefused
from aosr.reporting.evaluation import purpose_settings
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import plan_limits
from aosr.search import cli
from aosr.reporting.validation import SchemeValidationError
from aosr.search import ledger
from aosr.search.constraints import Reason, check
from aosr.search.labels import COUNT_REASONS
from aosr.search.layout import place, plan_from_cells, plan_from_unit, project_in, space_for
from aosr.search.layout_settings import LayoutSettings, PlanRange, RoomRange
from aosr.search.run import CandidateJob
from aosr.search.seat_lock import check_room_range
from aosr.search.stage_one_worker import StageOneComputed
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore, fill_settings_document
from tests.engine import _search_stage_one_cases as search, _stage_one_cases as stage
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._search_room_cases import settings
from tests.engine._search_store_cases import settings_document
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_room_search import NAME, _cut_room_with_a_side_door, ready_project
from tests.engine.test_search_room_plan import _plan_slices
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

DAY = datetime.date(2026, 12, 14)
CAPABILITIES = config_path("capabilities.toml")
BOUNDS_PATTERN = r"1.*100.*公尺"


def _stage_one_body(room_range: dict[str, object]) -> dict[str, object]:
    """組一份可進網頁 preview／start 與命令列 start 的第一階段搜尋設定表單。"""
    document = settings_document()
    document.pop("purpose")
    document["stage"] = "stage_one_fem_only"
    layout = cast(dict[str, object], document["layout"])
    layout.pop("speaker_height_m")
    layout.pop("cabinet")
    layout["room_range"] = room_range
    return document


def _stage_one_scheme() -> Scheme:
    """能直接開第一階段搜尋的方案（全向聲源、無家具、六面固定阻抗、主位加六方向）。"""
    item = ready_project()
    document = item.model_dump(mode="json") | {"source_model": "omnidirectional", "furniture": None}
    return Scheme.model_validate(document)


def _jobs(tmp_path: Path, launcher: FakeLauncher, scheme: Scheme | None = None) -> SearchJobs:
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text(
        (scheme or _stage_one_scheme()).model_dump_json(), encoding="utf-8"
    )
    return SearchJobs(
        tmp_path, launcher=launcher, engine_commit="c" * 40,
        capabilities=CAPABILITIES, scheme_lock=threading.Lock(), python="py",
    )


@pytest.mark.parametrize("edge", ("Lx", "Ly", "Lz"))
@pytest.mark.parametrize(
    "span",
    [
        {"low": 5.0, "high": 100.5},
        {"low": 0.99, "high": 5.0},
        {"low": 0.5, "high": 101.0},
    ],
)
def test_room_range_rejects_edges_outside_room_input_bounds(edge: str, span: dict[str, float]) -> None:
    """房間外框搜尋範圍超出 1–100 m 時，RoomRange 與 LayoutSettings 直接拒收。"""
    with pytest.raises(ValidationError, match=BOUNDS_PATTERN):
        RoomRange.model_validate({edge: span})
    with pytest.raises(ValidationError, match=BOUNDS_PATTERN):
        settings(room_range={edge: span})


@pytest.mark.parametrize("edge", ("Lx", "Ly", "Lz"))
def test_room_range_accepts_exact_registered_endpoints(edge: str) -> None:
    """登記的上下限端點（含 1.0 m 與 100.0 m）都允許。"""
    bounds = room_input_bounds()
    declared = RoomRange.model_validate({edge: {"low": bounds.min_dimension_m, "high": bounds.max_length_m}})
    chosen = getattr(declared, edge)
    assert chosen is not None
    assert (chosen.low, chosen.high) == (bounds.min_dimension_m, bounds.max_length_m)


@pytest.mark.parametrize(
    "field",
    (
        "side_front_inset_m",
        "side_back_inset_m",
        "front_corner_end_m",
        "front_corner_side_m",
        "back_corner_end_m",
        "back_corner_side_m",
    ),
)
def test_plan_range_rejects_high_above_room_input_bounds(field: str) -> None:
    """房型（切角與側牆內推）搜尋上限超過 100 m 時直接拒收；剛好等於上限允許。"""
    maximum = room_input_bounds().max_length_m
    assert PlanRange.model_validate({field: {"low": 0.0, "high": maximum}}) is not None
    with pytest.raises(ValidationError, match=r"100.*公尺"):
        PlanRange.model_validate({field: {"low": 0.0, "high": maximum + 0.5}})
    with pytest.raises(ValidationError, match=r"100.*公尺"):
        RoomRange.model_validate({"plan": {field: {"low": 0.0, "high": maximum + 0.5}}})


def test_search_room_range_reads_single_source_room_input_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """搜尋範圍讀的是 room_input_bounds()，不是在搜尋模組裡另抄一份 1 與 100。"""
    custom = RoomInputBounds(min_dimension_m=2.0, max_length_m=50.0)
    monkeypatch.setattr("aosr.search.layout_settings.room_input_bounds", lambda: custom)
    assert RoomRange.model_validate({"Lx": {"low": 2.0, "high": 50.0}}).Lx is not None
    with pytest.raises(ValidationError, match=r"2.*50.*公尺"):
        RoomRange.model_validate({"Lx": {"low": 1.5, "high": 10.0}})
    with pytest.raises(ValidationError, match=r"2.*50.*公尺"):
        RoomRange.model_validate({"Lx": {"low": 5.0, "high": 50.5}})
    with pytest.raises(ValidationError, match=r"50.*公尺"):
        PlanRange.model_validate({"front_corner_end_m": {"low": 0.0, "high": 50.5}})


def test_search_store_and_cli_start_reject_room_range_above_100m(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """建搜尋資料夾與命令列 start 在寫檔前拒收超過 100 m 的搜尋範圍。"""
    monkeypatch.setattr(runtime, "configure_calculation_jax", lambda: None)
    scheme = _stage_one_scheme()
    project_path = tmp_path / "project.json"
    settings_path = tmp_path / "settings.json"
    root = tmp_path / "searches"
    project_path.write_text(scheme.model_dump_json(), encoding="utf-8")
    body = _stage_one_body({"Lx": {"low": 5.0, "high": 100.5}}) | {"purpose": scheme.purpose}
    settings_path.write_text(json.dumps(body), encoding="utf-8")
    entered_compute = False

    def _never_compute(store: SearchStore, capabilities: Path, commit: str) -> NoReturn:
        nonlocal entered_compute
        entered_compute = True
        raise RuntimeError("超出 1–100 m 的搜尋範圍不該進計算")

    exit_code = cli.main([
        "start", "--project", str(project_path), "--settings", str(settings_path),
        "--root", str(root), "--engine-commit", "unused",
    ], compute_factory=_never_compute)
    assert exit_code == 1
    assert not entered_compute
    assert "100" in capsys.readouterr().err
    assert not root.exists()

    # 即使呼叫端以 model_construct 繞過欄位驗證，SearchStore.create 的 checked_inputs 仍會重驗拒收。
    valid_body = _stage_one_body({"Lx": {"low": 5.0, "high": 8.0}}) | {"purpose": scheme.purpose}
    valid_settings = SearchSettings.model_validate(fill_settings_document(scheme, valid_body))
    assert valid_settings.layout.room_range is not None and valid_settings.layout.room_range.Lx is not None
    bad_range = RoomRange.model_construct(Lx=valid_settings.layout.room_range.Lx.model_copy(update={"high": 100.5}))
    forged = valid_settings.model_copy(
        update={"layout": valid_settings.layout.model_copy(update={"room_range": bad_range})}
    )
    with pytest.raises(ValidationError, match=BOUNDS_PATTERN):
        SearchStore.create(
            root, project=scheme, settings=forged,
            identity=SearchIdentity("physical", "program", purpose_settings(CAPABILITIES.with_name("quality_targets.toml"), scheme.purpose)),
            versions={"python": "test", "optuna": "test", "numpy": "test"},
        )
    assert not root.exists()


@pytest.mark.parametrize(
    "room_range",
    [
        {"Lx": {"low": 5.0, "high": 100.5}},
        {"Ly": {"low": 0.5, "high": 5.0}},
        {"Lz": {"low": 2.0, "high": 101.0}},
    ],
)
def test_room_search_settings_and_jobs_refuse_out_of_bounds(tmp_path: Path, room_range: dict[str, object]) -> None:
    """01 一鍵搜房型（room_search_settings 與 SearchJobs.room_search）在開跑前拒收超界範圍。"""
    scheme = ready_project()
    with pytest.raises(RoomSearchRefused, match=BOUNDS_PATTERN):
        room_search_settings(scheme, {"room_range": room_range}, today=DAY)
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, scheme)
    with pytest.raises(SettingsRefused, match=BOUNDS_PATTERN):
        jobs.room_search(NAME, {"room_range": room_range})
    assert not launcher.launched


def test_room_search_keeps_its_own_wording_for_a_non_numeric_high() -> None:
    """控制組：界線驗證排在 01 自己的格式檢查之後，「最多」填錯字照舊回 01 的用字，不換成模型的欄位錯誤。"""
    with pytest.raises(RoomSearchRefused, match="房型範圍的「最多」要是數字"):
        room_search_settings(ready_project(), {"room_range": {"Lx": {"low": 5.0, "high": "x"}}}, today=DAY)


def test_room_search_refuses_overlong_plan_range_even_with_door_shrinking(tmp_path: Path) -> None:
    """有門窗的切角房送出超過 100 m 的切角上限，必須拒收，不可默默縮成門窗容許值後開跑。"""
    project_with_door = _cut_room_with_a_side_door(tmp_path)
    overlong = {"room_range": {"plan": {"front_corner_side_m": {"low": 0.4, "high": 100.5}}}}
    with pytest.raises(RoomSearchRefused, match=r"100.*公尺"):
        room_search_settings(project_with_door, overlong, today=DAY)
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, project_with_door)
    with pytest.raises(SettingsRefused, match=r"100.*公尺"):
        jobs.room_search(NAME, overlong)
    assert not launcher.launched


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("room-search", {"room_range": {"Lx": {"low": 5.0, "high": 100.5}}}),
        ("room-search", {"room_range": {"Lx": {"low": 0.5, "high": 5.0}}}),
        ("preview", _stage_one_body({"Lx": {"low": 5.0, "high": 100.5}})),
        ("start", _stage_one_body({"Lx": {"low": 5.0, "high": 100.5}})),
        ("preview", _stage_one_body({"Lz": {"low": 0.9, "high": 3.0}})),
        ("start", _stage_one_body({"Lz": {"low": 0.9, "high": 3.0}})),
    ],
)
def test_web_api_search_endpoints_reject_out_of_bounds_room_range(
    tmp_path: Path, endpoint: str, payload: dict[str, object],
) -> None:
    """網頁 API（room-search、preview、start）在開跑前就以 400 拒收超出 1–100 m 的搜尋範圍。"""
    launcher = FakeLauncher()
    scheme = _stage_one_scheme()
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    app = create_app(GuiSettings(
        engine_commit="c" * 40, data_dir=tmp_path, gradient_launcher=launcher,
        startup_fingerprint="f", startup_physics_identity="p",
    ))

    async def _post() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            return await client.post(f"/api/search-jobs/schemes/{NAME}/{endpoint}", json=payload)

    import asyncio
    response = asyncio.run(_post())
    assert response.status_code == 400
    body = response.json()
    assert "error" in body and "100" in body["error"]
    assert not launcher.launched


def test_web_api_accepts_boundary_room_range_up_to_100m(tmp_path: Path) -> None:
    """邊界控制組：搜尋範圍落在 1–100 m（含 100.0 m）時，room-search 與 preview 正常放行。"""
    launcher = FakeLauncher()
    scheme = _stage_one_scheme()
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    app = create_app(GuiSettings(
        engine_commit="c" * 40, data_dir=tmp_path, gradient_launcher=launcher,
        startup_fingerprint="f", startup_physics_identity="p",
    ))

    async def _run() -> tuple[httpx.Response, httpx.Response]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            preview = await client.post(
                f"/api/search-jobs/schemes/{NAME}/preview",
                json=_stage_one_body({"Lx": {"low": 1.0, "high": 100.0}}),
            )
            started = await client.post(
                f"/api/search-jobs/schemes/{NAME}/room-search",
                json={"room_range": {"Lx": {"low": 5.0, "high": 100.0}}},
            )
            return preview, started

    import asyncio
    preview, started = asyncio.run(_run())
    assert preview.status_code == 200, preview.text
    assert started.status_code == 200, started.text
    assert len(launcher.launched) == 1


# ── 返工第 1 輪（astra 審 #1941）：切角後側牆超過 100 m、01 切角格式用字 ──


@pytest.mark.parametrize("key", ("low", "high"))
def test_room_search_keeps_its_own_wording_for_a_non_numeric_plan_cell(key: str) -> None:
    """切角格填錯字照舊回 01 的用字「切角範圍的上限與下限要是數字」，不換成模型的欄位代號。"""
    span: dict[str, object] = {"low": 0, "high": 2, key: "x"}
    with pytest.raises(RoomSearchRefused) as refused:
        room_search_settings(ready_project(), {"room_range": {"plan": {"front_corner_side_m": span}}}, today=DAY)
    assert str(refused.value) == "切角範圍的上限與下限要是數字"


def _side_wall_layout(back_inset: dict[str, float], depth: dict[str, float], *,
                      width: dict[str, float] | None = None, **cells: dict[str, float]) -> LayoutSettings:
    """前牆 x0（前後長是 Lx）、寬預設 19～20 m、側牆前端不推、後端照給的範圍推；另可加切角格。"""
    return layout_for(room_range={"Lx": depth, "Ly": width or {"low": 19.0, "high": 20.0},
                                  "plan": {"side_back_inset_m": back_inset, **cells}})


@pytest.mark.parametrize("cells", [
    {},
    # 後角沿後牆那條腿固定 0：角永遠不切，沿側牆的腿不會讓側牆變短。
    {"back_corner_side_m": {"low": 0.5, "high": 1.0}},
    # 兩條腿都最多 0.2 m：斜牆最多 0.4 m，短於最短牆 0.5 m，整個範圍都不切（astra 複審反例）。
    {"back_corner_side_m": {"low": 0.0, "high": 0.2}, "back_corner_end_m": {"low": 0.0, "high": 0.2}},
    # 沿後牆那條腿最多 1e-10 m，不超過長度容差，照樣當零、不切（astra 複審反例）。
    {"back_corner_side_m": {"low": 0.0, "high": 1.0}, "back_corner_end_m": {"low": 0.0, "high": 1e-10}},
    # 兩條腿都最多 0.3 m：加起來 0.6 m，但側牆只斜 7 m／99.9 m，斜牆最多 √(0.18+0.18·7/√(99.9²+7²)) ≈ 0.439 m，
    # 短於最短牆，整個範圍都不切（astra 第二次複審反例）。
    {"back_corner_side_m": {"low": 0.0, "high": 0.3}, "back_corner_end_m": {"low": 0.0, "high": 0.3}},
])
def test_store_refuses_a_range_whose_side_walls_are_always_over_100m(
        tmp_path: Path, cells: dict[str, dict[str, float]]) -> None:
    """前後長 99.9～100 m、後端內推 6～7 m：最短的候選側牆也有 √(99.9²+6²) ≈ 100.08 m，建目錄前就拒收。"""
    chosen = _side_wall_layout({"low": 6.0, "high": 7.0}, {"low": 99.9, "high": 100.0}, **cells)
    with pytest.raises(SchemeValidationError, match=r"側牆都超過 100 公尺（最短也有 100\.080 m）"):
        search.make_store(tmp_path, budget=24, layout=chosen)
    assert not (tmp_path / "searches").exists()


def test_store_refuses_an_acute_corner_whose_legs_never_reach_a_cut() -> None:
    """銳角前角：沿前牆 0.49～0.50 m、沿側牆 0.07～0.08 m，後端內推 10～11 m。兩腿範圍四個頂點的斜牆上界最多約 0.4984 m，
    短於最短牆，整個範圍都不切；側牆最短 √(99.55²+10²) ≈ 100.051 m，建目錄前就拒收（astra 第三次複審反例）。"""
    chosen = _side_wall_layout({"low": 10.0, "high": 11.0}, {"low": 99.55, "high": 100.0}, width={"low": 29.0, "high": 30.0},
                               front_corner_end_m={"low": 0.49, "high": 0.50}, front_corner_side_m={"low": 0.07, "high": 0.08})
    with pytest.raises(SchemeValidationError, match=r"側牆都超過 100 公尺（最短也有 100\.051 m）"):
        check_room_range(stage.scheme(), chosen)


def test_store_keeps_an_acute_corner_whose_longest_legs_do_cut(tmp_path: Path) -> None:
    """控制組：同一個銳角，沿側牆改成 0.09～0.10 m，兩腿上限的斜牆約 0.500005 m 會真切，扣掉 0.10 m 後可能落回 100 m 內，照樣建檔。"""
    chosen = _side_wall_layout({"low": 10.0, "high": 11.0}, {"low": 99.55, "high": 100.0}, width={"low": 29.0, "high": 30.0},
                               front_corner_end_m={"low": 0.49, "high": 0.50}, front_corner_side_m={"low": 0.09, "high": 0.10})
    assert search.make_store(tmp_path, budget=24, layout=chosen).settings.layout.room_range is not None


def test_store_keeps_a_range_whose_best_side_wall_measures_exactly_100m(tmp_path: Path) -> None:
    """前後長 99.12 m、後端內推 15.34 m、後角沿側牆切 0.3 m：實數上側牆剛好 √(99.12²+15.34²) − 0.3 = 100 m，
    逐題量出來也是 100.0 m、合法；下界帶浮點捨入多出 1e-14 m 級，不准因此拒收（astra 複審反例，指揮 12-14 選 A）。"""
    from aosr.geometry.shoebox import Room

    chosen = _side_wall_layout({"low": 15.34, "high": 16.0}, {"low": 99.12, "high": 100.0},
                               width={"low": 39.0, "high": 40.0},
                               back_corner_side_m={"low": 0.0, "high": 0.3}, back_corner_end_m={"low": 0.0, "high": 1.0})
    best = {"plan_side_front_inset": 0.0, "plan_side_back_inset": 15.34, "plan_front_corner_end": 0.0,
            "plan_front_corner_side": 0.0, "plan_back_corner_end": 1.0, "plan_back_corner_side": 0.3}
    plan = plan_from_cells(best, "x0")
    assert plan is not None
    side_walls = [edge.length_m() for edge in plan.plan_walls(Room(99.12, 40.0, 2.9)).edges(plan_limits())
                  if edge.wall in ("left", "right")]
    assert side_walls == [100.0, 100.0]
    assert search.make_store(tmp_path, budget=24, layout=chosen).settings.layout.room_range is not None


def test_store_keeps_a_side_wall_range_that_a_real_corner_cut_can_bring_under_100m(tmp_path: Path) -> None:
    """控制組：後角兩條腿都可到 0.5～1 m，切角能把側牆扣回 100 m 內，不是必然超長，照樣建目錄。"""
    chosen = _side_wall_layout({"low": 6.0, "high": 7.0}, {"low": 99.9, "high": 100.0},
                               back_corner_side_m={"low": 0.5, "high": 1.0}, back_corner_end_m={"low": 0.5, "high": 1.0})
    assert search.make_store(tmp_path, budget=24, layout=chosen).settings.layout.room_range is not None


def test_constraints_record_an_overlong_side_wall_as_illegal() -> None:
    """側牆 √(100²+7²) m 超過 100 m：限制檢查記成這一題不合法、量超出多少，不讓建方案時丟例外。"""
    from aosr.geometry.shoebox import Room
    from aosr.search.layout import params_from_unit

    original = stage.scheme()
    chosen = _side_wall_layout({"low": 0.0, "high": 7.0}, {"low": 99.0, "high": 100.0})
    unit = dict.fromkeys(space_for(chosen), 0.5) | {"plan_side_back_inset": 1.0}
    candidate = project_in(original, Room(100.0, 20.0, original.scene.room_m.Lz),
                           plan_from_unit(unit, chosen, original), replace_plan=True)
    violations = check(candidate, chosen, place(candidate, chosen, params_from_unit(unit, chosen, project=original)))
    assert [item.reason for item in violations] == [Reason.PLAN_WALL_TOO_LONG]
    assert violations[0].amount_m == pytest.approx(math.hypot(100.0, 7.0) - 100.0, rel=1e-9)
    assert COUNT_REASONS[Reason.PLAN_WALL_TOO_LONG] == "房型有牆太長"


def test_a_range_mixing_legal_and_overlong_side_walls_keeps_running(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """前後長 99.99～100 m、後端內推 0～3 m：內推過約 1.42 m 的題側牆超過 100 m，只記不合法、不求解，整場照跑完。"""
    from aosr.reporting import fem_slices
    from aosr.search.stage_one_run import start_stage_one_search

    chosen = _side_wall_layout({"low": 0.0, "high": 3.0}, {"low": 99.99, "high": 100.0})
    store = search.make_store(tmp_path, budget=24, layout=chosen)
    fake = search.FakeCompute(store, monkeypatch)
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _plan_slices)
    solved: set[int] = set()

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        solved.update(job.trial_number for job in jobs if job.trial_number is not None)
        yield from fake(jobs, workers)

    status = start_stage_one_search(store, compute=compute, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)
    assert status.state == "budget_exhausted"
    rows = ledger.read_for(store).rows
    long = [row for row in rows if math.hypot(row.params_m["room_Lx"], row.params_m["plan_side_back_inset"]) > 100.0]
    assert long and all(row.outcome == "illegal" and row.reason == "plan_wall_too_long"
                        and row.trial_number not in solved for row in long)
    assert solved
