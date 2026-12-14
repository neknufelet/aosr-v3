"""搜尋範圍（房型與切角）必須接上同一份房型輸入界線（#1933，沿用 #1848 的 1–100 m）。

先在開跑前的所有入口（搜尋設定模型、建資料夾、命令列 start、網頁 preview／start／room-search）
就擋掉超出界線的搜尋範圍，不讓搜尋先開跑、抽到越界尺寸時才整場失敗。
"""
from __future__ import annotations

import datetime
import json
import threading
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
from aosr.reporting.scheme import Scheme
from aosr.search import cli
from aosr.search.layout_settings import PlanRange, RoomRange
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore, fill_settings_document
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._search_room_cases import settings
from tests.engine._search_store_cases import settings_document
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_room_search import NAME, _cut_room_with_a_side_door, ready_project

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
