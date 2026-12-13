"""網頁開跑（GradientPrepare.start 與自動接續）應與預覽共用可達材料判斷（#1839）。

走真實 HTTP 路由（``create_app`` + ``POST /api/gradient/schemes/{name}/plan`` 與 ``/start`` 帶 ``prepare=True``），
驗證：
1. 材料庫有閒置壞材料（空腔下限低於 ``min_cavity_m``、或流阻出界），但所有搜尋區都只准用玻璃棉時，
   預覽放行並提醒、網頁按「開始」（即使選單帶到該閒置材料）也照樣開跑，不會在 ``_materials()`` 被擋；
   若搜尋區准用清單真的列入該壞材料，預覽與網頁開跑兩邊都拒收、啟動 0 個工作。
2. 尚未建替身時按網頁「開始」，先啟動建替身；建好安裝後自動接續（``_current_input_version``）
   不會因閒置壞材料拋 ``PlanRefused`` 而誤判成方案改過（``stale``），照常自動開跑搜尋。
3. 預覽後別的分頁把閒置壞材料存進材料庫，原分頁按「開始」先對 ``checked``，回 409 要求重預覽而非 400。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import httpx

from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design, zone_keys
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _place_surrogate
from tests.engine.test_gui_gradient_prepare import _finish_build
from tests.engine.test_material_gradient_library import _optimizable


def _search_design(scheme: Scheme, allowed: dict[tuple[str, str], tuple[str, ...]]) -> DesignSettings:
    return DesignSettings(
        scheme_id=NAME,
        zones={
            wall: {
                zone: (
                    ZoneDesign(mode="keep_original")
                    if wall == "floor"
                    else ZoneDesign(mode="search", allowed=allowed.get((wall, zone), ("glass_wool_48k",)))
                )
                for zone in zones
            }
            for wall, zones in zone_keys(scheme).items()
        },
    )


def _setup_case(tmp_path: Path, *, surrogate: bool, entries: tuple[library.LibraryEntry, ...]) -> tuple[Path, Scheme]:
    data_dir = _data(tmp_path, surrogate=surrogate)
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    write_design(data_dir, _search_design(scheme, {}), scheme)
    if entries:
        user_library_path(data_dir).write_text(library.dump_user_library(entries), encoding="utf-8")
    return data_dir, scheme


def _idle_bad_cavity() -> library.OptimizableEntry:
    return _optimizable(
        id="idle_rock",
        label="閒置岩棉",
        cavity={"adjustable": True, "range_m": [0.0005, 0.1], "initial_m": 0.04},
    )


def _idle_bad_physics() -> library.OptimizableEntry:
    porous = _optimizable().porous.model_dump(mode="json")
    return _optimizable(
        id="idle_flow",
        label="閒置流阻棉",
        porous={**porous, "flow_resistivity_pa_s_m2": 3000.0},
    )


def test_web_prepare_start_allows_idle_materials_and_refuses_reachable(tmp_path: Path) -> None:
    """有替身時，閒置壞材料（空腔下限過小與物理拒算）在預覽與網頁開跑皆放行並提醒；可達時兩邊同拒。"""
    idle_cavity = _idle_bad_cavity()
    idle_physics = _idle_bad_physics()
    data_dir, scheme = _setup_case(tmp_path, surrogate=True, entries=(idle_cavity, idle_physics))
    launcher = FakeLauncher()

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost",
        ) as client:
            preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={"family": "idle_rock"})
            assert preview.status_code == 200, preview.text
            preview_body = preview.json()
            warnings = "\n".join(cast(list[str], preview_body.get("material_warnings", [])))
            assert "閒置岩棉" in warnings and "材料頁" in warnings
            assert "閒置流阻棉" in warnings and "3000" in warnings
            presets = cast(list[str | None], preview_body["plan"]["presets"])
            assert presets[0] is None and all(preset == "glass_wool_48k_50mm_gap50" for preset in presets[1:])

            version = str(preview_body["input_version"])
            started = await client.post(
                f"/api/gradient/schemes/{NAME}/start?checked={version}",
                json={"family": "idle_rock", "prepare": True},
            )
            assert started.status_code == 200, started.text
            started_body = started.json()
            assert not started_body.get("preparing")
            assert isinstance(started_body.get("job_id"), str)
            assert len(launcher.launched) == 1
            assert "surrogate" not in launcher.launched[0][0]

            # 搜尋區真的列入空腔壞材料時，預覽與網頁開跑都要拒收、不開新工作
            write_design(data_dir, _search_design(scheme, {("x0", "r0_c0"): ("glass_wool_48k", "idle_rock")}), scheme)
            bad_preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={"family": "idle_rock"})
            assert bad_preview.status_code == 400, bad_preview.text
            assert "閒置岩棉" in bad_preview.json()["error"] and "idle_rock" in bad_preview.json()["error"]
            bad_start = await client.post(
                f"/api/gradient/schemes/{NAME}/start",
                json={"family": "idle_rock", "prepare": True},
            )
            assert bad_start.status_code == 400, bad_start.text
            assert "閒置岩棉" in bad_start.json()["error"] and "idle_rock" in bad_start.json()["error"]
            assert len(launcher.launched) == 1

            # 搜尋區真的列入物理拒算材料時，預覽與網頁開跑也都要拒收、不開新工作
            write_design(data_dir, _search_design(scheme, {("x0", "r0_c0"): ("glass_wool_48k", "idle_flow")}), scheme)
            bad_phys_preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={"family": "idle_flow"})
            assert bad_phys_preview.status_code == 400, bad_phys_preview.text
            assert "閒置流阻棉" in bad_phys_preview.json()["error"] and "3000" in bad_phys_preview.json()["error"]
            bad_phys_start = await client.post(
                f"/api/gradient/schemes/{NAME}/start",
                json={"family": "idle_flow", "prepare": True},
            )
            assert bad_phys_start.status_code == 400, bad_phys_start.text
            assert "閒置流阻棉" in bad_phys_start.json()["error"] and "3000" in bad_phys_start.json()["error"]
            assert len(launcher.launched) == 1

    asyncio.run(scenario())


def test_web_prepare_build_and_auto_start_allows_idle_invalid_cavity(tmp_path: Path) -> None:
    """無替身時按網頁開始，先建替身；建好安裝後自動接續（_current_input_version）不被閒置壞材料擋成 stale。"""
    data_dir, _scheme = _setup_case(tmp_path, surrogate=False, entries=(_idle_bad_cavity(),))
    launcher = FakeLauncher()

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost",
        ) as client:
            preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={"family": "idle_rock"})
            assert preview.status_code == 200, preview.text
            preview_body = preview.json()
            assert preview_body["surrogate"]["found"] is False
            version = str(preview_body["input_version"])

            started = await client.post(
                f"/api/gradient/schemes/{NAME}/start?checked={version}",
                json={"family": "idle_rock", "prepare": True},
            )
            assert started.status_code == 200, started.text
            started_body = started.json()
            assert started_body["preparing"] is True
            build_id = str(started_body["build"]["build_id"])
            assert len(launcher.launched) == 1
            assert "surrogate" in launcher.launched[0][0]

            _place_surrogate(data_dir, _axis_scheme())
            _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")

            # 透過網頁查詢準備進度觸發 advance()；若背景監視已接續，也要等狀態穩定
            prep_view: dict[str, object] = {}
            for _ in range(50):
                reply = await client.get("/api/gradient/prepare")
                assert reply.status_code == 200, reply.text
                prep_view = cast(dict[str, object], reply.json()["prepare"])
                if prep_view.get("state") != "preparing":
                    break
                await asyncio.sleep(0.05)

            assert prep_view.get("state") == "started", prep_view
            assert isinstance(prep_view.get("job_id"), str)
            assert len(launcher.launched) == 2
            assert "surrogate" not in launcher.launched[1][0]

    asyncio.run(scenario())


def test_web_prepare_start_returns_409_stale_when_idle_bad_material_added_after_preview(tmp_path: Path) -> None:
    """預覽後別的分頁把閒置壞材料寫進材料庫，原分頁按開始應先對 checked 回 409 要求重預覽，而非先炸 400。"""
    data_dir, _scheme = _setup_case(tmp_path, surrogate=True, entries=())
    launcher = FakeLauncher()

    async def scenario() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost",
        ) as client:
            preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
            assert preview.status_code == 200, preview.text
            version = str(preview.json()["input_version"])

            user_library_path(data_dir).write_text(library.dump_user_library((_idle_bad_cavity(),)), encoding="utf-8")

            stale = await client.post(
                f"/api/gradient/schemes/{NAME}/start?checked={version}",
                json={"prepare": True},
            )
            assert stale.status_code == 409, stale.text
            assert "預覽之後改過了" in stale.json()["error"]
            assert len(launcher.launched) == 0

    asyncio.run(scenario())
