"""#1639 網頁那一格「低頻用哪個算」：預設顯卡、改了存檔，每個開低頻有限元素的入口都把它交給子行程。

漏接一個入口，那個入口的子行程就會沒寫裝置、悄悄走舊的單緒處理器——這幾題就是守那件事。
"""
from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.app import GuiHandlers, GuiSettings
from aosr.gui.fem_device import FemDeviceSetting, fem_device_routes
from aosr.gui.jobs import JobManager
from aosr.reporting.fem_devices import FemStage, fem_cores
from aosr.runtime import FEM_CPU_CORES_VAR, FEM_DEVICE_VAR, FemCompute
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._modal_cases import scheme


def test_setting_defaults_to_gpu_and_remembers_cpu(tmp_path: Path) -> None:
    setting = FemDeviceSetting(tmp_path)
    assert setting.device() == setting.default() == "gpu"
    # 核心數照規定表那一段（compute_devices.toml），這裡不另寫數字。
    assert setting.compute("room_run_fem") == FemCompute("gpu", fem_cores("room_run_fem"))
    assert setting.set("cpu") == "cpu"
    assert FemDeviceSetting(tmp_path).compute("room_model_fem") == FemCompute("cpu", fem_cores("room_model_fem"))
    assert FemDeviceSetting.modal() == FemCompute("cpu", fem_cores("modal_check"))
    with pytest.raises(ValueError):
        setting.set("cuda")
    (tmp_path / "fem_device.json").write_text('{"device": "tpu"}', encoding="utf-8")
    with pytest.raises(ValueError, match="只收 gpu 或 cpu"):
        setting.device()


def test_routes_read_and_change_the_one_setting(tmp_path: Path) -> None:
    client = TestClient(Starlette(routes=fem_device_routes(FemDeviceSetting(tmp_path))))
    assert client.get("/api/fem-device").json() == {"device": "gpu", "default": "gpu", "cpu_cores": fem_cores("room_run_fem")}
    changed = client.post("/api/fem-device", json={"device": "cpu"})
    assert changed.status_code == 200 and changed.json()["device"] == "cpu"
    assert client.get("/api/fem-device").json()["device"] == "cpu"
    assert client.post("/api/fem-device", json={"device": "fast"}).status_code == 400
    assert client.get("/api/fem-device").json()["device"] == "cpu"


class _PopenReached(Exception):
    """拿到環境就停：不開行程、不求解。"""


def test_every_web_fem_entry_hands_the_device_to_its_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """算這間房（含封存區重算）、自訂房間、搜尋（搜房型與找擺位都從這裡開）照那一格；模態一律處理器多核。"""
    handlers = GuiHandlers(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher(),
                                       startup_fingerprint="f", startup_physics_identity="p"))
    for device in ("gpu", "cpu"):
        handlers.fem_device.set(device)
        entries: tuple[tuple[str, JobManager, FemStage], ...] = (
            ("jobs", handlers.jobs, "room_run_fem"), ("archive", handlers.archive_jobs, "room_run_fem"),
            ("room_models", handlers.room_models.manager, "room_model_fem"))
        for name, manager, stage in entries:
            assert manager.fem is not None and manager.fem() == FemCompute(device, fem_cores(stage)), name
        assert handlers.search_jobs.fem is not None
        assert handlers.search_jobs.fem() == FemCompute(device, fem_cores("placement_search_fem"))
        assert handlers.modal_jobs.manager.fem is not None
        assert handlers.modal_jobs.manager.fem() == FemCompute("cpu", fem_cores("modal_check"))

    seen: list[dict[str, str]] = []

    def capture(argv: object, **kwargs: object) -> NoReturn:
        env = kwargs["env"]
        assert isinstance(env, dict)
        seen.append(env)
        raise _PopenReached

    monkeypatch.setattr("aosr.gui.jobs.subprocess.Popen", capture)
    handlers.fem_device.set("gpu")
    with pytest.raises(_PopenReached):
        handlers.jobs.start(tmp_path / "scheme.json")
    with pytest.raises(_PopenReached):
        handlers.modal_jobs._start(scheme(), cache_only=False, result_id="test")
    assert [(env[FEM_DEVICE_VAR], env[FEM_CPU_CORES_VAR]) for env in seen] == [
        ("gpu", str(fem_cores("room_run_fem"))), ("cpu", str(fem_cores("modal_check")))]
    assert all(env["OMP_NUM_THREADS"] == "1" for env in seen)


def test_search_launch_carries_the_device(tmp_path: Path) -> None:
    from tests.engine.test_gui_search_jobs import NAME, _body, _jobs

    launcher = FakeLauncher()
    search = _jobs(tmp_path, launcher)
    search.fem = lambda: FemCompute("cpu", fem_cores("placement_search_fem"))
    search.start(NAME, _body())
    _, _, env, _ = launcher.launched[0]
    assert (env[FEM_DEVICE_VAR], env[FEM_CPU_CORES_VAR]) == ("cpu", str(fem_cores("placement_search_fem")))


def test_baseline_that_failed_on_the_gpu_is_not_relaunched_and_says_why() -> None:
    """#1645 雲端 shard-a：原牆基準在沒顯卡的機器上一算就停；頁面要照那一句講原因、不再自己重開、不掛著「計算中」。"""
    from aosr.gui.zone_result_routes import AUTO_ATTEMPTS, Found, auto_allowed, device_failure

    said = "顯卡不能用：建顯卡分解器失敗（CUDA_ERROR_NO_DEVICE）；要改用處理器請到「所有參數」頁把「低頻用哪個算」改成處理器"
    gpu = Found({"status": "failed", "stderr_tail": ["room_run_fem 實際：顯卡 1 張", said]})
    other = Found({"status": "failed", "stderr_tail": ["Traceback …", "ValueError: 別的錯"]})
    assert device_failure(gpu) == said and device_failure(other) is None
    assert not auto_allowed("failed", gpu, 0)
    assert auto_allowed("failed", other, 0) and AUTO_ATTEMPTS > 0
