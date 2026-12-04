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
from aosr.gui.fem_device import FEM_CPU_CORES, FemDeviceSetting, fem_device_routes
from aosr.runtime import FEM_CPU_CORES_VAR, FEM_DEVICE_VAR, FemCompute
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._modal_cases import scheme


def test_setting_defaults_to_gpu_and_remembers_cpu(tmp_path: Path) -> None:
    setting = FemDeviceSetting(tmp_path)
    assert setting.device() == setting.default() == "gpu"
    assert setting.compute() == FemCompute("gpu", FEM_CPU_CORES)
    assert setting.set("cpu") == "cpu"
    assert FemDeviceSetting(tmp_path).compute() == FemCompute("cpu", FEM_CPU_CORES)
    assert FemDeviceSetting.modal() == FemCompute("cpu", FEM_CPU_CORES)
    with pytest.raises(ValueError):
        setting.set("cuda")
    (tmp_path / "fem_device.json").write_text('{"device": "tpu"}', encoding="utf-8")
    with pytest.raises(ValueError, match="只收 gpu 或 cpu"):
        setting.device()


def test_routes_read_and_change_the_one_setting(tmp_path: Path) -> None:
    client = TestClient(Starlette(routes=fem_device_routes(FemDeviceSetting(tmp_path))))
    assert client.get("/api/fem-device").json() == {"device": "gpu", "default": "gpu", "cpu_cores": FEM_CPU_CORES}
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
        expected = FemCompute(device, FEM_CPU_CORES)
        for name, manager in (("jobs", handlers.jobs), ("archive", handlers.archive_jobs),
                              ("room_models", handlers.room_models.manager)):
            assert manager.fem is not None and manager.fem() == expected, name
        assert handlers.search_jobs.fem is not None and handlers.search_jobs.fem() == expected
        assert handlers.modal_jobs.manager.fem is not None
        assert handlers.modal_jobs.manager.fem() == FemCompute("cpu", FEM_CPU_CORES)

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
        ("gpu", str(FEM_CPU_CORES)), ("cpu", str(FEM_CPU_CORES))]
    assert all(env["OMP_NUM_THREADS"] == "1" for env in seen)


def test_search_launch_carries_the_device(tmp_path: Path) -> None:
    from tests.engine.test_gui_search_jobs import NAME, _body, _jobs

    launcher = FakeLauncher()
    search = _jobs(tmp_path, launcher)
    search.fem = lambda: FemCompute("cpu", FEM_CPU_CORES)
    search.start(NAME, _body())
    _, _, env, _ = launcher.launched[0]
    assert (env[FEM_DEVICE_VAR], env[FEM_CPU_CORES_VAR]) == ("cpu", str(FEM_CPU_CORES))
