"""考卷專用：每個 pytest 工人一支雙精度網頁主機，每題仍起獨立資料夾、應用程式與埠（#2032）。

材料曲線（``/api/material-curve``）與分區可信範圍（``range_check``）需要 ``jax_enable_x64``；
pytest 本身刻意不開雙精度（見 ``tests/engine/conftest.py``）。原本純介面考卷每題冷啟一支
``python -B -m aosr.gui`` 子行程，重複付 Python／JAX 載入與 JIT 編譯成本。這個輔助行程只活在
``tests/engine/``，走 stdin/stdout JSON-line 指令（不另開控制埠），父行程結束或 EOF 就自動收尾。
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import uvicorn

ENGINE_COMMIT = "a" * 40


@dataclass
class _RunningApp:
    server: uvicorn.Server
    thread: threading.Thread
    lock_fd: int


def _send(payload: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _start_app(data_dir: Path, fem_device: str, startup_fingerprint: str,
               startup_physics_identity: str) -> tuple[_RunningApp, str]:
    import httpx
    import uvicorn

    from aosr.gui.__main__ import SHUTDOWN_GRACE_SECONDS, hold_data_folder
    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.gpu_status import probe_gpu

    lock_fd = hold_data_folder(data_dir)
    started = False
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    try:
        settings = GuiSettings(
            engine_commit=ENGINE_COMMIT, data_dir=data_dir,
            startup_fingerprint=startup_fingerprint,
            startup_physics_identity=startup_physics_identity,
            gpu_check=probe_gpu,
        )
        config = uvicorn.Config(
            create_app(settings), host="127.0.0.1", port=0, log_level="warning",
            proxy_headers=False, timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("共用雙精度網頁沒有起來")
            time.sleep(0.02)
        port = int(server.servers[0].sockets[0].getsockname()[1])
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(trust_env=False) as client:
            response = client.post(f"{base}/api/fem-device", json={"device": fem_device}, timeout=5)
            response.raise_for_status()
        started = True
        return _RunningApp(server=server, thread=thread, lock_fd=lock_fd), base
    finally:
        if not started:
            if server is not None and thread is not None:
                server.should_exit = True
                thread.join(timeout=15)
            os.close(lock_fd)


def _stop_app(running: _RunningApp) -> None:
    try:
        running.server.should_exit = True
        running.thread.join(timeout=15)
    finally:
        os.close(running.lock_fd)


def main() -> None:
    # 對齊 aosr.gui.__main__ 契約：量指紋前不准載入 app、uvicorn 或 httpx。
    from aosr import runtime

    runtime.configure_calculation_jax()
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.paths import config_path
    from aosr.reporting.calculation_fingerprint import calculation_fingerprint
    from aosr.reporting.physics_identity import physics_identity

    capabilities_path = config_path("capabilities.toml")
    startup_fingerprint = calculation_fingerprint(capabilities_path=capabilities_path)
    startup_physics_identity = physics_identity(
        capabilities=load_capabilities(capabilities_path),
        directivity=load_directivity_defaults(config_path("directivity_defaults.toml")),
    )
    # 指紋與物理身分算完才預載網頁執行期。
    for module_name in ("httpx", "uvicorn", "aosr.gui.app"):
        importlib.import_module(module_name)
    apps: dict[int, _RunningApp] = {}
    next_id = 1
    _send({"ok": True, "ready": True})
    try:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                command = cast(dict[str, object], json.loads(text))
                action = command.get("cmd")
                if action == "start":
                    folder = Path(cast(str, command["data_dir"]))
                    device = cast(str, command.get("fem_device", "cpu"))
                    running, base = _start_app(folder, device, startup_fingerprint, startup_physics_identity)
                    app_id = next_id
                    next_id += 1
                    apps[app_id] = running
                    _send({"ok": True, "id": app_id, "url": base})
                elif action == "stop":
                    app_id = cast(int, command["id"])
                    if app_id in apps:
                        _stop_app(apps.pop(app_id))
                    _send({"ok": True})
                elif action == "shutdown":
                    _send({"ok": True})
                    break
                else:
                    _send({"ok": False, "error": f"不認識的指令：{action}"})
            except Exception as exc:  # 轉成 JSON 回給父行程，不讓整支主機無聲退出
                _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        for running in list(apps.values()):
            _stop_app(running)


if __name__ == "__main__":
    main()
