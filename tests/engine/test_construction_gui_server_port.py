"""正式網頁考卷用的本機服務（``real_server``）交出來的網址，一定是自己那一份服務在聽。

以前先在父行程借一個空埠、關掉、再叫子行程去聽；子行程開機要好幾秒，這段空檔裡別的考卷行程（並行跑的另一份
服務）可能剛好拿到同一個埠。子行程聽不到埠就結束，但健康檢查打到的是別人的服務，照樣回 200，考卷就拿別人的資料夾
去考（雲端紅過：先寫好的 materials.json 那一筆讀不到，KeyError 'woven_sample'）。這一題在「要起子行程」那一刻
讓一個冒名的服務先去聽：交出來的網址必須仍是本題資料夾的那一份服務。"""
from __future__ import annotations

import json
import socketserver
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from typing import IO
from pathlib import Path

import httpx
import pytest

from aosr.materials.library import SCHEMA_VERSION
from tests.engine._construction_gui_server import real_server
from tests.engine.test_gui_material_designer_browser import _tuning_sample


class _Squatter(BaseHTTPRequestHandler):
    """冒名服務：不管問什麼都回 200 和一份空的材料清單（跟並行的另一份網頁服務一樣，健康檢查分不出來）。"""

    def handle(self) -> None:
        self.raw_requestline = self.rfile.readline()
        if not self.parse_request():
            return
        body = json.dumps({"materials": [], "squatter": True}).encode()
        self.send_response_only(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def _port_argument(command: list[str]) -> int:
    return int(command[command.index("--port") + 1])


@pytest.fixture
def squatters(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[socketserver.ThreadingTCPServer]]:
    """起子行程的那一刻，先讓冒名服務聽上命令列給的那個埠（給的是 0 就聽一個新的空埠：那時還沒有埠可以搶）。"""
    started: list[socketserver.ThreadingTCPServer] = []
    spawn = subprocess.Popen

    def squat_then_spawn(command: list[str], *, cwd: Path, env: dict[str, str], stdout: int,
                         stderr: IO[bytes]) -> subprocess.Popen[bytes]:
        server = socketserver.ThreadingTCPServer(("127.0.0.1", _port_argument(command)), _Squatter)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return spawn(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr)

    # real_server 用的就是 subprocess 模組上的 Popen；這一題結束 monkeypatch 就換回來。
    monkeypatch.setattr(subprocess, "Popen", squat_then_spawn)
    yield started
    for server in started:
        server.shutdown()
        server.server_close()


def test_the_address_handed_out_is_this_folders_own_server_even_if_another_takes_a_free_port(
        tmp_path: Path, squatters: list[socketserver.ThreadingTCPServer]) -> None:
    entry = _tuning_sample(False) | {"provenance": "literature"}
    (tmp_path / "materials.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, "materials": [entry]}))
    with real_server(tmp_path) as base:
        assert len(squatters) == 1
        with httpx.Client(trust_env=False) as client:
            listing = client.get(f"{base}/api/materials", timeout=15).json()
    assert "squatter" not in listing
    assert [row["entry"]["id"] for row in listing["materials"] if not row["builtin"]] == ["woven_sample"]
