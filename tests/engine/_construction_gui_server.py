"""構造結果讀回需雙精度：用正式網頁入口起獨立本機行程，不改 pytest 的算數全域設定。"""
from __future__ import annotations

import atexit
import signal
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, cast

import httpx

from aosr.gui.jobs import _proc_stat
from aosr.runtime import child_process_env


def calculation_group_exists(pid: int, start_ticks: object) -> bool:
    """那一筆計算的行程組還在不在。組還有成員時核心不會把這個行程號再發出去，所以：
    領頭在就比開始時脈（不同＝行程號已被重用、原組早沒了）；領頭不在、組號還探得到，就是原組留下的成員。"""
    stat = _proc_stat(pid)
    if stat is not None:
        return stat[1] == pid and stat[2] == start_ticks
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_calculations(folder: Path, base: str) -> None:
    """只按本題資料夾的紀錄停整組；停止端點自己核出生身分、停不掉回錯，每一筆都停過才彙報。"""
    left = []
    with httpx.Client(trust_env=False) as client:
        for path in sorted((folder / "runs").glob("*.json")):
            state = json.loads(path.read_text())
            try:
                response = client.post(f"{base}/api/runs/{path.stem}/stop", json={}, timeout=15)
                body = response.json() if response.status_code == 200 else None
            except (httpx.HTTPError, ValueError) as exc:
                # 斷線、逾時、回的不是 JSON：記下這一筆，照樣去停下一筆。
                left.append(f"{path.stem}：停止請求失敗 {type(exc).__name__}")
                continue
            if not isinstance(body, dict) or body.get("status") in (None, "running"):
                left.append(f"{path.stem}：{response.status_code} {response.text}")
            elif isinstance(pid := state.get("pid"), int) and pid > 0 and calculation_group_exists(pid, state.get("proc_start_ticks")):
                left.append(f"{path.stem}：行程組 {pid} 收尾後仍存在")
    if left:
        raise RuntimeError("計算收尾未確認：" + "；".join(left))


def _own_listening_port(pid: int) -> int | None:
    """這個行程自己拿著、正在聽的 127.0.0.1 埠；還沒開始聽（或行程已經不在）回 None。

    埠交給子行程自己向核心要（``--port 0``），父行程從 /proc 讀它真的聽在哪：不先借埠再放掉，
    免得子行程開機那幾秒，並行的另一份服務拿走同一個埠、健康檢查打到別人的服務。"""
    sockets = set()
    try:
        descriptors = list(Path(f"/proc/{pid}/fd").iterdir())
    except FileNotFoundError:
        return None
    for descriptor in descriptors:
        try:
            sockets.add(str(descriptor.readlink()))
        except FileNotFoundError:
            continue
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        address, port = fields[1].split(":")
        # 0A＝LISTEN；0100007F＝127.0.0.1（/proc/net/tcp 按本機位元組序寫）。
        if fields[3] == "0A" and address == "0100007F" and f"socket:[{fields[9]}]" in sockets:
            return int(port, 16)
    return None


def server_env(*, xdg_cache_home: Path | None = None) -> dict[str, str]:
    """正式網頁子行程的環境：照計算子行程的白名單，另補考卷隔離好的 XDG_CACHE_HOME（#1759）。

    白名單不帶 XDG_CACHE_HOME、只帶 HOME；不補這一格，網頁開的計算會從 HOME 推回真的家目錄編譯快取。
    未傳入 ``xdg_cache_home`` 時由 tests/engine/conftest.py 的 isolated_jax_cache 設好；沒設就是夾具沒套上，直接報錯不猜。
    """
    env = child_process_env(threads=1)
    env["XDG_CACHE_HOME"] = os.environ["XDG_CACHE_HOME"] if xdg_cache_home is None else str(xdg_cache_home)
    return env


class _SharedGuiHost:
    """每個 pytest 工人最多起一支雙精度主機子行程（#2032）；命令序列化送收。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._child: subprocess.Popen[str] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=80)
        self._stderr_thread: threading.Thread | None = None

    def _drain_stderr(self, stream: IO[str] | None) -> None:
        if stream is None:
            return
        while line := stream.readline():
            self._stderr_lines.append(line)

    def _stderr_tail(self) -> str:
        return "".join(self._stderr_lines)[-2000:]

    def _parse_reply_locked(self, raw: str, context: str) -> dict[str, object]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            detail = self._stderr_tail()
            self._close_locked()
            raise RuntimeError(f"{context}（回覆不是有效 JSON：{raw!r}）：{detail}") from exc
        if not isinstance(data, dict):
            detail = self._stderr_tail()
            self._close_locked()
            raise RuntimeError(f"{context}（回覆不是物件：{raw!r}）：{detail}")
        return cast(dict[str, object], data)

    def _ensure_locked(self) -> subprocess.Popen[str]:
        if self._child is not None and self._child.poll() is None:
            return self._child
        self._close_locked()
        self._stderr_lines.clear()
        repo_root = Path(__file__).resolve().parents[2]
        child = subprocess.Popen(
            [sys.executable, "-B", "-m", "tests.engine._x64_gui_host"],
            cwd=repo_root, env=server_env(), text=True, encoding="utf-8",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._child = child
        self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(child.stderr,), daemon=True)
        self._stderr_thread.start()
        assert child.stdout is not None
        ready = child.stdout.readline()
        if not ready:
            detail = self._stderr_tail()
            self._close_locked()
            raise RuntimeError(f"共用雙精度網頁主機沒有起來：{detail}")
        data = self._parse_reply_locked(ready, "共用雙精度網頁主機沒有起來")
        if not data.get("ok"):
            detail = self._stderr_tail()
            self._close_locked()
            raise RuntimeError(f"共用雙精度網頁主機沒有起來：{detail}")
        return child

    def _request_locked(self, child: subprocess.Popen[str], payload: dict[str, object]) -> dict[str, object]:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(json.dumps(payload) + "\n")
        child.stdin.flush()
        reply = child.stdout.readline()
        if not reply:
            detail = self._stderr_tail()
            self._close_locked()
            raise RuntimeError(f"共用雙精度網頁主機中斷：{detail}")
        data = self._parse_reply_locked(reply, "共用雙精度網頁主機回覆損毀")
        if not data.get("ok"):
            raise RuntimeError(f"共用雙精度網頁主機回錯：{data.get('error')}")
        return data

    def request(self, payload: dict[str, object]) -> dict[str, object]:
        with self._lock:
            child = self._ensure_locked()
            return self._request_locked(child, payload)

    def stop_if_alive(self, app_id: int) -> None:
        """只在主機子行程還活著時送 stop；已經死掉或不存在就直接收尾，絕不為停止而重啟新子行程。"""
        with self._lock:
            child = self._child
            if child is None or child.poll() is not None:
                self._close_locked()
                return
            try:
                self._request_locked(child, {"cmd": "stop", "id": app_id})
            except OSError:
                self._close_locked()

    def _close_locked(self) -> None:
        child, stderr_thread = self._child, self._stderr_thread
        self._child, self._stderr_thread = None, None
        if child is not None:
            try:
                if child.poll() is None and child.stdin is not None:
                    child.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    child.stdin.flush()
                    child.stdin.close()
                child.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                child.kill()
                child.wait()
            if child.stdout is not None:
                child.stdout.close()
            if stderr_thread is not None:
                stderr_thread.join(timeout=2)
            if child.stderr is not None:
                child.stderr.close()

    def close(self) -> None:
        with self._lock:
            self._close_locked()


_SHARED_HOST = _SharedGuiHost()
atexit.register(_SHARED_HOST.close)


@contextmanager
def shared_real_server(folder: Path, *, fem_device: str = "cpu") -> Iterator[str]:
    """在工人共用的雙精度子行程裡起獨立資料夾、獨立 ``create_app`` 與獨立埠（#2032）。"""
    reply = _SHARED_HOST.request({"cmd": "start", "data_dir": str(folder), "fem_device": fem_device})
    app_id = cast(int, reply["id"])
    base = cast(str, reply["url"])
    try:
        yield base
    finally:
        try:
            _stop_calculations(folder, base)
        finally:
            _SHARED_HOST.stop_if_alive(app_id)


@contextmanager
def real_server(folder: Path, *, fem_device: str = "cpu", xdg_cache_home: Path | None = None) -> Iterator[str]:
    """起正式網頁（``python -m aosr.gui``）；低頻有限元素裝置照「所有參數」頁那一格設好（#1645）。

    預設處理器：雲端沒有顯卡，網頁預設的顯卡在那裡一算就報錯停下（不會自己換處理器），真算的考卷要明講用處理器。
    """
    base = None
    log = folder / "gui.stderr"
    with log.open("wb") as stream:
        child = subprocess.Popen([sys.executable, "-B", "-m", "aosr.gui", "--engine-commit", "a" * 40,
            "--data-dir", str(folder), "--port", "0"], cwd=folder,
            env=server_env(xdg_cache_home=xdg_cache_home), stdout=subprocess.DEVNULL, stderr=stream)
        try:
            deadline = time.monotonic() + 30
            with httpx.Client(trust_env=False) as client:
                while True:
                    if child.poll() is not None or time.monotonic() > deadline:
                        where = "子行程一直沒聽上埠" if base is None else f"{base} 健康檢查沒過"
                        raise RuntimeError(f"正式網頁沒有起來（{where}）：{log.read_text()}")
                    if base is None:
                        port = _own_listening_port(child.pid)
                        if port is None:
                            time.sleep(.05)
                            continue
                        base = f"http://127.0.0.1:{port}"
                    try:
                        response = client.get(f"{base}/api/input-defaults", timeout=1)
                    except httpx.TransportError:
                        time.sleep(.05)
                        continue
                    response.raise_for_status()
                    # 回 200 的那一刻子行程還拿著這個埠，才確定回話的是它（讀到埠之後它若死掉、埠被別人拿走，就不算）。
                    if child.poll() is not None or _own_listening_port(child.pid) != port:
                        raise RuntimeError(f"正式網頁沒有起來（{base} 回話時子行程已不在聽）：{log.read_text()}")
                    chosen = client.post(f"{base}/api/fem-device", json={"device": fem_device}, timeout=5)
                    chosen.raise_for_status()
                    break
            yield base
        finally:
            try:
                # 還沒聽上埠就沒有人能從網頁開計算，沒有東西要停。
                if base is not None:
                    _stop_calculations(folder, base)
            finally:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
