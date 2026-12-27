"""完成核對的內容快照、單次核對與快取；只讀檔、核摘要，不載入 JAX。"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from aosr.gradient.folder_files import EXPORTED_SCHEME_FILE, RESULT_FILE, SEARCH_PROGRESS_FILE, folder_standing
from aosr.gradient.legacy_documents import finished
from aosr.gradient.result_documents import direct_finished
from aosr.gui.gpu_status import PROBE_TIMEOUT_S
from aosr.runtime import child_process_env, configure_jax


@dataclass(frozen=True)
class FolderSnapshot:
    folder: Path | None
    endpoint: bool
    fingerprints: tuple[tuple[str, str], ...] | None


@dataclass(frozen=True)
class FolderCheck:
    completed: bool = False
    unavailable: bool = False


def folder_snapshot(folder: Path | None, *, endpoint: bool) -> FolderSnapshot:
    """內容摘要才是快取鍵；讀不到與沒有待核的檔案分開。搜尋的進度檔只給人看、每算完一次就變，不算進去（#2137）。"""
    try:
        fingerprints = (tuple((path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(folder.iterdir())
                              if not path.name.startswith('.') and path.suffix in ('.json', '.jsonl') and path.name != SEARCH_PROGRESS_FILE)
                        if folder is not None and any((folder / name).is_file() for name in (RESULT_FILE, EXPORTED_SCHEME_FILE))
                        else ())
    except OSError:
        fingerprints = None
    return FolderSnapshot(folder, endpoint, fingerprints)


def _checked_folder(snapshot: FolderSnapshot) -> FolderCheck:
    """照這一份是哪一版，用它自己的格式讀完、核摘要；混在一起或認不出的一律不算做完。"""
    folder = snapshot.folder
    if folder is None:
        return FolderCheck()
    standing = folder_standing(folder)
    if standing == "direct":
        return FolderCheck(direct_finished(folder, endpoint=snapshot.endpoint))
    return FolderCheck(standing == "legacy" and finished(folder, endpoint=snapshot.endpoint))


def rebuilt_scheme(folder: Path) -> bytes:
    """舊搜尋選定的那一份方案，照它自己的紀錄重建（#2208 另算 04）；只在 CPU 子行程裡讀檔重建，不求解、不寫檔。
    重建不出同一份時照講原因，不拿別的頂替。"""
    source = ("import sys; from pathlib import Path; from aosr.gradient.job_actions import rebuilt_choice\n"
              "try:\n    text = rebuilt_choice(Path(sys.argv[1])).model_dump_json()\n"
              "except (OSError, ValueError) as error:\n    sys.stderr.write(f'重建失敗：{error}'); raise SystemExit(4)\n"
              "sys.stdout.write(text)")
    env = child_process_env()
    configure_jax(platforms='cpu', enable_x64=True, env=env)
    env.update(CUDA_VISIBLE_DEVICES='', XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONIOENCODING='utf-8')
    try:
        done = subprocess.run((sys.executable, '-c', source, str(folder)), env=env, capture_output=True, text=True,
                              encoding='utf-8', timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError('舊結果重建不出來：讀檔的程式沒有跑完') from error
    if done.returncode != 0:
        said = done.stderr.rpartition('重建失敗：')
        raise ValueError(f"舊結果重建不出來：{said[2].strip() if said[1] else '讀檔的程式出錯了'}")
    return done.stdout.encode('utf-8')


class FolderChecks:
    """工作鎖只用來取快取與登記核對；讀檔核對在鎖外，回鎖內核快照仍相同才存結果。"""

    # 延續原本程序共用的快取；即使有兩個工作管理器，同一內容也只會開一個核對。
    _cache_lock = threading.Lock()
    _results: dict[FolderSnapshot, FolderCheck] = {}
    _running: set[FolderSnapshot] = set()

    def __init__(self, lock: threading.RLock) -> None:
        self.lock = lock

    def check(self, snapshot: FolderSnapshot, *, probe: bool = True) -> FolderCheck:
        if snapshot.fingerprints is None:
            return FolderCheck(unavailable=True)
        if not snapshot.fingerprints:
            return FolderCheck()
        with self.lock, self._cache_lock:
            if snapshot in self._results:
                return self._results[snapshot]
            if snapshot in self._running or not probe:
                return FolderCheck(unavailable=True)
            self._running.add(snapshot)
        result = FolderCheck(unavailable=True)
        try:
            result = _checked_folder(snapshot)
        finally:
            with self.lock, self._cache_lock:
                self._running.remove(snapshot)
                if folder_snapshot(snapshot.folder, endpoint=snapshot.endpoint) == snapshot:
                    self._results[snapshot] = result
                else:
                    result = FolderCheck(unavailable=True)
        return result


_CHECKS = FolderChecks(threading.RLock())


def _completed_files(folder: Path | None, *, endpoint: bool) -> bool:
    """給既有的獨立讀檔入口沿用同一套核對；工作 API 用工作鎖協調這份共用快取。"""
    return _CHECKS.check(folder_snapshot(folder, endpoint=endpoint)).completed
