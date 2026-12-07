"""#1744 紅考卷用的子行程輔助：扮演舊行程存檔端（卡在換檔中點）與新行程開站還原端。

這個模組只給 ``tests/engine/test_save_restore_race.py`` 開子行程用，不改動任何產品程式。
同步全部用標準輸入／輸出管線與 ``threading.Condition``，不使用任何 ``sleep``。"""
from __future__ import annotations

import fcntl
import os
import sys
import threading
from pathlib import Path

from aosr.gui import scheme_store, zone_design
from aosr.gui.__main__ import hold_data_folder
from aosr.gui.zone_design import DesignSettings, design_files, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import rectangle_document, recut_ceiling

NAME = "together"
PAUSED_LINE = "paused"
SAVED_LINE = "saved"
REFUSED_PREFIX = "refused:"
ZONES: dict[str, dict[str, dict[str, object]]] = {"ceiling": {"r1_c1": {"mode": "search"}}}
Snapshot = tuple[bytes | None, bytes | None, bytes | None]


def _old_scheme() -> Scheme:
    return Scheme.model_validate(rectangle_document() | {"scheme_id": NAME})


def _new_scheme() -> Scheme:
    return Scheme.model_validate(recut_ceiling() | {"scheme_id": NAME})


def _design(depth: float) -> DesignSettings:
    return DesignSettings.model_validate({"scheme_id": NAME, "room_max_depth_m": depth, "zones": ZONES})


def target_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    """方案、做法、分區位置三份檔的路徑。"""
    return (
        data_dir / "schemes" / f"{NAME}.json",
        data_dir / zone_design.design_relative(NAME),
        data_dir / zone_design.places_relative(NAME),
    )


def journal_path(data_dir: Path) -> Path:
    """這一份方案的「換到一半」紀錄路徑。"""
    return data_dir / zone_design.SAVING_DIR / f"{NAME}.json"


def snapshot_files(data_dir: Path) -> Snapshot:
    """讀方案、做法、分區位置三份檔此刻的位元組；不存在記 None。"""
    scheme_path, design_path, places_path = target_paths(data_dir)
    return (
        scheme_path.read_bytes() if scheme_path.exists() else None,
        design_path.read_bytes() if design_path.exists() else None,
        places_path.read_bytes() if places_path.exists() else None,
    )


def expected_together_states(data_dir: Path) -> tuple[Snapshot, Snapshot]:
    """一起存案例（方案＋做法＋分區位置）的舊版與新版預期位元組。"""
    old_scheme, new_scheme = _old_scheme(), _new_scheme()
    old_design, new_design = _design(0.11), _design(0.23)
    old_files = design_files(data_dir, old_design, old_scheme, stamp=True)
    new_files = design_files(data_dir, new_design, new_scheme, stamp=True)
    old_state: Snapshot = (
        old_scheme.model_dump_json().encode("utf-8"),
        old_files[0][1].encode("utf-8"),
        old_files[1][1].encode("utf-8"),
    )
    new_state: Snapshot = (
        new_scheme.model_dump_json().encode("utf-8"),
        new_files[0][1].encode("utf-8"),
        new_files[1][1].encode("utf-8"),
    )
    return old_state, new_state


def expected_design_only_states(data_dir: Path) -> tuple[Snapshot, Snapshot]:
    """單獨存做法案例的舊版（尚無分區位置檔）與新版預期位元組。"""
    scheme = _old_scheme()
    old_design, new_design = _design(0.11), _design(0.23)
    old_files = design_files(data_dir, old_design, scheme, stamp=False)
    new_files = design_files(data_dir, new_design, scheme, stamp=True)
    scheme_bytes = scheme.model_dump_json().encode("utf-8")
    old_state: Snapshot = (scheme_bytes, old_files[0][1].encode("utf-8"), None)
    new_state: Snapshot = (scheme_bytes, new_files[0][1].encode("utf-8"), new_files[1][1].encode("utf-8"))
    return old_state, new_state


def _seed_files(data_dir: Path, *, stamp_places: bool) -> Path:
    scheme_path = data_dir / "schemes" / f"{NAME}.json"
    scheme_path.parent.mkdir(parents=True, exist_ok=True)
    (data_dir / "designs").mkdir(parents=True, exist_ok=True)
    old = _old_scheme()
    scheme_path.write_text(old.model_dump_json(), encoding="utf-8")
    write_design(data_dir, _design(0.11), old, stamp=stamp_places)
    return scheme_path


def _write_line(line: str) -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def _pause_on_pipe() -> None:
    _write_line(PAUSED_LINE)
    sys.stdin.readline()


def _store_together_once(scheme_path: Path) -> str:
    part = scheme_store.DesignPart(settings=_design(0.23))
    try:
        response = scheme_store.store_scheme(
            threading.Lock(), lambda _name: None, scheme_path, _new_scheme(), False, None, part,
        )
    except (OSError, ValueError) as exc:
        return f"{REFUSED_PREFIX}{type(exc).__name__}"
    return SAVED_LINE if response.status_code == 200 else f"{REFUSED_PREFIX}{response.status_code}"


def _run_together(data_dir: Path, stop_after: int) -> None:
    scheme_path = _seed_files(data_dir, stamp_places=True)
    real_swap = scheme_store._swap
    count = [0]

    def paused_swap(temporary: Path, target: Path, create_only: bool) -> None:
        real_swap(temporary, target, create_only)
        count[0] += 1
        if count[0] == stop_after:
            _pause_on_pipe()

    setattr(scheme_store, "_swap", paused_swap)
    try:
        outcome = _store_together_once(scheme_path)
    finally:
        setattr(scheme_store, "_swap", real_swap)
    _write_line(outcome)


def _run_design_only(data_dir: Path, stop_after: int) -> None:
    _seed_files(data_dir, stamp_places=False)
    real_replace = zone_design._replace
    count = [0]

    def paused_replace(path: Path, text: str) -> None:
        real_replace(path, text)
        count[0] += 1
        if count[0] == stop_after:
            _pause_on_pipe()

    setattr(zone_design, "_replace", paused_replace)
    try:
        try:
            write_design(data_dir, _design(0.23), _old_scheme(), stamp=True)
        except (OSError, ValueError) as exc:
            outcome = f"{REFUSED_PREFIX}{type(exc).__name__}"
        else:
            outcome = SAVED_LINE
    finally:
        setattr(zone_design, "_replace", real_replace)
    _write_line(outcome)


def _run_entry_lock_race(data_dir: Path, stop_after: int) -> None:
    """照正式入口順序：主執行緒先拿資料夾鎖，工作執行緒存檔停在換完第 k 份，主執行緒照 main 的 finally 關描述子。"""
    scheme_path = _seed_files(data_dir, stamp_places=True)
    descriptor = hold_data_folder(data_dir)
    real_swap = scheme_store._swap
    condition = threading.Condition()
    paused = [False]
    resume = [False]
    result: list[str] = []
    count = [0]

    def paused_swap(temporary: Path, target: Path, create_only: bool) -> None:
        real_swap(temporary, target, create_only)
        count[0] += 1
        if count[0] == stop_after:
            with condition:
                paused[0] = True
                condition.notify_all()
                while not resume[0]:
                    condition.wait()

    def worker_body() -> None:
        outcome = _store_together_once(scheme_path)
        with condition:
            result.append(outcome)
            condition.notify_all()

    setattr(scheme_store, "_swap", paused_swap)
    worker = threading.Thread(target=worker_body, daemon=False)
    try:
        worker.start()
        with condition:
            while not paused[0] and not result:
                condition.wait()
        if not paused[0]:
            raise RuntimeError(f"存檔執行緒未停在預期點就結束：{result}")
        os.close(descriptor)
        descriptor = -1
        _pause_on_pipe()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with condition:
            resume[0] = True
            condition.notify_all()
        worker.join()
        setattr(scheme_store, "_swap", real_swap)
    _write_line(result[0])


def _run_restore(data_dir: Path, *, acquire_lock: bool) -> None:
    if not acquire_lock:
        zone_design.design_routes(data_dir, threading.Lock())
        return
    descriptor = hold_data_folder(data_dir)
    try:
        zone_design.design_routes(data_dir, threading.Lock())
    finally:
        os.close(descriptor)


def _run_pause_unfinished_words(data_dir: Path) -> None:
    """停在 unfinished_words 對紀錄檔呼 Path.stat 的那一刻（2d6db6b19 正拿著排他鎖；修後無鎖）。"""
    target = journal_path(data_dir)
    real_stat = Path.stat
    paused = [False]

    def paused_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        result = real_stat(self, follow_symlinks=follow_symlinks)
        if not paused[0] and self == target:
            paused[0] = True
            _pause_on_pipe()
        return result

    setattr(Path, "stat", paused_stat)
    try:
        words = zone_design.unfinished_words(data_dir, NAME)
    finally:
        setattr(Path, "stat", real_stat)
    _write_line("" if words is None else words)


def _run_try_lock_file(target: Path) -> None:
    """開檔並以非阻塞排他 flock 試鎖指定路徑：拿到印 locked，拿不到印 busy。"""
    descriptor = os.open(target, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _write_line("busy")
        else:
            _write_line("locked")
    finally:
        os.close(descriptor)


def main(argv: list[str]) -> None:
    mode = argv[1]
    data_dir = Path(argv[2])
    if mode == "together":
        _run_together(data_dir, int(argv[3]))
    elif mode == "design_only":
        _run_design_only(data_dir, int(argv[3]))
    elif mode == "entry_lock_race":
        _run_entry_lock_race(data_dir, int(argv[3]))
    elif mode == "restore":
        _run_restore(data_dir, acquire_lock=False)
    elif mode == "restore_with_lock":
        _run_restore(data_dir, acquire_lock=True)
    elif mode == "unfinished_words":
        words = zone_design.unfinished_words(data_dir, NAME)
        _write_line("" if words is None else words)
    elif mode == "pause_unfinished_words":
        _run_pause_unfinished_words(data_dir)
    elif mode == "try_lock_file":
        _run_try_lock_file(Path(argv[2]))
    else:
        raise ValueError(f"不認識的測試模式：{mode}")


if __name__ == "__main__":
    main(sys.argv)
