"""票 #1744 紅考卷：舊行程存檔還在換檔（或還沒刪紀錄），新行程開站還原。

兩個真的子行程透過標準輸入／輸出管線卡時序（不用 sleep），驗證：
1. 最後方案、做法、分區位置三份必須是同一版（全舊或全新）；
2. 舊行程回報已儲存時，最後三份必須全是新版；
3. 「換到一半」紀錄不見時，三份必須一致。

另含一題照正式入口（``aosr.gui.__main__``）順序：舊行程主執行緒在 ``finally`` 關掉資料夾鎖描述子後，
非守護工作執行緒仍在存檔，新行程此時拿得到資料夾鎖並開站還原。"""
from __future__ import annotations

import select
import subprocess
import sys
from pathlib import Path

import pytest

from aosr.gui.zone_design import UNFINISHED_WORDS
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._save_restore_race_writer import (
    NAME,
    PAUSED_LINE,
    REFUSED_PREFIX,
    SAVED_LINE,
    Snapshot,
    expected_design_only_states,
    expected_together_states,
    journal_path,
    snapshot_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WRITER_MODULE = "tests.engine._save_restore_race_writer"
# 子行程超時秒數沿用 tests/engine/test_search_crossover_process.py:69（60 秒），不另設門檻數字。
CHILD_TIMEOUT_S = 60


def _child_env(data_dir: Path) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1))
    env["TMPDIR"] = str(data_dir)
    return env


def _kill_and_wait(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=CHILD_TIMEOUT_S)


def _wait_paused(process: subprocess.Popen[str]) -> None:
    assert process.stdout is not None
    readable, _, _ = select.select([process.stdout], [], [], CHILD_TIMEOUT_S)
    if not readable:
        _kill_and_wait(process)
        pytest.fail(f"舊行程未在 {CHILD_TIMEOUT_S} 秒內停在預期換檔點，已強殺")
    line = process.stdout.readline().strip()
    if line != PAUSED_LINE:
        _out, err = process.communicate(timeout=CHILD_TIMEOUT_S)
        pytest.fail(f"舊行程未印出 {PAUSED_LINE!r}（實際 {line!r}，離開碼 {process.returncode}）：{err}")


def _run_restore(data_dir: Path, mode: str) -> None:
    argv = [sys.executable, "-m", WRITER_MODULE, mode, str(data_dir)]
    with subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(data_dir),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            _out, err = process.communicate(timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_and_wait(process)
            pytest.fail(f"新行程開站還原（{mode}）逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
    assert process.returncode == 0, f"新行程開站還原失敗（離開碼 {process.returncode}）：{err}"


def _run_race(data_dir: Path, writer_mode: str, stop_after: int, *, restore_mode: str = "restore") -> str:
    argv = [sys.executable, "-m", WRITER_MODULE, writer_mode, str(data_dir), str(stop_after)]
    with subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(data_dir),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as writer:
        try:
            _wait_paused(writer)
            _run_restore(data_dir, restore_mode)
            try:
                out, err = writer.communicate(input="go\n", timeout=CHILD_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill_and_wait(writer)
                pytest.fail(f"舊行程放行後逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
        finally:
            if writer.poll() is None:
                _kill_and_wait(writer)
    assert writer.returncode == 0, f"舊行程異常結束（離開碼 {writer.returncode}）：{err}"
    outcome = out.strip()
    assert outcome == SAVED_LINE or outcome.startswith(REFUSED_PREFIX), f"舊行程回報格式不預期：{outcome!r}"
    return outcome


def _version_tags(final: Snapshot, old_state: Snapshot, new_state: Snapshot) -> dict[str, str]:
    labels = ("scheme", "design", "places")
    tags: dict[str, str] = {}
    for label, current, old, new in zip(labels, final, old_state, new_state, strict=True):
        if current == old and current == new:
            tags[label] = "unchanged"
        elif current == old:
            tags[label] = "old"
        elif current == new:
            tags[label] = "new"
        else:
            tags[label] = "other"
    return tags


def _assert_race_invariants(data_dir: Path, reported: str, old_state: Snapshot, new_state: Snapshot) -> None:
    final = snapshot_files(data_dir)
    journal_exists = journal_path(data_dir).exists()
    tags = _version_tags(final, old_state, new_state)
    consistent = final in (old_state, new_state)
    assert consistent, f"最後三份不是同一版（A={reported!r}、紀錄存在={journal_exists}）：{tags}"
    if reported == SAVED_LINE:
        assert final == new_state, f"舊行程回報已儲存，但最後三份不是全新（紀錄存在={journal_exists}）：{tags}"
    if not journal_exists:
        assert consistent, f"換到一半紀錄已不見，但最後三份不一致（A={reported!r}）：{tags}"


def test_together_save_paused_after_first_swap_stays_consistent_with_startup_restore(tmp_path: Path) -> None:
    """一起存（_write_staged）停在換完第一份（方案）之後，新行程開站還原：不可留下舊方案配新做法且無紀錄。"""
    old_state, new_state = expected_together_states(tmp_path)
    reported = _run_race(tmp_path, "together", stop_after=1)
    _assert_race_invariants(tmp_path, reported, old_state, new_state)


def test_together_save_paused_before_journal_unlink_matches_reported_result(tmp_path: Path) -> None:
    """一起存（_write_staged）停在三份全換完、刪紀錄之前，新行程開站還原：舊行程若報存好，三份必須是新的。"""
    old_state, new_state = expected_together_states(tmp_path)
    reported = _run_race(tmp_path, "together", stop_after=3)
    _assert_race_invariants(tmp_path, reported, old_state, new_state)


def test_design_only_save_paused_after_first_swap_stays_consistent_with_startup_restore(tmp_path: Path) -> None:
    """單獨存做法（write_design）停在換完第一份（做法）之後，新行程開站還原：不可留下舊做法配新分區位置。"""
    old_state, new_state = expected_design_only_states(tmp_path)
    reported = _run_race(tmp_path, "design_only", stop_after=1)
    _assert_race_invariants(tmp_path, reported, old_state, new_state)


def test_design_only_save_paused_before_journal_unlink_matches_reported_result(tmp_path: Path) -> None:
    """單獨存做法（write_design）停在兩份全換完、刪紀錄之前，新行程開站還原：舊行程若報存好，檔必須是新的。"""
    old_state, new_state = expected_design_only_states(tmp_path)
    reported = _run_race(tmp_path, "design_only", stop_after=2)
    _assert_race_invariants(tmp_path, reported, old_state, new_state)


def test_startup_after_folder_lock_release_cannot_corrupt_still_writing_thread(tmp_path: Path) -> None:
    """照正式入口順序：舊行程主執行緒放掉資料夾鎖後工作執行緒仍在存檔，新行程拿到鎖開站還原仍須保住一致。"""
    old_state, new_state = expected_together_states(tmp_path)
    reported = _run_race(tmp_path, "entry_lock_race", stop_after=1, restore_mode="restore_with_lock")
    _assert_race_invariants(tmp_path, reported, old_state, new_state)


def _start_paused_together(data_dir: Path, stop_after: int) -> subprocess.Popen[str]:
    argv = [sys.executable, "-m", WRITER_MODULE, "together", str(data_dir), str(stop_after)]
    return subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(data_dir),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _query_unfinished_words(data_dir: Path) -> str | None:
    argv = [sys.executable, "-m", WRITER_MODULE, "unfinished_words", str(data_dir)]
    with subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(data_dir),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            out, err = process.communicate(timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_and_wait(process)
            pytest.fail(f"查詢 unfinished_words 逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
    assert process.returncode == 0, f"查詢 unfinished_words 失敗（離開碼 {process.returncode}）：{err}"
    line = out.strip()
    return line or None


def test_killed_writer_is_restored_on_startup_after_kernel_releases_lock(tmp_path: Path) -> None:
    """寫的人死掉照常放回：A 停在換完第一份後被強殺，核心放掉鎖之後 B 開站還原，三份全是舊的、紀錄不見。"""
    old_state, _new_state = expected_together_states(tmp_path)
    with _start_paused_together(tmp_path, stop_after=1) as writer:
        try:
            _wait_paused(writer)
        finally:
            _kill_and_wait(writer)
    assert journal_path(tmp_path).is_file(), "A 被強殺後「換到一半」紀錄應該還在"
    _run_restore(tmp_path, "restore")
    assert snapshot_files(tmp_path) == old_state, "A 死掉後 B 開站還原，三份應全部放回舊版"
    assert not journal_path(tmp_path).exists(), "放回完成後「換到一半」紀錄應該已刪掉"


def test_locked_journal_stays_untouched_by_restore_and_clears_when_writer_finishes(tmp_path: Path) -> None:
    """拿不到鎖的那份留著，寫的人做完就解：B 開站還原不動紀錄與三份檔，放行 A 後紀錄不見、三份全新。"""
    old_state, new_state = expected_together_states(tmp_path)
    with _start_paused_together(tmp_path, stop_after=1) as writer:
        try:
            _wait_paused(writer)
            paused_state = snapshot_files(tmp_path)
            assert paused_state not in (old_state, new_state), "前提：A 停在換完第一份的半途狀態"
            assert journal_path(tmp_path).is_file(), "前提：A 停住當下紀錄必須存在"
            _run_restore(tmp_path, "restore")
            assert journal_path(tmp_path).is_file(), "B 開站拿不到鎖時不准刪掉紀錄"
            assert snapshot_files(tmp_path) == paused_state, "B 開站拿不到鎖時不准動任何一份檔"
            try:
                out, err = writer.communicate(input="go\n", timeout=CHILD_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill_and_wait(writer)
                pytest.fail(f"放行 A 後逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
        finally:
            if writer.poll() is None:
                _kill_and_wait(writer)
    assert writer.returncode == 0, f"A 異常結束（離開碼 {writer.returncode}）：{err}"
    assert out.strip() == SAVED_LINE, f"A 應正常存完，實際回報：{out.strip()!r}"
    assert not journal_path(tmp_path).exists(), "A 做完後「換到一半」紀錄應已刪掉"
    assert snapshot_files(tmp_path) == new_state, "A 做完後三份應全是新版"


def test_unfinished_words_distinguishes_live_writer_from_dead_writer(tmp_path: Path) -> None:
    """第 6 條 B：A 還活著停住時 unfinished_words 回「另一個網頁行程正在存」；A 被強殺後回原本「清磁碟後重開」那一句。"""
    expected_saving = f"方案「{NAME}」另一個網頁行程正在存這一份，稍後再試"
    expected_dead = f"方案「{NAME}」{UNFINISHED_WORDS}"
    with _start_paused_together(tmp_path, stop_after=1) as writer:
        try:
            _wait_paused(writer)
            while_alive = _query_unfinished_words(tmp_path)
            assert while_alive == expected_saving, f"寫的人還活著時應回新那一句，實際：{while_alive!r}"
            assert UNFINISHED_WORDS not in while_alive
            _run_restore(tmp_path, "restore")
            after_restore = _query_unfinished_words(tmp_path)
            assert after_restore == expected_saving, f"B 開站還原後寫的人仍活著，應仍回新那一句，實際：{after_restore!r}"
        finally:
            _kill_and_wait(writer)
    after_kill = _query_unfinished_words(tmp_path)
    assert after_kill == expected_dead, f"A 被強殺後應回原本那一句，實際：{after_kill!r}"
