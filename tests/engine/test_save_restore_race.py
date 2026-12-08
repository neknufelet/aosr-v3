"""票 #1744 紅考卷：舊行程存檔還在換檔（或還沒刪紀錄），新行程開站還原。

兩個真的子行程透過標準輸入／輸出管線卡時序（不用 sleep），驗證：
1. 最後方案、做法、分區位置三份必須是同一版（全舊或全新）；
2. 舊行程回報已儲存時，最後三份必須全是新版；
3. 「換到一半」紀錄不見時，三份必須一致。

另含一題照正式入口（``aosr.gui.__main__``）順序：舊行程主執行緒在 ``finally`` 關掉資料夾鎖描述子後，
非守護工作執行緒仍在存檔，新行程此時拿得到資料夾鎖並開站還原。"""
from __future__ import annotations

import os
import select
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from aosr.gui import zone_design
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


def _open_fd_count() -> int:
    return sum(1 for _ in Path("/proc/self/fd").iterdir())


def _fds_pointing_to(target: Path) -> list[int]:
    resolved = target.resolve()
    matched: list[int] = []
    for entry in Path("/proc/self/fd").iterdir():
        with suppress(OSError, ValueError):
            if entry.readlink() == resolved:
                matched.append(int(entry.name))
    return matched


def _probe_file_lock(target: Path) -> str:
    argv = [sys.executable, "-m", WRITER_MODULE, "try_lock_file", str(target)]
    with subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(target.parent),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            out, err = process.communicate(timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_and_wait(process)
            pytest.fail(f"子行程試鎖紀錄逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
    assert process.returncode == 0, f"子行程試鎖失敗（離開碼 {process.returncode}）：{err}"
    return out.strip()


def test_write_locked_journal_does_not_leak_fd_on_unlink_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """阻擋 1：改名後暫存檔 unlink 若丟 PermissionError 不准漏關描述子；失敗路徑清理暫存檔丟錯也不准蓋原錯或漏關。"""
    journal = journal_path(tmp_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    real_unlink = Path.unlink

    def deny_after_replace_unlink(self: Path, missing_ok: bool = False) -> None:
        # 放過 _put_bytes 內部的暫存檔清理；只針對改名成功（journal 已出現）之後的暫存檔 unlink 丟 PermissionError。
        if journal.exists() and self.parent == journal.parent and self.name.endswith(".tmp"):
            raise PermissionError("模擬暫存檔 unlink 權限不足")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", deny_after_replace_unlink)
    before_count = _open_fd_count()
    descriptor = -1
    try:
        descriptor = zone_design._write_locked_journal(journal, b"{}")
    except PermissionError:
        pass
    if descriptor >= 0:
        os.close(descriptor)
    after_count = _open_fd_count()
    leaked_fds = _fds_pointing_to(journal)
    try:
        assert journal.is_file(), "前提：暫存檔應已改名成正式紀錄"
        lock_probe = _probe_file_lock(journal)
        assert after_count == before_count and not leaked_fds, (
            f"_write_locked_journal 出錯後漏關描述子：開著數 {before_count}->{after_count}、"
            f"指向紀錄={leaked_fds}（另一子行程試鎖={lock_probe!r}）"
        )
        assert lock_probe == "locked", f"另一子行程應拿得到紀錄鎖，實際：{lock_probe!r}"
    finally:
        for fd in leaked_fds:
            with suppress(OSError):
                os.close(fd)

    # 失敗路徑：改名本身失敗且清理暫存檔丟 PermissionError 時，不可漏關描述子、也不可蓋掉原本的錯。
    journal_fail = tmp_path / "fail_case" / "journal.json"
    journal_fail.parent.mkdir(parents=True, exist_ok=True)
    real_replace = Path.replace
    replace_attempted = [False]

    def fail_journal_replace(self: Path, target: Path) -> Path:
        if target == journal_fail:
            replace_attempted[0] = True
            raise OSError("模擬改名失敗")
        return real_replace(self, target)

    def deny_fail_cleanup_unlink(self: Path, missing_ok: bool = False) -> None:
        if replace_attempted[0] and self.parent == journal_fail.parent and self.name.endswith(".tmp"):
            raise PermissionError("模擬清理暫存檔失敗")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "replace", fail_journal_replace)
    monkeypatch.setattr(Path, "unlink", deny_fail_cleanup_unlink)
    before_fail_count = _open_fd_count()
    with pytest.raises(OSError, match="模擬改名失敗"):
        zone_design._write_locked_journal(journal_fail, b"{}")
    after_fail_count = _open_fd_count()
    assert after_fail_count == before_fail_count, (
        f"改名失敗且清暫存檔出錯時漏關描述子：開著數 {before_fail_count}->{after_fail_count}"
    )


def test_unfinished_words_query_does_not_block_startup_restore(tmp_path: Path) -> None:
    """阻擋 2：舊行程留下紀錄且鎖已放掉，查詢停在 unfinished_words 裡時，新行程開站還原仍須放回並刪紀錄。"""
    old_state, new_state = expected_together_states(tmp_path)
    with _start_paused_together(tmp_path, stop_after=1) as writer:
        try:
            _wait_paused(writer)
        finally:
            _kill_and_wait(writer)
    assert journal_path(tmp_path).is_file(), "前提：舊行程死掉後紀錄仍在、鎖已放掉"
    assert snapshot_files(tmp_path) not in (old_state, new_state), "前提：三份處於半途狀態"

    argv = [sys.executable, "-m", WRITER_MODULE, "pause_unfinished_words", str(tmp_path)]
    with subprocess.Popen(
        argv, cwd=REPO_ROOT, env=_child_env(tmp_path),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as querier:
        try:
            _wait_paused(querier)
            _run_restore(tmp_path, "restore")
            try:
                _out, err = querier.communicate(input="go\n", timeout=CHILD_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill_and_wait(querier)
                pytest.fail(f"查詢行程放行後逾時（>{CHILD_TIMEOUT_S} 秒），已強殺")
        finally:
            if querier.poll() is None:
                _kill_and_wait(querier)
    assert querier.returncode == 0, f"查詢行程異常結束（離開碼 {querier.returncode}）：{err}"
    assert not journal_path(tmp_path).exists(), "查詢行程停在 unfinished_words 裡時，B 開站還原應刪掉紀錄"
    assert snapshot_files(tmp_path) == old_state, "查詢行程停在 unfinished_words 裡時，B 開站還原應把三份全放回舊版"


def test_unfinished_words_falls_back_conservatively_when_proc_locks_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """/proc/locks 讀不到時：判不出寫入行程活不活，照保守那一句（UNFINISHED_WORDS 或紀錄讀不懂）寫日誌，不放行。"""
    journal = journal_path(tmp_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("{}", encoding="utf-8")

    def deny_proc_locks() -> str:
        raise PermissionError("模擬讀不到 /proc/locks")

    monkeypatch.setattr(zone_design, "read_proc_locks", deny_proc_locks)
    with caplog.at_level("WARNING", logger="aosr.gui.zone_design"):
        words = zone_design.unfinished_words(tmp_path, NAME)
    assert words == f"方案「{NAME}」{UNFINISHED_WORDS}"
    assert any("/proc/locks" in record.message for record in caplog.records)

    journal.write_text("{bad json", encoding="utf-8")
    broken_words = zone_design.unfinished_words(tmp_path, NAME)
    assert broken_words is not None and "紀錄讀不懂" in broken_words
