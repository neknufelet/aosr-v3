"""#1922：拒收的接續與終點不在資料夾多留任何檔；接續拒收要講對是哪一份設定變了。

這三件原本只有本機慢考卷真跑命令列才看得到，
雲端 verify 不收慢考卷，所以 #1749 與 #1384 改壞了也沒人發現。這裡用樁在每一次提交都考同一條：

- 接續第一次讀停止記號不拿停止記號鎖（拿鎖要建 ``.stop-lock``）；停止記號改成整份換上去，不拿鎖也讀不到寫一半的記號。
- 搜尋設定指紋是換樣板設定指紋的一部分：先核窄的那條，拿掉 ``max_steps`` 這種搜尋設定改動才講「設定指紋變了」。
- 終點核結果檔跟帳本對不上時，收掉這一跑剛寫的段落檔（``endpoint-phase.json``）。

#2208 起只有直解的資料夾准動，這幾題的資料夾改記直解那一版；舊版的資料夾在更前面就拒絕，最後一題補上。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

from aosr.config.paths import config_path
from aosr.gradient import cli, folder_files, result_documents
from tests.engine._gradient_input_cases import _current_identity


# 直解的專案檔：這幾題讀內容的那一支都是樁，檔裡只要認得出是哪一版。
DIRECT_PROJECT = '{"format_version": "aosr.material_gradient_project.v2", "solver": "direct"}\n'


def _not_reached(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("拒收之前不准起子行程或往下算")


def _asked(folder: Path) -> argparse.Namespace:
    """命令列只給資料夾、其餘照預設的接續。"""
    return cli._parser().parse_args(["resume", str(folder)])


def _entries(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _resume_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: str) -> Path:
    """一個只有 ``project.json`` 與開頭就留著的舊停止記號的資料夾；``project.json`` 交回記著 ``identity`` 的樁。"""
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / folder_files.PROJECT_FILE).write_text(DIRECT_PROJECT, encoding="utf-8")
    (folder / folder_files.STOP_FILE).write_text("old-stop\n", encoding="utf-8")
    project = SimpleNamespace(physics_identity=identity, capabilities_path=config_path("capabilities.toml"), device="cpu")
    monkeypatch.setattr(result_documents, "read_direct_project", lambda _: project)
    monkeypatch.setattr(cli, "_spawn_and_wait", _not_reached)
    return folder


def test_resume_refused_for_other_physics_identity_leaves_the_folder_as_it_was(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """抓 #1749 的停止記號鎖：接續一開始為了讀停止記號就建 ``.stop-lock``，物理身分不同拒收後資料夾多一個檔。"""
    folder = _resume_folder(tmp_path, monkeypatch, "phys-v1:" + "1" * 64)
    before = _entries(folder)
    assert cli._resume(_asked(folder)) == cli.EXIT_FAILED
    assert "物理身分" in capsys.readouterr().err
    assert _entries(folder) == before


def test_resume_refused_by_the_input_check_leaves_the_folder_as_it_was(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一條，拒收在核輸入（窄頻率軸替身、設定改過都在這一步）：資料夾每個檔的位元組前後相同、沒多出檔。"""
    folder = _resume_folder(tmp_path, monkeypatch, _current_identity())

    def refuse(_project: object) -> NoReturn:
        raise ValueError("替身的頻率軸蓋不住計分範圍")
    monkeypatch.setattr(cli, "_check_inputs", refuse)
    before = _entries(folder)
    with pytest.raises(ValueError, match="頻率軸"):
        cli._resume(_asked(folder))
    assert _entries(folder) == before


def test_stop_replaces_the_marker_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """接續第一次讀停止記號不拿鎖，靠的是停止記號整份換上去：新記號是另一個 inode（開頭快照記的那份比得出不同），
    內容換新，暫存檔不留。修前 ``write_text`` 先截斷再寫，同一個 inode，讀的人可能讀到寫一半的記號。"""
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / folder_files.PROJECT_FILE).write_text(DIRECT_PROJECT, encoding="utf-8")
    monkeypatch.setattr(result_documents, "read_direct_project", lambda _: None)
    marker = folder / folder_files.STOP_FILE
    marker.write_text("old-stop\n", encoding="utf-8")
    old = marker.stat().st_ino
    assert cli._stop(argparse.Namespace(folder=folder)) == 0
    assert marker.stat().st_ino != old and marker.read_text(encoding="utf-8") != "old-stop\n"
    assert sorted(_entries(folder)) == [".stop-lock", folder_files.PROJECT_FILE, folder_files.STOP_FILE]


@pytest.mark.parametrize("command", ("resume", "stop", "endpoint"))
def test_an_old_folder_is_refused_before_anything_is_read_or_written(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str) -> None:
    """#2208：舊流程的資料夾（專案檔沒寫求解方式）三個指令都在讀專案、拿鎖、起子行程之前拒絕，資料夾一個位元都不變。"""
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / folder_files.PROJECT_FILE).write_text("{}\n", encoding="utf-8")
    (folder / folder_files.STOP_FILE).write_text("old-stop\n", encoding="utf-8")
    monkeypatch.setattr(result_documents.DirectProject, "model_validate_json", _not_reached)
    monkeypatch.setattr(cli, "_spawn_and_wait", _not_reached)
    before, touched = _entries(folder), folder.stat().st_mtime_ns
    assert cli.main([command, str(folder)]) == cli.EXIT_FAILED
    assert folder_files.LEGACY_TEXT in capsys.readouterr().err
    assert _entries(folder) == before and folder.stat().st_mtime_ns == touched


def test_the_old_start_no_longer_opens_anything(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#2208：舊流程的開跑沒有了：命令列不認得替身那一格，讀方案、建資料夾之前就講；不留半個資料夾。"""
    scheme = tmp_path / "scheme.json"
    scheme.write_text("{}", encoding="utf-8")
    presets = ",".join(["none"] * 6)
    with pytest.raises(SystemExit) as refused:
        cli.main(["start", "--scheme", str(scheme), "--surrogate", str(tmp_path / "gone.npz"), "--presets", presets,
                  "--purpose", "x", "--input-version", "v", "--root", str(tmp_path / "root")])
    said = capsys.readouterr().err
    assert refused.value.code not in (0, None) and "--surrogate" in said
    assert [path.name for path in tmp_path.iterdir()] == ["scheme.json"]
