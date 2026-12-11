"""#1811 舊第一階段快照被拒絕接續：網頁不再一直給接續鈕，被拒訊息要有「…失敗：」開頭。

舊快照＝第一階段的設定還帶著這一版第一階段不用的 refine；`SearchSettings.require_execution()` 會拒收，
命令列接續與 auto 一進去就回同一句「請新開搜尋、從頭重跑」，而且故意不改 status.json（#1468／#1790）。
這種資料夾的 status.json 停在「進行中」、外圈沒有結論、服務也不在了：修前 `_actions` 只看 status 判，
接續鈕一直出現；按下去開的 auto 每次都同一句拒收，網頁再判中斷，鈕又回來，使用者永遠按不完。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.gradient_jobs import ActionRefused
from aosr.gui.search_jobs import SearchJobs
from aosr.search.run import SearchStatus
from aosr.search.settings import SearchSettings
from aosr.search.store import SETTINGS_FILE
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, _body, _folder, _jobs


def _legacy_stage_one_snapshot(folder: Path) -> None:
    """把這場的搜尋快照換成舊形狀：第一階段帶著 refine（這一版第一階段不用 refine）。

    只改快照與它的內容摘要，候選與帳本都不碰：接續被拒之前就不該有任何東西被改。
    """
    path = folder / SETTINGS_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    settings = cast(dict[str, object], document["settings"])
    settings["stage"] = "stage_one_fem_only"
    settings["refine"] = {"budget": 1, "convergence_run": 1}
    validated = SearchSettings.model_validate(settings, context={"read_only_snapshot": True})
    document["fingerprint"] = validated.fingerprint
    path.write_text(json.dumps(document), encoding="utf-8")


def _refused_job(tmp_path: Path) -> tuple[SearchJobs, str, FakeLauncher]:
    """一場被舊快照擋住接續的搜尋：status 還停在進行中、外圈沒結論、服務不在。"""
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    folder = _folder(jobs, job_id, SearchStatus())
    _legacy_stage_one_snapshot(folder)
    launcher.active.clear()
    return jobs, job_id, launcher


def test_old_snapshot_refusal_hides_resume(tmp_path: Path) -> None:
    """修前：status 停在進行中，`_actions` 就給接續鈕；按了開的 auto 又只會拒收，鈕永遠回來。"""
    jobs, job_id, _ = _refused_job(tmp_path)
    view = jobs.get(job_id)
    assert view["state"] == "interrupted"
    assert cast(dict[str, bool], view["actions"])["resume"] is False


def test_old_snapshot_refusal_message_says_failure_first(tmp_path: Path) -> None:
    """修前：舊快照被拒時沒有「…失敗：」開頭；而且還在開服務，每次按都真跑一次註定被拒的 auto。"""
    jobs, job_id, launcher = _refused_job(tmp_path)
    launches = len(launcher.launched)
    with pytest.raises(ActionRefused) as caught:
        jobs.resume(job_id)
    message = str(caught.value)
    assert message.startswith("接續失敗：")
    assert "從頭重跑" in message
    assert len(launcher.launched) == launches
