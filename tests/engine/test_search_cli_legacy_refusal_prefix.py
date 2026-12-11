"""#1811：命令列 resume 與 auto 拒收舊快照時，stderr 也要有「…失敗：」開頭。

舊快照＝第一階段設定還帶著這一版不用的 refine（`SearchSettings.require_execution()` 拒收）。#1790 的
f5a350576 把這道拒收拉出來、不改 status.json，但訊息變成只印原因、少了其他錯誤出口都有的動作名稱與
「失敗：」。這裡只驗訊息開頭與拒收原因原文，順便核 status.json 一個位元都沒動。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from aosr.search import cli
from aosr.search.run import SearchStatus
from aosr.search.settings import SearchSettings
from aosr.search.stage_one_worker import StageOneComputeFunction
from aosr.search.store import SETTINGS_FILE, SearchStore
from tests.engine import _search_stage_one_cases as search

REASON = "第一階段不使用 refine；舊資料仍可查閱，請新開搜尋、從頭重跑，並移除這些設定"


def _forbidden(*args: object) -> StageOneComputeFunction:
    pytest.fail("舊快照拒收前不可啟動計算")


def _legacy_refused_store(tmp_path: Path) -> tuple[SearchStore, bytes]:
    """第一階段舊快照：設定帶著這一版第一階段不用的 refine，狀態還停在進行中。"""
    store = search.make_store(tmp_path)
    path = store.path / SETTINGS_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    document["settings"]["refine"] = {"budget": 1, "convergence_run": 1}
    settings = SearchSettings.model_validate(document["settings"], context={"read_only_snapshot": True})
    document["fingerprint"] = settings.fingerprint
    path.write_text(json.dumps(document), encoding="utf-8")
    store.status_path.write_text(SearchStatus(state="running").model_dump_json(), encoding="utf-8")
    return store, store.status_path.read_bytes()


def test_resume_legacy_refusal_says_search_failed_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    store, status_before = _legacy_refused_store(tmp_path)
    code = cli.main(["resume", str(store.path), "--engine-commit", "test"], compute_factory=_forbidden)
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("搜尋失敗：")
    assert REASON in err
    assert store.status_path.read_bytes() == status_before


def test_auto_legacy_refusal_says_outer_loop_failed_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    store, status_before = _legacy_refused_store(tmp_path)
    code = cli.main(["auto", str(store.path), "--engine-commit", "test",
                     "--modal-cache-dir", str(tmp_path / "cache")], compute_factory=_forbidden)
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("自動外圈失敗：")
    assert REASON in err
    assert store.status_path.read_bytes() == status_before
