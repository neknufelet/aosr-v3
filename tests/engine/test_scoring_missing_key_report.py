"""#921：第一階段那一段少一格時，源頭報設定錯並指名缺哪一格，名次段照常印得出整份報告。

第二階段低頻頻響讀的三項低頻尺每一格各少一次：頻段、平滑、截尾、七個目標、四張權重表。設定完整時報告輸出照舊（對照組）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult, save_result
from aosr.scoring.low_frequency_three_axis_settings import SETTING_KEYS
from aosr.search.refine import RefineLedger, RefineRow
from aosr.search.refine_run import header_for
from aosr.search.report import build_report, render_text
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore, refine_result_name
from tests.engine._search_run_cases import RUN_DATE, make_store
from tests.engine.test_low_frequency_response_reload import saved as saved


def _without(path: Path, key: str, out: Path) -> Path:
    """抄一份登記簿，拿掉第一階段那一段裡 key 那一格；權重表連它的分項列一起拿掉。"""
    blocks = path.read_text(encoding="utf-8").split("\n[[")
    kept: list[str] = []
    dropping_items = False
    for block in blocks:
        if block.startswith("stage_one.weight.item]]"):
            if not dropping_items:
                kept.append(block)
            continue
        dropping_items = block.startswith("stage_one.weight]]") and f'key = "{key}"' in block
        if not dropping_items and f'key = "{key}"' not in block:
            kept.append(block)
    out.write_text("\n[[".join(kept), encoding="utf-8")
    return out


def _store_with_scored_baseline(saved: SchemeResult, root: Path) -> tuple[SearchStore, Path]:
    """細算帳上一列已計分的原方案：名次段才會真的叫排名層。"""
    store, path = make_store(root)
    store.ensure_refine_dir()
    save_result(saved, store.refine_result_path(None))
    RefineLedger.create(store.refine_ledger_path, header_for(store)).append(
        RefineRow(round=1, trial_number=None, result_file=refine_result_name(None),
                  outcome="scored", total_cost=1.0, seconds=1.0))
    store.status_path.write_text(SearchStatus().model_dump_json())
    store.baseline_path.write_text(saved.model_dump_json())
    return store, path


def test_full_settings_report_still_prints_ranks(saved: SchemeResult, tmp_path: Path) -> None:
    """對照組：整段齊全時報告照常印出名次，沒有排名失敗字樣。"""
    store, path = _store_with_scored_baseline(saved, tmp_path / "search")
    text = render_text(build_report(store, quality_targets_path=path, run_date=RUN_DATE))
    assert "排名失敗" not in text
    assert any("排名第" in line for line in text.splitlines())


@pytest.mark.parametrize("key", SETTING_KEYS)
def test_missing_stage_one_key_is_a_named_setting_error(saved: SchemeResult, tmp_path: Path, key: str) -> None:
    """排名層自己就把缺格報成設定錯（ValueError）並指名是哪一格，不丟缺鍵錯誤。"""
    store, path = _store_with_scored_baseline(saved, tmp_path / "search")
    short = _without(path, key, tmp_path / "short.toml")
    registry = load_quality_targets(short)
    with pytest.raises(ValueError, match=key):
        compare_results([saved], quality_targets=registry, run_date=RUN_DATE)


@pytest.mark.parametrize("key", SETTING_KEYS)
def test_report_prints_when_a_stage_one_key_is_missing(saved: SchemeResult, tmp_path: Path, key: str) -> None:
    """缺格時整份報告照印：名次段寫排名失敗並帶出缺的那一格，不是整份印不出來。"""
    store, path = _store_with_scored_baseline(saved, tmp_path / "search")
    short = _without(path, key, tmp_path / "short.toml")
    text = render_text(build_report(store, quality_targets_path=short, run_date=RUN_DATE))
    assert key in text
    assert any("排名失敗" in line and key in line for line in text.splitlines())
