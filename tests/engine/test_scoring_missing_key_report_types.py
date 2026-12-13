"""#921：報告考卷的存檔工具須標成報告入口接受的搜尋存檔型別。"""
from pathlib import Path
from typing import get_type_hints

from aosr.search.store import SearchStore
from tests.engine.test_scoring_missing_key_report import _store_with_scored_baseline


def test_scored_baseline_declares_search_store() -> None:
    assert get_type_hints(_store_with_scored_baseline)["return"] == tuple[SearchStore, Path]
