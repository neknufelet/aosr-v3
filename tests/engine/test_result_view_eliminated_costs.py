"""被淘汰的方案，結果頁的分項照排名層算好的代價印（逐塊審主線第四步 Astra 高 4a-02）。

修前結果頁只從排得上的那一列取重新評分過的分項：聲道匹配超過底線被淘汰的方案，排名層明明留著每一類的代價，
結果頁卻退回評估器原樣的「已量 —」，比較頁取同一份分項也跟著空。修後照方案實際所在的那一列取；仍然沒有總分與名次。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from aosr.gui.result_view import _categories, ranked_categories
from aosr.reporting.result import SchemeResult
from tests.engine import _ranking_fixtures as fixtures
from tests.engine._search_review_cases import with_matching


def test_an_eliminated_scheme_keeps_its_category_costs() -> None:
    candidate = with_matching(fixtures._three()[0], breached=True)
    ranking = fixtures._rank(candidate)
    [eliminated] = ranking.eliminated
    assert not ranking.rankable and eliminated.candidate_id == candidate.candidate_id
    costs, ranked = ranked_categories(ranking, candidate.candidate_id)
    result = cast(SchemeResult, SimpleNamespace(candidate=candidate,
                                                scheme=SimpleNamespace(purpose=fixtures._CONTEXT.purpose, furniture=None)))
    views = {view.category: view for view in _categories(result, costs, ranked, fixtures._registry())}
    costed = [item for item in eliminated.evaluations if item.category_cost is not None]
    assert costed
    for item in costed:
        view = views[item.category.value]
        assert item.category_cost is not None
        assert view.cost == item.category_cost.value and view.cost_text != "—", view
        assert view.state_label == "已算代價", view
