"""換樣板接受了候選、新配置卻沒有可換的目標時，整段照「沒有可換的樣板」收尾（逐塊審主線第三步 agy 高 N1）。

修前 ``_stop`` 只看「這一輪加下一輪最壞值」放不放得進求值上限：下一輪最壞值是 0（沒有可換的）時照「沒停」交回 0，
決定列的 ``next_round_bound`` 要至少 1，剛接受了更好的解整場就拋例外失敗。修後接受了候選、下一輪沒得換就停在
「沒有可換的樣板」、不記下一輪最壞值；帳本讀回的兩道核對（停止原因跟決定、照設定重算）也收這一種。
可換的目標由產品的 ``alternatives``／``next_round_bound`` 算；這裡換成固定回「沒有」，只量收尾那一段。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gradient import template_ledger, template_segment
from aosr.gradient.template_ledger import TemplateDecision, TemplateOutcome, TemplateRow
from aosr.gradient.template_rounds import TEMPLATE_STOP_NO_ALTERNATIVES, TemplateContext, TemplateRoundResult

LIMITS = SimpleNamespace(max_rounds=5, max_seconds=3600.0, max_evaluations=1000)


def _nothing_to_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (template_segment, template_ledger):
        monkeypatch.setattr(module, "next_round_bound", lambda *args, **kwargs: 0)
    monkeypatch.setattr(template_ledger, "alternatives", lambda *args, **kwargs: ())


def test_accepting_into_a_point_with_nothing_to_swap_ends_the_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓剛接受了候選、下一輪沒得換時把 0 寫進決定列（``next_round_bound`` 至少 1）讓整場失敗。"""
    _nothing_to_swap(monkeypatch)
    result = SimpleNamespace(opened=True, stop_reason=None, point=SimpleNamespace(designs=()))
    context = SimpleNamespace(settings=SimpleNamespace(templates=LIMITS), fixed_surfaces={}, allowed={"x0": ("fam_a", "fam_b")},
                              max_depths={"x0": 0.06}, ties=())
    reason, bound = template_segment._stop(cast(TemplateRoundResult, result), 0, 40, 10.0, cast(TemplateContext, context))
    assert (reason, bound) == (TEMPLATE_STOP_NO_ALTERNATIVES, None)
    decision = TemplateDecision(baseline_value=2.0, quick_count=1, threshold=0.05, accepted="x0->fam_b", round_evaluations=40,
                                total_evaluations=40, next_round_bound=bound,
                                outcomes=(TemplateOutcome(candidate="x0->fam_b", quick_value=1.5, value=1.0, improvement=1.0),))
    row = cast(TemplateRow, SimpleNamespace(stop_reason=reason, round=0, surfaces=(("x0", "glass_wool_48k_50mm"),)))
    template_ledger._check_stop_reason("第 1 輪", row, decision, ())
    settings = SimpleNamespace(templates=LIMITS, candidates=SimpleNamespace(improvement_threshold=0.05))
    template_ledger._check_settings("第 1 輪", row, decision, 0, 10.0, cast(MaterialGradientSettings, settings), {})
