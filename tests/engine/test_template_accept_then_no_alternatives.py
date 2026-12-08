"""換樣板接受了候選、新配置卻沒有可換的目標時，整段照「沒有可換的樣板」收尾（逐塊審主線第三步 agy 高 N1）。

修前 ``_stop`` 只看「這一輪加下一輪最壞值」放不放得進求值上限：下一輪最壞值是 0（沒有可換的）時照「沒停」交回 0，
決定列的 ``next_round_bound`` 要至少 1，剛接受了更好的解整場就拋例外失敗。修後接受了候選、下一輪沒得換就停在
「沒有可換的樣板」、不記下一輪最壞值；帳本讀回的兩道核對（停止原因跟決定、照設定重算）也收這一種。
可換的目標由產品的 ``alternatives``／``next_round_bound`` 算；這裡換成固定回「沒有」，只量收尾那一段。
"""
from __future__ import annotations

from pathlib import Path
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


def test_real_template_ledger_round_trip_after_accept_leaves_no_alternatives(tmp_path: Path) -> None:
    """Fable L5：不用 monkeypatch 與假列，寫一本真的換樣板帳本（接受候選後沒得換、stop_reason=沒有可換的樣板）再讀回。"""
    import numpy as np
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gradient import material_gradient as search
    from aosr.gradient import template_rounds as rounds
    from tests.engine._material_gradient_templates_probe import kept_walls, synthetic_header
    from tests.engine._six_search_helpers import expand_components

    raw = load_material_gradient_settings(config_path("material_gradient.toml")).model_dump()
    raw["family"] = [
        {"id": "fam_a", "presets": ["glass_wool_24k_100mm"], "thicknesses_m": [0.1], "cavity_range_m": [0.0, 0.0],
         "max_total_depth_m": 0.2, "template_preset": "glass_wool_24k_100mm", "initial_thickness_m": 0.1,
         "initial_cavity_m": None},
        {"id": "fam_b", "presets": ["glass_wool_24k_50mm"], "thicknesses_m": [0.05], "cavity_range_m": [0.0, 0.0],
         "max_total_depth_m": 0.2, "template_preset": "glass_wool_24k_50mm", "initial_thickness_m": 0.05,
         "initial_cavity_m": None},
    ]
    settings = MaterialGradientSettings.model_validate(raw)
    start_surfaces = (("floor", None), ("ceiling", None), ("x0", "glass_wool_24k_100mm"),
                      ("xL", None), ("y0", None), ("yL", None))
    after_surfaces = (("floor", None), ("ceiling", None), ("x0", "glass_wool_24k_50mm"),
                      ("xL", None), ("y0", None), ("yL", None))
    fixed = {face: "scheme-material" for face in ("floor", "ceiling", "xL", "y0", "yL")}
    allowed = {"x0": ("fam_a", "fam_b")}
    max_depths = {"x0": 0.06}
    assert rounds.alternatives(start_surfaces, settings, fixed, allowed, max_depths) == (("x0", "fam_b"),)
    assert rounds.alternatives(after_surfaces, settings, fixed, allowed, max_depths) == ()
    header = synthetic_header(settings, start_surfaces, kept_walls([20000.0] * 6)).model_copy(
        update={"fixed_surfaces": fixed, "allowed_targets": allowed, "max_depths": max_depths})
    names = ("x0.layer1.thickness_m",)
    c_start = expand_components(4.0, 1.0, (4.0, 2.0, 0.5))
    c_quick = expand_components(2.0, 0.5, (2.0, 1.0, 0.25))
    c_after = expand_components(1.0, 0.25, (1.0, 0.5, 0.125))
    origin = template_ledger.TemplateStart(start_surfaces, (float(0.1).hex(),), 4.0, 1.0, c_start)
    qrow = template_ledger.quick_row(0, 0, rounds.QuickScore(
        "x0", "fam_b", after_surfaces, names, np.asarray([0.05]), 2.0, 0.5, c_quick, 0.1))
    base_res = search.DescentResult(
        np.asarray([0.1]), (search.DescentStep(0, (0.1,), 4.0, 1.0, c_start, 0.0, 0.0, 0.05),),
        search.STOP_STEP, 0.0, 1)
    cand_res = search.DescentResult(
        np.asarray([0.05]),
        (search.DescentStep(0, (0.05,), 2.0, 0.5, c_quick, 0.0, 0.0, 0.05),
         search.DescentStep(1, (0.05,), 1.0, 0.25, c_after, 0.0, 0.0, 0.05)),
        search.STOP_STEP, 0.0, 2)
    decision = TemplateDecision(
        baseline_value=4.0, quick_count=1, threshold=settings.candidates.improvement_threshold,
        accepted="x0->fam_b", round_evaluations=4, total_evaluations=4, next_round_bound=None,
        outcomes=(TemplateOutcome(candidate="x0->fam_b", quick_value=2.0, value=1.0, improvement=3.0),))
    drow = template_ledger.decision_row(
        4, 0, surfaces=after_surfaces, variable_names=names, theta_hex=(float(0.05).hex(),),
        value=1.0, screening_total=0.25, components=c_after, seconds=0.2, decision=decision,
        stop_reason=TEMPLATE_STOP_NO_ALTERNATIVES)
    rows = (qrow, *template_ledger.segment_rows(base_res, "baseline_retune", 1, round=0, surfaces=start_surfaces, variable_names=names),
            *template_ledger.segment_rows(cand_res, "candidate_retune", 2, round=0, surfaces=after_surfaces, variable_names=names, candidate="x0->fam_b"),
            drow)
    path: Path = tmp_path / "templates.jsonl"
    template_ledger.create_template_ledger(path, header)
    template_ledger.append_template_rows(path, header, rows, settings=settings, start=origin)
    loaded_header, loaded_rows = template_ledger.read_template_ledger(path, expected_header=header, settings=settings, start=origin)
    template_ledger.check_template_rows(loaded_header, loaded_rows, settings=settings, start=origin)
    finished = template_segment.finished_result(loaded_rows)
    assert finished is not None and finished.stop_reason == TEMPLATE_STOP_NO_ALTERNATIVES
