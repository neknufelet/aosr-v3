"""擺位報告接線的平面房考卷：平面方案要拿到真表、長方體方案不讀界線、界線參數只能明寫。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.reporting.result import SchemeResult
from aosr.search.run import CandidateJob, SearchStatus
from aosr.search.store import SearchStore
from tests.engine._search_run_cases import make_store
from tests.engine.test_search_report import _ResultCompute

# 零切角、零內推的平面：幾何結果跟長方體一樣，只驗「平面走得住、表出得來」。
CUT_PLAN: dict[str, object] = {"front_wall": "x0",
                               "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                               "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                               "front_left": {"along_end_m": 0.0, "along_side_m": 0.0},
                               "front_right": {"along_end_m": 0.0, "along_side_m": 0.0},
                               "back_left": {"along_end_m": 0.0, "along_side_m": 0.0},
                               "back_right": {"along_end_m": 0.0, "along_side_m": 0.0}}


def _baseline_result(store: SearchStore) -> None:
    """用輕量替身計算，把原方案空檔補成真正可讀的結果檔；不跑搜尋、不解物理。"""
    compute = _ResultCompute(store)
    job = CandidateJob(None, store.project, store.baseline_path)
    tuple(compute((job,), 1))


def _reader() -> Callable[[Path], SchemeResult | None]:
    """讀檔案回 SchemeResult（結果讀回）；檔案缺席回 None。"""

    def read(path: Path) -> SchemeResult | None:
        return SchemeResult.model_validate_json(path.read_bytes()) if path.exists() else None

    return read


@pytest.fixture
def plan_store(tmp_path: Path) -> SearchStore:
    """帶零切角平面的搜尋存放：原方案結果檔就是一份帶平面的 SchemeResult。"""
    store, _ = make_store(tmp_path, scene_changes={"plan": CUT_PLAN})
    _baseline_result(store)
    return store


def test_plan_room_reports_a_real_checklist(tmp_path: Path, plan_store: SearchStore) -> None:
    """平面房的方案走 placement_report 後，原方案要拿得到真表；表不能是「幾何算不出來」開頭的缺席。"""
    from aosr.search.report_comparison import placement_report

    read = _reader()
    status = SearchStatus(baseline_outcome="scored")
    report = placement_report(plan_store, status, (), read, default_precision_contracts_path())
    assert report.original is not None and report.original.rows
    assert not report.original_note.startswith("幾何算不出來，沒檢查")


def test_box_room_does_not_read_plan_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """長方體房（方案沒有平面）不讀平面界線：plan_limits 換成一叫就擲錯，表照樣拿得到。"""
    from aosr.search import report_comparison
    from aosr.search.report_comparison import placement_report

    store, _ = make_store(tmp_path)
    assert store.project.scene.plan is None
    _baseline_result(store)
    read = _reader()
    status = SearchStatus(baseline_outcome="scored")

    def broken(*args: object, **kwargs: object) -> object:
        raise AssertionError("長方體房不應讀平面界線")

    monkeypatch.setattr(report_comparison, "plan_limits", broken)
    report = placement_report(store, status, (), read, default_precision_contracts_path())
    assert report.original is not None and report.original.rows


def test_plan_limits_must_be_passed_by_keyword(tmp_path: Path) -> None:
    """平面界線只能明寫：check_placement_standards 少了 plan_limits 就要擲 TypeError，不能偷偷用預設值。"""
    from aosr.config.paths import config_path
    from aosr.config.placement_standards import load_placement_standards
    from aosr.search.standards_check import check_placement_standards
    from tests.engine._precision_contracts import contract_value
    from tests.engine._search_store_cases import reference_project

    project = reference_project(tmp_path)  # 長方體房（無平面）
    standards = load_placement_standards(config_path("placement_standards.toml"))
    # 型別檢查器本來就會擋少傳的呼叫；這裡故意繞過靜態型別，只考執行期也擋得住。
    check: Callable[..., object] = check_placement_standards
    with pytest.raises(TypeError):
        check(project, "x0", standards, boundary_rel=contract_value("placement_standard_boundary"))
