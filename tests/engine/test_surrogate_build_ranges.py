"""建替身收每一區的可調範圍、照投影後的起點核固定材料（逐塊審主線第三步 agy 高 新-01）。

修前建替身不收 ``--range``：核固定材料只核沒投影的起點，核對紀錄的起跑配置也沒有範圍；網頁預覽照紀錄講「核過」，開跑照
投影後的起點重核，沒過就叫重建，重建又只核沒投影的——永遠過不了。修後建替身跟開跑收同一個 ``--range``、核對配置照範圍投影，
起跑配置的寫法記範圍（沒有範圍逐位照舊）。只量參數與交給核對的面，不建替身、不載入物理。
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.material_gradient import MOUNT_RIGID, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, fixed_candidates, run, surrogate_build
from aosr.gradient.holdout_score import _score_record
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.fixed_surfaces import parse_ranges
from aosr.gradient.surrogate_fixed_checks import configuration_document, configuration_sha256
from aosr.gradient.surrogate_files import RESULT_FILE, SurrogateResult, holdout_skip_text, holdout_summary
from aosr.physics.fem_reduced_build import STOP_BUDGET, STOP_RESIDUAL_MET, STOP_ROUND_LIMIT
from aosr.physics.fem_reduced_check import HoldoutScore, scored_within_contract
from tests.engine.test_material_gradient_max_depth import PRESET, _kept

RANGE = "x0=glass_wool_48k:0.1,0.1"
BASE = ["--scheme", "s.json", "--work", "work", "--slot", "slot", "--capabilities", "caps.toml"]


def test_build_takes_the_same_range_as_the_start() -> None:
    """抓建替身的命令列不收 ``--range``（網頁開跑那一份帶了，建替身那一份帶不進去）。"""
    args = surrogate_build._parser().parse_args([*BASE, "--range", RANGE])
    assert parse_ranges(args.range) == parse_ranges([RANGE])
    assert surrogate_build._parser().parse_args(BASE).range == []


def test_build_checks_the_candidates_on_the_projected_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓建替身算核對配置時沒把範圍交給起跑設計、也沒讓那幾面起點照範圍投影（開跑那一道兩樣都做）。"""
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    designs = run.designs_for((PRESET,) * 6, settings, kept=_kept())
    seen: dict[str, object] = {}

    def start_designs(*args: object, **kwargs: object) -> tuple[object, dict[str, tuple[str, ...]]]:
        seen["ranges"] = kwargs.get("ranges")
        return designs, {"x0": ("fixed:panel",)}

    def configurations(*args: object, **kwargs: object) -> dict[str, object]:
        seen["ranged"] = kwargs.get("ranged")
        return {}

    monkeypatch.setattr(cli, "start_designs", start_designs)
    monkeypatch.setattr(fixed_candidates, "candidate_configurations", configurations)
    ranges = parse_ranges([RANGE])
    start = surrogate_build._Start(presets=(PRESET,) * 6, mount=MOUNT_RIGID, fixed_surfaces={}, max_depths={},
                                   allowed={"x0": ("fixed:panel",)}, table=(), code_identity="c" * 64, ranges=ranges)
    job = SimpleNamespace(start=start, scheme=SimpleNamespace(scene=SimpleNamespace(density_kg_m3=1.2, sound_speed_m_s=343.0)),
                          materials=SimpleNamespace(settings=settings))
    surrogate_build._configurations(cast(surrogate_build._Run, job), (50.0,), cast(CapabilityTable, None), cast(DirectivityDefaults, None))
    assert seen == {"ranges": ranges, "ranged": frozenset({"x0"})}


def _document(ranges: dict[str, dict[str, ZoneRange]] | None = None) -> dict[str, object]:
    return configuration_document(presets=(PRESET,) * 6, mount=MOUNT_RIGID, fixed_surfaces={}, max_depths={},
                                  allowed={"x0": ("fixed:panel",)}, scene_json="{}", ranges=ranges)


def test_ranges_enter_the_start_configuration_only_when_given() -> None:
    """抓起跑配置的寫法不記範圍（建替身核的跟開跑那一組看起來同一組）；沒有範圍時逐位照舊（舊紀錄照收）。"""
    document = _document()
    assert "ranges" not in document
    assert _document(ranges={}) == document
    ranged = _document(ranges=parse_ranges([RANGE]))
    assert ranged == {**document, "ranges": [RANGE]}
    assert configuration_sha256(ranged) != configuration_sha256(document)


# 留出判決用自造的逐組證據，實跑命令列到寫結果與裝格子；物理解法另由小房間整檔考。
FAILED_CATEGORY = ("timbre_balance",)
SKIPPED = _score_record(np.asarray([[math.nan, 0.0, 0.0, 0.0]] * 2), np.ones(4), FAILED_CATEGORY)
COMPUTABLE = HoldoutScore("算得出", 0.0004, (), (), None, None)
SKIP_WORDS = holdout_skip_text(10, 3, holdout_summary((SKIPPED,))[2])


def test_skip_sentence_matches_the_agreed_wording() -> None:
    assert SKIP_WORDS == "10 組裡略過 3 組：這幾組的材料組合，分數本來就算不出來（完整計算也一樣），不算替身不準"


def _verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: tuple[HoldoutScore, ...], *,
             stop_reason: str = STOP_BUDGET, band_error: float = 0.0) -> tuple[int, SurrogateResult]:
    from aosr.physics import fem_reduced_store

    stage = tmp_path / "stage"
    stage.mkdir()
    job = SimpleNamespace(work=tmp_path, stage=stage, slot=tmp_path / "slot", replace=None, device="cpu", device_reason=None,
                          scheme=SimpleNamespace(purpose="dedicated_two_channel_listening_room"), materials=None, fixed={}, fixed_surfaces={},
                          progress=SimpleNamespace(phase=lambda *a, **kw: None))
    operators = SimpleNamespace(source_points={}, receiver_points={}, mesh_hash="", physics_identity="")
    prepared = SimpleNamespace(operators=operators, axis=(50.0,), holdout=records)
    ledger = SimpleNamespace(stop_reason=stop_reason, full_solves=8, rank=4, seconds={"total": 1.0})
    report = SimpleNamespace(frequency_db_by_seat={"main": 0.0}, band_db_by_seat={"main": band_error})
    rulers = run.holdout_rulers(job.scheme.purpose)
    assert rulers.score is not None
    within = scored_within_contract(report.band_db_by_seat, records, band_db=rulers.band.value, score=rulers.score.value)
    monkeypatch.setattr(surrogate_build, "STOPS", surrogate_build._StopGate())
    monkeypatch.setattr(surrogate_build, "_identity_before_loading", lambda: None)
    monkeypatch.setattr(surrogate_build, "_open", lambda *a: job)
    monkeypatch.setattr(surrogate_build, "_prepare", lambda *a: prepared)
    monkeypatch.setattr(surrogate_build, "_built", lambda *a: (SimpleNamespace(ledger=ledger), None))
    monkeypatch.setattr(surrogate_build, "_validate", lambda *a: (report, 1.0, records, within))
    monkeypatch.setattr(fem_reduced_store, "save_reduced", lambda *a: None)
    monkeypatch.setattr(fem_reduced_store, "save_operators_stamp", lambda *a, **kw: None)
    for name in ("gated_surrogate", "check_surrogate_matches_scheme", "check_surrogate_axis_covers_scoring"):
        monkeypatch.setattr(run, name, lambda *a, **kw: None)
    from aosr.gradient import surrogate_coverage
    monkeypatch.setattr(surrogate_coverage, "_bind_training", lambda *a: None)  # 假替身不做訓練說明綁定。
    monkeypatch.setattr(surrogate_coverage, "check_covers", lambda *a, **kw: None)
    code = surrogate_build.main(BASE)
    return code, SurrogateResult.model_validate_json((tmp_path / RESULT_FILE).read_text(encoding="utf-8"))


@pytest.mark.parametrize("over", [False, True])
def test_holdout_verdict_reports_skips_and_only_computable_maximum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 over: bool) -> None:
    ruler = run.holdout_rulers().score
    assert ruler is not None
    largest = HoldoutScore("算得出", ruler.value * 2 if over else COMPUTABLE.error, (), (), None, None)
    code, result = _verdict(tmp_path, monkeypatch, (COMPUTABLE,) * 6 + (largest,) + (SKIPPED,) * 3)
    assert SKIP_WORDS in result.message
    assert result.message.count(SKIP_WORDS) == 1
    assert all(word not in result.message for word in (*FAILED_CATEGORY, "音色", "聆聽", "那一路", "整間貼滿吸音"))
    assert result.score_error == largest.error and code == (4 if over else 0)
    fields = result.model_dump()
    assert (fields.get("holdout_total"), fields.get("holdout_skipped"), fields.get("holdout_skip_reason")) == (
        10, 3, holdout_summary((SKIPPED,))[2])


@pytest.mark.parametrize("full,reduced,probe", [
    ((), FAILED_CATEGORY, None), (FAILED_CATEGORY, (), ()),
    (FAILED_CATEGORY, ("channel_matching",), FAILED_CATEGORY),
    (FAILED_CATEGORY, FAILED_CATEGORY, ()),
])
def test_budget_with_uncomputable_scores_does_not_promise_rebuilding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    full: tuple[str, ...], reduced: tuple[str, ...],
                                                                    probe: tuple[str, ...] | None) -> None:
    bad = HoldoutScore("判不過", math.inf, full, reduced, probe, None)
    code, result = _verdict(tmp_path, monkeypatch, (COMPUTABLE, bad, SKIPPED))
    assert "加大完整解預算" not in result.message
    assert "有 1 組替身或完整解算出非有限數，重建不一定有用，請回報" in result.message
    assert code == 4 and result.score_error == COMPUTABLE.error


def test_budget_with_finite_overruns_or_band_overrun_keeps_the_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rulers = run.holdout_rulers()
    assert rulers.score is not None
    over = HoldoutScore("算得出", rulers.score.value * 2, (), (), None, None)
    for index, (records, band) in enumerate((((over, SKIPPED), 0.0), ((COMPUTABLE, SKIPPED), rulers.band.value * 2))):
        folder = tmp_path / str(index)
        folder.mkdir()
        code, result = _verdict(folder, monkeypatch, records, band_error=band)
        assert code == 4 and "加大完整解預算" in result.message


@pytest.mark.parametrize("stop_reason", [STOP_RESIDUAL_MET, STOP_ROUND_LIMIT])
def test_residual_rebuild_hints_are_unchanged(stop_reason: str) -> None:
    hint = surrogate_build._rebuild_hint(stop_reason)
    assert "加大完整解預算" not in hint and "加預算沒用" in hint and "stop_residual" in hint


def test_all_skipped_has_no_score_and_does_not_promise_more_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, result = _verdict(tmp_path, monkeypatch, (SKIPPED,) * 2)
    assert code == 4 and result.score_error is None
    assert "2 組裡略過 2 組" in result.message and "加大完整解預算" not in result.message


@pytest.mark.parametrize("stop_reason", [STOP_RESIDUAL_MET, STOP_ROUND_LIMIT, STOP_BUDGET])
@pytest.mark.parametrize("full,reduced,probe", [
    ((), FAILED_CATEGORY, None), (FAILED_CATEGORY, (), ()),
    (FAILED_CATEGORY, FAILED_CATEGORY, ()),
    (("low_frequency_response",), ("low_frequency_response",), ("low_frequency_response",)),
])
def test_uncomputable_scores_override_stop_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_reason: str,
                                               full: tuple[str, ...], reduced: tuple[str, ...],
                                               probe: tuple[str, ...] | None) -> None:
    bad = HoldoutScore("判不過", math.inf, full, reduced, probe, None)
    code, result = _verdict(tmp_path, monkeypatch, (COMPUTABLE, bad), stop_reason=stop_reason)
    assert "另有 1 組算不出分數，判不過" in result.message
    assert "有 1 組替身或完整解算出非有限數，重建不一定有用，請回報" in result.message
    assert "更嚴的停止殘差" not in result.message and "加大完整解預算" not in result.message
    assert code == 4 and result.score_error == COMPUTABLE.error


@pytest.mark.parametrize("stop_reason", [STOP_RESIDUAL_MET, STOP_ROUND_LIMIT])
def test_all_skipped_overrides_residual_stop_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_reason: str) -> None:
    code, result = _verdict(tmp_path, monkeypatch, (SKIPPED,) * 2, stop_reason=stop_reason)
    assert "更嚴的停止殘差" not in result.message and "加大完整解預算" not in result.message
    assert "全部組都略過，沒有算得出的組可比分數，重建不一定有用，請回報" in result.message
    assert code == 4 and result.score_error is None


@pytest.mark.parametrize("over", [False, True])
def test_command_line_prints_the_skip_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str], over: bool) -> None:
    ruler = run.holdout_rulers().score
    assert ruler is not None
    row = HoldoutScore("算得出", ruler.value * 2 if over else COMPUTABLE.error, (), (), None, None)
    code, result = _verdict(tmp_path, monkeypatch, (row,) * 7 + (SKIPPED,) * 3)
    output = capsys.readouterr()
    assert SKIP_WORDS in output.out
    assert result.message in output.out and code == (4 if over else 0)
