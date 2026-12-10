"""驗證收據版本 3：准用看帶能量與每組留出材料的分數誤差，逐頻 dB 差只報不判（#1603，老闆 2026-12-03 拍板）。

沿用 ``test_fem_reduced`` 的小房間替身與留出報告；分數誤差是合成的數字（算法另有考卷），這裡只考收據怎麼記、閘門怎麼判：
逐頻差超過舊尺但分數與帶能量都在尺內的替身要准用；分數超尺、收據數字被改、組數對不上、這次沒讀進分數尺都拒；
分數尺之前的版本 2 收據照舊用逐頻與帶能量判。
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_check import HoldoutScore, ValidationReport
from aosr.physics.fem_reduced_receipt import (
    RECEIPT_FORMAT_VERSION, SCORED_RECEIPT_VERSION, HoldoutRulers, ReducedModelNotValidated, Ruler, ScoreBasis,
    load_validated_reduced, receipt_frequency_db, receipt_path, save_validation_receipt,
)
from aosr.physics.fem_reduced_store import save_reduced
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value
# holdout_report、model 是借來的 module 範圍 fixture（同 test_fem_reduced_receipt）。
from tests.engine.test_fem_reduced import HOLDOUT, holdout_report, model, operators

FREQUENCY_NAME, BAND_NAME, SCORE_NAME = (
    "fem_reduced_holdout_frequency_db", "fem_reduced_holdout_band_db", "fem_reduced_holdout_score")
SCORE = Ruler(SCORE_NAME, contract_value(SCORE_NAME))
# 合成的用途與六類權重（收據只記、閘門只比逐位相同，不拿來算）。
BASIS = ScoreBasis("music_stereo", (0.2, 0.15, 0.15, 0.1, 0.15, 0.25))
RULERS = HoldoutRulers(frequency=Ruler(FREQUENCY_NAME, contract_value(FREQUENCY_NAME)),
                       band=Ruler(BAND_NAME, contract_value(BAND_NAME)), score=SCORE, score_basis=BASIS)
SECONDS = 3.5


def _scores(fraction: float = 0.5) -> list[float]:
    return [fraction * SCORE.value * (index + 1) / len(HOLDOUT) for index in range(len(HOLDOUT))]


def _saved(model: ReducedModel, report: ValidationReport, path: Path, scores: list[float] | None,
           rulers: HoldoutRulers = RULERS) -> Path:
    save_reduced(model, path)
    return save_validation_receipt(path, report, rulers=rulers, seconds=SECONDS, score_errors=scores)


def _edit(path: Path, change: Callable[[dict[str, object]], object]) -> None:
    receipt = receipt_path(path)
    document = json.loads(receipt.read_text(encoding="utf-8"))
    change(document)
    receipt.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _number(value: float) -> dict[str, object]:
    return {"decimal": value if math.isfinite(value) else None, "hex": value.hex()}


def _coarse(report: ValidationReport) -> ValidationReport:
    """逐頻差推到舊尺的兩倍（帶能量不動）：分數尺之後這一格只報不判。"""
    over = 2.0 * RULERS.frequency.value
    return dataclasses.replace(report, frequency_db_by_seat={name: over for name in report.frequency_db_by_seat})


def test_scored_receipt_records_scores_and_rulers_and_ignores_the_frequency_ruler(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """抓版本 3 收據沒記每組分數、最大值、分數尺，或還拿逐頻舊尺判：逐頻差超過 0.224 dB、分數與帶能量在尺內的替身要准用。"""
    path = tmp_path / "rom.npz"
    scores = _scores()
    document = json.loads(_saved(model, _coarse(holdout_report), path, scores).read_text(encoding="utf-8"))
    assert document["format_version"] == SCORED_RECEIPT_VERSION != RECEIPT_FORMAT_VERSION
    assert document["score"] == {"holdout_errors": [_number(value) for value in scores], "max": _number(max(scores)),
                                 "basis": {"purpose": BASIS.purpose,
                                           "category_weights": [_number(value) for value in BASIS.category_weights]}}
    assert set(document["rulers"]) == {"band", "score"}
    assert document["rulers"]["score"] == {"name": SCORE_NAME, "value": _number(contract_value(SCORE_NAME))}
    assert document["within_contract"] is True and document["status"] == "通過"
    assert load_validated_reduced(path, rulers=RULERS).ledger == model.ledger
    assert receipt_frequency_db(path) == 2.0 * RULERS.frequency.value


@pytest.mark.parametrize("bad", [(1.0 + MUTANT_MARGIN), math.inf], ids=["over", "infinite"])
def test_a_score_over_the_ruler_fails_and_the_gate_refuses(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path, bad: float) -> None:
    """抓一組分數超尺（或算不出）還寫通過、閘門照收；改成通過也要被重判擋下。"""
    path = tmp_path / "rom.npz"
    scores = _scores()
    scores[-1] = bad * SCORE.value if math.isfinite(bad) else bad
    document = json.loads(_saved(model, holdout_report, path, scores).read_text(encoding="utf-8"))
    assert document["within_contract"] is False and document["status"] == "不通過"
    with pytest.raises(ReducedModelNotValidated, match="不通過"):
        load_validated_reduced(path, rulers=RULERS)
    _edit(path, lambda doc: doc.update(within_contract=True, status="通過"))
    with pytest.raises(ReducedModelNotValidated, match="重判不過"):
        load_validated_reduced(path, rulers=RULERS)


def _shift_one(doc: dict[str, object]) -> None:
    score = doc["score"]
    assert isinstance(score, dict)
    score["holdout_errors"][0] = _number(0.0)


@pytest.mark.parametrize(("change", "words"), [
    (lambda doc: doc["score"].update(max=_number(0.0)), "最大分數誤差"),
    (lambda doc: doc["score"]["holdout_errors"].pop(), "組數"),
    (lambda doc: doc["score"]["holdout_errors"][0].update(decimal=1.0), "兩份不一致"),
    (lambda doc: doc.pop("score"), "score"),
    (lambda doc: doc["rulers"].pop("score"), "尺"),
    (lambda doc: doc["rulers"]["score"].update(name=FREQUENCY_NAME), "尺"),
    (lambda doc: doc["score"]["holdout_errors"][0].update(_number(-0.0)), "負"),
    (lambda doc: doc.update(format_version=RECEIPT_FORMAT_VERSION), "尺"),
    (lambda doc: doc["score"].pop("basis"), "用途"),
    (lambda doc: doc["score"]["basis"].update(purpose="music_multichannel"), "用途"),
], ids=["max-not-max", "count", "hex-decimal", "no-score", "no-score-ruler", "renamed-ruler", "negative-zero",
        "renumbered-v2", "no-basis", "other-purpose-recorded"])
def test_a_tampered_scored_receipt_is_refused(model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path,
                                              change: Callable[[dict[str, object]], object], words: str) -> None:
    """抓收據的分數區被改（最大值不是最大、組數少一組、hex 與十進位對不上、整區拿掉、分數改成負的、沒記用途或改了用途）、
    尺名換掉、或版本號改回 2（改用逐頻判）還准用。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path, _scores())
    _edit(path, change)
    with pytest.raises(ReducedModelNotValidated, match=words):
        load_validated_reduced(path, rulers=RULERS)


def test_scored_receipt_needs_a_score_ruler_to_be_judged(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """抓這次沒讀進分數尺還放行版本 3 收據（等於沒判）；也不准寫有分數卻沒尺的收據、或分數組數跟留出組數不同的收據。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path, _scores())
    legacy = dataclasses.replace(RULERS, score=None)
    with pytest.raises(ReducedModelNotValidated, match="分數尺"):
        load_validated_reduced(path, rulers=legacy)
    other = tmp_path / "other.npz"
    with pytest.raises(ValueError, match="分數尺"):
        _saved(model, holdout_report, other, _scores(), rulers=legacy)
    third = tmp_path / "third.npz"
    with pytest.raises(ValueError, match="留出材料"):
        _saved(model, holdout_report, third, _scores()[:-1])
    fourth = tmp_path / "fourth.npz"
    with pytest.raises(ValueError, match="score_basis"):
        _saved(model, holdout_report, fourth, _scores(), rulers=dataclasses.replace(RULERS, score_basis=None))


@pytest.mark.parametrize("basis", [ScoreBasis("music_multichannel", BASIS.category_weights),
                                   ScoreBasis(BASIS.purpose, (*BASIS.category_weights[:-1], 0.3))], ids=["purpose", "weights"])
def test_scored_receipt_is_refused_under_another_purpose_or_changed_weights(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path, basis: ScoreBasis) -> None:
    """抓用 A 用途（或舊權重）算的分數拿去准用 B 用途（或改過權重）的搜尋：低頻權重一變，同一份聲壓差的分數誤差就不一樣。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path, _scores())
    assert load_validated_reduced(path, rulers=RULERS).ledger == model.ledger
    with pytest.raises(ReducedModelNotValidated, match="用途"):
        load_validated_reduced(path, rulers=dataclasses.replace(RULERS, score_basis=basis))


def test_receipts_from_before_the_score_ruler_are_still_judged_by_frequency_and_band(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """抓舊替身（版本 2 收據、沒有分數）在分數尺之後一律被拒，或反過來不再用逐頻舊尺判：舊收據照舊收，逐頻超尺照舊拒。"""
    fine, coarse = tmp_path / "fine.npz", tmp_path / "coarse.npz"
    _saved(model, holdout_report, fine, None)
    assert json.loads(receipt_path(fine).read_text(encoding="utf-8"))["format_version"] == RECEIPT_FORMAT_VERSION
    assert load_validated_reduced(fine, rulers=RULERS).ledger == model.ledger
    _saved(model, _coarse(holdout_report), coarse, None)
    with pytest.raises(ReducedModelNotValidated):
        load_validated_reduced(coarse, rulers=RULERS)


def _synthetic_saved(tmp_path: Path, scores: list[float] | None = None,
                     records: tuple[HoldoutScore, ...] | None = None) -> Path:
    """只造一階矩陣與報告；本組考卷不建替身、不做完整解。"""
    import numpy as np
    from aosr.geometry.shoebox import Point
    from aosr.physics.fem_reduced_check import points_hex
    from aosr.physics.fem_reduced_store import computation_digest, matrices_digest
    from tests.engine._material_gradient_zones_case import scheme
    from tests.engine.test_endpoint_input_guards import _model

    case = scheme()
    reduced = _model(case)
    pressure = np.ones((2, len(reduced.frequencies_hz), len(reduced.source_names), len(reduced.receiver_names)), dtype=np.complex128)
    report = ValidationReport(
        {name: 0.0 for name in reduced.receiver_names}, {name: 0.0 for name in reduced.receiver_names}, {}, (),
        pressure.shape[0] * pressure.shape[1], pressure, pressure.copy(), matrices_digest(reduced.matrices),
        computation_digest(reduced), points_hex(case.speakers),
        points_hex({point.receiver_id: Point(*point.position_m) for point in case.receiver_set.points}))
    path = tmp_path / "synthetic.npz"
    if records is None:
        _saved(reduced, report, path, scores)
    else:
        save_reduced(reduced, path)
        save_validation_receipt(path, report, rulers=RULERS, seconds=SECONDS, score_records=records)
    return path


def _v4_document(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    """版本 4 的明確樣本；先由舊入口寫模型與依據，再只換分數區。"""
    path = _synthetic_saved(tmp_path, [0.0, 0.0])
    document = json.loads(receipt_path(path).read_text(encoding="utf-8"))
    categories = ["timbre_balance", "listening_area_stability", "channel_matching"]
    document["format_version"] = 4
    document["score"].pop("holdout_errors")
    document["score"]["holdouts"] = [
        {"status": "略過", "error": _number(math.inf), "full_failed_categories": categories,
         "reduced_failed_categories": categories, "probe_failed_categories": categories,
         "skip_reason": "材料或房間幾何那一路算不出"},
        {"status": "算得出", "error": _number(0.0), "full_failed_categories": [],
         "reduced_failed_categories": [], "probe_failed_categories": None, "skip_reason": None}]
    return path, document


def _write_document(path: Path, document: dict[str, object]) -> None:
    receipt_path(path).write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def test_v4_gate_rejudges_a_valid_skip_and_finite_group(tmp_path: Path) -> None:
    path, document = _v4_document(tmp_path)
    _write_document(path, document)
    refusal = None
    try:
        load_validated_reduced(path, rulers=RULERS)
    except ReducedModelNotValidated as error:
        refusal = str(error)
    assert refusal is None, refusal


@pytest.mark.parametrize(("change", "words"), [
    (lambda rows: rows[0].pop("probe_failed_categories"), "探針"),
    (lambda rows: rows[0].pop("full_failed_categories"), "失效類別"),
    (lambda rows: rows[0].pop("reduced_failed_categories"), "失效類別"),
    (lambda rows: rows[0].update(probe_failed_categories=[]), "重判不過"),
    (lambda rows: rows[0].update(reduced_failed_categories=["timbre_balance"]), "重判不過"),
    (lambda rows: rows[0].update(full_failed_categories=["low_frequency_response"],
                               reduced_failed_categories=["low_frequency_response"],
                               probe_failed_categories=["low_frequency_response"]), "重判不過"),
    (lambda rows: rows[0].update(status="我說可以"), "狀態"),
    (lambda rows: rows[1].update(error=_number((1.0 + MUTANT_MARGIN) * SCORE.value)), "重判不過"),
    (lambda rows: rows[1].update(rows[0]), "重判不過"),
    (lambda rows: rows[0].update(full_failed_categories=["invented"], reduced_failed_categories=["invented"],
                               probe_failed_categories=["invented"]), "失效類別"),
], ids=["missing-probe", "missing-full", "missing-reduced", "probe-finite", "different-failures", "low-frequency",
        "invented-status", "self-reported-true", "all-skipped", "invented-category"])
def test_v4_gate_rejects_incomplete_or_forged_skip_evidence(tmp_path: Path,
                                                        change: Callable[[list[dict[str, object]]], object], words: str) -> None:
    path, document = _v4_document(tmp_path)
    score = document["score"]
    assert isinstance(score, dict)
    rows = score["holdouts"]
    assert isinstance(rows, list)
    change(rows)
    if words == "重判不過":
        # 最大差也一致改掉，讓本題只考重判，而非抓到自報數字兩份不一致。
        score["max"] = _number(max((float.fromhex(row["error"]["hex"])
            for row in rows if row["status"] != "略過"), default=math.inf))
    _write_document(path, document)
    with pytest.raises(ReducedModelNotValidated) as caught:
        load_validated_reduced(path, rulers=RULERS)
    assert words in str(caught.value), str(caught.value)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_legacy_versions_keep_their_original_verdicts(tmp_path: Path, version: int) -> None:
    path = _synthetic_saved(tmp_path, [0.0, math.inf] if version == 3 else None)
    document = json.loads(receipt_path(path).read_text(encoding="utf-8"))
    document["format_version"] = version
    if version == 1:
        for key in ("source_points", "receiver_points"):
            document["reduced_model"].pop(key)
    document.update(status="通過", within_contract=True)
    _write_document(path, document)
    if version == 3:
        with pytest.raises(ReducedModelNotValidated, match="重判不過"):
            load_validated_reduced(path, rulers=RULERS)
    else:
        assert load_validated_reduced(path, rulers=RULERS).receiver_names


@pytest.mark.parametrize("version", [None, "4"])
def test_missing_or_string_version_is_refused(tmp_path: Path, version: object) -> None:
    path, document = _v4_document(tmp_path)
    if version is None:
        document.pop("format_version")
    else:
        document["format_version"] = version
    _write_document(path, document)
    with pytest.raises(ReducedModelNotValidated, match="版本"):
        load_validated_reduced(path, rulers=RULERS)


@pytest.mark.parametrize("all_skipped", [False, True])
def test_v4_writer_records_evidence_and_roundtrips_the_verdict(tmp_path: Path, all_skipped: bool) -> None:
    categories = ("timbre_balance", "listening_area_stability", "channel_matching")
    skipped = HoldoutScore("略過", math.inf, categories, categories, categories, "材料或房間幾何那一路算不出")
    finite = HoldoutScore("算得出", 0.0, (), (), None, None)
    records = (skipped, skipped if all_skipped else finite)
    path = _frozen_v4_saved(tmp_path, all_skipped=all_skipped)
    document = json.loads(receipt_path(path).read_text(encoding="utf-8"))
    assert document["format_version"] == 4
    assert document["score"]["holdouts"][0] == {
        "status": "略過", "error": _number(math.inf), "full_failed_categories": list(categories),
        "reduced_failed_categories": list(categories), "probe_failed_categories": list(categories),
        "skip_reason": skipped.skip_reason}
    assert document["score"]["max"] == _number(math.inf if all_skipped else 0.0)
    assert document["within_contract"] is (not all_skipped)
    if all_skipped:
        with pytest.raises(ReducedModelNotValidated, match="不通過"):
            load_validated_reduced(path, rulers=RULERS)
    else:
        assert load_validated_reduced(path, rulers=RULERS).receiver_names
        for basis in (ScoreBasis("another-purpose", BASIS.category_weights),
                      ScoreBasis(BASIS.purpose, tuple(reversed(BASIS.category_weights)))):
            with pytest.raises(ReducedModelNotValidated, match="用途"):
                load_validated_reduced(path, rulers=dataclasses.replace(RULERS, score_basis=basis))


def test_v4_gate_checks_band_energy_even_for_skipped_materials(tmp_path: Path) -> None:
    path, document = _v4_document(tmp_path)
    seats = document["seats"]
    assert isinstance(seats, dict)
    for seat in seats.values():
        seat["band_db"] = _number((1.0 + MUTANT_MARGIN) * RULERS.band.value)
    _write_document(path, document)
    with pytest.raises(ReducedModelNotValidated, match="重判不過"):
        load_validated_reduced(path, rulers=RULERS)


def _frozen_v4_saved(tmp_path: Path, *, all_skipped: bool) -> Path:
    """手造合成 v4：沿既有凍結文件填兩種判決，不走逐組收據寫入端。"""
    path, document = _v4_document(tmp_path)
    score = document["score"]
    assert isinstance(score, dict)
    rows = score["holdouts"]
    assert isinstance(rows, list)
    if all_skipped:
        rows[1] = dict(rows[0])
        score["max"] = _number(math.inf)
    document.update(within_contract=not all_skipped, status="不通過" if all_skipped else "通過")
    _write_document(path, document)
    return path


def test_v5_writer_binds_mixed_holdouts_to_training_identity(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    trained = dataclasses.replace(model, training_group_digests=("a" * 64,))
    digests = ("a" * 64,) + ("b" * 64,) * (len(HOLDOUT) - 1)
    report = dataclasses.replace(holdout_report, holdout_group_digests=digests)
    path = tmp_path / "mixed-v5.npz"
    save_reduced(trained, path)
    written = save_validation_receipt(path, report, rulers=RULERS, seconds=SECONDS,
        score_records=[HoldoutScore("算得出", 0.0, (), (), None, None) for _ in HOLDOUT])
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["format_version"] == 5
    assert document["validation"]["independent_holdouts"] == len(HOLDOUT) - 1
    assert [row["group_sha256"] for row in document["score"]["holdouts"]] == list(digests)
    assert [row["in_training"] for row in document["score"]["holdouts"]] == [True] + [False] * (len(HOLDOUT) - 1)
    assert load_validated_reduced(path, rulers=RULERS).training_group_digests == trained.training_group_digests
