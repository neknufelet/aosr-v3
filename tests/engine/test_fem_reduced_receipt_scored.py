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
from aosr.physics.fem_reduced_check import ValidationReport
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
