"""替身驗證收據與准用閘門（#561，老闆 2026-10-28 拍 A′）。

建模（:func:`aosr.physics.fem_reduced_build.build_reduced_model`）殘差達標或完整解預算用完就停；停在哪裡都還不能用，
建完必做留出驗證（:func:`aosr.physics.fem_reduced_check.validate_reduced`），兩把尺（精度契約登記簿那兩條）
都過才准用。這一支把驗證結果寫成 ``<名>.validation.json``，跟同名的 npz／manifest 放在一起：

- 收據對到那一份替身：manifest 整份摘要、``npz_sha256``、輸入雜湊、網格雜湊、物理身分從核過的 manifest 抄，
  模型內容摘要（``matrices_digest``）由載入的模型現算，不從呼叫端信；驗證報告帶的模型內容摘要必須等於它，
  別份替身的報告寫不成這份的收據。
- 驗證要整份做完才寫得成收據：留出至少一組、完整解次數＝組數×頻點數、耗時大於零、完整解聲壓有限非零；正無限大的誤差照記、判不過。
- 建模帳摘要（``full_solves`` 只算建模）與驗證另列（留出組數、``validation_full_solves``、``validation_seconds``）
  分兩格寫，不相加；建模預算 ``max_full_solves`` 不含驗證。
- 每座位逐頻、完整覆蓋帶、部分覆蓋帶的 dB 差，hex 一份（權威，閘門重判用這份）、十進位一份給人看。
- 兩把尺的名字與當次讀到的值只是抄錄；數字由呼叫端從登記簿讀進來，這裡不寫任何尺的數字。

:func:`load_validated_reduced` 是准用閘門：替身讀不進來、收據缺（驗證未完成不能當成通過）、讀不開、版本不對、
對不到這份替身、驗證區塊缺或次數對不上、狀態不是「通過」、``within_contract`` 不是 True、數字兩份不一致、
或拿收據抄的每座位數字用這次讀進來的尺重判不過，一律拋 :class:`ReducedModelNotValidated`。
閘門不看建模的停止原因：預算停止、殘差目標未達但收據通過照樣准用；殘差達標但收據不通過照樣拒用。

版本 2（#561 辛一審查 B1）：``reduced_model`` 區多記喇叭與座位座標（名字 → 三個 ``float.hex()``，從驗證報告抄，
報告是從完整模型的算子取的）。網格雜湊與物理身分都不含位置，同一間房把喇叭移 0.1 m 的方案拿舊替身會照樣過、
目標靜默算錯；呼叫端給了 ``expected_source_points``／``expected_receiver_points`` 就逐名逐座標字串比，
不同就拒用並點名哪一支喇叭或哪一個座位。版本 1 收據沒有座標：呼叫端沒給預期座標時照舊放行，
給了就一律拒（收據沒記座標，驗證未完成不能當成通過）。

版本 3（#1603，老闆 2026-12-03 拍板）：准用改看「分數誤差」與帶能量兩把尺，逐頻 dB 差只報不判。分數誤差是每一組留出材料
用替身聲壓與完整解聲壓各算一次搜尋目標的差（呼叫端算好傳進來，:mod:`aosr.gradient.holdout_score`），收據多一個 ``score``
區（每組一格、最大一格，hex 一份、十進位一份），尺記 ``band`` 與 ``score`` 兩把。閘門照收據的版本判：版本 3 用帶能量與分數
重判；版本 1、2（分數尺之前建的）照舊用逐頻與帶能量重判，舊替身照收。

版本 4（#1468）：``score.holdouts`` 每組記三態、差值、完整解／替身／合成聲壓探針的失效類別與略過原因。
略過與判不過的差值記正無限大，``score.max`` 只取未略過組（全略過記正無限大、判不過）。閘門從這些證據重判，
不信自報狀態；兩側與探針的失效集合必須相同、不能含低頻目標，且至少剩一組算得出。版本 1–3 沿用原判法。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard, cast

import numpy as np

from aosr.physics import fem_reduced_check
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_check import (
    HOLDOUT_STATUSES, PRESSURE_SCORE_CATEGORIES, HoldoutScore, HoldoutStatus, PointHex, ValidationReport,
    holdout_record_valid, scored_within_contract, seats_within_contract, within_reduced_contract,
)
from aosr.physics.fem_reduced_store import (
    _is_sha, computation_digest, fixed_digest, load_operators_stamp, load_reduced, manifest_path, matrices_digest, operators_path,
    publish_exclusive,
)

RECEIPT_FORMAT_VERSION = 2
# 帶分數誤差的收據（#1603）：准用看帶能量與分數兩把尺。
SCORED_RECEIPT_VERSION = 3
RECORD_RECEIPT_VERSION = 4
INDEPENDENT_RECEIPT_VERSION = 5
_READABLE_VERSIONS = (1, 2, 3, 4, 5)
_POINT_KINDS = (("source_points", "喇叭"), ("receiver_points", "座位"))
RECEIPT_STATUSES = ("通過", "不通過")
_PASSED = RECEIPT_STATUSES[0]
_UNFINISHED = "驗證未完成不能當成通過"


class ReducedModelNotValidated(ValueError):
    """准用閘門拒用：訊息說是哪一條。"""


@dataclass(frozen=True)
class Ruler:
    """一把尺：精度契約登記簿裡的名字，與這次從登記簿讀到的值（呼叫端讀好傳進來）。"""

    name: str
    value: float


@dataclass(frozen=True)
class HoldoutRulers:
    """留出驗證的尺：每座位逐頻最大 dB 差、完整覆蓋 1/3 八度帶的最大帶能量 dB 差、每組留出材料的分數誤差（#1603）。

    版本 3、4 收據准用看 ``band`` 與 ``score``；``frequency`` 留給分數尺之前的舊收據重判與沿用抽查。
    """

    frequency: Ruler
    band: Ruler
    score: Ruler | None = None
    score_basis: ScoreBasis | None = None


@dataclass(frozen=True)
class ScoreBasis:
    """分數誤差是在哪一個用途、哪一組六類權重、階段與類內設定、以及評分公式下算的（#1603 審查、#1841）。

    寫版本 3–5 收據要給；准用時給了就要跟收據記的逐位相同（用途字串、權重的 hex、目標設定指紋、評分閉包摘要），
    任一不同或新版預期對上缺少完整身分的舊收據都拒（分數要照現在的設定重驗）。
    """

    purpose: str
    category_weights: tuple[float, ...]
    objective_fingerprint: str | None = None
    formula_digest: str | None = None


def receipt_path(npz_path: Path) -> Path:
    return npz_path.with_name(npz_path.stem + ".validation.json")


def _model_identity(npz_path: Path, model: ReducedModel) -> dict[str, str]:
    """對到這份替身的六格：兩個雜湊從 manifest 原文抄（:func:`load_reduced` 剛核過），三格取它讀出的模型，
    模型內容摘要現算。"""
    document = json.loads(manifest_path(npz_path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("替身 manifest 格式不符")
    return {"manifest_sha256": str(document["manifest_sha256"]), "npz_sha256": str(document["npz_sha256"]),
            "input_hash": model.input_hash, "mesh_hash": model.mesh_hash,
            "physics_identity": model.physics_identity, "matrices_digest": matrices_digest(model.matrices)}


def _number(value: float) -> dict[str, float | str | None]:
    """hex 一份（逐位）、十進位一份給人看；非有限數十進位記 null，hex 照記（``nan``／``inf``）。"""
    return {"decimal": value if math.isfinite(value) else None, "hex": value.hex()}


def scored_report_within_contract(report: ValidationReport, scores: Sequence[float] | Sequence[HoldoutScore], *,
                                 band_db: float, score: float) -> bool:
    """新建收據與建模共用的判法：逐頻不比舊尺，但每座位必須有限，與准用閘門一致。

    帶與分數那一段呼叫當下才從模組取 ``scored_within_contract``：建模原本就直接叫那一支，考卷替換它時這裡照樣接得到。"""
    return (all(math.isfinite(value) for value in report.frequency_db_by_seat.values())
            and fem_reduced_check.scored_within_contract(report.band_db_by_seat, scores, band_db=band_db, score=score))


def _checked_report(report: ValidationReport, model: ReducedModel, seconds: float) -> None:
    """報告要對這份替身、而且整份做完；不然就不寫收據。"""
    if report.model_digest != matrices_digest(model.matrices):
        raise ValueError("驗證報告不是對這份替身做的（模型內容摘要不同）")
    if report.computation_digest != computation_digest(model):
        raise ValueError("驗證報告不是對這份替身的計算條件做的（頻率軸、空氣、喇叭／座位順序或出身不同）")
    seats = set(model.receiver_names)
    if set(report.frequency_db_by_seat) != seats or set(report.band_db_by_seat) != seats:
        raise ValueError("驗證報告的座位跟替身不同")
    if report.partial_band_db_by_seat and set(report.partial_band_db_by_seat) != seats:
        raise ValueError("驗證報告部分覆蓋帶的座位跟替身不同")
    shape = (len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
    if report.full_pressure.shape[1:] != shape or report.reduced_pressure.shape != report.full_pressure.shape:
        raise ValueError("驗證報告的頻點、喇叭或座位數跟替身不同")
    holdouts = report.full_pressure.shape[0]
    if holdouts < 1:
        raise ValueError(f"驗證報告沒有任何留出材料：{_UNFINISHED}")
    if report.full_solves != holdouts * len(model.frequencies_hz):
        raise ValueError(f"驗證報告的完整解次數不等於留出組數×頻點數，報告不是整份做完的：{_UNFINISHED}")
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"驗證耗時必須是大於零的有限數：{_UNFINISHED}")
    if not np.all(np.isfinite(report.full_pressure)) or np.any(report.full_pressure == 0):
        raise ValueError(f"完整解聲壓不是有限非零數：{_UNFINISHED}")
    values = (*report.frequency_db_by_seat.values(), *report.band_db_by_seat.values())
    if not all(math.isfinite(value) or value == math.inf for value in values):
        raise ValueError(f"驗證報告有座位的逐頻或帶數字不是有限數：{_UNFINISHED}")
    for points, names, label in ((report.source_points, model.source_names, "喇叭"),
                                 (report.receiver_points, model.receiver_names, "座位")):
        if set(points) != set(names) or not all(_is_point_hex(list(value)) for value in points.values()):
            raise ValueError(f"驗證報告的{label}座標跟替身的{label}不同或不是三個有限的 float.hex：{_UNFINISHED}")
    # 收據記的座標從報告抄；替身記了建模那份的座標就要逐名相同，舊位置建的替身拿不到新位置的收據（3c 2）。
    recorded = model.build_points()
    if recorded is not None:
        for built, reported, label in ((recorded[0], report.source_points, "喇叭"),
                                       (recorded[1], report.receiver_points, "座位")):
            for name in built:
                if tuple(reported[name]) != tuple(built[name]):
                    raise ValueError(f"驗證報告的{label} {name} 座標跟替身建模時的不同：替身是別的位置建的，"
                                     "不能發這個位置的收據")


def save_validation_receipt(npz_path: Path, report: ValidationReport, *, rulers: HoldoutRulers,
                            seconds: float, score_errors: Sequence[float] | None = None,
                            score_records: Sequence[HoldoutScore] | None = None) -> Path:
    """寫 ``<名>.validation.json``，回收據路徑；``seconds`` 是驗證（不含建模）的耗時。

    先 :func:`load_reduced` 核過那份替身，再核報告是對它做的、而且整份做完（見 :func:`_checked_report`）；
    收據已存在就報錯，不覆寫。給了 ``score_errors``（每組留出材料一格）就寫版本 3、准用看帶能量與分數（``rulers.score``
    要給）；新入口給 ``score_records`` 寫版本 5、核獨立留出與逐組略過證據；兩者都沒給照舊寫版本 2。
    """
    model = load_reduced(npz_path)
    _checked_report(report, model, seconds)
    flags = _checked_independence(model, report, required=score_records is not None)
    records = _checked_records(score_records, score_errors)
    scored = _checked_scores(report, rulers, tuple(row.error for row in records) if records is not None else score_errors)
    within = (within_reduced_contract(report, frequency_db=rulers.frequency.value, band_db=rulers.band.value)
              if scored is None else
              scored_report_within_contract(report, records if records is not None else scored[0],
                                     band_db=rulers.band.value, score=scored[1].value))
    within = within and (records is None or _independent_computable(flags, records))
    ledger = model.ledger
    seats = {
        name: {"frequency_db": _number(report.frequency_db_by_seat[name]),
               "band_db": _number(report.band_db_by_seat[name]),
               "partial_band_db": (_number(report.partial_band_db_by_seat[name])
                                   if report.partial_band_db_by_seat else None)}
        for name in model.receiver_names}
    document: dict[str, object] = {
        "format_version": (INDEPENDENT_RECEIPT_VERSION if records is not None else
                           RECEIPT_FORMAT_VERSION if scored is None else SCORED_RECEIPT_VERSION),
        "reduced_model": {
            **_model_identity(npz_path, model),
            "source_points": {name: list(report.source_points[name]) for name in model.source_names},
            "receiver_points": {name: list(report.receiver_points[name]) for name in model.receiver_names}},
        "build": {"full_solves": ledger.full_solves, "stop_reason": ledger.stop_reason, "rank": ledger.rank,
                  "seconds": dict(ledger.seconds), "max_full_solves": ledger.settings.max_full_solves,
                  "stop_residual": ledger.settings.stop_residual},
        "validation": {"holdout_sets": int(report.full_pressure.shape[0]),
                       "validation_full_solves": report.full_solves, "validation_seconds": seconds},
        "budget_note": "build.full_solves 與 max_full_solves 只算建模；留出驗證的完整解次數與耗時另列在 validation，不相加",
        "seats": seats,
        "rulers": {key: {"name": ruler.name, "value": _number(ruler.value)}
                   for key, ruler in (("frequency", rulers.frequency), ("band", rulers.band)) if scored is None or key == "band"},
        "within_contract": within,
        "status": _PASSED if within else RECEIPT_STATUSES[1],
    }
    if scored is not None:
        errors, score_ruler = scored
        cast(dict[str, object], document["rulers"])["score"] = {"name": score_ruler.name, "value": _number(score_ruler.value)}
        basis = cast(ScoreBasis, rulers.score_basis)
        document["score"] = _score_document(errors, basis, records)
    if records is not None:
        _add_independence(document, report, flags)
    text = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    target = receipt_path(npz_path)
    publish_exclusive(target, text.encode("utf-8"))  # 寫到一半中斷不留半份收據（3c 6）
    return target


def _checked_independence(model: ReducedModel, report: ValidationReport, *, required: bool) -> tuple[bool, ...]:
    """新模型任何版本都不能全拿訓練組驗自己；產品 v5 另要求模型記得訓練組身分。"""
    training = model.training_group_digests
    if training is None:
        if required:
            raise ValueError("替身沒記訓練組身分，不能寫 v5 留出收據")
        return ()
    digests = report.holdout_group_digests
    if len(digests) != report.full_pressure.shape[0] or not all(_is_sha(value) for value in digests):
        raise ValueError("驗證報告的留出組身分缺、格式不符或組數對不上")
    flags = tuple(value in training for value in digests)
    if all(flags):
        raise ValueError("留出全是訓練組，沒有獨立留出，不能寫准用收據")
    return flags


def _independent_computable(flags: Sequence[bool], records: Sequence[HoldoutScore]) -> bool:
    return any(not trained and row.status == "算得出" for trained, row in zip(flags, records, strict=True))


def _independent_group_count(digests: Sequence[str], flags: Sequence[bool]) -> int:
    """獨立留出只數不同身分；逐列驗證與完整解組數仍保留原義。"""
    return len({digest for digest, trained in zip(digests, flags, strict=True) if not trained})


def _add_independence(document: dict[str, object], report: ValidationReport, flags: tuple[bool, ...]) -> None:
    """只有 v5 多記逐組身分、訓練旗標及獨立組數；總驗證組數與解次數維持原義。"""
    _section(document, "validation")["independent_holdouts"] = _independent_group_count(report.holdout_group_digests, flags)
    rows = cast(list[dict[str, object]], _section(document, "score")["holdouts"])
    for row, digest, trained in zip(rows, report.holdout_group_digests, flags, strict=True):
        row.update(group_sha256=digest, in_training=trained)


def _checked_records(records: Sequence[HoldoutScore] | None,
                     errors: Sequence[float] | None) -> tuple[HoldoutScore, ...] | None:
    if records is None:
        return None
    if errors is not None:
        raise ValueError("分數誤差與逐組紀錄只能給一種，避免兩份證據對不上")
    if any(not holdout_record_valid(row) for row in records):
        raise ValueError("留出分數紀錄的狀態、差值或失效證據對不上")
    return tuple(records)


def _score_document(errors: tuple[float, ...], basis: ScoreBasis,
                    records: tuple[HoldoutScore, ...] | None) -> dict[str, object]:
    basis_document: dict[str, object] = {
        "purpose": basis.purpose,
        "category_weights": [_number(value) for value in basis.category_weights],
    }
    if basis.objective_fingerprint is not None:
        basis_document["objective_fingerprint"] = basis.objective_fingerprint
    if basis.formula_digest is not None:
        basis_document["formula_digest"] = basis.formula_digest
    document: dict[str, object] = {"basis": basis_document}
    if records is None:
        document.update(holdout_errors=[_number(value) for value in errors], max=_number(max(errors)))
        return document
    document["holdouts"] = [{"status": row.status, "error": _number(row.error),
        "full_failed_categories": list(row.full_failed_categories), "reduced_failed_categories": list(row.reduced_failed_categories),
        "probe_failed_categories": None if row.probe_failed_categories is None else list(row.probe_failed_categories),
        "skip_reason": row.skip_reason} for row in records]
    document["max"] = _number(max((row.error for row in records if row.status != "略過"), default=math.inf))
    return document


def _checked_scores(report: ValidationReport, rulers: HoldoutRulers,
                    score_errors: Sequence[float] | None) -> tuple[tuple[float, ...], Ruler] | None:
    """分數誤差要每組留出材料一格、非負（非有限數照記、判不過），而且有分數尺；沒給是 None（寫版本 2）。"""
    if score_errors is None:
        return None
    if rulers.score is None:
        raise ValueError("給了分數誤差卻沒給分數尺，收據判不了")
    if rulers.score_basis is None:
        raise ValueError("給了分數誤差卻沒說是哪個用途、哪組權重算的（score_basis），收據判不了")
    errors = tuple(float(value) for value in score_errors)
    if len(errors) != report.full_pressure.shape[0]:
        raise ValueError(f"分數誤差有 {len(errors)} 格，留出材料有 {report.full_pressure.shape[0]} 組：{_UNFINISHED}")
    if any(value < 0.0 or math.copysign(1.0, value) < 0.0 for value in errors):
        raise ValueError("分數誤差是兩個分數相減的絕對值，不會是負的")
    return errors, rulers.score


def _section(document: Mapping[str, object], key: str) -> dict[str, object]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ReducedModelNotValidated(f"驗證收據的 {key} 格式不符")
    return value


def _read_receipt(npz_path: Path) -> dict[str, object]:
    path = receipt_path(npz_path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReducedModelNotValidated(f"替身沒有驗證收據 {path}：{_UNFINISHED}，拒用") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReducedModelNotValidated(f"驗證收據讀不開：{path}") from exc
    if not isinstance(document, dict):
        raise ReducedModelNotValidated(f"驗證收據讀不開：{path}")
    version = document.get("format_version")
    if type(version) is not int or version not in _READABLE_VERSIONS:
        raise ReducedModelNotValidated("驗證收據格式版本不符")
    return document


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_point_hex(value: object) -> bool:
    """三個字串、每個都是正規化的有限 ``float.hex()``。"""
    if not isinstance(value, list) or len(value) != len(("x", "y", "z")):
        return False
    for item in value:
        if not isinstance(item, str):
            return False
        try:
            number = float.fromhex(item)
        except (ValueError, OverflowError):
            return False
        if not math.isfinite(number) or number.hex() != item:
            return False
    return True


def _check_points(document: Mapping[str, object], model: ReducedModel,
                  expected: Mapping[str, Mapping[str, PointHex] | None]) -> None:
    """版本 2 收據的座標要齊、格式要對；呼叫端給了預期座標就逐名逐座標比（版本 1 收據沒有座標，給了預期就拒）。"""
    recorded = _section(document, "reduced_model")
    if document.get("format_version") == 1:
        if any(value is not None for value in expected.values()):
            raise ReducedModelNotValidated(f"驗證收據是版本 1，收據沒記座標，{_UNFINISHED}（這次要核喇叭與座位座標），拒用")
        return
    for key, label in _POINT_KINDS:
        points = recorded.get(key)
        names = model.source_names if key == "source_points" else model.receiver_names
        if (not isinstance(points, dict) or set(points) != set(names)
                or not all(_is_point_hex(value) for value in points.values())):
            raise ReducedModelNotValidated(f"驗證收據的{label}座標缺、名字跟替身不同或不是 float.hex，拒用")
        wanted = expected[key]
        if wanted is None:
            continue
        if set(wanted) != set(points):
            raise ReducedModelNotValidated(
                f"這次方案的{label} {sorted(wanted)} 跟驗證收據記的 {sorted(points)} 不同，拒用")
        for name in names:
            if points[name] != list(wanted[name]):
                raise ReducedModelNotValidated(
                    f"{label} {name} 的座標跟驗證收據記的不同（收據 {points[name]}、這次方案 {list(wanted[name])}）："
                    "替身是別的位置建的，拒用")


def _check_validation(document: Mapping[str, object], model: ReducedModel) -> None:
    """驗證區塊要在、而且是整份做完的：組數 ≥ 1、完整解次數＝組數×這份替身的頻點數、耗時 > 0。"""
    validation = document.get("validation")
    if not isinstance(validation, dict):
        raise ReducedModelNotValidated(f"驗證收據沒有驗證區塊：{_UNFINISHED}，拒用")
    sets, solves, seconds = (validation.get(key) for key in (
        "holdout_sets", "validation_full_solves", "validation_seconds"))
    if not _is_int(sets) or sets < 1:
        raise ReducedModelNotValidated(f"驗證收據的留出組數不是正整數：{_UNFINISHED}，拒用")
    if not _is_int(solves) or solves != sets * len(model.frequencies_hz):
        raise ReducedModelNotValidated(f"驗證收據的完整解次數不等於留出組數×頻點數：{_UNFINISHED}，拒用")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0.0 < seconds < math.inf:
        raise ReducedModelNotValidated(f"驗證收據的驗證耗時不是大於零的有限數：{_UNFINISHED}，拒用")


def _hex_value(name: str, field: str, number: object) -> float:
    """hex 是權威；十進位那份必須等於 hex 還原的值（非有限數十進位記 null），不一致就拒。"""
    if not isinstance(number, dict) or not isinstance(number.get("hex"), str):
        raise ReducedModelNotValidated(f"驗證收據{name}的 {field} 格式不符")
    try:
        value = float.fromhex(str(number["hex"]))
    except (ValueError, OverflowError) as exc:  # 超大指數是 OverflowError，一樣是不合法的 hex
        raise ReducedModelNotValidated(f"驗證收據{name}的 {field} hex 不合法") from exc
    decimal = number.get("decimal")
    expected = value if math.isfinite(value) else None
    if type(decimal) is not type(expected) or decimal != expected:
        raise ReducedModelNotValidated(f"驗證收據{name}的 {field} 收據數字兩份不一致（hex 與十進位）")
    return value


def _seat_values(document: Mapping[str, object], model: ReducedModel, field: str) -> dict[str, float]:
    """收據抄的每座位數字，取 hex 那一份還原成 float；座位要跟替身一樣。"""
    seats = _section(document, "seats")
    if set(seats) != set(model.receiver_names):
        raise ReducedModelNotValidated("驗證收據的座位跟替身不同")
    values: dict[str, float] = {}
    for name, entry in seats.items():
        number = entry.get(field) if isinstance(entry, dict) else None
        if field == "partial_band_db" and number is None:
            continue
        values[name] = _hex_value(f"座位 {name} ", field, number)
    return values


def _score_values(document: Mapping[str, object]) -> tuple[float, ...]:
    """版本 3 收據的分數誤差：每組一格、組數等於驗證區塊的留出組數、最大那一格等於每組的最大值（都取 hex 那一份）。"""
    score = _section(document, "score")
    entries = score.get("holdout_errors")
    if not isinstance(entries, list) or not entries:
        raise ReducedModelNotValidated(f"驗證收據沒有每組留出材料的分數誤差：{_UNFINISHED}，拒用")
    values = tuple(_hex_value(f"留出第 {index + 1} 組", "score", entry) for index, entry in enumerate(entries))
    if len(values) != _section(document, "validation").get("holdout_sets"):
        raise ReducedModelNotValidated(f"驗證收據的分數誤差組數不等於留出組數：{_UNFINISHED}，拒用")
    if any(value < 0.0 or math.copysign(1.0, value) < 0.0 for value in values):
        raise ReducedModelNotValidated("驗證收據的分數誤差有負的（兩個分數相減的絕對值不會是負的），拒用")
    largest = _hex_value("全部留出材料", "score.max", score.get("max"))
    if largest.hex() != max(values).hex():
        raise ReducedModelNotValidated("驗證收據記的最大分數誤差不是每組分數誤差的最大值，拒用")
    return values


def _failed_categories(entry: Mapping[str, object], field: str) -> tuple[str, ...]:
    value = entry.get(field)
    if (not isinstance(value, list) or not all(isinstance(item, str) for item in value)
            or len(set(value)) != len(value) or not set(value) <= set(PRESSURE_SCORE_CATEGORIES)):
        raise ReducedModelNotValidated(f"驗證收據的失效類別 {field} 缺或格式不符，拒用")
    return tuple(value)


def _score_record(entry: object, index: int) -> HoldoutScore:
    if not isinstance(entry, dict) or entry.get("status") not in HOLDOUT_STATUSES:
        raise ReducedModelNotValidated("驗證收據的留出組狀態不在封閉集合，拒用")
    full = _failed_categories(entry, "full_failed_categories")
    reduced = _failed_categories(entry, "reduced_failed_categories")
    if "probe_failed_categories" not in entry or (entry["status"] == "略過" and entry["probe_failed_categories"] is None):
        raise ReducedModelNotValidated("驗證收據的略過證據缺探針結果，拒用")
    probe = None if entry["probe_failed_categories"] is None else _failed_categories(entry, "probe_failed_categories")
    reason = entry.get("skip_reason")
    if "skip_reason" not in entry or (reason is not None and not isinstance(reason, str)):
        raise ReducedModelNotValidated("驗證收據的略過原因缺或格式不符，拒用")
    return HoldoutScore(cast(HoldoutStatus, entry["status"]), _hex_value(f"留出第 {index + 1} 組", "score", entry.get("error")),
                        full, reduced, probe, reason)


def _score_records(document: Mapping[str, object]) -> tuple[HoldoutScore, ...]:
    """版本 4 的三態與證據逐組還原；不採信狀態，交給共用判法從證據重判。"""
    score = _section(document, "score")
    entries = score.get("holdouts")
    if not isinstance(entries, list) or not entries:
        raise ReducedModelNotValidated(f"驗證收據沒有每組留出材料的分數紀錄：{_UNFINISHED}，拒用")
    records = tuple(_score_record(entry, index) for index, entry in enumerate(entries))
    if len(records) != _section(document, "validation").get("holdout_sets"):
        raise ReducedModelNotValidated("驗證收據的分數紀錄組數不等於留出組數，拒用")
    largest = max((row.error for row in records if row.status != "略過"), default=math.inf)
    if _hex_value("全部留出材料", "score.max", score.get("max")).hex() != largest.hex():
        raise ReducedModelNotValidated("驗證收據記的最大分數誤差不是未略過組的最大值，拒用")
    return records


def _check_basis(document: Mapping[str, object], expected: ScoreBasis | None) -> None:
    """版本 3–5 收據記的用途、六類權重、目標設定指紋與評分公式摘要；這次給了預期就逐位比（權重比 hex），不同或缺就拒。"""
    basis = _section(document, "score").get("basis")
    weights = basis.get("category_weights") if isinstance(basis, dict) else None
    if not isinstance(basis, dict) or not isinstance(basis.get("purpose"), str) or not isinstance(weights, list) or not weights:
        raise ReducedModelNotValidated("驗證收據沒記分數是哪個用途、哪組權重算的，拒用")
    recorded_objective = basis.get("objective_fingerprint")
    recorded_formula = basis.get("formula_digest")
    if recorded_objective is not None and (not isinstance(recorded_objective, str) or not recorded_objective):
        raise ReducedModelNotValidated("驗證收據記的目標設定指紋格式不符，拒用")
    if recorded_formula is not None and (not isinstance(recorded_formula, str) or not recorded_formula):
        raise ReducedModelNotValidated("驗證收據記的評分公式摘要格式不符，拒用")
    recorded = (basis["purpose"], tuple(_hex_value(f"第 {i + 1} 類", "category_weights", w).hex() for i, w in enumerate(weights)))
    if expected is not None and recorded != (expected.purpose, tuple(value.hex() for value in expected.category_weights)):
        raise ReducedModelNotValidated(f"驗證收據的分數是用途「{recorded[0]}」那組權重算的，跟這次的用途「{expected.purpose}」"
                                       "或現在的權重不同，分數不算數，要照這次的用途重建（重驗）替身，拒用")
    if expected is not None and expected.objective_fingerprint is not None and recorded_objective != expected.objective_fingerprint:
        raise ReducedModelNotValidated("驗證收據記的目標與類內評分設定跟現在不同（或缺少目標設定指紋），分數不算數，要照現在的設定重驗替身，拒用")
    if expected is not None and expected.formula_digest is not None and recorded_formula != expected.formula_digest:
        raise ReducedModelNotValidated("驗證收據記的評分公式摘要跟現在不同（或缺少評分公式摘要），分數不算數，要照現在的程式重驗替身，拒用")


def _check_v5_verdict(document: Mapping[str, object], model: ReducedModel, rulers: HoldoutRulers) -> None:
    """照 v4 核全部組的分數與帶能量，再由 manifest 重算身分旗標與獨立而可算的組。"""
    _check_verdict(dict(document, format_version=RECORD_RECEIPT_VERSION), model, rulers)
    training = model.training_group_digests
    if training is None:
        raise ReducedModelNotValidated("v5 留出收據的替身沒有訓練組身分，拒用")
    rows = cast(list[dict[str, object]], _section(document, "score")["holdouts"])
    flags: list[bool] = []
    digests: list[str] = []
    for row in rows:
        digest, recorded = row.get("group_sha256"), row.get("in_training")
        if not isinstance(digest, str) or not _is_sha(digest) or type(recorded) is not bool:
            raise ReducedModelNotValidated("留出組身分或訓練旗標缺、格式不符，拒用")
        trained = digest in training
        if recorded != trained:
            raise ReducedModelNotValidated("留出組的訓練旗標跟 manifest 重算結果不同，拒用")
        flags.append(trained)
        digests.append(digest)
    independent = _section(document, "validation").get("independent_holdouts")
    if not _is_int(independent) or independent != _independent_group_count(digests, flags):
        raise ReducedModelNotValidated("獨立留出組數跟 manifest 重算結果不同，拒用")
    if not _independent_computable(flags, _score_records(document)):
        raise ReducedModelNotValidated("沒有獨立而且算得出的留出組，拒用")


def _check_verdict(document: Mapping[str, object], model: ReducedModel, rulers: HoldoutRulers) -> None:
    if document.get("format_version") == INDEPENDENT_RECEIPT_VERSION:
        _check_v5_verdict(document, model, rulers)
        return
    status = document.get("status")
    if status not in RECEIPT_STATUSES:
        raise ReducedModelNotValidated(f"驗證收據狀態「{status}」不在封閉集合 {RECEIPT_STATUSES}，拒用")
    if status != _PASSED:
        raise ReducedModelNotValidated(f"驗證收據狀態是「{status}」，拒用")
    if document.get("within_contract") is not True:
        raise ReducedModelNotValidated("驗證收據的 within_contract 不是 True，拒用")
    scored = document.get("format_version") in (SCORED_RECEIPT_VERSION, RECORD_RECEIPT_VERSION)
    if scored and rulers.score is None:
        raise ReducedModelNotValidated("驗證收據看分數誤差，這次沒有讀進分數尺，判不了，拒用")
    recorded = _section(document, "rulers")
    wanted = (("band", rulers.band), ("score", rulers.score)) if scored else (("frequency", rulers.frequency), ("band", rulers.band))
    for key, ruler in wanted:
        entry = recorded.get(key)
        if ruler is None or not isinstance(entry, dict) or entry.get("name") != ruler.name:
            raise ReducedModelNotValidated(f"驗證收據記的尺名跟這次的 {key} 尺不同，拒用")
    _seat_values(document, model, "partial_band_db")  # 只報不判，但兩份數字一樣要一致
    if scored:
        frequency = _seat_values(document, model, "frequency_db")  # 只報不判，但兩份數字一樣要一致
        assert rulers.score is not None
        _check_basis(document, rulers.score_basis)
        scores = (_score_records(document) if document.get("format_version") == RECORD_RECEIPT_VERSION
                  else _score_values(document))
        if not all(math.isfinite(value) for value in frequency.values()) or not scored_within_contract(
                _seat_values(document, model, "band_db"), scores,
                band_db=rulers.band.value, score=rulers.score.value):
            raise ReducedModelNotValidated("收據抄的帶能量與分數誤差用這次讀進來的尺重判不過（尺改緊了，舊收據不算），拒用")
        return
    if not seats_within_contract(
            _seat_values(document, model, "frequency_db"), _seat_values(document, model, "band_db"),
            frequency_db=rulers.frequency.value, band_db=rulers.band.value):
        raise ReducedModelNotValidated("收據抄的每座位數字用這次讀進來的尺重判不過（尺改緊了，舊收據不算），拒用")


def load_validated_reduced(npz_path: Path, *, rulers: HoldoutRulers, expected_mesh_hash: str | None = None,
                           expected_physics_identity: str | None = None,
                           current_operators_digest: str | None = None,
                           expected_source_points: Mapping[str, PointHex] | None = None,
                           expected_receiver_points: Mapping[str, PointHex] | None = None) -> ReducedModel:
    """准用閘門：:func:`load_reduced` 核完替身，再核驗證收據；任何一條不過都拋 :class:`ReducedModelNotValidated`
    （替身本身讀不進來也包成它，原錯誤留在 ``__cause__``）。給了預期的喇叭或座位座標（名字 → 三個 ``float.hex()``）
    就跟收據記的逐名逐座標比；版本 1 收據沒有座標，給了預期一律拒。給了完整模型指紋就一定要給物理身分（3c 第二輪新-3：
    沒給身分時指紋比對整段跳過、照樣放行）；同身分不讀指紋小檔是刻意的（沒換身分就不是沿用）。"""
    if current_operators_digest is not None and expected_physics_identity is None:
        raise ReducedModelNotValidated("給了完整模型指紋卻沒給這一次的物理身分：判不了是不是跨身分沿用，拒用")
    try:
        model = load_reduced(npz_path, expected_mesh_hash=expected_mesh_hash,
                             expected_physics_identity=expected_physics_identity if current_operators_digest is None else None)
        if (current_operators_digest is not None and expected_physics_identity is not None
                and model.physics_identity != expected_physics_identity):
            if not operators_path(npz_path).exists():
                raise ValueError("替身物理身分不同、沒有指紋小檔，要重建")
            stamp = load_operators_stamp(npz_path)
            if stamp["operators_digest"] != current_operators_digest:
                raise ValueError("身分不同、完整模型指紋不同，完整模型真的變了、要重建")
            # 舊程式寫指紋時沒核斜牆材質（#1462 回頭審）：有斜牆的替身，指紋小檔要記著跟替身本身相同的斜牆材質。
            if stamp.get("fixed_sha256") != (fixed_digest(model) if model.fixed_layers else None):
                raise ValueError("指紋小檔記的斜牆（固定圖層）材質跟替身的不同或沒記，不能靠指紋沿用、要重建")
        identity = _model_identity(npz_path, model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ReducedModelNotValidated(f"替身讀不進來或對不上，拒用：{exc}") from exc
    document = _read_receipt(npz_path)
    recorded = _section(document, "reduced_model")
    for field, value in identity.items():
        if recorded.get(field) != value:
            raise ReducedModelNotValidated(f"驗證收據對不到這份替身：{field} 不同（替身換過或收據是別份的），拒用")
    _check_points(document, model, {"source_points": expected_source_points,
                                    "receiver_points": expected_receiver_points})
    _check_validation(document, model)
    _check_verdict(document, model, rulers)
    return model


def receipt_frequency_db(npz_path: Path) -> float:
    """收據記的每座位逐頻最大 dB 差的最大值（hex 那一份）。替身沿用抽查拿它當底：分數尺之後逐頻只報不判，
    建的時候驗過多大，抽查不該比它還嚴。只在准用閘門核過之後叫；讀不懂就拋 :class:`ReducedModelNotValidated`。"""
    seats = _section(_read_receipt(npz_path), "seats")
    values = [_hex_value(f"座位 {name} ", "frequency_db", entry.get("frequency_db") if isinstance(entry, dict) else None)
              for name, entry in seats.items()]
    if not values:
        raise ReducedModelNotValidated("驗證收據沒有任何座位的逐頻差")
    return max(values)
