"""替身驗證收據與准用閘門（#561，老闆 2026-10-28 拍 A′）：建完必做留出驗證、兩把尺都過才准用。

沿用 ``test_fem_reduced`` 的小房間替身與留出材料（``HOLDOUT``）；尺一律從精度契約登記簿讀，收據只抄錄。
閘門只看收據不看建模停止原因：預算停止、殘差目標未達但收據通過照樣准用；殘差達標但收據不通過照樣拒用。
修補一（獨立審查三條）：別份替身的報告寫不成收據、沒做完的驗證寫不成也過不了閘門、到預算之前先量殘差。
收據版本 2（#561 辛一審查 B1）：記喇叭與座位座標，閘門拿呼叫端給的預期座標逐名逐座標比；版本 1 收據給了預期一律拒。
#983（顧問 #967）：報告帶驗證當下的計算條件指紋，矩陣相同但密度、聲速或同點數頻率軸不同的替身寫不成收據。
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.geometry.shoebox import Point
from aosr.physics.fem_reduced import FullOperators, ReducedModel, even_indices
from aosr.physics.fem_reduced_build import build_reduced_model
from aosr.physics.fem_reduced_check import PointHex, ValidationReport, points_hex, validate_reduced
from aosr.physics.fem_reduced_receipt import (
    RECEIPT_FORMAT_VERSION, HoldoutRulers, ReducedModelNotValidated, Ruler, load_validated_reduced, receipt_path,
    save_validation_receipt,
)
from aosr.physics.fem_reduced_store import (
    computation_digest, load_reduced, manifest_path, matrices_digest, save_reduced,
)
from tests.engine._precision_contracts import contract_value
# holdout_report、model、operators 是借來的 module 範圍 fixture：holdout_report 與 operators 本檔各建一次；model 整場只建一次、
# 經存檔共用，本檔讀回自己的一份（`_fem_reduced_cache.shared_model`）。
from tests.engine.test_fem_reduced import (
    AXIS, HOLDOUT, SEATS, TRAINING, _settings, holdout_report, model, operators,
)

FREQUENCY_NAME = "fem_reduced_holdout_frequency_db"
BAND_NAME = "fem_reduced_holdout_band_db"
RULERS = HoldoutRulers(frequency=Ruler(FREQUENCY_NAME, contract_value(FREQUENCY_NAME)),
                       band=Ruler(BAND_NAME, contract_value(BAND_NAME)))
BUDGET_STOP = "預算停止、殘差目標未達"
RESIDUAL_STOP = "抽到的候選殘差都在停止值內"
UNFINISHED = "驗證未完成不能當成通過"
VALIDATION_SECONDS = 7.25
IDENTITY = ("manifest_sha256", "npz_sha256", "input_hash", "mesh_hash", "physics_identity")
ARRAYS = ("stiffness", "mass", "boundary", "sources", "receivers")
FIRST_SEAT = next(iter(SEATS))


def _saved(model: ReducedModel, report: ValidationReport, path: Path, rulers: HoldoutRulers = RULERS) -> Path:
    save_reduced(model, path)
    return save_validation_receipt(path, report, rulers=rulers, seconds=VALIDATION_SECONDS)


def _edit(path: Path, change: Callable[[dict[str, object]], object]) -> None:
    receipt = receipt_path(path)
    document = json.loads(receipt.read_text(encoding="utf-8"))
    change(document)
    receipt.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _same_matrices(left: ReducedModel, right: ReducedModel) -> bool:
    return all(getattr(left.matrices, name).dtype == getattr(right.matrices, name).dtype
               and getattr(left.matrices, name).tobytes() == getattr(right.matrices, name).tobytes()
               for name in ARRAYS)


def _sources(operators: FullOperators) -> dict[str, PointHex]:
    return points_hex(operators.source_points)


def _receivers(operators: FullOperators) -> dict[str, PointHex]:
    return points_hex({name: operators.receiver_points[name] for name in SEATS})


def test_receipt_roundtrip_bitwise_and_solve_counts_apart(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path) -> None:
    """抓收據掉位、身分從呼叫端抄、建模與驗證次數混成一格：每座位 hex 逐位等於報告，六格身分等於 manifest 與模型，
    喇叭與座位座標逐字等於完整模型算子的 float.hex。"""
    path = tmp_path / "rom.npz"
    receipt = _saved(model, holdout_report, path)
    assert receipt == receipt_path(path)
    document = json.loads(receipt.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    assert holdout_report.model_digest == matrices_digest(model.matrices)
    assert document["format_version"] == RECEIPT_FORMAT_VERSION
    assert document["reduced_model"] == {
        **{field: manifest[field] for field in IDENTITY}, "matrices_digest": holdout_report.model_digest,
        "source_points": {name: list(point) for name, point in _sources(operators).items()},
        "receiver_points": {name: list(point) for name, point in _receivers(operators).items()}}
    for name in SEATS:
        seat = document["seats"][name]
        for field, values in (("frequency_db", holdout_report.frequency_db_by_seat),
                              ("band_db", holdout_report.band_db_by_seat),
                              ("partial_band_db", holdout_report.partial_band_db_by_seat)):
            assert seat[field]["hex"] == values[name].hex()
            assert seat[field]["decimal"] == values[name]
    build, validation = document["build"], document["validation"]
    assert build["full_solves"] == model.ledger.full_solves
    assert build["stop_reason"] == model.ledger.stop_reason == RESIDUAL_STOP
    assert build["max_full_solves"] == model.ledger.settings.max_full_solves
    assert validation["validation_full_solves"] == holdout_report.full_solves == len(HOLDOUT) * len(AXIS)
    assert validation["holdout_sets"] == len(HOLDOUT)
    assert validation["validation_seconds"] == VALIDATION_SECONDS
    assert holdout_report.full_solves > 0  # 兩格若被加在一起，建模那一格就會多出這麼多
    assert "validation_full_solves" not in build and "full_solves" not in validation
    assert document["rulers"]["frequency"] == {
        "name": FREQUENCY_NAME, "value": {"decimal": RULERS.frequency.value, "hex": RULERS.frequency.value.hex()}}
    assert document["rulers"]["band"]["name"] == BAND_NAME
    assert document["within_contract"] is True and document["status"] == "通過"
    with pytest.raises(FileExistsError):
        save_validation_receipt(path, holdout_report, rulers=RULERS, seconds=VALIDATION_SECONDS)


def test_report_from_other_model_cannot_write_receipt(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """審查 B1 原樣重現：座位取值列乘 100（聲壓多 40 dB）另存一份，拿原替身的合格報告替它寫收據要被拒。"""
    other = dataclasses.replace(model, matrices=dataclasses.replace(
        model.matrices, receivers=model.matrices.receivers * 100))
    path = tmp_path / "other.npz"
    save_reduced(other, path)
    with pytest.raises(ValueError, match="驗證報告不是對這份替身做的"):
        save_validation_receipt(path, holdout_report, rulers=RULERS, seconds=VALIDATION_SECONDS)
    assert not receipt_path(path).exists()


def test_zero_reduced_pressure_writes_a_failed_receipt(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """3c 9：完整解做齊、替身一個座位全為零；帶能量無限大是判不過，不能說沒驗完。"""
    import numpy as np

    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    full, reduced = holdout_report.full_pressure.copy(), holdout_report.reduced_pressure.copy()
    full[..., 0], reduced[..., 0] = 1.0, 0.0
    assert np.all(full[..., 0] != 0) and np.all(reduced[..., 0] == 0)
    report = dataclasses.replace(holdout_report, full_pressure=full, reduced_pressure=reduced,
        frequency_db_by_seat={**holdout_report.frequency_db_by_seat, FIRST_SEAT: math.inf},
        band_db_by_seat={**holdout_report.band_db_by_seat, FIRST_SEAT: math.inf})
    records = [HoldoutScore("判不過", math.inf, (), ("low_frequency_response",), None, None)] * len(HOLDOUT)
    path = tmp_path / "zero-pressure.npz"
    save_reduced(model, path)
    written = save_validation_receipt(path, report, rulers=scored_rulers, seconds=VALIDATION_SECONDS, score_records=records)
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["status"] == "不通過" and document["within_contract"] is False
    assert document["seats"][FIRST_SEAT]["band_db"] == {"decimal": None, "hex": "inf"}
    with pytest.raises(ReducedModelNotValidated, match="不通過"):
        load_validated_reduced(path, rulers=scored_rulers)


def test_zero_pressure_build_publishes_not_validated_result(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """3c 9：驗證判不過後，真的寫網頁讀的 result.json；無限大顯示為不可估，不讓結果模型拋例外。"""
    import argparse
    from types import SimpleNamespace

    from aosr.gradient import run, surrogate_build as build
    from aosr.gradient.surrogate_files import EXIT_NOT_USABLE, RESULT_FILE
    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    report = dataclasses.replace(holdout_report,
        frequency_db_by_seat={**holdout_report.frequency_db_by_seat, FIRST_SEAT: math.inf},
        band_db_by_seat={**holdout_report.band_db_by_seat, FIRST_SEAT: math.inf})
    records = (HoldoutScore("判不過", math.inf, (), ("low_frequency_response",), None, None),) * len(HOLDOUT)
    job = SimpleNamespace(stage=tmp_path, work=tmp_path, scheme=SimpleNamespace(purpose="music_stereo"),
        progress=SimpleNamespace(phase=lambda *args, **kwargs: None), device="cpu", device_reason="考卷")
    prepared = SimpleNamespace(operators=operators, axis=AXIS, holdout=HOLDOUT)
    monkeypatch.setattr(build, "_identity_before_loading", lambda: None)
    monkeypatch.setattr(build, "_open", lambda *args: job)
    monkeypatch.setattr(build, "_prepare", lambda *args: prepared)
    monkeypatch.setattr(build, "_built", lambda *args: (model, None))
    monkeypatch.setattr(build, "_validate", lambda *args: (report, VALIDATION_SECONDS, records, False))
    monkeypatch.setattr(run, "holdout_rulers", lambda purpose: scored_rulers)
    assert build.build(argparse.Namespace(capabilities=tmp_path / "capabilities.toml")) == EXIT_NOT_USABLE
    document = json.loads((tmp_path / RESULT_FILE).read_text(encoding="utf-8"))
    assert document["verdict"] == "not_validated" and document["within_contract"] is False
    assert document["frequency_db_by_seat"][FIRST_SEAT] is None
    assert document["band_db_by_seat"][FIRST_SEAT] is None


def _denser_air(model: ReducedModel) -> ReducedModel:
    return dataclasses.replace(model, density_kg_m3=model.density_kg_m3 * 13.0 / 12.0)


def _slower_sound(model: ReducedModel) -> ReducedModel:
    return dataclasses.replace(model, sound_speed_m_s=model.sound_speed_m_s - 3.0)


def _shifted_axis(model: ReducedModel) -> ReducedModel:
    return dataclasses.replace(model, frequencies_hz=tuple(value * 1.01 for value in model.frequencies_hz))


CONDITION_CHANGES = (_denser_air, _slower_sound, _shifted_axis)
CONDITION_IDS = ("density", "sound_speed", "frequency_axis")


@pytest.mark.parametrize("change", CONDITION_CHANGES, ids=CONDITION_IDS)
def test_report_from_other_conditions_cannot_write_receipt(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path,
        change: Callable[[ReducedModel], ReducedModel]) -> None:
    """#983（顧問 #967）原樣重現：矩陣不變，只改密度、只改聲速、或換成點數相同但值不同的頻率軸另存一份，
    拿原替身的合格報告替它寫收據要被拒，收據不准出現（寫出來就是新檔雜湊配舊條件的誤差數字）。"""
    other = change(model)  # 小矩陣原封不動、頻點數不變：舊的模型內容摘要與形狀檢查都攔不到
    path = tmp_path / "other.npz"
    save_reduced(other, path)
    with pytest.raises(ValueError, match="計算條件"):
        save_validation_receipt(path, holdout_report, rulers=RULERS, seconds=VALIDATION_SECONDS)
    assert not receipt_path(path).exists()


def test_report_carries_computation_digest_of_validated_model(
        model: ReducedModel, holdout_report: ValidationReport) -> None:
    """抓報告沒帶或帶錯計算條件指紋：validate_reduced 回來的那一格等於被驗模型現算的指紋；只改密度、聲速、
    或同點數的頻率軸，指紋各自跟原模型不同（純函式，不解）。"""
    original = computation_digest(model)
    assert holdout_report.computation_digest == original
    for change in CONDITION_CHANGES:
        assert computation_digest(change(model)) != original, change.__name__


def _empty(report: ValidationReport) -> tuple[ValidationReport, float]:
    """審查 B2 原樣重現：零組留出、零次完整解、零秒。"""
    return dataclasses.replace(report, full_pressure=report.full_pressure[:0],
                               reduced_pressure=report.reduced_pressure[:0], full_solves=0), 0.0


def _short(report: ValidationReport) -> tuple[ValidationReport, float]:
    return dataclasses.replace(report, full_solves=report.full_solves - 1), VALIDATION_SECONDS


def _instant(report: ValidationReport) -> tuple[ValidationReport, float]:
    return report, 0.0


def _not_finite(report: ValidationReport) -> tuple[ValidationReport, float]:
    return dataclasses.replace(report, frequency_db_by_seat={
        **report.frequency_db_by_seat, FIRST_SEAT: math.nan}), VALIDATION_SECONDS


@pytest.mark.parametrize("damage", (_empty, _short, _instant, _not_finite),
                         ids=("review_empty", "solves_short", "zero_seconds", "nan_seat"))
def test_unfinished_validation_cannot_write_receipt(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path,
        damage: Callable[[ValidationReport], tuple[ValidationReport, float]]) -> None:
    """抓沒做完的驗證寫成通過：零組零次零秒、次數少一次、耗時零、座位數字非有限數，一律不寫收據。"""
    path = tmp_path / "rom.npz"
    save_reduced(model, path)
    report, seconds = damage(holdout_report)
    with pytest.raises(ValueError, match=UNFINISHED):
        save_validation_receipt(path, report, rulers=RULERS, seconds=seconds)
    assert not receipt_path(path).exists()


def _drop(path: Path) -> HoldoutRulers:
    receipt_path(path).unlink()
    return RULERS


def _change(change: Callable[[dict[str, object]], object]) -> Callable[[Path], HoldoutRulers]:
    def mutate(path: Path) -> HoldoutRulers:
        _edit(path, change)
        return RULERS
    return mutate


def _section(document: dict[str, object], *keys: str) -> dict[str, object]:
    node: object = document
    for key in keys:
        assert isinstance(node, dict)
        node = node[key]
    assert isinstance(node, dict)
    return node


def _flip_last(document: dict[str, object], field: str) -> None:
    identity = _section(document, "reduced_model")
    value = str(identity[field])
    identity[field] = value[:-1] + ("0" if value[-1] != "0" else "1")


def _tighten(path: Path) -> HoldoutRulers:
    """逐頻尺傳成收據最大值的一半：收據本身一字不改，換尺之後就該不算。"""
    seats = json.loads(receipt_path(path).read_text(encoding="utf-8"))["seats"]
    largest = max(float.fromhex(seat["frequency_db"]["hex"]) for seat in seats.values())
    return dataclasses.replace(RULERS, frequency=Ruler(FREQUENCY_NAME, largest / 2.0))


_GATE_CASES: tuple[tuple[str, Callable[[Path], HoldoutRulers], str], ...] = (
    ("no_receipt", _drop, UNFINISHED),
    ("npz_sha256", _change(lambda d: _flip_last(d, "npz_sha256")), "npz_sha256 不同"),
    ("physics_identity", _change(lambda d: _flip_last(d, "physics_identity")), "physics_identity 不同"),
    ("matrices_digest", _change(lambda d: _flip_last(d, "matrices_digest")), "matrices_digest 不同"),
    ("status", _change(lambda d: d.__setitem__("status", "不通過")), "狀態是「不通過」"),
    ("within_contract", _change(lambda d: d.__setitem__("within_contract", False)), "within_contract 不是 True"),
    ("tightened_ruler", _tighten, "這次讀進來的尺重判不過"),
    ("drop_validation", _change(lambda d: d.pop("validation")), "沒有驗證區塊"),
    ("zero_solves", _change(lambda d: _section(d, "validation").__setitem__("validation_full_solves", 0)),
     "完整解次數不等於"),
    ("zero_sets", _change(lambda d: _section(d, "validation").__setitem__("holdout_sets", 0)), "留出組數"),
    ("decimal_mismatch", _change(
        lambda d: _section(d, "seats", FIRST_SEAT, "frequency_db").__setitem__("decimal", 999.0)),
     "收據數字兩份不一致"),
    ("bad_hex", _change(lambda d: _section(d, "seats", FIRST_SEAT, "band_db").__setitem__("hex", "zz")),
     "hex 不合法"),
    ("point_not_float_hex", _change(lambda d: _section(d, "reduced_model", "receiver_points").__setitem__(
        FIRST_SEAT, ["1.0", "0x0.0p+0", "0x0.0p+0"])), "座位座標缺、名字跟替身不同或不是 float.hex"),
    ("point_missing", _change(lambda d: _section(d, "reduced_model").pop("source_points")),
     "喇叭座標缺"),
    ("overflow_hex", _change(
        lambda d: _section(d, "seats", FIRST_SEAT, "band_db").__setitem__("hex", "0x1p+999999999")),
     "hex 不合法"),
)


@pytest.mark.parametrize(("mutate", "message"), [case[1:] for case in _GATE_CASES],
                         ids=[case[0] for case in _GATE_CASES])
def test_gate_rejects_with_named_reason(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path,
        mutate: Callable[[Path], HoldoutRulers], message: str) -> None:
    """抓閘門漏一條：沒收據、對到別份替身、狀態不通過、within_contract 假、尺改緊、驗證區塊缺或次數組數不對、
    數字兩份不一致、hex 不合法，各自拋 ReducedModelNotValidated 並說出是哪一條。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    rulers = mutate(path)
    with pytest.raises(ReducedModelNotValidated, match=message):
        load_validated_reduced(path, rulers=rulers)


def test_gate_wraps_model_load_failure(model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """抓閘門漏包替身本身的錯：npz 壞一個位元也是拋 ReducedModelNotValidated，原錯誤留在 __cause__。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x04
    path.write_bytes(bytes(data))
    with pytest.raises(ReducedModelNotValidated, match="替身讀不進來") as caught:
        load_validated_reduced(path, rulers=RULERS)
    assert isinstance(caught.value.__cause__, ValueError)


def test_residual_reached_but_holdout_fails_is_refused(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """邊界 2：殘差達標的替身，收據在較緊的尺下寫成「不通過」，之後拿正式尺也一律拒用。"""
    path = tmp_path / "rom.npz"
    strict = dataclasses.replace(RULERS, frequency=Ruler(
        FREQUENCY_NAME, max(holdout_report.frequency_db_by_seat.values()) / 2.0))
    receipt = _saved(model, holdout_report, path, rulers=strict)
    document = json.loads(receipt.read_text(encoding="utf-8"))
    assert model.ledger.stop_reason == RESIDUAL_STOP
    assert document["status"] == "不通過" and document["within_contract"] is False
    with pytest.raises(ReducedModelNotValidated, match="不通過"):
        load_validated_reduced(path, rulers=RULERS)


def test_budget_stop_with_passing_receipt_is_allowed(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """邊界 1：建模帳記「預算停止、殘差目標未達」但留出驗證通過，閘門放行，停止原因照實帶出。"""
    budget = dataclasses.replace(model, ledger=dataclasses.replace(model.ledger, stop_reason=BUDGET_STOP))
    path = tmp_path / "budget.npz"
    receipt = _saved(budget, holdout_report, path)
    assert json.loads(receipt.read_text(encoding="utf-8"))["build"]["stop_reason"] == BUDGET_STOP
    gated = load_validated_reduced(path, rulers=RULERS, expected_mesh_hash=model.mesh_hash,
                                   expected_physics_identity=model.physics_identity)
    assert gated.ledger.stop_reason == BUDGET_STOP


def test_budget_equal_to_actual_solves_still_measures_residual(
        model: ReducedModel, operators: FullOperators) -> None:
    """審查 B3 原樣重現：上限設成不設上限那次實際的建模次數；最後一批解完先量殘差，已達標就記殘差達標、
    不記「殘差目標未達」，而且矩陣跟不設上限那次逐位相同。"""
    capped = build_reduced_model(operators, AXIS, TRAINING, settings=_settings().model_copy(
        update={"max_full_solves": model.ledger.full_solves}))
    assert capped.ledger.stop_reason == RESIDUAL_STOP
    assert capped.ledger.full_solves == model.ledger.full_solves
    assert capped.ledger.rounds[-1].max_residual <= capped.ledger.settings.stop_residual
    assert _same_matrices(capped, model)


def test_budget_exhausted_records_budget_stop(operators: FullOperators) -> None:
    """抓預算停止記成舊字、沒量殘差就記未達：上限＝起始快照數，起始那批解完先量一輪（真的沒達），
    再記「預算停止、殘差目標未達」，那一輪準備了下一批但不解。"""
    settings = _settings()
    initial = (len(even_indices(settings.initial_impedance_count, len(TRAINING)))
               * len(even_indices(settings.initial_frequency_count, len(AXIS))))
    built = build_reduced_model(operators, AXIS, TRAINING,
                                settings=settings.model_copy(update={"max_full_solves": initial}))
    ledger = built.ledger
    assert ledger.stop_reason == BUDGET_STOP
    assert ledger.full_solves == initial
    assert ledger.rounds and ledger.rounds[-1].max_residual > settings.stop_residual
    assert ledger.rounds[-1].solved == 0 and ledger.rounds[-1].proposed > 0


def test_gate_returns_same_model_as_load_reduced(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    """抓閘門回的不是核過的那一份：放行時回的模型跟 load_reduced 逐陣列相同、出身與建模帳相同。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    gated = load_validated_reduced(path, rulers=RULERS)
    loaded = load_reduced(path)
    assert _same_matrices(gated, loaded)
    for name in ARRAYS:
        assert getattr(loaded.matrices, name).shape == getattr(gated.matrices, name).shape
    assert dataclasses.replace(gated, matrices=loaded.matrices) == loaded


def test_gate_reads_back_recorded_points(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path) -> None:
    """抓座標寫進去讀不回來：拿完整模型算子的座標當預期，閘門放行。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    gated = load_validated_reduced(path, rulers=RULERS, expected_source_points=_sources(operators),
                                   expected_receiver_points=_receivers(operators))
    assert _same_matrices(gated, load_reduced(path))


def _moved(points: dict[str, PointHex], name: str) -> dict[str, PointHex]:
    x, y, z = points[name]
    return {**points, name: ((float.fromhex(x) + 0.1).hex(), y, z)}


@pytest.mark.parametrize("kind", ("source_points", "receiver_points"))
@pytest.mark.parametrize("where", ("receipt", "expected"))
def test_gate_rejects_moved_point_naming_it(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path,
        kind: str, where: str) -> None:
    """審查 B1：收據裡一支喇叭或一個座位的 x 改 0.1 m，或呼叫端預期的那一格移 0.1 m，閘門拒用並點名是哪一支／哪一座。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    expected = {"source_points": _sources(operators), "receiver_points": _receivers(operators)}
    name = next(iter(expected[kind]))
    moved = _moved(expected[kind], name)
    if where == "receipt":
        _edit(path, lambda d: _section(d, "reduced_model").__setitem__(
            kind, {key: list(value) for key, value in moved.items()}))
    else:
        expected[kind] = moved
    label = "喇叭" if kind == "source_points" else "座位"
    with pytest.raises(ReducedModelNotValidated, match=f"{label} {name} 的座標跟驗證收據記的不同"):
        load_validated_reduced(path, rulers=RULERS, expected_source_points=expected["source_points"],
                               expected_receiver_points=expected["receiver_points"])


def _version_one(document: dict[str, object]) -> None:
    document["format_version"] = 1
    identity = _section(document, "reduced_model")
    identity.pop("source_points")
    identity.pop("receiver_points")


def test_version_one_receipt_without_points_rejected_when_points_expected(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path) -> None:
    """抓舊收據蒙混：版本 1 收據沒記座標，呼叫端給了預期座標（任一種）一律拒；沒給預期照舊放行。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    _edit(path, _version_one)
    assert _same_matrices(load_validated_reduced(path, rulers=RULERS), load_reduced(path))
    with pytest.raises(ReducedModelNotValidated, match=f"收據沒記座標，{UNFINISHED}"):
        load_validated_reduced(path, rulers=RULERS, expected_source_points=_sources(operators))
    with pytest.raises(ReducedModelNotValidated, match=f"收據沒記座標，{UNFINISHED}"):
        load_validated_reduced(path, rulers=RULERS, expected_receiver_points=_receivers(operators))


def test_receipt_refuses_seat_moved_since_the_build(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path) -> None:
    """3c 2：替身是在座位原位置建的；同名座位搬到別處另組完整模型重驗，收據會照這次的座標寫，舊位置的替身拿到新位置的
    合格收據（審查重現：左右牆同材料時兩處聲壓剛好一樣，驗證照過）。發收據前要跟建模那份的座標比，不同就不寫：
    報告直接換座標、或拿搬過座位的完整模型重驗，兩條路都要拒，而且不留收據。"""
    path = tmp_path / "rom.npz"
    save_reduced(model, path)
    moved = _moved(_receivers(operators), FIRST_SEAT)
    with pytest.raises(ValueError, match="建模時"):
        save_validation_receipt(path, dataclasses.replace(holdout_report, receiver_points=moved), rulers=RULERS,
                                seconds=VALIDATION_SECONDS)
    assert not receipt_path(path).exists()
    x, y, z = (float.fromhex(value) for value in moved[FIRST_SEAT])
    elsewhere = dataclasses.replace(operators, receiver_points={**operators.receiver_points, FIRST_SEAT: Point(x, y, z)})
    with pytest.raises(ValueError, match="建模時") as refused:
        validate_reduced(model, elsewhere, HOLDOUT[:1])
    message = str(refused.value)  # G戊 Fable L4：給人看的是十進位公尺，不是 float.hex
    assert "請重建替身" in message and "公尺" in message and "0x" not in message, message
    # 驗證那一關擋住之後，收據這一關也要自己擋得住：拿沒記建模座標的同一份替身在新位置真的驗完，報告交給收據。
    report = validate_reduced(dataclasses.replace(model, source_points=None, receiver_points=None), elsewhere, HOLDOUT[:1])
    with pytest.raises(ValueError, match="建模時"):
        save_validation_receipt(path, report, rulers=RULERS, seconds=VALIDATION_SECONDS)
    assert not receipt_path(path).exists()


def _review_zero_point_report() -> tuple[ReducedModel, ValidationReport]:
    """合成聲壓：只有軸端一點的替身為零；那點不在任何完整帶，完整帶兩側聲壓完全相同。"""
    import numpy as np

    from aosr.physics.fem_reduced_check import third_octave_bands
    from tests.engine._material_gradient_zones_case import scheme
    from tests.engine.test_endpoint_input_guards import _model

    case = scheme()
    model = _model(case)
    model = dataclasses.replace(model, ledger=dataclasses.replace(model.ledger, seconds={"total": 1.0}))
    shape = (1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
    full = np.ones(shape, dtype=np.complex128)
    reduced = full.copy()
    reduced[0, 0, 0, 0] = 0.0
    bands = third_octave_bands(model.frequencies_hz)
    assert any(not band.partial for band in bands)
    assert not any(0 in band.indices for band in bands if not band.partial)
    with np.errstate(divide="ignore"):
        frequency = np.max(np.abs(20.0 * np.log10(np.abs(reduced) / np.abs(full))), axis=(0, 1, 2))
    report = ValidationReport(
        {name: float(value) for name, value in zip(model.receiver_names, frequency, strict=True)},
        dict.fromkeys(model.receiver_names, 0.0), {}, bands, len(model.frequencies_hz), full, reduced,
        matrices_digest(model.matrices), computation_digest(model), points_hex(case.speakers),
        points_hex({point.receiver_id: Point(*point.position_m) for point in case.receiver_set.points}))
    return model, report


@pytest.mark.parametrize("version", (3, 5))
def test_frequency_infinity_cannot_write_a_passing_scored_receipt(tmp_path: Path, version: int) -> None:
    """修補一輪第 1 條：帶能量與合成分數差均為零，逐頻無限大仍須寫不通過，與准用閘門一致。"""
    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    model, report = _review_zero_point_report()
    path = tmp_path / "single-zero.npz"
    if version == 5:
        model = dataclasses.replace(model, training_group_digests=("a" * 64,))
        report = dataclasses.replace(report, holdout_group_digests=("b" * 64,) * report.full_pressure.shape[0])
    save_reduced(model, path)
    if version == 3:
        written = save_validation_receipt(path, report, rulers=scored_rulers, seconds=VALIDATION_SECONDS, score_errors=[0.0])
    else:
        written = save_validation_receipt(path, report, rulers=scored_rulers, seconds=VALIDATION_SECONDS,
            score_records=[HoldoutScore("算得出", 0.0, (), (), None, None)])
    document = json.loads(written.read_text(encoding="utf-8"))
    if version == 5:
        assert document["format_version"] == 5
    assert document["status"] == "不通過" and document["within_contract"] is False
    assert document["seats"][model.receiver_names[0]]["frequency_db"] == {"decimal": None, "hex": "inf"}
    with pytest.raises(ReducedModelNotValidated, match="不通過"):
        load_validated_reduced(path, rulers=scored_rulers)


@pytest.mark.parametrize("bad", (math.inf, -math.inf, 0.0), ids=("positive-inf", "negative-inf", "zero"))
def test_broken_full_pressure_is_unfinished_validation(tmp_path: Path, bad: float) -> None:
    """修補一輪第 2 條：完整解本身壞掉，不能以替身不準的名義發收據。"""
    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    model, report = _review_zero_point_report()
    full, reduced = report.full_pressure.copy(), report.reduced_pressure.copy()
    full[0, 0, 0, 0], reduced[0, 0, 0, 0] = bad, 1.0
    report = dataclasses.replace(report, full_pressure=full, reduced_pressure=reduced)
    path = tmp_path / "broken-full.npz"
    save_reduced(model, path)
    with pytest.raises(ValueError, match=UNFINISHED):
        save_validation_receipt(path, report, rulers=scored_rulers, seconds=VALIDATION_SECONDS,
            score_records=[HoldoutScore("算得出", 0.0, (), (), None, None)])
    assert not receipt_path(path).exists()


# #1771：每組身分逐位比較，留出不能由訓練組冒充。
from collections.abc import Sequence

from aosr.physics.fem_reduced_boundary import FrequencyBoundaryImpedances

def test_training_only_validation_cannot_authorize_a_new_surrogate(operators: FullOperators, tmp_path: Path) -> None:
    """3c 4：只用一組材料建模，又拿同一組當唯一留出；獨立留出零組，不能發准用收據。"""
    trained = build_reduced_model(operators, AXIS, TRAINING[:1], settings=_settings())
    report = validate_reduced(trained, operators, TRAINING[:1])
    path = tmp_path / "training-only.npz"
    save_reduced(trained, path)
    with pytest.raises(ValueError, match="留出"):
        save_validation_receipt(path, report, rulers=RULERS, seconds=VALIDATION_SECONDS)
        load_validated_reduced(path, rulers=RULERS)


def _group_answers(sets: Sequence[FrequencyBoundaryImpedances], operators: FullOperators) -> tuple[str, ...]:
    """獨立答案：沿 input_hash 的單組 JSON 格式算，不呼叫產品身分函式。"""
    import hashlib

    from aosr.physics.fem_reduced import impedance_rows

    rows = impedance_rows(sets, AXIS, patch_keys=operators.patch_keys)
    documents = [[None if row[key][0] is None else
                  [[complex(value).real.hex(), complex(value).imag.hex()] for value in row[key] if value is not None]
                  for key in operators.patch_keys] for row in rows]
    return tuple(hashlib.sha256(json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                          allow_nan=False).encode("utf-8")).hexdigest() for document in documents)


def test_group_manifest_roundtrip_extension_legacy_and_tampering(operators: FullOperators, tmp_path: Path) -> None:
    from aosr.physics.fem_reduced_build import ReducedModelBuilder

    builder = ReducedModelBuilder(operators, AXIS, TRAINING[:1], settings=_settings())
    try:
        first = builder.build()
        extended = builder.extend(TRAINING[1:2], max_rounds=1)
    finally:
        builder.release()
    expected = _group_answers(TRAINING[:2], operators)
    report = validate_reduced(first, operators, TRAINING[:1])
    assert report.holdout_group_digests == expected[:1]
    assert first.training_group_digests == expected[:1]
    assert extended.training_group_digests == expected
    path = tmp_path / "groups.npz"
    save_reduced(extended, path)
    assert load_reduced(path).training_group_digests == expected
    manifest = manifest_path(path)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    assert document["training_groups_sha256"] == list(expected)
    document["training_groups_sha256"][0] = "0" * len(expected[0])
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="雜湊"):
        load_reduced(path)
    legacy = dataclasses.replace(extended, training_group_digests=None)
    old_path = tmp_path / "legacy.npz"
    save_reduced(legacy, old_path)
    before = manifest_path(old_path).read_bytes()
    assert "training_groups_sha256" not in json.loads(before)
    assert load_reduced(old_path).training_group_digests is None
    assert manifest_path(old_path).read_bytes() == before


def _independent_case(model: ReducedModel, report: ValidationReport) -> tuple[ReducedModel, ValidationReport]:
    # 合成逐組身分；第一組訓練過、其餘獨立，聲壓與座位尺沿用真驗證。
    trained = dataclasses.replace(model, training_group_digests=("a" * 64,))
    digests = tuple(("a" if index == 0 else "b") * 64 for index in range(report.full_pressure.shape[0]))
    return trained, dataclasses.replace(report, holdout_group_digests=digests)


def _save_v5(model: ReducedModel, report: ValidationReport, path: Path, *, skipped: bool = False) -> Path:
    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    categories = ("timbre_balance",)
    records = [HoldoutScore("略過", math.inf, categories, categories, categories, "材料或幾何算不出")
               if skipped and index > 0 else HoldoutScore("算得出", 0.0, (), (), None, None)
               for index in range(report.full_pressure.shape[0])]
    save_reduced(model, path)
    return save_validation_receipt(path, report, rulers=scored_rulers, seconds=VALIDATION_SECONDS, score_records=records)


def test_v5_writer_records_independence_and_gate_recounts(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    trained, report = _independent_case(model, holdout_report)
    path = tmp_path / "mixed.npz"
    document = json.loads(_save_v5(trained, report, path).read_text(encoding="utf-8"))
    assert document["format_version"] == 5
    assert document["validation"]["independent_holdouts"] == len(HOLDOUT) - 1
    assert [row["group_sha256"] for row in document["score"]["holdouts"]] == list(report.holdout_group_digests)
    assert [row["in_training"] for row in document["score"]["holdouts"]] == [True] + [False] * (len(HOLDOUT) - 1)
    assert load_validated_reduced(path, rulers=scored_rulers).training_group_digests == trained.training_group_digests


@pytest.mark.parametrize("damage", ("flag", "digest", "count", "missing-digest", "non-bool"))
def test_v5_gate_rejects_forged_independence(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path, damage: str) -> None:
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    trained, report = _independent_case(model, holdout_report)
    path = tmp_path / "forged.npz"
    document = json.loads(_save_v5(trained, report, path).read_text(encoding="utf-8"))
    row = document["score"]["holdouts"][0]
    if damage == "flag":
        row["in_training"] = False
    elif damage == "digest":
        row["group_sha256"] = "c" * 64
    elif damage == "count":
        document["validation"]["independent_holdouts"] = len(HOLDOUT)
    elif damage == "missing-digest":
        row.pop("group_sha256")
    else:
        row["in_training"] = 1
    receipt_path(path).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="留出"):
        load_validated_reduced(path, rulers=scored_rulers)


def test_v5_gate_requires_a_computable_independent_holdout(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    trained, report = _independent_case(model, holdout_report)
    path = tmp_path / "independent-skipped.npz"
    document = json.loads(_save_v5(trained, report, path, skipped=True).read_text(encoding="utf-8"))
    assert document["within_contract"] is False
    document.update(within_contract=True, status="通過")
    receipt_path(path).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="留出"):
        load_validated_reduced(path, rulers=scored_rulers)


def test_v5_writer_refuses_a_model_without_training_group_identity(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    legacy = dataclasses.replace(model, training_group_digests=None)
    with pytest.raises(ValueError, match="訓練組"):
        _save_v5(legacy, holdout_report, tmp_path / "no-groups.npz")


@pytest.mark.parametrize("version", (1, 2, 3, 4))
def test_frozen_legacy_verdict_allows_training_only_holdouts(
        model: ReducedModel, operators: FullOperators, tmp_path: Path, version: int) -> None:
    from tests.engine.test_fem_reduced_receipt_scored import BASIS, RULERS as scored_rulers, SCORE

    # 凍結舊格式文件，只有檔案綁定與真驗證的逐位數值依這次模型填入；不呼叫收據寫入端。
    report = validate_reduced(model, operators, TRAINING[:1])
    path = tmp_path / "old.npz"
    save_reduced(model, path)
    manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    zero = {"decimal": 0.0, "hex": "0x0.0p+0"}
    document: dict[str, object] = {
        "format_version": version,
        "reduced_model": {**{key: manifest[key] for key in IDENTITY}, "matrices_digest": report.model_digest,
            "source_points": {name: list(point) for name, point in report.source_points.items()},
            "receiver_points": {name: list(point) for name, point in report.receiver_points.items()}},
        "validation": {"holdout_sets": 1, "validation_full_solves": len(AXIS), "validation_seconds": VALIDATION_SECONDS},
        "seats": {name: {"frequency_db": {"decimal": report.frequency_db_by_seat[name],
                                        "hex": report.frequency_db_by_seat[name].hex()},
                         "band_db": {"decimal": report.band_db_by_seat[name], "hex": report.band_db_by_seat[name].hex()},
                         "partial_band_db": None} for name in model.receiver_names},
        "rulers": {key: {"name": ruler.name, "value": {"decimal": ruler.value, "hex": ruler.value.hex()}}
                   for key, ruler in (("frequency", RULERS.frequency), ("band", RULERS.band))},
        "status": "通過", "within_contract": True}
    if version >= 3:
        _section(document, "rulers").pop("frequency")
        _section(document, "rulers")["score"] = {"name": SCORE.name, "value": {"decimal": SCORE.value, "hex": SCORE.value.hex()}}
        document["score"] = {"basis": {"purpose": BASIS.purpose, "category_weights": [
            {"decimal": value, "hex": value.hex()} for value in BASIS.category_weights]}, "max": zero}
        if version == 3:
            _section(document, "score")["holdout_errors"] = [zero]
        else:
            _section(document, "score")["holdouts"] = [{"status": "算得出", "error": zero, "full_failed_categories": [],
                "reduced_failed_categories": [], "probe_failed_categories": None, "skip_reason": None}]
    if version == 1:
        for key in ("source_points", "receiver_points"):
            _section(document, "reduced_model").pop(key)
    receipt_path(path).write_text(json.dumps(document), encoding="utf-8")
    before = receipt_path(path).read_bytes(), manifest_path(path).read_bytes(), path.read_bytes()
    assert load_validated_reduced(path, rulers=scored_rulers).input_hash == model.input_hash
    assert before == (receipt_path(path).read_bytes(), manifest_path(path).read_bytes(), path.read_bytes())


def test_v5_counts_distinct_independent_groups_and_rejects_inflation(
        model: ReducedModel, holdout_report: ValidationReport, tmp_path: Path) -> None:
    import numpy as np

    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    trained, _ = _independent_case(model, holdout_report)
    digests = ("b" * 64, "b" * 64, "a" * 64)
    report = dataclasses.replace(holdout_report,
        full_pressure=np.repeat(holdout_report.full_pressure[:1], len(digests), axis=0),
        reduced_pressure=np.repeat(holdout_report.reduced_pressure[:1], len(digests), axis=0),
        full_solves=len(digests) * len(model.frequencies_hz), holdout_group_digests=digests)
    path = tmp_path / "duplicate-holdouts.npz"
    written = _save_v5(trained, report, path)
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["validation"]["holdout_sets"] == len(digests)
    assert [row["group_sha256"] for row in document["score"]["holdouts"]] == list(digests)
    assert [row["in_training"] for row in document["score"]["holdouts"]] == [False, False, True]
    assert document["validation"]["independent_holdouts"] == 1
    assert load_validated_reduced(path, rulers=scored_rulers).training_group_digests == trained.training_group_digests
    document["validation"]["independent_holdouts"] = 2
    written.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="留出"):
        load_validated_reduced(path, rulers=scored_rulers)
