"""替身留出驗證遇到無限大誤差（零聲壓）時，建模判「不通過」並寫出網頁讀得到的結果（#1468 G戊剩 3c 9）。

從 test_gui_surrogate_builds.py 分出來：那支已近 1000 行的上限。"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.gradient import run
from aosr.gradient import surrogate_build
from aosr.gradient.surrogate_build import _Run
from aosr.gradient.surrogate_files import MODEL_FILE, RESULT_FILE, SurrogateResult
from aosr.physics.fem_reduced import ReducedModel


def _review_validation_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, frequency_only: bool = True
                             ) -> tuple[_Run, surrogate_build._Prepared, ReducedModel]:
    """隔離完整解與算分的成本；收據、_validate 判決、建模與結果寫入均走產品原碼。"""
    import dataclasses

    from aosr.geometry.shoebox import Point
    from aosr.physics import fem_reduced_check
    from aosr.physics.fem_reduced_check import HoldoutScore
    from tests.engine.test_fem_reduced_receipt import _review_zero_point_report
    from tests.engine.test_fem_reduced_receipt_scored import RULERS as scored_rulers

    model, report = _review_zero_point_report()
    model = dataclasses.replace(model, training_group_digests=("a" * 64,))
    report = dataclasses.replace(report, holdout_group_digests=("b" * 64,) * report.full_pressure.shape[0])
    records = (HoldoutScore("算得出", 0.0, (), (), None, None),)
    if not frequency_only:
        reduced = report.reduced_pressure.copy()
        reduced[..., 0] = 0.0
        report = dataclasses.replace(report, reduced_pressure=reduced,
            band_db_by_seat={**report.band_db_by_seat, model.receiver_names[0]: math.inf})
        records = (HoldoutScore("判不過", math.inf, (), ("low_frequency_response",), None, None),)
    operators = SimpleNamespace(mesh_hash=model.mesh_hash, physics_identity=model.physics_identity,
        source_points={name: Point(*(float.fromhex(value) for value in point)) for name, point in report.source_points.items()},
        receiver_points={name: Point(*(float.fromhex(value) for value in point)) for name, point in report.receiver_points.items()})
    job = SimpleNamespace(stage=tmp_path, work=tmp_path, scheme=SimpleNamespace(purpose="music_stereo"),
        progress=SimpleNamespace(phase=lambda *args, **kwargs: None, validation=lambda *args: None),
        workers=1, dense_threads=1, device="cpu", device_reason="考卷")
    prepared = SimpleNamespace(operators=operators, axis=model.frequencies_hz, holdout=[{}])
    monkeypatch.setattr(run, "holdout_rulers", lambda purpose: scored_rulers)
    monkeypatch.setattr(fem_reduced_check, "validate_reduced", lambda *args, **kwargs: report)
    monkeypatch.setattr(surrogate_build, "_holdout_scores", lambda *args: records)
    monkeypatch.setattr(surrogate_build, "_identity_before_loading", lambda: None)
    monkeypatch.setattr(surrogate_build, "_open", lambda *args: job)
    monkeypatch.setattr(surrogate_build, "_prepare", lambda *args: prepared)
    monkeypatch.setattr(surrogate_build, "_built", lambda *args: (model, None))
    return cast(_Run, job), cast(surrogate_build._Prepared, prepared), model


def test_frequency_infinity_makes_validate_return_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """修補一輪第 1 條：不替換 _validate，確認它自己回報不通過，而不是等補指紋時才爆掉。"""
    from aosr.physics.fem_reduced_store import save_reduced

    job, prepared, model = _review_validation_inputs(tmp_path, monkeypatch)
    path = tmp_path / MODEL_FILE
    save_reduced(model, path)
    report, _, _, within = surrogate_build._validate(job, prepared, model, path, config_path("capabilities.toml"))
    assert any(value == math.inf for value in report.frequency_db_by_seat.values())
    assert within is False


def test_frequency_infinity_build_writes_not_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """修補一輪第 1 條：整段建模接真 _validate 與收據，網頁須拿得到不通過的 result.json。"""
    import argparse

    from aosr.gradient.surrogate_files import EXIT_NOT_USABLE

    _review_validation_inputs(tmp_path, monkeypatch)
    assert surrogate_build.build(argparse.Namespace(capabilities=config_path("capabilities.toml"))) == EXIT_NOT_USABLE
    result = SurrogateResult.model_validate_json((tmp_path / RESULT_FILE).read_text(encoding="utf-8"))
    assert result.verdict == "not_validated" and result.within_contract is False


def test_infinite_holdout_result_uses_existing_plain_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """修補一輪第 3 條：真的寫結果訊息，逐頻與帶能量不可估時沿用既有白話，不印 inf dB。"""
    import argparse

    from aosr.gradient.surrogate_files import EXIT_NOT_USABLE

    _review_validation_inputs(tmp_path, monkeypatch, frequency_only=False)
    assert surrogate_build.build(argparse.Namespace(capabilities=config_path("capabilities.toml"))) == EXIT_NOT_USABLE
    result = SurrogateResult.model_validate_json((tmp_path / RESULT_FILE).read_text(encoding="utf-8"))
    assert "帶能量最大差 算不出來，" in result.message
    assert "逐頻最大差 算不出來 只報不判" in result.message
    assert "inf dB" not in result.message
