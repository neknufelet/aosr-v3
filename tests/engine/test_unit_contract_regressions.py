"""驗收複查的兩題（#405）：用途快照讀回，以及「唯一主人」考卷不得被下游遮住。

第一題重現驗收者對 4b21a65d 的判定：``purpose.canonical()`` 是自己的快照，
``QualityPurpose.model_validate`` 必須讀得回，校準統計才數得出來；父版（加 unit 欄前）
留下的快照沒有資格單位，也要照樣讀得回。
第二題重現「唯一主人」的漏抓：把聲道匹配端改回字面值 ``"oct"``，再改共用單位表，
下游音色讀取器會拋同名鍵的錯；只隔離聲道匹配端自己的核對，才驗得到它真的讀同一個主人。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, load_quality_targets
from aosr.scoring import channel_matching_settings, unit_contract
from aosr.scoring.timbre import TimbreSettings
from aosr.search.report_calibration import calibration_progress


_PURPOSE = "dedicated_two_channel_listening_room"
_SMOOTHING_KEY = "timbre_balance.smoothing_width_octave_ripple"


def _calibration_counts(purpose: QualityPurpose) -> list[tuple[str, int, int]]:
    """直接照用途內容數；不呼叫格式化成字串的函式。"""
    return [(item.category, item.calibrated, item.total)
            for item in calibration_progress(purpose).categories]


def test_purpose_canonical_reads_back_and_keeps_calibration_counts() -> None:
    """正式用途的正規化快照要能被自己的模型讀回，指紋與校準統計都不能消失。"""
    purpose = load_quality_targets(config_path("quality_targets.toml")).purposes[0]
    assert purpose.name == _PURPOSE

    snapshot = QualityPurpose.model_validate(purpose.canonical())

    assert snapshot.name == purpose.name
    assert snapshot.canonical() == purpose.canonical()
    assert snapshot.fingerprint == purpose.fingerprint
    counts = _calibration_counts(snapshot)
    assert counts == _calibration_counts(purpose)
    assert sum(total for _, _, total in counts) > 0


def test_parent_snapshot_without_a_qualification_unit_still_reads_back() -> None:
    """父版的快照沒有資格 unit；加欄後仍要讀得回，否則舊報告的校準統計會消失。"""
    purpose = load_quality_targets(config_path("quality_targets.toml")).purposes[0]
    content = purpose.canonical()
    qualification = cast(list[dict[str, object]], content["qualification"])
    for entry in qualification:
        entry.pop("unit", None)

    snapshot = QualityPurpose.model_validate(content)

    assert snapshot.canonical() == content
    assert _calibration_counts(snapshot) == _calibration_counts(purpose)


def test_channel_matching_smoothing_unit_is_checked_before_timbre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """聲道匹配端的平滑寬度單位要自己讀共用主人；下游音色讀取器不准替它擋。"""
    calls: list[str] = []

    def stub_timbre(*args: object, **kwargs: object) -> TimbreSettings:
        calls.append("called")
        return cast(TimbreSettings, object())

    monkeypatch.setattr(channel_matching_settings, "load_timbre_settings", stub_timbre)
    loaded = channel_matching_settings._load_settings(
        config_path("quality_targets.toml"), _PURPOSE
    )
    assert loaded.timbre is not None
    assert calls == ["called"]

    calls.clear()
    monkeypatch.setitem(unit_contract.SETTING_UNITS, _SMOOTHING_KEY, "s")
    with pytest.raises(ValueError, match=_SMOOTHING_KEY):
        channel_matching_settings._load_settings(
            config_path("quality_targets.toml"), _PURPOSE
        )
    assert calls == [], "聲道匹配端把下游音色讀取器當成自己的單位核對"
