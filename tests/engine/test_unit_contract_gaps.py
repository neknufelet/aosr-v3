"""單位契約三塊：資格頻率單位、評估器原始量單位、同一條鍵一個主人（#405）。

三題各自在 origin/main 會紅：
- 資格條目還沒有 unit 欄，缺單位或寫錯單位時排名照跑；
- 評估器原始量的單位是各檔字面值，沒有一個共用的預期單位契約；
- ``timbre_balance.smoothing_width_octave_ripple`` 的預期單位同時住在兩個設定表。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import QualificationEntry, TargetEntry, Unit, load_quality_targets
from aosr.scoring import channel_matching_settings
from aosr.scoring.channel_matching_cost import cost_channel_matching_evaluation
from aosr.scoring.channel_matching_settings import _load_settings as _load_channel_matching_settings
from aosr.scoring.listening_area_cost import cost_listening_area_evaluation
from aosr.scoring.reverberation_cost import eligibility_rules
from aosr.scoring.timbre import load_timbre_settings
from aosr.scoring.timbre_cost import cost_timbre_evaluation
from tests.engine.test_raw_quantity_units import _CASES


_PURPOSE = "dedicated_two_channel_listening_room"
_CRITICAL_BANDS_KEY = "ranking.eligibility.critical_bands"
_SMOOTHING_KEY = "timbre_balance.smoothing_width_octave_ripple"
_COSTERS = {
    "timbre": cost_timbre_evaluation,
    "channel_matching": cost_channel_matching_evaluation,
    "listening_area": cost_listening_area_evaluation,
}
_MUTATED_KEY = {
    "timbre": "timbre_balance.residual_rms_db",
    "channel_matching": "channel_matching.tilt_difference_weighted_mean",
    "listening_area": "listening_area_stability.tilt_weighted_mean_deviation",
}


def _registry_with_changed_critical_band_unit(
    tmp_path: Path, replacement: str | None
) -> Path:
    """把正式登記簿的關鍵頻帶單位換掉或拿掉；只動那一條，其他照抄。"""
    text = config_path("quality_targets.toml").read_text(encoding="utf-8")
    marker = f'key = "{_CRITICAL_BANDS_KEY}"'
    head, found, tail = text.partition(marker)
    assert found, f"正式登記簿找不到 {_CRITICAL_BANDS_KEY}"
    block, next_table, rest = tail.partition("[[purpose.")
    old = 'unit = "Hz"'
    assert old in block, f"{_CRITICAL_BANDS_KEY} 那一條沒有 unit = \"Hz\""
    changed = (
        block.replace(old + "\n", "", 1)
        if replacement is None
        else block.replace(old, f'unit = "{replacement}"', 1)
    )
    path = tmp_path / f"quality_targets-{replacement or 'missing'}.toml"
    path.write_text(head + found + changed + next_table + rest, encoding="utf-8")
    return path


def _contract_unit(category: str, key: str) -> str:
    """契約裡這一條登記簿鍵的預期單位；聲道匹配的契約表以量法名稱當鍵。"""
    from aosr.scoring import unit_contract

    if category == "timbre":
        return unit_contract.TIMBRE_TARGET_UNITS[key]
    if category == "channel_matching":
        metric = key.removeprefix("channel_matching.")
        for suffix in ("_weighted_mean", "_worst"):
            metric = metric.removesuffix(suffix)
        return unit_contract.CHANNEL_MATCHING_METRIC_UNITS[metric]
    return unit_contract.LISTENING_AREA_TARGET_UNITS[key]


def _contract_owner(category: str) -> tuple[dict[str, Unit], str]:
    """回這一類的契約表與要改的那一格；聲道匹配以量法名稱為鍵。"""
    from aosr.scoring import unit_contract

    if category == "timbre":
        return unit_contract.TIMBRE_TARGET_UNITS, _MUTATED_KEY[category]
    if category == "channel_matching":
        return unit_contract.CHANNEL_MATCHING_METRIC_UNITS, "tilt_difference"
    return unit_contract.LISTENING_AREA_TARGET_UNITS, _MUTATED_KEY[category]


def test_frequency_qualification_requires_its_unit(tmp_path: Path) -> None:
    """關鍵頻帶是 Hz：正式登記簿要標單位；缺單位或換成別的單位要在載入時指名那一條。"""
    registry = load_quality_targets(config_path("quality_targets.toml"))
    purpose = registry.purpose(_PURPOSE)
    entry = purpose.entry(_CRITICAL_BANDS_KEY)
    assert isinstance(entry, QualificationEntry)
    assert entry.unit == "Hz"
    assert eligibility_rules(purpose)[1] == (125.0, 250.0)

    missing = _registry_with_changed_critical_band_unit(tmp_path, None)
    with pytest.raises(ValueError, match=re.escape(_CRITICAL_BANDS_KEY)):
        load_quality_targets(missing)

    wrong = _registry_with_changed_critical_band_unit(tmp_path, "s")
    with pytest.raises(ValueError, match=re.escape(_CRITICAL_BANDS_KEY)):
        load_quality_targets(wrong)


@pytest.mark.parametrize("category", sorted(_CASES))
def test_evaluator_raw_units_come_from_the_registry_contract(
    category: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """評估器蓋的原始量單位要等於契約、契約要等於登記簿；契約一改，代價端要指名那一條擋下。"""
    from aosr.scoring import unit_contract

    build, key_of, _, _ = _CASES[category]
    registry = load_quality_targets(config_path("quality_targets.toml"))
    purpose = registry.purpose(_PURPOSE)

    evaluation = build()
    for quantity in evaluation.raw_quantities:
        key = key_of(quantity.name)
        if key is None:
            continue
        expected = _contract_unit(category, key)
        assert quantity.unit == expected, (
            f"{quantity.name} 的單位是 {quantity.unit}，契約給 {key} 的單位是 {expected}"
        )
        entry = purpose.entry(key)
        assert isinstance(entry, TargetEntry), key
        assert entry.unit == expected, f"{key} 登記簿寫 {entry.unit}，單位契約是 {expected}"

    if category == "listening_area":
        # 網頁逐對明細也是評估器輸出；它的單位同樣只能從契約來。
        from aosr.scoring.listening_area import (
            _LISTENING_AREA_METRIC_KEYS,
            listening_area_pair_deviations,
        )
        from tests.engine.test_listening_area import (
            _BROADBAND_RANGE_HZ,
            _receiver_set,
            _results,
        )

        receivers = _receiver_set()
        for pair in listening_area_pair_deviations(
            receivers, _results(receivers), broadband_range_hz=_BROADBAND_RANGE_HZ
        ):
            key = _LISTENING_AREA_METRIC_KEYS[pair.metric]
            expected = _contract_unit(category, key)
            assert pair.unit == expected, (
                f"逐對明細 {pair.metric} 的單位是 {pair.unit}，契約給 {key} 的單位是 {expected}"
            )

    changed_key = _MUTATED_KEY[category]
    owner, owner_key = _contract_owner(category)
    monkeypatch.setitem(owner, owner_key, "s")
    changed = build()
    units = [
        quantity.unit
        for quantity in changed.raw_quantities
        if key_of(quantity.name) == changed_key
    ]
    assert units and all(unit == "s" for unit in units), (
        f"{changed_key} 的評估器輸出沒有跟著唯一契約改成 s"
    )
    with pytest.raises(ValueError, match=re.escape(changed_key)):
        _COSTERS[category](changed, purpose, registry.fingerprint)


def test_smoothing_width_ripple_unit_has_one_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """同一條平滑寬度鍵兩邊讀同一個預期單位；改那一個主人，兩個讀取端都要指名擋下。"""
    from aosr.scoring import unit_contract

    assert unit_contract.SETTING_UNITS[_SMOOTHING_KEY] == "oct"
    _load_channel_matching_settings(config_path("quality_targets.toml"), _PURPOSE)
    load_timbre_settings(config_path("quality_targets.toml"), _PURPOSE)

    monkeypatch.setitem(unit_contract.SETTING_UNITS, _SMOOTHING_KEY, "s")
    with pytest.raises(ValueError, match=re.escape(_SMOOTHING_KEY)):
        load_timbre_settings(config_path("quality_targets.toml"), _PURPOSE)
    # 隔離下游音色讀取器：它也會讀同一條鍵，不能讓它的錯替聲道匹配端證明這條守衛。
    monkeypatch.setattr(
        channel_matching_settings, "load_timbre_settings", lambda *args, **kwargs: object()
    )
    with pytest.raises(ValueError, match=re.escape(_SMOOTHING_KEY)):
        channel_matching_settings._load_settings(
            config_path("quality_targets.toml"), _PURPOSE
        )
