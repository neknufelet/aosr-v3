"""替身涵蓋要分開記「沒有空氣層的構造」與「真的留下來的空腔範圍」（Astra 補審第十一批 #1113 r1-2、r1-4）。

- r1-2：建模時匯出下限（``export.min_cavity_m``）比整族最大空腔還大，訓練每一片的空氣層都被拿掉（只剩棉層），涵蓋卻照設定
  記了空腔範圍；開跑改回 0.001 m，帶空腔的構造照放行（阻抗不同：考卷原文 100 Hz 2003.958−938.255j 對 802.263−374.402j）。
- r1-4：家族空腔下界是正的（0.02 m），訓練只抽到正空腔；同族沒有空氣層的成員（起跑指定 48K 50 mm）照放行。
期望值手寫，不由 ``coverage_for`` 生成。
"""
from __future__ import annotations

import json
from pathlib import Path

from aosr.config.material_gradient import ExportSettings, MaterialGradientSettings
from aosr.gradient.surrogate_coverage import COVERAGE_VERSION, check_covers, coverage_for, untrainable_problems
from aosr.gradient.surrogate_files import TRAINING_FILE
from tests.engine.test_surrogate_coverage import BASE, _materials, _refused


def _settings(*, min_cavity_m: float | None = None, cavity: tuple[float, float] | None = None) -> MaterialGradientSettings:
    raw = BASE.model_dump(mode="json")
    if cavity is not None:
        raw["family"][0]["cavity_range_m"] = list(cavity)
        raw["family"][0]["initial_cavity_m"] = max(cavity[0], raw["family"][0]["initial_cavity_m"])
    settings = MaterialGradientSettings.model_validate(raw)
    if min_cavity_m is None:
        return settings
    # 建模時的匯出下限比整族最大空腔還大：#1468 第三步 3b agy N2 之後新設定建不出這種組合（上限介於 0 和最小空腔之間拒收），
    # 舊替身的訓練紀錄仍可能是這樣建的；這裡只換匯出下限、不重驗，照舊考涵蓋怎麼記、開跑怎麼擋。
    return settings.model_copy(update={"export": ExportSettings(min_cavity_m=min_cavity_m)})


def _trained(directory: Path, settings: MaterialGradientSettings, *, legacy: bool = False) -> Path:
    """這一份設定建模會寫的訓練說明；``legacy`` 寫成 bare 那一格加進來之前的 v2 紀錄（沒有 bare、空腔記設定上的範圍）。"""
    coverage = coverage_for(_materials(settings=settings))
    assert coverage is not None
    document = coverage.model_dump(mode="json")
    if legacy:
        ranges = {family.id: list(family.cavity_range_m) for family in settings.family}
        for family in document["families"]:
            family.pop("bare", None)
            if family["cavity_m"] is not None:
                family["cavity_m"] = ranges[family["id"]]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": document}), encoding="utf-8")
    return path


def test_cavities_the_export_rule_dropped_in_training_do_not_cover_a_run_that_keeps_them(tmp_path: Path) -> None:
    """抓 r1-2：訓練時匯出下限 0.26 m（比最大空腔 0.25 大，空氣層全拿掉），開跑 0.001 m 帶空腔照放行。"""
    wide = _settings(cavity=(0.0, 0.249))
    training = _trained(tmp_path, _settings(min_cavity_m=0.26, cavity=(0.0, 0.249)))
    _refused(training, _materials(settings=wide), "家族 glass_wool_48k 的空腔沒訓練過")


def test_positive_cavities_only_do_not_cover_a_member_without_an_air_layer(tmp_path: Path) -> None:
    """抓 r1-4：家族空腔 0.02～0.25（訓練只抽到正空腔），同族沒有空氣層的成員要拒收。"""
    settings = _settings(cavity=(0.02, 0.25))
    assert "glass_wool_48k_50mm" in settings.family[0].presets
    _refused(_trained(tmp_path, settings), _materials(settings=settings), "家族 glass_wool_48k", "沒有空氣層")


def test_the_same_export_rule_and_a_zero_cavity_floor_still_pass(tmp_path: Path) -> None:
    """對照：空腔下界 0（訓練就抽到沒有空氣層的那一角）、匯出規則一樣，照舊放行。"""
    settings = _settings(cavity=(0.0, 0.2))
    check_covers(_trained(tmp_path, settings), _materials(settings=settings))


def test_a_product_build_with_another_export_rule_records_what_it_kept(tmp_path: Path) -> None:
    """審查補 r1-2：家族照產品設定檔、只把匯出下限改成 0.26（48K 空腔最大 0.25，全部拿掉），修前不寫涵蓋，開跑回 0.001
    走舊替身那一條照產品家族放行。匯出規則不同就要寫涵蓋，開跑留得下空腔就拒收。"""
    training = _trained(tmp_path, _settings(min_cavity_m=0.26))
    _refused(training, _materials(), "家族 glass_wool_48k 的空腔沒訓練過")


def test_cavities_shallower_than_the_build_export_rule_do_not_cover_a_run_that_keeps_them(tmp_path: Path) -> None:
    """審查補 r1-2：建模下限 0.1（0～0.1 的空腔全拿掉）、開跑 0.001，0.001～0.1 的空腔替身沒見過空氣層，要拒收。"""
    training = _trained(tmp_path, _settings(min_cavity_m=0.1, cavity=(0.0, 0.249)))
    _refused(training, _materials(settings=_settings(cavity=(0.0, 0.249))),
             "家族 glass_wool_48k 的空腔範圍 [0.001, 0.249] 超出訓練過的 [0.1, 0.249]")


def test_records_written_before_the_bare_field_fall_back_to_their_cavity_range(tmp_path: Path) -> None:
    """舊 v2 紀錄沒有 bare：空腔下界是正的（0.02）就當沒見過沒有空氣層的構造，同族沒有空氣層的成員照擋；
    下界 0 就當見過，照舊放行。"""
    positive = _settings(cavity=(0.02, 0.25))
    _refused(_trained(tmp_path / "positive", positive, legacy=True), _materials(settings=positive), "沒有空氣層")
    zero = _settings(cavity=(0.0, 0.2))
    check_covers(_trained(tmp_path / "zero", zero, legacy=True), _materials(settings=zero))


def test_a_family_training_can_never_cover_is_refused_before_training() -> None:
    """審查補 r1-4：家族空腔下界是正的、成員卻有沒有空氣層的構造，訓練只抽換樣板、永遠抽不到；建模前就講，不白跑訓練。
    產品設定檔照舊建得了。"""
    assert untrainable_problems(_materials()) == []
    problems = untrainable_problems(_materials(settings=_settings(cavity=(0.02, 0.25))))
    assert any("家族 glass_wool_48k" in item and "沒有空氣層" in item for item in problems), problems
