"""命令列固定面放了不屬於任何家族的構造，也要替身真的訓練過（Astra 補審第十一批 #1113 r2-A）。

修前 ``--fixed-surface floor=mpp_t1mm_d0p5_gap50``（微孔板，不在任何家族）涵蓋閘門放行：閘門只核固定面構造的家族，不屬家族的
那一份沒人核；同一塊板寫成准用清單 ``fixed:mpp_t1mm_d0p5_gap50`` 卻會拒收（沒訓練過）。替身訓練只放原牆、方案存檔、家族樣板與
准用清單的固定材料候選，固定面那一份構造從沒放上去過。修後跟准用清單的固定材料同一條：同內容、訓練放過那幾片才收。
方案自己的材料（保留字，網頁的固定面一律是它）照舊不核。期望值手寫。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.config.material_gradient import SCHEME_MATERIAL
from aosr.gradient.surrogate_coverage import SurrogateNotTrainedOn, check_covers, reachable_families
from aosr.gradient.surrogate_files import TRAINING_FILE
from tests.engine.test_surrogate_coverage import BASE, ZONE, _fixed_targets, _legacy, _materials, _written

MPP = "mpp_t1mm_d0p5_gap50"


def _covers(training: Path, fixed_surfaces: dict[str, str]) -> None:
    check_covers(training, _materials(), reachable=reachable_families(BASE, [], {}, fixed_surfaces.values()),
                 fixed_surfaces=fixed_surfaces)


def test_a_fixed_surface_outside_every_family_needs_a_surrogate_trained_with_it(tmp_path: Path) -> None:
    """抓 r2-A：固定面放微孔板（不屬任何家族），替身沒訓練過它照樣放行——有涵蓋紀錄的、舊替身、沒有訓練說明的都要拒收。"""
    assert BASE.family_of(MPP) is None
    trained = _written(tmp_path / "trained", _fixed_targets({"x0@r1_c1": ("glass_wool_48k", "fixed:glass_wool_24k_50mm")}))
    for training in (trained, _legacy(tmp_path), tmp_path / "absent" / TRAINING_FILE):
        with pytest.raises(SurrogateNotTrainedOn, match=f"固定面 \\['{ZONE}'\\] 放的 {MPP} 不屬於任何家族，替身沒在這幾片訓練過它"):
            _covers(training, {ZONE: MPP})


def test_a_fixed_surface_trained_as_a_fixed_candidate_on_those_patches_passes(tmp_path: Path) -> None:
    """對照：建替身時把同一份構造當准用清單的固定材料放在同一片訓練過，就收；換一片沒放過的照樣拒收；方案自己的材料不核。"""
    training = _written(tmp_path, _fixed_targets({ZONE: ("glass_wool_48k", f"fixed:{MPP}")}))
    _covers(training, {ZONE: MPP})
    with pytest.raises(SurrogateNotTrainedOn, match=f"固定面 \\['x0@r1_c1'\\] 放的 {MPP}"):
        _covers(training, {"x0@r1_c1": MPP})
    _covers(training, {"x0@r1_c1": SCHEME_MATERIAL})
