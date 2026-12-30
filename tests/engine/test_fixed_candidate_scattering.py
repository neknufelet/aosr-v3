"""准用清單的固定材料自己帶散射係數（Astra 補審 #1103 r2-N2＝#1121 r2-N4）：換上去那一片的搜尋評分與匯出都用它。

修前固定候選只帶表面阻抗材料：搜尋的評分常數整場共用方案原本那一區的散射，終點匯出也只換材料、散射留舊值
（材料散射 0.84／0.85、原區 0.12，匯出後讀回 0.12）。這裡守換上去那一刻散射跟著換。
"""
from __future__ import annotations


import numpy as np

from aosr.gradient.impedance_angles import patched_scattering
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import fixed_candidates
from tests.engine._fixed_scattering_cases import CARRIED, _fixed_entry


def test_a_user_fixed_material_brings_its_own_scattering_into_the_candidate() -> None:
    """抓固定候選只帶材料、把材料庫那一筆的散射丟掉；沒帶散射的照舊不寫（快照與資料夾名逐位不變）。"""
    [carried] = fixed_candidates(('fixed:panel_scatter',), (), (_fixed_entry(CARRIED),))
    [plain] = fixed_candidates(('fixed:panel_scatter',), (), (_fixed_entry(None),))
    assert carried.scattering == CARRIED
    assert plain.scattering is None and 'scattering' not in plain.model_dump()


def test_patched_scattering_keeps_one_number_per_patch_until_a_band_material_arrives() -> None:
    """抓換散射把整張表攤成二維（一維的評分常數逐位不同）、或逐頻帶的材料只取一個數。"""
    rows = np.asarray([0.1, 0.12, 0.3])
    report = (250.0, 1000.0, 4000.0)
    assert patched_scattering(rows, report, {}) is rows
    assert patched_scattering(rows, report, {1: CARRIED}).tolist() == [0.1, 0.85, 0.3]
    bands = MaterialScattering.model_validate({'source': '合成', 'bands': [
        {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 4000.0, 'value': 0.9}]})
    two = patched_scattering(rows, report, {2: bands})
    assert two.shape == (3, 3)
    assert two[:2].tolist() == [[0.1] * 3, [0.12] * 3]
    assert two[2].tolist() == list(bands.on_axis(report))
