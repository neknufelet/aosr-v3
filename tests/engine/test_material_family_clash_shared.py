"""材料庫有一筆材料的代號跟搜尋設定的材料家族同名時（#1202-2、#1468 分區 P3 #1506-r），網頁拒收那一句一個字都不准變。

網頁那條（``GradientJobs._materials``，開跑計畫 ``plan`` 與深度核對 ``depth_targets`` 共用）在接上材料庫之前先比代號，
撞名就拒收，用「材料「顯示名」（代號）」點名。這一支先釘住那一句的全文：同名判斷搬到材料層共用一支之後，網頁照樣是這一句。

資料全是考卷自己編的：搜尋設定照 ``test_gui_gradient_family_clash`` 那一份（內建設定檔第一個家族的代號改成 ``steel_vpr``），
材料庫一筆可最佳化材料照 ``test_material_library_vpr`` 的 32K 棉，代號改成 ``steel_vpr``。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from tests.engine.test_gui_gradient_family_clash import CLASH_ID, _optimizable_jobs
from tests.engine.test_gui_gradient_jobs import _scheme
from tests.engine.test_material_library_vpr import _wool

# 網頁拒收那一句的全文（主線 47a7da59 的 gui/gradient_jobs.py 寫出來的樣子）。
WEB_WORDS = f"材料「{_wool()['label']}」（{CLASH_ID}）的代號跟搜尋設定的材料家族同名，請到材料庫改代號"


def test_the_web_refusal_keeps_its_exact_words_in_plan_and_depth_targets(tmp_path: Path) -> None:
    """抓：同名判斷搬家之後，網頁開跑計畫或深度核對拒收的字樣變了（多一個字、少一個字、換了點名格式都算）。"""
    jobs = _optimizable_jobs(tmp_path)
    with pytest.raises(PlanRefused) as planned:
        jobs.plan(_scheme(), None, GradientRequest())
    with pytest.raises(PlanRefused) as targets:
        jobs.depth_targets()
    assert str(planned.value) == WEB_WORDS
    assert str(targets.value) == WEB_WORDS
