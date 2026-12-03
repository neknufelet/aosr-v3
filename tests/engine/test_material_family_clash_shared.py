"""材料庫有一筆材料的代號跟搜尋設定的材料家族同名時（#1202-2、#1468 分區 P3 #1506-r），網頁拒收那一句一個字都不准變。

網頁那條（``GradientJobs._materials``，開跑計畫 ``plan`` 與深度核對 ``depth_targets`` 共用）在接上材料庫之前先比代號，
撞名就拒收，用「材料「顯示名」（代號）」點名。這一支先釘住那一句的全文：同名判斷搬到材料層共用一支之後，網頁照樣是這一句。
命令列兩條起跑路（開跑 ``gradient.cli`` 的 ``_start_materials``、建替身 ``surrogate_build._open``）叫同一支：同名就拒、句子一樣，
不同名照跑。

資料全是考卷自己編的：搜尋設定照 ``test_gui_gradient_family_clash`` 那一份（內建設定檔第一個家族的代號改成 ``steel_vpr``），
材料庫一筆可最佳化材料照 ``test_material_library_vpr`` 的 32K 棉，代號改成 ``steel_vpr``。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.gradient import cli, surrogate_build
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.materials.search_library import MaterialsRefused
from tests.engine._material_gradient_zones_case import scheme
from tests.engine.test_gui_gradient_family_clash import (
    CLASH_ID, _clash_settings_path, _optimizable_jobs, _write_optimizable_clash_library,
)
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


def _clash_library(tmp_path: Path) -> Path:
    """材料庫檔：一筆可最佳化材料，代號是撞名的 ``steel_vpr``（內建搜尋設定裡沒有這個家族，換回內建設定就不撞）。"""
    path = tmp_path / "materials.json"
    _write_optimizable_clash_library(path)
    return path


def test_command_line_start_refuses_a_clash_with_the_web_words_and_runs_without_one(tmp_path: Path) -> None:
    """抓：命令列開跑（``--materials``）沒擋同名，撞名的可最佳化材料一路走進家族驗證丟 pydantic 的原始錯誤（修前），
    或句子跟網頁不一樣。控制組：同一份材料庫配內建搜尋設定（不撞名）照接成家族、照寫材料快照。"""
    args = argparse.Namespace(materials=_clash_library(tmp_path), presets=(None,), max_steps=None)
    with pytest.raises(MaterialsRefused) as refused:
        cli._start_materials(args, _clash_settings_path(tmp_path), {})
    assert str(refused.value) == WEB_WORDS
    materials, _, snapshot, _ = cli._start_materials(args, config_path("material_gradient.toml"), {})
    assert [entry.id for entry in materials.entries] == [CLASH_ID] and snapshot is not None


def test_command_line_surrogate_build_refuses_a_clash_with_the_web_words_and_opens_without_one(tmp_path: Path) -> None:
    """抓：命令列建替身（``--materials``）沒擋同名（修前丟 pydantic 的原始錯誤），或句子跟網頁不一樣。
    控制組：同一份材料庫配內建搜尋設定照開建（只開建、不算），那一筆接成家族。"""
    library_path, scheme_path = _clash_library(tmp_path), tmp_path / "scheme.json"
    scheme_path.write_text(scheme().model_dump_json(), encoding="utf-8")

    def opened(name: str, settings: Path) -> surrogate_build._Run:
        args = surrogate_build._parser().parse_args([
            "--scheme", str(scheme_path), "--work", str(tmp_path / name / "work"), "--slot", str(tmp_path / name / "slot"),
            "--capabilities", str(config_path("capabilities.toml")), "--settings", str(settings),
            "--materials", str(library_path)])
        return surrogate_build._open(args)

    with pytest.raises(MaterialsRefused) as refused:
        opened("clash", _clash_settings_path(tmp_path))
    assert str(refused.value) == WEB_WORDS
    job = opened("clean", config_path("material_gradient.toml"))
    assert [entry.id for entry in job.materials.entries] == [CLASH_ID]
