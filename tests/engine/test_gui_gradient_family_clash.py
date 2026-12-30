"""材料庫某一筆材料的代號撞上搜尋設定裡的家族代號時（#1202-2），開跑計畫與深度核對照樣拒收。

``GradientJobs._materials`` 把搜尋設定的家族與材料庫的可最佳化材料接在一起（``search_library.with_user_materials``：設定的家族在前、
每筆可最佳化材料一個家族接在後），不檢查代號撞名。撞了名時，可最佳化材料會撞進 pydantic 的家族驗證、丟出原始的 ``ValidationError``；
省略 ``family`` 會選到被撞名的那個家族、明填 ``family`` 卻被當成另一種材料拒收——幾條不同的結果。修法是在 ``_materials``
接上材料庫之前先算材料代號與家族代號的重疊、非空就一律 ``PlanRefused``，用「材料「顯示名」（代號）」的格式點名每一筆
（``plan`` 與 ``depth_targets`` 走同一支，拿到同一句話）。

考卷照 ``tests/engine/test_material_library_vpr.py`` 的寫法：自訂搜尋設定把第一個玻璃棉家族的代號改成 ``steel_vpr``，
材料庫放一筆同代號的材料（可調 VPR 或可最佳化材料）；省略、明選與深度核對都拒收、訊息都含代號、「同名」與「改代號」；
拿掉那筆材料後省略與明選都成功（控制組）。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials import library
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _scheme
from tests.engine.test_material_library_vpr import VPR, _vpr, _wool, _panel, _table, _fixed_vpr

Doc = dict[str, object]

CLASH_ID = VPR  # 撞名的代號：可調 VPR「steel_vpr」跟改過的自訂搜尋設定第一個家族同代號。


def _clash_settings_path(tmp_path: Path) -> Path:
    """讀內建的材料梯度設定檔（material_gradient.toml，TOML 格式）、把第一個家族的 id 改成 ``steel_vpr``，寫回 ``tmp_path``。"""
    source = config_path("material_gradient.toml")
    text = source.read_text(encoding="utf-8")
    updated = text.replace('id = "glass_wool_48k"', f'id = "{CLASH_ID}"', 1)
    # 疊層登記的家族代號跟著改（#2162：列了家族表沒有的代號會拒收）。
    head, stacks = updated.split("[[stacked]]", 1)
    updated = "[[stacked]]".join([head, stacks.replace('"glass_wool_48k"', f'"{CLASH_ID}"')])
    assert f'id = "{CLASH_ID}"' in updated, "第一個家族代號沒有照樣被改掉"
    target = tmp_path / "material_gradient.toml"
    target.write_text(updated, encoding="utf-8")
    return target


def _write_library(path: Path, with_vpr: bool) -> None:
    """直接寫檔：可調 VPR 夾在舊材料中間，跟 ``test_material_library_vpr`` 同一種排法。"""
    old = [_wool(), _panel(), _table(), _fixed_vpr()]
    materials = [*old[:2], _vpr(), *old[2:]] if with_vpr else old
    path.write_text(json.dumps({"schema_version": library.SCHEMA_VERSION, "materials": materials}, ensure_ascii=False),
                    encoding="utf-8")


def _jobs(data_dir: Path, settings_path: Path) -> GradientJobs:
    return GradientJobs(data_dir, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), settings_path=settings_path)


def _plan(tmp_path: Path, with_vpr: bool, request: GradientRequest) -> object:
    """排好材料庫與自訂搜尋設定之後，回傳開跑計畫那一支；給了 ``request``（省略或明填家族）。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_library(user_library_path(data_dir), with_vpr)
    settings_path = _clash_settings_path(tmp_path)
    return _jobs(data_dir, settings_path).plan(_scheme(), DesignSettings(scheme_id="zoned", zones={
        "x0": {"r0_c0": ZoneDesign(mode="search"), "r1_c1": ZoneDesign(mode="search")},
        "ceiling": {"r0_c1": ZoneDesign(mode="keep_original")}}), request)


def _write_optimizable_clash_library(path: Path) -> None:
    """直接寫檔：一筆可最佳化材料（不是 VPR、不是固定材料）把代號換成撞名的代號（跟自訂搜尋設定第一個家族同名）。"""
    materials = [_wool() | {"id": CLASH_ID}]
    path.write_text(json.dumps({"schema_version": library.SCHEMA_VERSION, "materials": materials}, ensure_ascii=False),
                    encoding="utf-8")


def _optimizable_jobs(tmp_path: Path) -> GradientJobs:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_optimizable_clash_library(user_library_path(data_dir))
    return _jobs(data_dir, _clash_settings_path(tmp_path))


def test_plan_refuses_a_material_id_that_clashes_with_a_family_id_when_family_is_omitted(tmp_path: Path) -> None:
    """省略 family（本來會選到被撞名的家族）：材料庫有一筆同代號的材料時照樣拒收，訊息點名代號、「同名」與「改代號」。"""
    with pytest.raises(PlanRefused) as caught:
        _plan(tmp_path, with_vpr=True, request=GradientRequest())
    message = str(caught.value)
    assert CLASH_ID in message and "同名" in message and "改代號" in message


def test_plan_refuses_a_material_id_that_clashes_with_a_family_id_when_family_is_named(tmp_path: Path) -> None:
    """明填 family="steel_vpr"（本來會被當成可調 VPR 拒收）：材料庫有一筆同代號的材料時照樣拒收，訊息點名代號、「同名」與「改代號」。"""
    with pytest.raises(PlanRefused) as caught:
        _plan(tmp_path, with_vpr=True, request=GradientRequest(family=CLASH_ID))
    message = str(caught.value)
    assert CLASH_ID in message and "同名" in message and "改代號" in message


def test_an_optimizable_material_that_clashes_with_a_family_id_is_refused_in_plan_and_depth_targets(tmp_path: Path) -> None:
    """可最佳化材料（不是 VPR、不是固定材料）撞名第一個家族：``plan`` 與 ``depth_targets`` 都擲 ``PlanRefused``
    （不走進 pydantic 的 ``ValidationError``），訊息點名代號、「同名」與「改代號」。"""
    jobs = _optimizable_jobs(tmp_path)
    design = DesignSettings(scheme_id="zoned", zones={
        "x0": {"r0_c0": ZoneDesign(mode="search"), "r1_c1": ZoneDesign(mode="search")},
        "ceiling": {"r0_c1": ZoneDesign(mode="keep_original")}})
    with pytest.raises(PlanRefused) as caught_plan:
        jobs.plan(_scheme(), design, GradientRequest())
    with pytest.raises(PlanRefused) as caught_targets:
        jobs.depth_targets()
    for caught in (caught_plan, caught_targets):
        message = str(caught.value)
        assert CLASH_ID in message and "同名" in message and "改代號" in message


def test_plan_goes_through_once_the_clashing_material_is_removed(tmp_path: Path) -> None:
    """控制組：材料庫拿掉那一筆同代號的 VPR 之後，省略 family 與明填 family="steel_vpr" 都成功。"""
    omitted = _plan(tmp_path / "omitted", with_vpr=False, request=GradientRequest())
    named = _plan(tmp_path / "named", with_vpr=False, request=GradientRequest(family=CLASH_ID))
    assert omitted is not None and named is not None


# ---- 拒收那一句的全文（原 test_material_family_clash_shared） ----


# 網頁拒收那一句的全文（主線 47a7da59 的 src/aosr/gui/gradient_jobs.py 寫出來的樣子）。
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
