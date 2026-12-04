"""材料自己帶的散射要算進搜尋帳本的身分（逐塊審主線第三步 Astra 高 3b-02）。

修前帳本標頭的評分常數指紋取方案原牆的散射；材料自己帶的散射（#1606 起使用者可最佳化材料、固定候選，替-01 起斜牆跟著外框
那一面換）是評分時才套上去的，標頭一個位元都不變：#1606 之前開的帳本接續與交終點照收，舊散射算的決定跟新評分混在同一份結果裡。
修後標頭記這一場每一個帶自己散射的材料（起跑設計與構造清單）的散射摘要，換樣板帳本照抄；沒有帶散射的材料，標頭逐位照舊。
標頭只讀模型中繼資料；這個測試物件沒有聲學矩陣或求值能力，不建立替身。材料是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import run
from aosr.gradient.material_gradient_ledger import MaterialGradientHeader
from aosr.materials.search_library import PresetMaterial, with_user_materials
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_boundary import boundary_patches
from aosr.scoring.gradient_objective_jax import gradient_objective_constants
from tests.engine._six_search_helpers import ledger_constants
from tests.engine.test_material_gradient import _gradient_settings, _receivers
from tests.engine.test_material_gradient_library import USER, _base, _kept, _optimizable

BUILTIN = "glass_wool_48k_50mm_gap50"
SCATTERING = {"value": 0.9, "source": "考卷自填"}


def _header(start: str, *, scattering: bool | dict[str, object], table: bool,
            products: tuple[PresetMaterial, ...] | None = None) -> MaterialGradientHeader:
    """六面都放 ``start`` 的標頭；``scattering`` 是使用者材料帶不帶散射（給字典就是帶那一份），``table`` 是把構造清單交給標頭，
    ``products`` 換掉產品構造表（不給照產品的）。"""
    entry = _optimizable(scattering=SCATTERING if scattering is True else scattering) if scattering else _optimizable()
    materials = with_user_materials(_base(), run.presets_table() if products is None else products, (entry,))
    designs = run.designs_for((start,) * 6, materials.settings, kept=_kept(), table=materials.presets)
    model = cast(ReducedModel, SimpleNamespace(input_hash="input-x", mesh_hash="mesh-x", physics_identity="physics-x",
                                              patch_keys=boundary_patches(), matrices=SimpleNamespace(boundary=(None,) * 6)))
    constants = gradient_objective_constants(np.asarray(FEM_LANE_FREQUENCIES_HZ), _gradient_settings(), _receivers(), 2)
    presets: tuple[PresetMaterial, ...] = materials.presets if table else ()
    return ledger.header_for(model, designs, materials.settings, objective_constants=ledger_constants(constants), table=presets)


def test_a_start_material_with_its_own_scattering_refuses_the_old_ledger(tmp_path: Path) -> None:
    """抓起跑那一族帶散射、標頭卻跟不帶散射的一樣：修前寫的帳本（標頭沒有散射摘要）接續時要拒收。"""
    old = _header(USER, scattering=False, table=True)
    new = _header(USER, scattering=True, table=True)
    assert new != old
    path = tmp_path / "ledger.jsonl"
    stale = new.model_copy(update={"scattering_digests": {}}) if "scattering_digests" in type(new).model_fields else new
    ledger.write_ledger(path, stale, ())
    with pytest.raises(ValueError, match="標頭.*對不上"):
        ledger.read_ledger(path, expected_header=new)
    assert ledger.read_ledger(path, expected_header=stale)[0] == stale


@pytest.mark.parametrize("table", (False, True))
def test_a_swap_candidate_with_its_own_scattering_is_in_the_identity(table: bool) -> None:
    """抓換樣板換得到的那一族帶散射、起跑那一族沒有：構造清單交給標頭時要記；換樣板帳本照抄。"""
    plain = _header(BUILTIN, scattering=False, table=table)
    carried = _header(BUILTIN, scattering=True, table=table)
    assert (carried != plain) == table
    template = run.template_header_for(carried, _base(), _kept(), base_ledger_sha256="e" * 64)
    assert template.scattering_digests == carried.scattering_digests


def test_without_scattering_the_header_bytes_do_not_move() -> None:
    """控制組：構造清單裡沒有帶散射的材料，標頭除了構造內容摘要（3a 替-08 起交了構造清單就記）以外逐位等於不交構造清單的
    （不寫散射摘要那一格）。"""
    with_table = _header(BUILTIN, scattering=False, table=True)
    assert with_table.material_digests
    assert with_table.model_copy(update={"material_digests": {}}) == _header(BUILTIN, scattering=False, table=False)
    assert "scattering_digests" not in with_table.model_dump()


def test_a_built_in_template_whose_content_changed_under_the_same_id_refuses_the_old_ledger(tmp_path: Path) -> None:
    """3a 替-08 帳本那一半：產品構造表把 48K 樣板的流阻從 19100 改成 30000、代號不變，修前兩本帳（第一本與換樣板那本）的
    標頭逐位相同，舊分數接著新材料算。標頭要記這一場用到的構造內容，內容不同就對不上：接續拒收、白話說要從頭重跑；
    舊帳本照樣打開得了（不比標頭的讀法，報告與結果頁走這一條；協調方 12-04 第 5 題）。"""
    changed = []
    for preset in run.presets_table():
        material = json.loads(json.dumps(preset.material))
        if preset.id == BUILTIN:
            material["layers"][0]["flow_resistivity_pa_s_m2"] = 30000.0
        changed.append(preset.model_copy(update={"material": material}))
    old = _header(BUILTIN, scattering=False, table=True)
    new = _header(BUILTIN, scattering=False, table=True, products=tuple(changed))
    assert new != old
    assert (run.template_header_for(new, _base(), _kept(), base_ledger_sha256="e" * 64)
            != run.template_header_for(old, _base(), _kept(), base_ledger_sha256="e" * 64))
    path = tmp_path / "ledger.jsonl"
    ledger.write_ledger(path, old, ())
    with pytest.raises(ValueError, match="要從頭重跑"):
        ledger.read_ledger(path, expected_header=new)
    assert ledger.read_ledger(path)[0] == old
    # 這一格加進來之前寫的舊帳本樣本（標頭沒有構造內容摘要）：接續拒收、講要從頭重跑；照樣打開得了。
    stale = tmp_path / "stale.jsonl"
    ledger.write_ledger(stale, new.model_copy(update={"material_digests": {}}), ())
    assert "material_digests" not in stale.read_text(encoding="utf-8").splitlines()[0]
    with pytest.raises(ValueError, match="material_digests.*要從頭重跑"):
        ledger.read_ledger(stale, expected_header=new)
    assert ledger.read_ledger(stale)[0].material_digests == {}


def test_a_refused_ledger_names_the_material_whose_scattering_changed(tmp_path: Path) -> None:
    """Fable L2（協調方 12-04 第 4 題進這包）：散射摘要換過拒收時，修前只說「材料自己帶的散射換過」，不講是哪一筆；構造清單
    整份都算進摘要（含這一場走不到的那一筆），人看不出是哪一筆擋住。拒收句要點名散射換過的那一筆（構造代號）。"""
    old = _header(BUILTIN, scattering={"value": 0.9, "source": "考卷自填"}, table=True)
    new = _header(BUILTIN, scattering={"value": 0.5, "source": "考卷自填"}, table=True)
    path = tmp_path / "ledger.jsonl"
    ledger.write_ledger(path, old, ())
    with pytest.raises(ValueError, match=f"散射換過.*{USER}"):
        ledger.read_ledger(path, expected_header=new)
