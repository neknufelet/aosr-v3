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
from aosr.gradient import template_ledger as templates
from aosr.gradient.material_gradient_ledger import MaterialGradientHeader
from aosr.gui.gradient_follow import search_rulers
from aosr.materials.search_library import PresetMaterial, with_user_materials
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_boundary import boundary_patches
from aosr.scoring.gradient_objective_jax import gradient_objective_constants
from tests.engine._six_search_helpers import ledger_constants
from tests.engine.test_material_gradient import _gradient_settings, _receivers
from tests.engine.test_material_gradient_library import USER, _base, _kept, _optimizable, _start

BUILTIN = "glass_wool_48k_50mm_gap50"
SCATTERING = {"value": 0.9, "source": "考卷自填"}
_MODEL = cast(ReducedModel, SimpleNamespace(input_hash="input-x", mesh_hash="mesh-x", physics_identity="physics-x",
                                            patch_keys=boundary_patches(), matrices=SimpleNamespace(boundary=(None,) * 6)))


def _header(start: str, *, scattering: bool | dict[str, object], table: bool) -> MaterialGradientHeader:
    """六面都放 ``start`` 的標頭；``scattering`` 是使用者材料帶不帶散射（給字典就是帶那一份），``table`` 是把構造清單交給標頭。"""
    entry = _optimizable(scattering=SCATTERING if scattering is True else scattering) if scattering else _optimizable()
    materials = with_user_materials(_base(), run.presets_table(), (entry,))
    designs = run.designs_for((start,) * 6, materials.settings, kept=_kept(), table=materials.presets)
    constants = gradient_objective_constants(np.asarray(FEM_LANE_FREQUENCIES_HZ), _gradient_settings(), _receivers(), 2)
    presets: tuple[PresetMaterial, ...] = materials.presets if table else ()
    return ledger.header_for(_MODEL, designs, materials.settings, objective_constants=ledger_constants(constants), table=presets)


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
    """控制組：構造清單裡沒有帶散射的材料，標頭逐位等於不交構造清單的（不寫散射摘要那一格）。"""
    with_table = _header(BUILTIN, scattering=False, table=True)
    assert with_table == _header(BUILTIN, scattering=False, table=False)
    assert "scattering_digests" not in with_table.model_dump()


def test_a_refused_ledger_names_the_material_whose_scattering_changed(tmp_path: Path) -> None:
    """Fable L2（協調方 12-04 第 4 題進這包）：散射摘要換過拒收時，修前只說「材料自己帶的散射換過」，不講是哪一筆；構造清單
    整份都算進摘要（含這一場走不到的那一筆），人看不出是哪一筆擋住。拒收句要點名散射換過的那一筆（構造代號）。"""
    old = _header(BUILTIN, scattering={"value": 0.9, "source": "考卷自填"}, table=True)
    new = _header(BUILTIN, scattering={"value": 0.5, "source": "考卷自填"}, table=True)
    path = tmp_path / "ledger.jsonl"
    ledger.write_ledger(path, old, ())
    with pytest.raises(ValueError, match=f"散射換過.*{USER}"):
        ledger.read_ledger(path, expected_header=new)


def test_program_mismatch_rejects_both_ledgers_and_old_headers_are_readable(tmp_path: Path) -> None:
    old = _header(BUILTIN, scattering=False, table=True)
    new = old.model_copy(update={"program_fingerprint": "calc-v1:" + "1" * 64})
    path = tmp_path / "ledger.jsonl"
    ledger.write_ledger(path, old, ())
    assert ledger.read_ledger(path, legacy=True) == (old, ())
    with pytest.raises(ValueError, match="評分程式.*從頭重跑"):
        ledger.read_ledger(path, expected_header=new)
    base_hash = run.file_sha256(path)
    old_template, new_template = (run.template_header_for(header, _base(), _kept(), base_ledger_sha256=base_hash)
                                  for header in (old, new))
    assert new_template.program_fingerprint == new.program_fingerprint
    template_path = tmp_path / "templates.jsonl"
    templates.create_template_ledger(template_path, old_template)
    assert templates.read_template_ledger(template_path, legacy=True) == (old_template, ())
    with pytest.raises(ValueError, match="評分程式.*從頭重跑"):
        templates.read_template_ledger(template_path, expected_header=new_template)


OTHER_PROGRAM = "calc-v1:" + "1" * 64


@pytest.fixture
def search_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """真的走命令列開跑寫出 ``project.json``，兩本帳的完整標頭也照產品寫：網頁認「哪把尺」要看的三份檔成套。"""
    code, _ = _start(tmp_path, monkeypatch, presets=",".join([BUILTIN] * 6))
    assert code == 0
    folder, = (tmp_path / "out").iterdir()
    _write_books(folder, run.read_project(folder).program_fingerprint)
    return folder


def _write_books(folder: Path, program: str | None, *, main: bool = True, template: bool = True) -> None:
    designs = run.designs_for((BUILTIN,) * 6, _base(), kept=_kept(), table=run.presets_table())
    constants = gradient_objective_constants(np.asarray(FEM_LANE_FREQUENCIES_HZ), _gradient_settings(), _receivers(), 2)
    header = ledger.header_for(_MODEL, designs, _base(), objective_constants=ledger_constants(constants), program_fingerprint=program)
    if main:
        (folder / run.LEDGER_FILE).unlink(missing_ok=True)
        ledger.write_ledger(folder / run.LEDGER_FILE, header, ())
    if template:
        (folder / run.TEMPLATES_FILE).unlink(missing_ok=True)
        templates.create_template_ledger(folder / run.TEMPLATES_FILE, run.template_header_for(
            header, _base(), _kept(), base_ledger_sha256=run.file_sha256(folder / run.LEDGER_FILE)))


def _change(path: Path, **changes: object) -> None:
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes) + "\n", encoding="utf-8")


def test_a_whole_search_is_the_present_ruler_even_when_this_program_is_newer(search_folder: Path) -> None:
    """控制組：命令列寫的專案配自己的兩本帳認得是現在的尺；整場都是別版程式算的（評分設定沒變、三份檔一致）也是，
    不因為網頁現在的程式不同就說是舊尺。換樣板帳還沒開也照認。"""
    assert search_rulers(search_folder) == ("current", "current")
    _change(search_folder / run.PROJECT_FILE, program_fingerprint=OTHER_PROGRAM)
    _write_books(search_folder, OTHER_PROGRAM)
    assert search_rulers(search_folder) == ("current", "current")
    (search_folder / run.TEMPLATES_FILE).unlink()
    assert search_rulers(search_folder) == ("current", None)
    _change(search_folder / run.PROJECT_FILE, objective_settings_fingerprint="0" * 64)
    assert search_rulers(search_folder) == (None, None)


@pytest.mark.parametrize("case", ["both-books", "main", "template", "template-objective", "template-constants",
                                  "template-recipe", "main-recipe", "no-program"])
def test_a_project_never_vouches_for_books_of_another_search(search_folder: Path, case: str) -> None:
    """#2161 審查第二輪：``project.json`` 是現在的，兩本帳（或其中一本）是別場的、或自己兜不起來，都不准說算法跟結果頁一樣。"""
    main, template = search_folder / run.LEDGER_FILE, search_folder / run.TEMPLATES_FILE
    if case in ("both-books", "main", "template"):
        _write_books(search_folder, OTHER_PROGRAM, main=case != "template", template=case != "main")
    elif case == "template-objective":
        _change(template, objective_fingerprint="0" * 64)
    elif case == "template-constants":
        constants = json.loads(template.read_text(encoding="utf-8"))["score_constants"]
        _change(template, score_constants=constants | {"category_weights": [1.0] * 6})
    elif case == "template-recipe":
        _change(template, settings_fingerprint="0" * 64)
    elif case == "main-recipe":
        _change(main, settings_fingerprint="0" * 64)
    else:  # 三份都沒記程式指紋：無從判定是不是同一場
        for path in (main, template, search_folder / run.PROJECT_FILE):
            _change(path, program_fingerprint=None)
    assert search_rulers(search_folder) == (None, "old")
