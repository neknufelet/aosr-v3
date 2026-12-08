"""Astra 補審第十二批 #1100（第 3 條）：重建替身換掉格子（``replace``）後，舊的那一份整份搬去 retired 資料夾，
可是開跑時寫進 ``project.json`` 的還是格子路徑：舊搜尋接續與首次終點都讀到新的那份，manifest 摘要不同，一律拒收。

修：換掉格子時在新的那份旁邊留一張「舊的搬去哪」的紀錄（逐份記 manifest 摘要），接續與終點照開始時記的摘要
先找格子、對不上再找紀錄裡同摘要的那一份；找到的照樣過准用閘門與收據核對。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from aosr.gradient import run
from aosr.gradient.surrogate_build import _install
from aosr.gradient.surrogate_files import MODEL_FILE
from aosr.gradient.surrogate_retired import located_surrogate
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path


def _digest(letter: str) -> str:
    return letter * 64


def _built(folder: Path, letter: str) -> Path:
    """一份假替身：模型檔與記了整份摘要的 manifest（摘要的讀法跟產品同一支）。"""
    folder.mkdir(parents=True)
    model = folder / MODEL_FILE
    model.write_text(letter, encoding="utf-8")
    manifest_path(model).write_text(json.dumps({"manifest_sha256": _digest(letter)}), encoding="utf-8")
    return model


def test_a_search_started_on_a_replaced_surrogate_still_finds_it(tmp_path: Path) -> None:
    slot, retired = tmp_path / "surrogates" / "key", tmp_path / "surrogates" / "retired"
    recorded = _built(slot, "a")  # 舊搜尋開跑時寫進 project.json 的路徑與摘要
    assert located_surrogate(recorded, _digest("a")) == recorded
    _install(_built(tmp_path / "stage-b", "b").parent, slot, retired / "key-1")
    assert located_surrogate(recorded, _digest("a")) == retired / "key-1" / MODEL_FILE
    assert located_surrogate(recorded, _digest("b")) == recorded
    # 再換一次：最早那一份還找得到，第二份也找得到。
    _install(_built(tmp_path / "stage-c", "c").parent, slot, retired / "key-2")
    assert located_surrogate(recorded, _digest("a")) == retired / "key-1" / MODEL_FILE
    assert located_surrogate(recorded, _digest("b")) == retired / "key-2" / MODEL_FILE
    assert located_surrogate(recorded, _digest("c")) == recorded


def test_an_unknown_or_tampered_copy_falls_back_to_the_recorded_path(tmp_path: Path) -> None:
    """抓照紀錄就交出一份摘要已經不同的舊檔（紀錄寫的摘要不算數，要重讀那一份的 manifest），或找不到時亂指。"""
    slot, retired = tmp_path / "surrogates" / "key", tmp_path / "surrogates" / "retired"
    recorded = _built(slot, "a")
    _install(_built(tmp_path / "stage-b", "b").parent, slot, retired / "key-1")
    old = retired / "key-1" / MODEL_FILE
    manifest_path(old).write_text(json.dumps({"manifest_sha256": _digest("d")}), encoding="utf-8")
    assert located_surrogate(recorded, _digest("a")) == recorded  # 之後核摘要那一步照舊拒收、講摘要變了
    assert located_surrogate(recorded, _digest("e")) == recorded


def test_replacing_a_slot_whose_old_manifest_cannot_be_read_still_installs(tmp_path: Path) -> None:
    """抓舊的 manifest 壞掉（例如被閘門拒收的那一份）時，留紀錄那一步把整個安裝弄失敗。"""
    slot, retired = tmp_path / "surrogates" / "key", tmp_path / "surrogates" / "retired"
    recorded = _built(slot, "a")
    manifest_path(recorded).write_text("{", encoding="utf-8")
    assert _install(_built(tmp_path / "stage-b", "b").parent, slot, retired / "key-1") == str(retired / "key-1")
    assert located_surrogate(recorded, _digest("b")) == recorded
    assert located_surrogate(recorded, _digest("a")) == recorded


class _Stop(Exception):
    """核到設定那一步就停：前面替身那幾格（閘門、摘要、收據）都核過了。"""


def test_resume_checks_run_on_the_copy_found_by_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查：考卷只考找路的小工具，``check_inputs`` 還是拿格子路徑去過閘門、核收據也不會紅。這裡把方案與閘門換成
    記下路徑的替身，收據兩份內容不同：格子裡是新的、retired 裡是開始時那一份；核過收據才走到設定那一步。"""
    slot, retired = tmp_path / "surrogates" / "key", tmp_path / "surrogates" / "retired"
    recorded = _built(slot, "a")
    receipt_path(recorded).write_text("開始時的收據", encoding="utf-8")
    _install(_built(tmp_path / "stage-b", "b").parent, slot, retired / "key-1")
    receipt_path(recorded).write_text("新的收據", encoding="utf-8")
    scheme = tmp_path / "scheme.json"
    scheme.write_text("{}", encoding="utf-8")
    gated: list[Path] = []
    monkeypatch.setattr(run, "scheme_from_document", lambda document: None)
    monkeypatch.setattr(run, "scheme_points_hex", lambda scheme: None)
    monkeypatch.setattr(run, "_check_same_points", lambda *args: None)
    monkeypatch.setattr(run, "gated_surrogate", lambda path, **kwargs: gated.append(path))
    monkeypatch.setattr(run, "project_settings", lambda project: (_ for _ in ()).throw(_Stop()))
    project = run.GradientProject.model_construct(
        scheme_path=str(scheme), scheme_sha256=run.file_sha256(scheme), surrogate_path=str(recorded),
        surrogate_manifest_sha256=_digest("a"), receipt_sha256=run.file_sha256(receipt_path(retired / "key-1" / MODEL_FILE)),
        source_points=(), receiver_points=(), mesh_hash="m", physics_identity="p", surrogate_physics_identity=None,
        operators_digest=None, purpose="p")
    with pytest.raises(_Stop):
        run.check_inputs(project, allow_legacy_objective=True)
    assert gated == [retired / "key-1" / MODEL_FILE]
