"""#1830 開門方向改存側檔：方案模型沒有這一格，門向只放在方案旁邊的側檔。

同一份方案只差門向時，方案檔逐位元組相同，搜尋帳本表頭的方案指紋與最佳化材料的輸入版本也相同；
側檔讀寫走 aosr.gui.scheme_view，鍵與值寫錯就擋下。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.gui import gradient_direct
from aosr.gui.scheme_view import DOOR_SWINGS, DoorSwing, SchemeView, read_view, view_path, write_view
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme
from aosr.search import ledger
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine._direct_gui_cases import _direct_jobs
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._furniture_cases import fingerprint, pair, reference_document
from tests.engine._search_store_cases import purpose_settings, settings_document

NAME = "sidecar-room"


def _scheme_file(data_dir: Path) -> Path:
    """兩份資料目錄各放同一份方案：位元組由同一個模型序列化，逐位元組相同。"""
    path = data_dir / "schemes" / f"{NAME}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Scheme.model_validate(reference_document()).model_dump_json(), encoding="utf-8")
    return path


def _store(data_dir: Path, path: Path) -> SearchStore:
    project = Scheme.model_validate_json(path.read_bytes())
    settings = SearchSettings.model_validate(settings_document() | {"purpose": project.purpose})
    identity = SearchIdentity("physical-test", "program-test", purpose_settings(project.purpose))
    return SearchStore.create(data_dir / "searches", project=project, settings=settings, identity=identity,
                              versions={"python": "test-python", "optuna": "test-optuna", "numpy": "test-numpy"})


def _gradient_input(data_dir: Path, path: Path) -> str:
    """最佳化材料頁預覽的輸入版本：天花交給搜尋；方案、分區做法、設定與材料庫換了任何一樣它就不同，搜尋身分也跟著它走。"""
    zones = {"ceiling": {"whole_wall": ZoneDesign(mode="search")}}
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), Scheme.model_validate_json(path.read_bytes()))
    return str(gradient_direct.preview(_direct_jobs(data_dir, FakeLauncher()), NAME, gradient_direct.PlanParameters())["input_version"])


def test_the_scheme_model_has_no_door_swing_field() -> None:
    """門向不准回到方案模型：帶著這一格的方案一律拒收，存出去的方案也沒有這一格。"""
    with pytest.raises(ValidationError):
        Scheme.model_validate(reference_document() | {"door_swings": {"x0:z1": "in_left"}})
    assert "door_swings" not in json.loads(Scheme.model_validate(reference_document()).model_dump_json())


def test_a_swing_never_reaches_the_calculation_input_or_the_fingerprint(tmp_path: Path) -> None:
    """側檔裡有門向，方案照樣是同一份：單對輸入與場景指紋不變。"""
    path = _scheme_file(tmp_path)
    plain = Scheme.model_validate_json(path.read_bytes())
    write_view(tmp_path, NAME, SchemeView(door_swings={"x0:z1": "out_right", "yL:z2": "in_right"}))
    assert read_view(tmp_path, NAME).door_swings == {"x0:z1": "out_right", "yL:z2": "in_right"}
    assert Scheme.model_validate_json(path.read_bytes()) == plain
    assert pair(plain) == pair(Scheme.model_validate(reference_document()))
    assert fingerprint(plain) == fingerprint(Scheme.model_validate(reference_document()))


def test_the_sidecar_sits_next_to_the_scheme_and_the_scheme_file_is_untouched(tmp_path: Path) -> None:
    path = _scheme_file(tmp_path)
    before = path.read_bytes()
    assert read_view(tmp_path, NAME).door_swings == {}  # 沒有側檔：空的
    for swing in DOOR_SWINGS:
        write_view(tmp_path, NAME, SchemeView(door_swings={"x0:z1": cast(DoorSwing, swing)}))
        assert view_path(tmp_path, NAME) == tmp_path / "scheme-views" / f"{NAME}.json"
        assert read_view(tmp_path, NAME).door_swings == {"x0:z1": swing}
        assert path.read_bytes() == before


@pytest.mark.parametrize("bad", [{"x9:z1": "in_left"}, {"x0": "in_left"}, {"x0:z1": "sideways"}, {"x0:z1": 3}])
def test_a_key_or_value_that_is_not_a_door_swing_is_refused(tmp_path: Path, bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SchemeView.model_validate({"door_swings": bad})
    with pytest.raises(ValidationError):
        SchemeView.model_validate({"door_swings": bad, "extra": 1})
    assert not view_path(tmp_path, NAME).exists()


def test_search_ledger_and_gradient_identity_do_not_move_with_the_swing(tmp_path: Path) -> None:
    """同一份方案只差門向：搜尋帳本表頭的方案指紋與最佳化材料的輸入版本逐字相同（#1830 驗收第 1 項）。"""
    plain_dir, swung_dir = tmp_path / "plain", tmp_path / "swung"
    plain_path, swung_path = _scheme_file(plain_dir), _scheme_file(swung_dir)
    write_view(swung_dir, NAME, SchemeView(door_swings={"x0:z1": "out_right"}))
    assert plain_path.read_bytes() == swung_path.read_bytes()
    assert not view_path(plain_dir, NAME).exists()
    assert read_view(swung_dir, NAME).door_swings == {"x0:z1": "out_right"}
    headers = [ledger.header_for(_store(folder, path)) for folder, path in ((plain_dir, plain_path), (swung_dir, swung_path))]
    assert headers[0].project_fingerprint == headers[1].project_fingerprint
    left, right = (header.model_dump() for header in headers)
    left.pop("search_id"); right.pop("search_id")  # 每個搜尋資料夾的代號本來就不同，其餘每一格都要相同
    assert left == right
    same = _gradient_input(plain_dir, plain_path)
    assert _gradient_input(swung_dir, swung_path) == same
    changed = json.loads(swung_path.read_bytes())
    changed["scene"]["sound_speed_m_s"] += 0.5
    swung_path.write_text(Scheme.model_validate(changed).model_dump_json(), encoding="utf-8")
    assert _gradient_input(swung_dir, swung_path) != same  # 真的會算進去的一改就不同
