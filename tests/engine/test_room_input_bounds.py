"""房型送出與讀檔時檢查尺寸，底層幾何保有自己的數值防護。"""
import json
from math import ulp
from pathlib import Path
from typing import cast

import pytest

from aosr import runtime
from aosr.reporting.scheme import load_scheme
from aosr.search import cli
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._gui_furniture_drawings import listening_document
from tests.engine.test_gui_app import _app
from tests.engine.test_gui_plan_room_outline import _with_plan


DIMENSIONS = "房間長、寬、高都必須在 1 到 100 公尺之間"


@pytest.mark.parametrize(("axis", "length"), [("Lx", 1e308), ("Ly", 2e-162), ("Lz", 101.0)])
def test_scheme_file_rejects_room_outside_bounds(tmp_path: Path, axis: str, length: float) -> None:
    document = _with_plan(listening_document(), front_left={"along_end_m": 1.1e-9, "along_side_m": 0.499999999})
    cast(dict[str, dict[str, dict[str, float]]], document["scene"])["plan"]["left"]["back_inset_m"] = ulp(0.0)
    cast(dict[str, dict[str, float]], document["scene"])["room_m"][axis] = length
    if axis == "Lx":
        cast(dict[str, dict[str, float]], document["scene"])["room_m"]["Ly"] = 0.75
    path = tmp_path / "scheme.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=DIMENSIONS):
        load_scheme(path)


def test_web_submit_rejects_room_outside_bounds(tmp_path: Path) -> None:
    document = listening_document()
    cast(dict[str, dict[str, float]], document["scene"])["room_m"]["Lz"] = 1e308
    with _app(tmp_path) as client:
        checked = client.post("/api/validate", json=document)
        assert any(DIMENSIONS in row["message"] for row in checked.json()["problems"])
        saved = client.put(f"/api/schemes/{document['scheme_id']}", json=document)
        assert saved.status_code >= 400
        assert DIMENSIONS in str(saved.json())


def test_search_cli_rejects_room_before_reading_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(runtime, "configure_calculation_jax", lambda: None)
    document = listening_document()
    cast(dict[str, dict[str, float]], document["scene"])["room_m"]["Lz"] = 1e308
    path = tmp_path / "scheme.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert cli.main(["start", "--project", str(path), "--settings", str(tmp_path / "missing.json"),
                     "--root", str(tmp_path), "--engine-commit", "unused"]) == 1
    assert DIMENSIONS in capsys.readouterr().err


@pytest.mark.parametrize(("change", "message"), [
    ({"front_left": {"along_end_m": 101.0, "along_side_m": 1.0}}, "切角的兩段長度都不得超過 100 公尺"),
    ({"left": {"front_inset_m": 0.0, "back_inset_m": 1.0}}, "每段牆的長度都不得超過 100 公尺"),
])
def test_scheme_file_rejects_overlong_cut_or_wall(
    tmp_path: Path, change: dict[str, dict[str, float]], message: str,
) -> None:
    document = _with_plan(listening_document())
    cast(dict[str, dict[str, float]], document["scene"])["room_m"]["Lx"] = 100.0
    cast(dict[str, dict[str, object]], document["scene"])["plan"].update(change)
    path = tmp_path / "scheme.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_scheme(path)
