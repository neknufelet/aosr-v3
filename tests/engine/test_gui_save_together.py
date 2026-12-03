"""方案與每一區的做法一起存（#1468 A-4）。

前兩題是搬前先釘：單獨存方案（PUT /api/schemes/<名字>，本文不帶做法）與單獨存做法（PUT /api/designs/<名字>）
現在回什麼、拒什麼、字句怎麼寫；後端改成能一次收兩份之後，這兩條老路要一字不差。
房間與做法都是考卷自己編的（共用的整面一區樣本），不是任何真資料。"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiHandlers, GuiSettings, create_app
from aosr.gui.file_version import STALE_WORDS
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import zone_document

NAME = "together"
OTHER = "together-other"


def _scheme(length: float, name: str = NAME) -> dict[str, object]:
    document = zone_document() | {"scheme_id": name}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": length, "Ly": 3.0, "Lz": 2.5}
    return document


def _design(depth: float, name: str = NAME) -> dict[str, object]:
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": name, "room_max_depth_m": depth,
            "zones": {"x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k", "none"]}}}}


@contextmanager
def _client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: str | None = None) -> Iterator[TestClient]:
    """起一台網頁（資料夾是這一題自己的）；``busy`` 給了就把每一份方案都當成「正在計算／已經有算好的結果」（凍結），
    不必真的算一次。凍結的判斷在建網頁那一刻就綁進各路由，所以要在建之前換掉。"""
    if busy is not None:
        monkeypatch.setattr(GuiHandlers, "_scheme_in_use", lambda _self, _name: busy)
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text(Scheme.model_validate(_scheme(5.0)).model_dump_json(), encoding="utf-8")
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        yield client


def _bytes(tmp_path: Path, folder: str, name: str = NAME) -> bytes | None:
    path = tmp_path / folder / f"{name}.json"
    return path.read_bytes() if path.exists() else None


def test_saving_the_scheme_alone_answers_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """搬前先釘：單獨存方案。回覆三格（代號、那一句、版本）；內容一樣回「沒有變動」；舊版本 409 照 STALE_WORDS；
    只准新建撞名 409「已經有叫」；從來不碰做法那一檔。"""
    with _client(tmp_path, monkeypatch) as client:
        opened = cast(str, client.get(f"/api/schemes/{NAME}").json()["version"])
        same = client.put(f"/api/schemes/{NAME}", json=_scheme(5.0), headers={"If-Match": opened})
        assert same.status_code == 200, same.text
        assert same.json() == {"scheme_id": NAME, "message": "方案沒有變動", "version": opened}
        saved = client.put(f"/api/schemes/{NAME}", json=_scheme(5.4), headers={"If-Match": opened})
        assert saved.status_code == 200, saved.text
        assert set(saved.json()) == {"scheme_id", "message", "version"}
        assert saved.json()["message"] == "方案已儲存" and saved.json()["version"] != opened
        late = client.put(f"/api/schemes/{NAME}", json=_scheme(4.6), headers={"If-Match": opened})
        assert late.status_code == 409 and late.json() == {"error": f"方案「{NAME}」{STALE_WORDS}"}
        taken = client.put(f"/api/schemes/{NAME}", json=_scheme(4.6), headers={"If-None-Match": "*"})
        assert taken.status_code == 409 and taken.json()["error"].startswith(f"已經有叫「{NAME}」的方案")
        fresh = client.put(f"/api/schemes/{OTHER}", json=_scheme(4.8, OTHER), headers={"If-None-Match": "*"})
        assert fresh.status_code == 200 and fresh.json()["message"] == "方案已儲存"
        assert _bytes(tmp_path, "designs") is None and _bytes(tmp_path, "designs", OTHER) is None
        assert json.loads(cast(bytes, _bytes(tmp_path, "schemes")))["scene"]["room_m"]["Lx"] == 5.4
    with _client(tmp_path / "frozen", monkeypatch, busy="正在計算") as client:
        frozen = client.put(f"/api/schemes/{NAME}", json=_scheme(5.4))
        assert frozen.status_code == 409
        assert frozen.json()["error"] == f"「{NAME}」正在計算；改過的設定請用「另存新名字」存成新方案，{NAME} 才留得住當比較基準"


def test_saving_the_zone_design_alone_answers_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """搬前先釘：單獨存做法。回覆四格（代號、那一句、每一區的做法、版本）；沒有方案 404；舊版本 409；
    代號跟網址不同、原方案指到自己、對不上方案的區、格式不對各 400，字句照舊；凍結時改了做法 409、一樣的照收；從來不碰方案檔。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = _bytes(tmp_path, "schemes")
        opened = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        saved = client.put(f"/api/designs/{NAME}", json=_design(0.11), headers={"If-Match": opened})
        assert saved.status_code == 200, saved.text
        assert set(saved.json()) == {"scheme_id", "message", "modes", "version"}
        assert saved.json()["message"] == "設計設定已儲存" and saved.json()["modes"]["x0"] == {"whole_wall": "search"}
        late = client.put(f"/api/designs/{NAME}", json=_design(0.23), headers={"If-Match": opened})
        assert late.status_code == 409 and late.json() == {"error": f"方案「{NAME}」每一區的做法{STALE_WORDS}"}
        missing = client.put(f"/api/designs/{OTHER}", json=_design(0.23, OTHER))
        assert missing.status_code == 404 and missing.json() == {"error": f"沒有方案「{OTHER}」，設計設定要跟著方案存"}
        wrong = client.put(f"/api/designs/{NAME}", json=_design(0.23, OTHER))
        assert wrong.status_code == 400 and wrong.json() == {"error": "設計設定的方案代號跟網址不同"}
        itself = client.put(f"/api/designs/{NAME}", json=_design(0.23) | {"original_scheme_id": NAME})
        assert itself.status_code == 400 and itself.json() == {"error": "原方案不能是這一份自己"}
        stray = client.put(f"/api/designs/{NAME}", json=_design(0.23) | {"zones": {"x0": {"r9": {"mode": "search"}}}})
        assert stray.status_code == 400 and stray.json() == {"error": "設計設定的 x0 分區 r9 方案裡沒有"}
        broken = client.put(f"/api/designs/{NAME}", json=_design(0.23) | {"room_max_depth_m": -1})
        assert broken.status_code == 400 and broken.json() == {"error": "設計設定格式不對：1 處"}
        assert json.loads(cast(bytes, _bytes(tmp_path, "designs")))["room_max_depth_m"] == 0.11
        assert _bytes(tmp_path, "schemes") == scheme
    with _client(tmp_path / "frozen", monkeypatch, busy="已經有算好的結果") as client:
        frozen = client.put(f"/api/designs/{NAME}", json=_design(0.11))
        assert frozen.status_code == 409
        assert frozen.json()["error"] == f"「{NAME}」已經有算好的結果，每一區的做法不能再改；要留住這一頁改的，按房間名字的選單「複製這一間」存成新的一間"
        assert client.put(f"/api/designs/{NAME}", json={"scheme_id": NAME}).status_code == 200
