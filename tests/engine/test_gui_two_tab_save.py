"""兩個分頁從同一版各改一處再存（Astra 補審第十一批 #1109 r1-3、第十批 #1103 r1-2）：以前後存的整份蓋掉先存的，兩邊都回成功。
打開時伺服器回那一份的版本，存回同一份時帶回去（If-Match）；檔已經不是那一版就 409、不蓋。沒帶版本的呼叫照舊。
房間尺寸與做法都是考卷自己編的，不是任何真資料。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import zone_document

NAME = "two-tabs"


def _scheme(length: float) -> dict[str, object]:
    document = zone_document() | {"scheme_id": NAME}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": length, "Ly": 3.0, "Lz": 2.5}
    return document


def _client(tmp_path: Path) -> TestClient:
    (tmp_path / "schemes").mkdir(exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text(Scheme.model_validate(_scheme(5.0)).model_dump_json(), encoding="utf-8")
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _stored_length(tmp_path: Path) -> float:
    document = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    return cast(float, document["scene"]["room_m"]["Lx"])


def test_the_later_save_from_an_old_version_does_not_overwrite_the_scheme(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        opened = cast(str, client.get(f"/api/schemes/{NAME}").json()["version"])
        other = client.put(f"/api/schemes/{NAME}", json=_scheme(5.4), headers={"If-Match": opened})
        assert other.status_code == 200, other.text
        newer = cast(str, other.json()["version"])
        assert newer != opened
        late = client.put(f"/api/schemes/{NAME}", json=_scheme(4.6), headers={"If-Match": opened})
        assert late.status_code == 409, late.text
        assert "別的分頁" in late.json()["error"]
        assert _stored_length(tmp_path) == 5.4
        again = client.put(f"/api/schemes/{NAME}", json=_scheme(4.6), headers={"If-Match": newer})
        assert again.status_code == 200, again.text
        assert _stored_length(tmp_path) == 4.6
        # 沒帶版本的呼叫（命令列、別的頁面）照舊存。
        assert client.put(f"/api/schemes/{NAME}", json=_scheme(4.8)).status_code == 200
        assert _stored_length(tmp_path) == 4.8


def test_the_later_save_from_an_old_version_does_not_overwrite_the_zone_design(tmp_path: Path) -> None:
    path = tmp_path / "designs" / f"{NAME}.json"
    with _client(tmp_path) as client:
        opened = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        first = {"scheme_id": NAME, "room_max_depth_m": 0.11}
        other = client.put(f"/api/designs/{NAME}", json=first, headers={"If-Match": opened})
        assert other.status_code == 200, other.text
        late = client.put(f"/api/designs/{NAME}", json={"scheme_id": NAME, "room_max_depth_m": 0.23}, headers={"If-Match": opened})
        assert late.status_code == 409, late.text
        assert "別的分頁" in late.json()["error"]
        assert json.loads(path.read_text(encoding="utf-8"))["room_max_depth_m"] == 0.11
        newer = cast(str, other.json()["version"])
        assert client.get(f"/api/designs/{NAME}").json()["version"] == newer
        again = client.put(f"/api/designs/{NAME}", json={"scheme_id": NAME, "room_max_depth_m": 0.23}, headers={"If-Match": newer})
        assert again.status_code == 200, again.text
        assert json.loads(path.read_text(encoding="utf-8"))["room_max_depth_m"] == 0.23
