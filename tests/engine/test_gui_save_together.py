"""方案與每一區的做法一起存（#1468 A-4）。

前兩題是搬前先釘：單獨存方案（PUT /api/schemes/<名字>，本文不帶做法）與單獨存做法（PUT /api/designs/<名字>）
現在回什麼、拒什麼、字句怎麼寫；後端改成能一次收兩份之後，這兩條老路要一字不差。
後面幾題考一起存：方案 PUT 的本文帶 ``zone_design``（``settings`` 是那一份做法、``version`` 是打開時做法那一版），
同一把鎖裡兩邊都核過才寫、一邊被拒兩邊都不寫；寫到一半失敗要還原；封存插不進兩份中間（修前網頁先存方案、再存做法，
中間被別頁刪掉，封存包收進「新方案配舊做法」的半套）。
房間與做法都是考卷自己編的（共用的整面一區樣本），不是任何真資料。"""
from __future__ import annotations

import errno
import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui import scheme_store, zone_design
from aosr.gui.app import GuiHandlers, GuiSettings, create_app
from aosr.gui.file_version import STALE_WORDS
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import recut_ceiling, rectangle_document, zone_document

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


def _together(length: float, depth: float, version: str | None, name: str = NAME) -> dict[str, object]:
    return _scheme(length, name) | {"zone_design": {"settings": _design(depth, name), "version": version}}


def _stored(tmp_path: Path, folder: str, key: str, name: str = NAME) -> object:
    document = json.loads(cast(bytes, _bytes(tmp_path, folder, name)))
    return document["scene"]["room_m"][key] if folder == "schemes" else document[key]


def test_scheme_and_design_are_saved_in_one_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一次請求兩份都寫進去（含分區位置那一檔），兩個版本一起回、等於之後打開時拿到的；方案沒變、只改做法也照存做法；
    存成新名字（If-None-Match: *）兩份一起建。修前方案那一支不認得 zone_design 這一格，整份 422。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = cast(str, client.get(f"/api/schemes/{NAME}").json()["version"])
        design = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        saved = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.11, design), headers={"If-Match": scheme})
        assert saved.status_code == 200, saved.text
        reply = saved.json()
        assert reply["message"] == "方案已儲存" and reply["zone_design"]["message"] == "設計設定已儲存"
        assert reply["zone_design"]["modes"]["x0"] == {"whole_wall": "search"}
        assert reply["version"] == client.get(f"/api/schemes/{NAME}").json()["version"]
        assert reply["zone_design"]["version"] == client.get(f"/api/designs/{NAME}").json()["version"]
        assert _stored(tmp_path, "schemes", "Lx") == 5.4 and _stored(tmp_path, "designs", "room_max_depth_m") == 0.11
        assert (tmp_path / "designs" / "places" / f"{NAME}.json").is_file()
        only_design = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, reply["zone_design"]["version"]),
                                 headers={"If-Match": reply["version"]})
        assert only_design.status_code == 200, only_design.text
        assert only_design.json()["message"] == "方案沒有變動" and only_design.json()["version"] == reply["version"]
        assert _stored(tmp_path, "designs", "room_max_depth_m") == 0.23
        fresh = client.put(f"/api/schemes/{OTHER}", json=_together(4.8, 0.17, None, OTHER), headers={"If-None-Match": "*"})
        assert fresh.status_code == 200, fresh.text
        assert _stored(tmp_path, "schemes", "Lx", OTHER) == 4.8 and _stored(tmp_path, "designs", "room_max_depth_m", OTHER) == 0.17


def test_a_refused_design_keeps_the_scheme_unwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """做法那一邊被拒（別的分頁先存過的舊版本、對不上方案的區、格式不對、指到自己），方案那一邊就算改了也不准先寫進去；
    回的碼與字句跟單獨存做法時一樣。修前網頁先存方案、做法才被拒，留下新方案配舊做法。"""
    with _client(tmp_path, monkeypatch) as client:
        opened = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        assert client.put(f"/api/designs/{NAME}", json=_design(0.11)).status_code == 200  # 別的分頁先存了做法
        before = (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs"))
        stale = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, opened))
        assert stale.status_code == 409 and stale.json() == {"error": f"方案「{NAME}」每一區的做法{STALE_WORDS}"}
        stray = _scheme(5.4) | {"zone_design": {"settings": _design(0.23) | {"zones": {"x0": {"r9": {"mode": "search"}}}}, "version": None}}
        refused = client.put(f"/api/schemes/{NAME}", json=stray)
        assert refused.status_code == 400 and refused.json() == {"error": "設計設定的 x0 分區 r9 方案裡沒有"}
        broken = _scheme(5.4) | {"zone_design": {"settings": _design(0.23) | {"room_max_depth_m": -1}, "version": None}}
        assert client.put(f"/api/schemes/{NAME}", json=broken).json() == {"error": "設計設定格式不對：1 處"}
        itself = _scheme(5.4) | {"zone_design": {"settings": _design(0.23) | {"original_scheme_id": NAME}, "version": None}}
        assert client.put(f"/api/schemes/{NAME}", json=itself).json() == {"error": "原方案不能是這一份自己"}
        assert (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs")) == before


def test_a_frozen_scheme_writes_neither_side(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """凍結（正在算或已經有算好的結果）：方案改了照方案那一句擋；方案沒改、只改做法照做法那一句擋；兩邊都不寫。
    一樣的方案配一樣的做法照收（網頁存檔時常常兩樣都沒改）。"""
    with _client(tmp_path, monkeypatch, busy="正在計算") as client:
        before = (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs"))
        changed = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.11, None))
        assert changed.status_code == 409 and "另存新名字" in changed.json()["error"]
        design_only = client.put(f"/api/schemes/{NAME}", json=_together(5.0, 0.11, None))
        assert design_only.status_code == 409
        assert design_only.json()["error"] == f"「{NAME}」正在計算，每一區的做法不能再改；要留住這一頁改的，按房間名字的選單「複製這一間」存成新的一間"
        assert (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs")) == before
        same = _scheme(5.0) | {"zone_design": {"settings": {"scheme_id": NAME}, "version": None}}
        assert client.put(f"/api/schemes/{NAME}", json=same).status_code == 200


def test_an_archive_cannot_land_between_the_scheme_and_its_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份換上的中間（方案換好、做法還沒）另一個執行緒來封存：封存要等這一次存完，包裡是新方案配新做法，不准半套。
    封存在存之前就搬走了方案（帶著打開時的版本）：方案那一邊 409，做法也不寫、不在包外留孤立的做法檔。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = cast(str, client.get(f"/api/schemes/{NAME}").json()["version"])
        assert client.put(f"/api/designs/{NAME}", json=_design(0.11)).status_code == 200
        design = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        archived: list[dict[str, object]] = []
        racer = threading.Thread(target=lambda: archived.append(client.post(f"/api/schemes/{NAME}/archive", json={}).json()))
        real_swap = getattr(scheme_store, "_swap", None)
        swaps: list[Path] = []

        def swap_with_racer(temporary: Path, target: Path, create_only: bool) -> None:
            swaps.append(target)
            if len(swaps) == 2:  # 方案換好了、做法還沒：封存從這裡插進來，等它（鎖住就等不到）
                racer.start()
                racer.join(timeout=0.5)
            assert real_swap is not None
            real_swap(temporary, target, create_only)

        monkeypatch.setattr(scheme_store, "_swap", swap_with_racer, raising=False)
        saved = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, design), headers={"If-Match": scheme})
        assert saved.status_code == 200, saved.text
        racer.join(timeout=30)
        assert swaps[:2] == [tmp_path / "schemes" / f"{NAME}.json", tmp_path / "designs" / f"{NAME}.json"]
        package = tmp_path / "archive" / "packages" / cast(str, archived[0]["package_id"])
        assert json.loads((package / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))["scene"]["room_m"]["Lx"] == 5.4
        assert json.loads((package / "designs" / f"{NAME}.json").read_text(encoding="utf-8"))["room_max_depth_m"] == 0.23
        late = client.put(f"/api/schemes/{NAME}", json=_together(4.6, 0.31, saved.json()["zone_design"]["version"]),
                          headers={"If-Match": saved.json()["version"]})
        assert late.status_code == 409 and late.json() == {"error": f"方案「{NAME}」{STALE_WORDS}"}
        assert _bytes(tmp_path, "schemes") is None and _bytes(tmp_path, "designs") is None


def test_a_failed_second_swap_puts_the_first_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份都寫成暫存檔之後換上；第二份（做法）換不上：已經換上的方案還原成原本的位元組，存成新名字的那一份拿掉，
    兩邊都是舊的，回一句白話（400，跟其他寫檔失敗一樣；原因不照抄原始錯誤，沒有錯誤代碼的一律「寫檔失敗」）。暫存檔不留在資料夾裡。"""
    with _client(tmp_path, monkeypatch) as client:
        assert client.put(f"/api/designs/{NAME}", json=_design(0.11)).status_code == 200
        before = {folder: _bytes(tmp_path, folder) for folder in ("schemes", "designs")}
        places = (tmp_path / "designs" / "places" / f"{NAME}.json").read_bytes()
        real_swap = getattr(scheme_store, "_swap", None)
        calls: list[Path] = []

        def second_fails(temporary: Path, target: Path, create_only: bool) -> None:
            calls.append(target)
            if len(calls) == 2:
                raise OSError("考卷讓第二個換上失敗")
            assert real_swap is not None
            real_swap(temporary, target, create_only)

        monkeypatch.setattr(scheme_store, "_swap", second_fails, raising=False)
        failed = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None))
        assert failed.status_code == 400, failed.text
        assert failed.json() == {"error": "方案與每一區的做法沒存成（寫檔失敗），兩份都還是原本的"}
        assert {folder: _bytes(tmp_path, folder) for folder in ("schemes", "designs")} == before
        assert (tmp_path / "designs" / "places" / f"{NAME}.json").read_bytes() == places
        calls.clear()
        fresh = client.put(f"/api/schemes/{OTHER}", json=_together(4.8, 0.17, None, OTHER), headers={"If-None-Match": "*"})
        assert fresh.status_code == 400 and "兩份都還是原本的" in fresh.json()["error"]
        assert _bytes(tmp_path, "schemes", OTHER) is None and _bytes(tmp_path, "designs", OTHER) is None
        leftovers = [path.name for folder in ("schemes", "designs", "designs/places") for path in (tmp_path / folder).glob(".*.tmp")]
        assert leftovers == []


def _fail_swap(monkeypatch: pytest.MonkeyPatch, number: int, raised: list[OSError]) -> list[Path]:
    """換掉 scheme_store._swap：第 ``number`` 次換上時丟 ``raised`` 最後那一個錯（考卷中途可以再放一個進去），其餘照真的換。
    回每一次換上的目標（呼叫的人可以清掉重數）。"""
    real_swap = scheme_store._swap
    calls: list[Path] = []

    def swap(temporary: Path, target: Path, create_only: bool) -> None:
        calls.append(target)
        if len(calls) == number:
            raise raised[-1]
        real_swap(temporary, target, create_only)

    monkeypatch.setattr(scheme_store, "_swap", swap)
    return calls


def test_a_failed_swap_says_why_in_plain_words_and_logs_the_raw_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    """換上失敗時回給網頁的那一句講白話的原因：磁碟滿了（ENOSPC）、沒有寫入權限（EACCES／EPERM），其他一律「寫檔失敗」；
    不帶英文的系統錯誤字樣，也不帶伺服器上的路徑。原始錯誤（含路徑）寫進伺服器日誌，助理查得到。
    修前把原始錯誤整句（[Errno 28] No space left on device，後面接伺服器上那份做法檔的完整路徑）塞進回覆給使用者看。"""
    server_path = tmp_path / "designs" / f"{NAME}.json"
    raised: list[OSError] = []
    with _client(tmp_path, monkeypatch) as client:
        calls = _fail_swap(monkeypatch, 2, raised)
        for code, reason in ((errno.ENOSPC, "磁碟滿了"), (errno.EACCES, "沒有寫入權限"), (errno.EPERM, "沒有寫入權限"),
                             (errno.EIO, "寫檔失敗")):
            raised.append(OSError(code, os.strerror(code), str(server_path)))
            calls.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=scheme_store.__name__):
                failed = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None))
            assert failed.status_code == 400, failed.text
            assert failed.json() == {"error": f"方案與每一區的做法沒存成（{reason}），兩份都還是原本的"}
            assert os.strerror(code) in caplog.text and str(server_path) in caplog.text
        assert _stored(tmp_path, "schemes", "Lx") == 5.0 and _bytes(tmp_path, "designs") is None


def test_a_resent_save_whose_design_is_already_stored_is_taken_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """伺服器兩份都寫好了、回覆在路上丟了：網頁手上還是打開時那兩個版本，照原樣再送一次。檔裡的做法跟送來的一模一樣，
    就沒有誰的改動會被蓋掉：照收（200），檔不變。修前做法那一邊只看版本，回 409 說「在別的分頁改過」、叫人去複製一間。
    控制組：做法內容不一樣（房間深度上限不同、只有原方案那一格不同）帶舊版本照樣 409，檔不動。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = cast(str, client.get(f"/api/schemes/{NAME}").json()["version"])
        design = cast(str, client.get(f"/api/designs/{NAME}").json()["version"])
        body = _together(5.4, 0.11, design)
        first = client.put(f"/api/schemes/{NAME}", json=body, headers={"If-Match": scheme})
        assert first.status_code == 200, first.text
        stored = (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs"))
        again = client.put(f"/api/schemes/{NAME}", json=body, headers={"If-Match": scheme})
        assert again.status_code == 200, again.text
        assert again.json()["message"] == "方案沒有變動" and again.json()["zone_design"]["version"] == first.json()["zone_design"]["version"]
        assert (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs")) == stored
        deeper = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, design), headers={"If-Match": scheme})
        assert deeper.status_code == 409 and deeper.json() == {"error": f"方案「{NAME}」每一區的做法{STALE_WORDS}"}
        pointed = _scheme(5.4) | {"zone_design": {"settings": _design(0.11) | {"original_scheme_id": OTHER}, "version": design}}
        repointed = client.put(f"/api/schemes/{NAME}", json=pointed, headers={"If-Match": scheme})
        assert repointed.status_code == 409 and repointed.json() == {"error": f"方案「{NAME}」每一區的做法{STALE_WORDS}"}
        assert (_bytes(tmp_path, "schemes"), _bytes(tmp_path, "designs")) == stored


def test_a_failed_places_swap_puts_both_back_and_removes_a_design_that_was_not_there(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第三份（分區位置那一檔）換不上：已經換上的方案與做法兩份都放回原本的。舊方案原本沒有做法檔，新寫進去的那一份要拿掉，
    不是留著（留著就是舊方案配新做法）；分區位置那一檔也不在。暫存檔不留。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = _bytes(tmp_path, "schemes")
        assert _bytes(tmp_path, "designs") is None
        places = tmp_path / "designs" / "places" / f"{NAME}.json"
        calls = _fail_swap(monkeypatch, 3, [OSError(errno.EIO, os.strerror(errno.EIO), str(places))])
        failed = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None))
        assert failed.status_code == 400, failed.text
        assert failed.json() == {"error": "方案與每一區的做法沒存成（寫檔失敗），兩份都還是原本的"}
        assert calls == [tmp_path / "schemes" / f"{NAME}.json", tmp_path / "designs" / f"{NAME}.json", places]
        assert _bytes(tmp_path, "schemes") == scheme
        assert _bytes(tmp_path, "designs") is None
        assert not places.exists()
        leftovers = [path.name for folder in ("schemes", "designs", "designs/places") for path in (tmp_path / folder).glob(".*.tmp")]
        assert leftovers == []


def test_save_as_onto_a_taken_name_writes_no_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一起存成新名字（If-None-Match: *）撞到已經有的名字：409「已經有叫」，做法檔與分區位置那一檔都沒寫，那一份方案也不動。
    兩種撞法各考一次：①核對時名字就在（事先就擋，連分區位置的資料夾都不建）；②核對時還空著、換上那一刻才有人寫進去
    （建連結撞名）：方案永遠第一個換，撞名就停，做法不准先換上去留在那裡。"""
    with _client(tmp_path, monkeypatch) as client:
        taken = tmp_path / "schemes" / f"{OTHER}.json"
        taken.write_text(Scheme.model_validate(_scheme(4.8, OTHER)).model_dump_json(), encoding="utf-8")
        before = taken.read_bytes()
        refused = client.put(f"/api/schemes/{OTHER}", json=_together(5.4, 0.17, None, OTHER), headers={"If-None-Match": "*"})
        assert refused.status_code == 409 and refused.json()["error"].startswith(f"已經有叫「{OTHER}」的方案")
        assert taken.read_bytes() == before and _bytes(tmp_path, "designs", OTHER) is None
        assert not (tmp_path / "designs" / "places").exists()

        late = "together-late"
        other_writer = Scheme.model_validate(_scheme(5.0, late)).model_dump_json()
        real_swap = scheme_store._swap

        def name_taken_meanwhile(temporary: Path, target: Path, create_only: bool) -> None:
            if target == tmp_path / "schemes" / f"{late}.json" and not target.exists():
                target.write_text(other_writer, encoding="utf-8")  # 別人在核對之後、換上之前寫進同一個名字
            real_swap(temporary, target, create_only)

        monkeypatch.setattr(scheme_store, "_swap", name_taken_meanwhile)
        collided = client.put(f"/api/schemes/{late}", json=_together(4.6, 0.31, None, late), headers={"If-None-Match": "*"})
        assert collided.status_code == 409, collided.text
        assert collided.json()["error"].startswith(f"已經有叫「{late}」的方案")
        assert _bytes(tmp_path, "schemes", late) == other_writer.encode("utf-8")
        assert _bytes(tmp_path, "designs", late) is None and not (tmp_path / "designs" / "places" / f"{late}.json").exists()
        leftovers = [path.name for folder in ("schemes", "designs", "designs/places") for path in (tmp_path / folder).glob(".*.tmp")]
        assert leftovers == []


def test_a_save_cut_off_between_files_reads_back_as_one_version_after_a_restart(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐塊審主線第五步 5a M2／5b 5-10（三份檔那一半）：同一次存檔要換方案、做法、分區位置三份，方案換好、做法還沒換上時
    行程停掉（考卷讓第二次換上丟 SystemExit：跟真的停掉一樣，不走「換失敗就放回去」那一條）。重開網頁（照建網頁那一條路
    再起一台）之後三份要是同一版：全是原本的，或全是這次存的。修前重開讀到新方案配舊做法、舊位置。
    天花板兩區對調位置、房間深度上限改了：三份的內容都跟原本的不同，看得出哪一份換了。"""
    path = tmp_path / "schemes" / f"{NAME}.json"
    path.parent.mkdir(parents=True)
    (tmp_path / "designs").mkdir()
    old = Scheme.model_validate(rectangle_document() | {"scheme_id": NAME})
    path.write_text(old.model_dump_json(), encoding="utf-8")
    zones = {"ceiling": {"r1_c1": {"mode": "search"}}}
    write_design(tmp_path, DesignSettings.model_validate({"scheme_id": NAME, "room_max_depth_m": 0.11, "zones": zones}), old)
    files = [path, tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    new = Scheme.model_validate(recut_ceiling() | {"scheme_id": NAME})
    settings = DesignSettings.model_validate({"scheme_id": NAME, "room_max_depth_m": 0.23, "zones": zones})
    real_swap = scheme_store._swap
    calls: list[Path] = []

    def stops_at_the_second(temporary: Path, target: Path, create_only: bool) -> None:
        calls.append(target)
        if len(calls) == 2:
            raise SystemExit("考卷：行程在換第二份的時候停掉")
        real_swap(temporary, target, create_only)

    monkeypatch.setattr(scheme_store, "_swap", stops_at_the_second)
    with pytest.raises(SystemExit):
        scheme_store.store_scheme(threading.Lock(), lambda _name: None, path, new, False, None,
                                  scheme_store.DesignPart(settings=settings))
    monkeypatch.setattr(scheme_store, "_swap", real_swap)
    assert calls == files[:2]  # 前提：方案換上了，換做法那一下停掉
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        read = client.get(f"/api/designs/{NAME}")
    changed = [file.read_bytes() != earlier for file, earlier in zip(files, before, strict=True)]
    assert changed in ([False] * 3, [True] * 3), f"重開之後三份不是同一版（方案、做法、分區位置各換了沒）：{changed}"
    assert read.status_code == 200 and read.json()["problems"] == [], read.text


def test_a_save_whose_halfway_record_cannot_be_written_says_why_in_plain_words(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """「換到一半」紀錄（designs/saving/<方案>.json）自己寫不進去（考卷讓寫紀錄那一步丟「磁碟滿了」）：一起存與單獨存做法兩條路
    都回白話一句，跟換檔失敗那一條同一套原因字句，不帶英文的系統錯誤、也不帶伺服器上的路徑；檔一份都沒動。
    修前那一步的原始錯誤（[Errno 28] No space left on device 加紀錄檔的完整路徑）整句回給網頁。"""
    with _client(tmp_path, monkeypatch) as client:
        scheme = _bytes(tmp_path, "schemes")
        real_put = zone_design._put_bytes

        def full_disk(path: Path, raw: bytes) -> None:
            if path.parent.name == "saving":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
            real_put(path, raw)

        monkeypatch.setattr(zone_design, "_put_bytes", full_disk)
        together = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None))
        alone = client.put(f"/api/designs/{NAME}", json=_design(0.23))
        assert together.json() == {"error": "方案與每一區的做法沒存成（磁碟滿了），兩份都還是原本的"}, together.text
        assert alone.json() == {"error": "每一區的做法沒存成（磁碟滿了），做法與分區位置都還是原本的"}, alone.text
        for reply in (together, alone):
            assert reply.status_code == 400
            assert str(tmp_path) not in reply.text and os.strerror(errno.ENOSPC) not in reply.text
        assert _bytes(tmp_path, "schemes") == scheme and _bytes(tmp_path, "designs") is None


def test_a_together_save_that_cannot_put_a_file_back_keeps_the_halfway_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查第 1 條（跟方案一起存那一半）：方案與做法換好 → 分區位置那一檔因磁碟滿寫不進去 → 舊方案也寫不回去（同一個原因）。
    這時「換到一半」紀錄要留著：清出空間重開網頁時才照它把三份放回原本的。修前放不回原本的也照樣刪掉紀錄，
    之後再也沒有辦法恢復一致（方案與做法是新的、位置是舊的）。"""
    with _client(tmp_path, monkeypatch) as client:
        assert client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None)).status_code == 200
        files = [tmp_path / "schemes" / f"{NAME}.json", tmp_path / "designs" / f"{NAME}.json",
                 tmp_path / "designs" / "places" / f"{NAME}.json"]
        before = [file.read_bytes() for file in files]
        real_swap, real_bytes = scheme_store._swap, scheme_store._replace_bytes
        full = errno.ENOSPC

        def places_full(temporary: Path, target: Path, create_only: bool) -> None:
            if target == files[2]:
                raise OSError(full, os.strerror(full), str(target))
            real_swap(temporary, target, create_only)

        def scheme_full(target: Path, raw: bytes) -> None:
            if target == files[0]:
                raise OSError(full, os.strerror(full), str(target))
            real_bytes(target, raw)

        monkeypatch.setattr(scheme_store, "_swap", places_full)
        monkeypatch.setattr(scheme_store, "_replace_bytes", scheme_full)
        failed = client.put(f"/api/schemes/{NAME}", json=_together(5.8, 0.31, None))
        monkeypatch.setattr(scheme_store, "_swap", real_swap)
        monkeypatch.setattr(scheme_store, "_replace_bytes", real_bytes)
        assert failed.status_code == 400, failed.text
        journal = tmp_path / zone_design.SAVING_DIR / f"{NAME}.json"
        assert journal.is_file(), "放不回原本的時候「換到一半」紀錄被刪掉了：重開網頁也救不回一致"
        zone_design.restore_unfinished_swaps(tmp_path)
        assert [file.read_bytes() for file in files] == before, "重開之後沒有照紀錄放回原本的"
        assert not journal.exists()


def test_a_scheme_whose_unfinished_record_cannot_be_put_back_is_neither_read_nor_written(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查第 2 條：上一次存到一半（方案換好、做法還沒換上）行程就停了；重開網頁時因磁碟滿放不回原本的。
    修前只寫日誌、照樣開放讀寫：網頁讀到新方案配舊做法（兩次讀到的方案版本一樣，版本核對也抓不到），
    接著再存一次還會蓋掉還沒處理的紀錄。修後讀方案、讀做法、存方案、存做法都回 409 白話一句，檔與紀錄都不動；
    清出空間重開之後照紀錄放回原本的、恢復正常。"""
    path = tmp_path / "schemes" / f"{NAME}.json"
    path.parent.mkdir(parents=True)
    (tmp_path / "designs").mkdir()
    old = Scheme.model_validate(rectangle_document() | {"scheme_id": NAME})
    path.write_text(old.model_dump_json(), encoding="utf-8")
    zones = {"ceiling": {"r1_c1": {"mode": "search"}}}
    write_design(tmp_path, DesignSettings.model_validate({"scheme_id": NAME, "zones": zones}), old)
    files = [path, tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    new = Scheme.model_validate(recut_ceiling() | {"scheme_id": NAME})
    settings = DesignSettings.model_validate({"scheme_id": NAME, "room_max_depth_m": 0.23, "zones": zones})
    real_swap = scheme_store._swap
    calls: list[Path] = []

    def stops_at_the_second(temporary: Path, target: Path, create_only: bool) -> None:
        calls.append(target)
        if len(calls) == 2:
            raise SystemExit("考卷：行程在換第二份的時候停掉")
        real_swap(temporary, target, create_only)

    monkeypatch.setattr(scheme_store, "_swap", stops_at_the_second)
    with pytest.raises(SystemExit):
        scheme_store.store_scheme(threading.Lock(), lambda _name: None, path, new, False, None,
                                  scheme_store.DesignPart(settings=settings))
    monkeypatch.setattr(scheme_store, "_swap", real_swap)
    assert calls == files[:2]  # 前提：方案換上了，換做法那一下停掉
    journal = tmp_path / zone_design.SAVING_DIR / f"{NAME}.json"
    assert journal.is_file()
    real_put = zone_design._put_bytes
    full = errno.ENOSPC

    def scheme_full(target: Path, raw: bytes) -> None:
        if target == files[0]:
            raise OSError(full, os.strerror(full), str(target))
        real_put(target, raw)

    monkeypatch.setattr(zone_design, "_put_bytes", scheme_full)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        mid = [file.read_bytes() for file in files]  # 重開時放不回原本的：方案那一份還是新的，做法與位置是舊的
        replies = [client.get(f"/api/schemes/{NAME}"), client.get(f"/api/designs/{NAME}"),
                   client.put(f"/api/schemes/{NAME}", json=_together(5.8, 0.31, None)),
                   client.put(f"/api/designs/{NAME}", json=_design(0.31))]
        for reply in replies:
            # 還沒放回原本的：四條路都不准讀寫（修前讀的兩條回 200、存的兩條照存）。
            assert reply.status_code == 409, f"上一次存到一半還沒放回原本的，卻照樣開放讀寫：{reply.text}"
            assert set(reply.json()) == {"error"} and NAME in reply.json()["error"], reply.text
            assert str(tmp_path) not in reply.text  # 白話一句，不帶伺服器上的路徑
        assert journal.is_file() and [file.read_bytes() for file in files] == mid  # 被擋下的請求一份都沒寫
    monkeypatch.setattr(zone_design, "_put_bytes", real_put)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        opened = client.get(f"/api/designs/{NAME}")
    assert opened.status_code == 200 and opened.json()["problems"] == [], opened.text
    assert [file.read_bytes() for file in files] == before and not journal.exists()


def _record_as_a_folder(root: Path, name: str) -> Path:
    """把 designs/saving/<名字>.json 建成一個資料夾：開站放回時讀它會丟 IsADirectoryError（讀不到，不是讀不懂）。"""
    journal = root / "designs" / "saving" / f"{name}.json"
    journal.mkdir(parents=True)
    return journal


def test_a_halfway_record_that_cannot_be_read_does_not_stop_the_site_from_starting(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """開站放回紀錄時讀不到（這裡是紀錄檔變成一個資料夾）會讓整個網頁起不來：修前開站那一下就丟 IsADirectoryError。
    讀不到的紀錄照「讀不懂」那一套處理：寫日誌、跳過、紀錄留著，網頁照常起來、別的方案照常讀得到。"""
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{OTHER}.json").write_text(
        Scheme.model_validate(_scheme(5.0, OTHER)).model_dump_json(), encoding="utf-8")
    journal = _record_as_a_folder(tmp_path, NAME)
    with _client(tmp_path, monkeypatch) as client:  # 修前這一行就丟 IsADirectoryError
        other = client.get(f"/api/schemes/{OTHER}")
        assert other.status_code == 200, other.text
        assert other.json()["scheme"]["scheme_id"] == OTHER
    assert journal.is_dir(), "讀不到的紀錄要留著"


def test_a_halfway_record_that_cannot_be_read_names_that_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """讀不到的紀錄（不是讀不懂）同樣要回「讀不懂」那一句、點名那個紀錄檔，那份方案照舊鎖住。
    修前開站那一下就丟 IsADirectoryError（網頁起不來）。"""
    journal = _record_as_a_folder(tmp_path, NAME)
    with _client(tmp_path, monkeypatch) as client:
        opened = client.get(f"/api/schemes/{NAME}")
        assert opened.status_code == 409, opened.text
        words = opened.json()["error"]
        assert f"designs/saving/{NAME}.json" in words, words
        assert "磁碟" not in words, words
    assert journal.is_dir(), "讀不到的紀錄要留著"


def test_an_unexpected_error_while_restoring_a_record_does_not_stop_the_site(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """開站處理紀錄時任何錯都不准讓網頁起不來：這裡讓讀那一份紀錄丟 RuntimeError（紀錄指到的檔是循環的符號連結就會這樣）。
    修前開站那一下就丟出去。修後：寫日誌、紀錄留著、那份方案回 409，別的方案照常讀得到。"""
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{OTHER}.json").write_text(
        Scheme.model_validate(_scheme(5.0, OTHER)).model_dump_json(), encoding="utf-8")
    journal = tmp_path / "designs" / "saving" / f"{NAME}.json"
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({f"schemes/{NAME}.json": None}), encoding="utf-8")
    real_read_journal = zone_design._read_journal
    seen: list[Path] = []

    def read_journal(data_dir: Path, path: Path) -> dict[Path, bytes | None]:
        if path == journal and not seen:  # 只咬這一份紀錄、只咬開站那一次讀
            seen.append(path)
            raise RuntimeError("循環連結")
        return real_read_journal(data_dir, path)

    monkeypatch.setattr(zone_design, "_read_journal", read_journal)
    with _client(tmp_path, monkeypatch) as client:  # 修前這一行就丟 RuntimeError
        opened = client.get(f"/api/schemes/{NAME}")
        assert opened.status_code == 409, opened.text
        other = client.get(f"/api/schemes/{OTHER}")
        assert other.status_code == 200, other.text
    assert journal.is_file(), "出錯的那份紀錄要留著"


def test_a_halfway_record_that_cannot_be_removed_after_restoring_does_not_stop_the_site(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """開站放回成功後刪紀錄那一下失敗（designs/saving 沒有寫入權限）會讓整個網頁起不來：修前開站就丟 PermissionError。
    刪不掉就寫日誌、紀錄留著（那份方案照舊鎖住），網頁照常起來。"""
    (tmp_path / "schemes").mkdir(parents=True)
    scheme_path = tmp_path / "schemes" / f"{NAME}.json"
    scheme_path.write_text(Scheme.model_validate(_scheme(5.0)).model_dump_json(), encoding="utf-8")
    journal, _ = zone_design.begin_swaps(tmp_path, NAME, [scheme_path])  # 讀得懂、放得回的紀錄
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == journal:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with _client(tmp_path, monkeypatch) as client:  # 修前這一行就丟 PermissionError
        opened = client.get(f"/api/schemes/{NAME}")
        assert opened.status_code == 409, opened.text
    assert journal.is_file(), "刪不掉的紀錄要留著"


def test_a_saving_folder_that_cannot_be_checked_does_not_stop_the_site_and_locks_schemes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """查紀錄資料夾本身出錯（designs/saving 進不去、I/O 錯）會讓整個網頁起不來：修前開站就丟 PermissionError。
    網頁照常起來；讀不到資料夾時不准當成沒有紀錄放行——任一方案先鎖住，回一句白話點名那個資料夾。"""
    saving = tmp_path / "designs" / "saving"
    saving.mkdir(parents=True)
    real_is_dir = Path.is_dir

    def is_dir(self: Path) -> bool:
        if self == saving:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    with _client(tmp_path, monkeypatch) as client:  # 修前這一行就丟 PermissionError
        opened = client.get(f"/api/schemes/{NAME}")
        assert opened.status_code == 409, opened.text
        assert "designs/saving" in opened.json()["error"], opened.text


def test_a_halfway_record_removed_between_check_and_read_is_treated_as_none(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """查到有紀錄、要讀時剛好被正常存檔刪掉：當成沒有紀錄（回 None），不准誤報「紀錄讀不懂」叫人去檢查已不存在的檔。"""
    journal = tmp_path / "designs" / "saving" / f"{NAME}.json"
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({f"schemes/{NAME}.json": None}), encoding="utf-8")
    real_read_text = Path.read_text

    def read_text(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        if self == journal:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(self))
        return real_read_text(self, encoding, errors)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert zone_design.unfinished_words(tmp_path, NAME) is None


def test_a_failed_swap_after_setting_aside_a_broken_places_file_says_what_happened(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """新乙第四輪第 4 條：壞位置檔的改名在寫紀錄之前，換檔失敗時位置檔已經被改名移走，回的卻是「兩份都還是原本的」；
    位置檔不見後「移過的區」那道檢查也會跳過。修法 (a)：改名挪到寫紀錄之後，紀錄記到壞檔原本的位元組，失敗時放得回去。"""
    with _client(tmp_path, monkeypatch) as client:
        assert client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None)).status_code == 200
        places = tmp_path / "designs" / "places" / f"{NAME}.json"
        places.write_text("{壞掉的", encoding="utf-8")
        _fail_swap(monkeypatch, 2, [OSError(errno.EIO, os.strerror(errno.EIO), str(places))])  # 換位置檔那一下失敗
        failed = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.31, None))
        assert failed.status_code == 400, failed.text
        assert failed.json() == {"error": "方案與每一區的做法沒存成（寫檔失敗），兩份都還是原本的"}, failed.text
        assert places.read_text(encoding="utf-8") == "{壞掉的", "壞掉的位置檔沒有放回原位"


def test_an_unreadable_halfway_record_says_to_check_that_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """新乙第四輪第 3 條：紀錄檔讀不懂（壞 JSON）時，這份方案被擋住的那一句要講清楚要看哪個檔。
    修前一律說「請助理清出磁碟空間或修好寫入權限後重開網頁」：照做也沒用，只有那個檔要檢查。"""
    journal = tmp_path / "designs" / "saving" / f"{NAME}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("{壞掉的", encoding="utf-8")  # 開站時的自動放回讀不懂，紀錄留著
    with _client(tmp_path, monkeypatch) as client:
        opened = client.get(f"/api/schemes/{NAME}")
        assert opened.status_code == 409, opened.text
        words = opened.json()["error"]
        assert f"designs/saving/{NAME}.json" in words, words
        assert "磁碟" not in words, words
        assert journal.read_text(encoding="utf-8") == "{壞掉的"  # 讀不懂的紀錄原封不動


def test_a_broken_places_file_is_set_aside_and_rebuilt_by_the_page_save_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查第 4 條（伺服器這一半）：網頁存檔走的是 PUT /api/schemes（本文帶 zone_design）。分區位置檔壞掉（讀不出來）時，
    這一條路要跟單獨存做法同一套：壞掉的那份先在同一個資料夾另存備份（後綴 .broken-<時間>）、回覆帶同一句白話，
    位置檔照這次存的方案重建。修前壞檔直接被換掉、沒有留下備份，回覆也沒有那句白話。"""
    with _client(tmp_path, monkeypatch) as client:
        first = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.23, None))
        assert first.status_code == 200, first.text
        places = tmp_path / "designs" / "places" / f"{NAME}.json"
        stamped = places.read_bytes()
        places.write_text("{壞掉的", encoding="utf-8")
        saved = client.put(f"/api/schemes/{NAME}", json=_together(5.4, 0.31, None))
        assert saved.status_code == 200, saved.text
        notice = saved.json()["zone_design"].get("notice")
        assert notice is not None and notice.startswith("分區位置檔壞了，已經照現在的方案重建"), saved.text
        assert str(tmp_path) not in saved.text  # 白話一句，不帶伺服器上的路徑
        backups = sorted(places.parent.glob(f"{NAME}.json.broken-*"))
        assert [backup.read_text(encoding="utf-8") for backup in backups] == ["{壞掉的"], "壞掉的那份沒有留下備份"
        assert places.read_bytes() == stamped  # 照這次存的方案重建
