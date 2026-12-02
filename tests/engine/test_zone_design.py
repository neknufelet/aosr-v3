"""設計設定（#1083）：每一區三種做法，跟著方案存、讀、封存、還原；對不上的寫入拒收、讀出照實列。"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import httpx
import pytest
from starlette.requests import Request
from starlette.types import Message

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.jobs import JobManager, ResultMoveConflict
from aosr.gui.scheme_archive import ArchivePackage, SchemeArchive
from aosr.gui.zone_design import DesignHandlers
from aosr.reporting.scheme import Scheme
from tests.engine._furniture_cases import reference_document
from tests.engine._surface_zone_cases import NEW, rectangle_document

NAME = "zoned"
Scenario = Callable[[httpx.AsyncClient], Awaitable[None]]


def _write_scheme(data_dir: Path, document: dict[str, object]) -> None:
    path = data_dir / "schemes" / f"{NAME}.json"
    path.write_text(Scheme.model_validate(document | {"scheme_id": NAME}).model_dump_json())


def _design(zones: dict[str, dict[str, dict[str, str]]], scheme_id: str = NAME) -> dict[str, object]:
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": zones}


def _run(tmp_path: Path, scenario: Scenario) -> None:
    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            await scenario(client)
    asyncio.run(go())


def test_unlisted_zones_are_fixed_and_a_saved_last_zone_comes_back(tmp_path: Path) -> None:
    """沒存過：每一區都是固定；存了最後一區交給搜尋、地板（整面一區）保留原牆，讀回只有那兩格變。"""
    _run(tmp_path, lambda client: _saved_last_zone(tmp_path, client))


async def _saved_last_zone(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    first = (await client.get(f"/api/designs/{NAME}")).json()
    assert first["modes"]["ceiling"] == {"r0_c0": "fixed", "r0_c1": "fixed", "r1_c0": "fixed", "r1_c1": "fixed"}
    assert first["modes"]["floor"] == {"whole_wall": "fixed"} and first["problems"] == []
    saved = await client.put(f"/api/designs/{NAME}", json=_design(
        {"ceiling": {"r1_c1": {"mode": "search"}}, "floor": {"whole_wall": {"mode": "keep_original"}}}))
    assert saved.status_code == 200, saved.text
    again = (await client.get(f"/api/designs/{NAME}")).json()
    assert again["modes"]["ceiling"] == {"r0_c0": "fixed", "r0_c1": "fixed", "r1_c0": "fixed", "r1_c1": "search"}
    assert again["modes"]["floor"] == {"whole_wall": "keep_original"}
    assert again["modes"]["x0"]["r1_c1"] == "fixed" and again["problems"] == []


def test_writes_that_do_not_match_the_scheme_are_refused_and_not_saved(tmp_path: Path) -> None:
    _run(tmp_path, lambda client: _refused_writes(tmp_path, client))


async def _refused_writes(tmp_path: Path, client: httpx.AsyncClient) -> None:
    missing = await client.put(f"/api/designs/{NAME}", json=_design({}))
    assert missing.status_code == 404 and "要跟著方案存" in missing.text
    bad_name = await client.get("/api/designs/-zoned")
    assert bad_name.status_code == 400 and "方案代號只收" in bad_name.text
    _write_scheme(tmp_path, rectangle_document())
    cases = [(_design({"ceilling": {"r0_c0": {"mode": "search"}}}), "牆 ceilling 方案裡沒有"),
             (_design({"ceiling": {"r9_c9": {"mode": "search"}}}), "ceiling 分區 r9_c9 方案裡沒有"),
             (_design({"ceiling": {"r1_c1": {"mode": "guess"}}}), "格式不對"),
             (_design({}, scheme_id="other"), "跟網址不同")]
    for body, words in cases:
        response = await client.put(f"/api/designs/{NAME}", json=body)
        assert response.status_code == 400 and words in response.text, response.text
    assert not (tmp_path / "designs" / f"{NAME}.json").exists()


def test_six_number_scheme_has_six_whole_walls(tmp_path: Path) -> None:
    """六面整面固定阻抗的方案存檔會折回六個數字：六面各算整面一區，照樣存得了做法。"""
    _run(tmp_path, lambda client: _six_numbers(tmp_path, client))


async def _six_numbers(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, reference_document())
    assert Scheme.model_validate(reference_document()).scene.surface_zones_by_wall is None
    modes = (await client.get(f"/api/designs/{NAME}")).json()["modes"]
    assert modes == {wall: {"whole_wall": "fixed"} for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}
    saved = await client.put(f"/api/designs/{NAME}", json=_design({"floor": {"whole_wall": {"mode": "search"}}}))
    assert saved.status_code == 200, saved.text
    assert saved.json()["modes"]["floor"] == {"whole_wall": "search"}


def test_read_reports_zones_the_scheme_no_longer_has(tmp_path: Path) -> None:
    """存完設定後方案的最後一區改了代號：讀出照實列那一條，改名後那一區照預設固定。"""
    _run(tmp_path, lambda client: _stale_read(tmp_path, client))


async def _stale_read(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    assert (await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "search"}}}))).status_code == 200
    document = rectangle_document()
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    zones["ceiling"][-1]["id"] = "renamed"
    _write_scheme(tmp_path, document)
    read = (await client.get(f"/api/designs/{NAME}")).json()
    assert read["problems"] == ["設計設定的 ceiling 分區 r1_c1 方案裡沒有"]
    assert read["modes"]["ceiling"]["renamed"] == "fixed"


def test_design_moves_with_archive_and_restore(tmp_path: Path) -> None:
    _run(tmp_path, lambda client: _archive_round_trip(tmp_path, client))


async def _archive_round_trip(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    body = _design({"ceiling": {"r1_c1": {"mode": "search"}}})
    assert (await client.put(f"/api/designs/{NAME}", json=body)).status_code == 200
    design = tmp_path / "designs" / f"{NAME}.json"
    saved = design.read_bytes()
    preview = (await client.get(f"/api/schemes/{NAME}/archive-preview")).json()
    assert f"designs/{NAME}.json" in preview["paths"]
    places = tmp_path / "designs" / "places" / f"{NAME}.json"
    stamped = places.read_bytes()  # 分區位置跟著設計設定一起搬（第十二批第 16 條）
    assert f"designs/places/{NAME}.json" in preview["paths"]
    archived = await client.post(f"/api/schemes/{NAME}/archive", json={})
    assert archived.status_code == 200, archived.text
    assert not design.exists() and not places.exists()
    assert (await client.get(f"/api/designs/{NAME}")).status_code == 404
    restored = await client.post(f"/api/archive/packages/{archived.json()['package_id']}/restore", json={})
    assert restored.status_code == 200, restored.text
    assert design.read_bytes() == saved and places.read_bytes() == stamped
    again = await client.post(f"/api/schemes/{NAME}/archive", json={})
    package = again.json()["package_id"]
    assert (tmp_path / "archive" / "packages" / package / "designs" / f"{NAME}.json").read_bytes() == saved
    deleted = await client.post(f"/api/archive/packages/{package}/delete", json={})
    assert deleted.status_code == 200, deleted.text
    assert not (tmp_path / "archive" / "packages" / package).exists() and not design.exists()


def test_packages_made_before_designs_existed_still_validate() -> None:
    old = ArchivePackage.model_validate({
        "package_id": "a" * 32, "scheme_id": NAME, "archived_at": "2026-11-01T00:00:00+08:00", "status": "complete",
        "result_ids": [], "artifact_ids": [], "paths": [f"schemes/{NAME}.json"]})
    assert old.paths == [f"schemes/{NAME}.json"]


def _archive_tools(root: Path) -> tuple[JobManager, SchemeArchive]:
    for name in ("schemes", "designs"):
        (root / name).mkdir()
    _write_scheme(root, rectangle_document())
    jobs = JobManager(root, (), "a" * 40, root / "unused")
    return jobs, SchemeArchive(jobs)


def test_write_racing_an_archive_leaves_no_orphan(tmp_path: Path) -> None:
    """審查第 B 條：還在收請求內容時方案被封存走，寫入要拒收、不留包外的孤立設計檔。"""
    jobs, archive = _archive_tools(tmp_path)
    body = json.dumps(_design({"ceiling": {"r1_c1": {"mode": "search"}}})).encode()

    async def receive() -> Message:
        archive.archive(NAME, [])
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request({"type": "http", "method": "PUT", "path": f"/api/designs/{NAME}", "headers": [],
                       "path_params": {"name": NAME}}, receive)
    response = asyncio.run(DesignHandlers(tmp_path, jobs._lock).item(request))
    assert response.status_code == 404
    assert not (tmp_path / "designs" / f"{NAME}.json").exists()


def test_old_package_restores_and_a_same_name_design_blocks_restore(tmp_path: Path) -> None:
    """審查第 C 條：沒有設計設定的舊包照樣還原；原位已有同名設計檔時拒絕還原，兩邊原樣留著。"""
    _jobs, archive = _archive_tools(tmp_path)
    scheme = tmp_path / "schemes" / f"{NAME}.json"
    original = scheme.read_bytes()
    package = archive.archive(NAME, [])
    assert package.paths == [f"schemes/{NAME}.json"]
    archive.restore(package.package_id)
    assert scheme.read_bytes() == original
    package = archive.archive(NAME, [])
    design = tmp_path / "designs" / f"{NAME}.json"
    design.write_text(json.dumps(_design({})))
    saved = design.read_bytes()
    with pytest.raises(ResultMoveConflict):
        archive.restore(package.package_id)
    assert not scheme.exists() and design.read_bytes() == saved
    assert (archive.packages_dir / package.package_id / "schemes" / f"{NAME}.json").read_bytes() == original


def test_room_and_wall_depth_caps_fold_into_every_zone_when_read(tmp_path: Path) -> None:
    """老闆 11-29「等於有三個地方寫厚度？」：網頁只剩每一區的「最深」。存檔裡的房間預設、每面牆兩層讀出來時折進每一區
    （跟那一區自己的取小，沒列到的區補一筆固定、保留原牆的區也帶），兩層不再出現；每一區實際的上限跟折之前一樣；
    檔案不動（讀不寫）。兩層都沒寫的設計設定原樣回。"""
    _run(tmp_path, lambda client: _folded(tmp_path, client))


async def _folded(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    plain = _design({"x0": {"r0_c0": {"mode": "search"}}})
    assert (await client.put(f"/api/designs/{NAME}", json=plain)).status_code == 200
    assert (await client.get(f"/api/designs/{NAME}")).json()["design"] == plain | {"original_scheme_id": None}
    zones: dict[str, dict[str, dict[str, object]]] = {
        "x0": {"r0_c0": {"mode": "search", "max_depth_m": 0.1}}, "yL": {"r0_c0": {"mode": "search", "max_depth_m": 0.3}},
        "ceiling": {"r0_c1": {"mode": "keep_original"}}}
    stored = _design({}) | {"zones": zones, "room_max_depth_m": 0.2, "wall_max_depth_m": {"x0": 0.15}}
    assert (await client.put(f"/api/designs/{NAME}", json=stored)).status_code == 200
    on_disk = (tmp_path / "designs" / f"{NAME}.json").read_text(encoding="utf-8")
    design = (await client.get(f"/api/designs/{NAME}")).json()["design"]
    assert "room_max_depth_m" not in design and "wall_max_depth_m" not in design
    folded = design["zones"]
    assert folded["x0"] == {"r0_c0": {"mode": "search", "max_depth_m": 0.1}, "r0_c1": {"mode": "fixed", "max_depth_m": 0.15},
                           "r1_c0": {"mode": "fixed", "max_depth_m": 0.15}, "r1_c1": {"mode": "fixed", "max_depth_m": 0.15}}
    assert folded["yL"]["r0_c0"] == {"mode": "search", "max_depth_m": 0.2}
    assert folded["ceiling"]["r0_c1"] == {"mode": "keep_original", "max_depth_m": 0.2}
    assert folded["floor"] == {"whole_wall": {"mode": "fixed", "max_depth_m": 0.2}}
    assert (tmp_path / "designs" / f"{NAME}.json").read_text(encoding="utf-8") == on_disk
    # 網頁存回去：只剩每一區，限制照舊。
    assert (await client.put(f"/api/designs/{NAME}", json=design)).status_code == 200
    assert (await client.get(f"/api/designs/{NAME}")).json()["design"] == design


def test_a_design_file_written_for_another_scheme_is_neither_used_nor_written_through(tmp_path: Path) -> None:
    """Astra 補審 #1087（第十二批第 17 條）：方案 zoned 的設計設定檔內文寫的是另一份方案（other）的設計；修前讀 zoned 照用
    other 的做法，指原方案時還照檔內代號寫回、蓋掉 other 自己的設計。現在讀與寫都拒收，other 的設計一個位元組都不動。"""
    _run(tmp_path, lambda client: _crossed_file(tmp_path, client))


async def _crossed_file(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    for name in ("other", "before"):
        (tmp_path / "schemes" / f"{name}.json").write_text(
            Scheme.model_validate(rectangle_document() | {"scheme_id": name}).model_dump_json())
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{NAME}.json").write_text(json.dumps(_design({"ceiling": {"r1_c1": {"mode": "search"}}}, "other")))
    others = tmp_path / "designs" / "other.json"
    others.write_text(json.dumps(_design({"floor": {"whole_wall": {"mode": "keep_original"}}}, "other")))
    before = others.read_bytes()
    read = await client.get(f"/api/designs/{NAME}")
    assert read.status_code == 400 and "other" in read.text, read.text
    pointed = await client.post(f"/api/gradient/schemes/{NAME}/baseline", json={"original_scheme_id": "before"})
    assert pointed.status_code >= 400, pointed.text
    assert others.read_bytes() == before


def test_a_zone_recut_to_another_place_does_not_inherit_the_old_settings(tmp_path: Path) -> None:
    """Astra 補審 #1087（第十二批第 16 條）：自動補滿的代號每次重切都重編，同名的區可能換到牆上別處。方案已存、做法還沒跟著
    重存（或第二步失敗）時，修前舊做法（交給搜尋）照名字套到位置完全不同的那一區；現在列成對不上、開跑擋下，設計設定檔位元組不變。
    只改原方案那一格不替舊做法蓋上新切法；網頁照這一刻的切法重存一次才放行。"""
    _run(tmp_path, lambda client: _recut(tmp_path, client))


async def _recut(tmp_path: Path, client: httpx.AsyncClient) -> None:
    document = rectangle_document()
    _write_scheme(tmp_path, document)
    (tmp_path / "schemes" / "before.json").write_text(
        Scheme.model_validate(rectangle_document() | {"scheme_id": "before"}).model_dump_json())
    body = _design({"ceiling": {"r1_c1": {"mode": "search"}}, "floor": {"whole_wall": {"mode": "keep_original"}}})
    assert (await client.put(f"/api/designs/{NAME}", json=body)).status_code == 200
    saved = (tmp_path / "designs" / f"{NAME}.json").read_bytes()
    assert "u_m" not in saved.decode() and "places" not in saved.decode()  # 設計設定檔照舊：位置另存，不寫進這一份
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])["ceiling"]
    first, second = (next(zone for zone in zones if zone["id"] == key) for key in ("r1_c0", "r1_c1"))
    first["u_m"], second["u_m"] = second["u_m"], first["u_m"]  # 同名的兩區換了位置：方案存了，做法還是舊的
    _write_scheme(tmp_path, document)
    moved = "設計設定的 ceiling 分區 r1_c1 是在牆上另一個位置存的（重新切過區），做法不套到現在這一區"
    read = (await client.get(f"/api/designs/{NAME}")).json()
    assert read["problems"] == [moved]
    # 網頁拿到的沒有那一區的舊做法（照預設固定），其餘照舊。
    assert "r1_c1" not in read["design"]["zones"]["ceiling"] and read["modes"]["ceiling"]["r1_c1"] == "fixed"
    assert read["design"]["zones"]["floor"] == {"whole_wall": {"mode": "keep_original"}}
    planned = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert planned.status_code == 400 and moved in planned.text, planned.text
    pointed = await client.post(f"/api/gradient/schemes/{NAME}/baseline", json={"original_scheme_id": "before"})
    assert pointed.status_code == 200, pointed.text
    assert (await client.get(f"/api/designs/{NAME}")).json()["problems"] == [moved]
    again = await client.put(f"/api/designs/{NAME}", json=read["design"])  # 網頁照它拿到的存回去：舊做法不跟著回來
    assert again.status_code == 200, again.text
    after = (await client.get(f"/api/designs/{NAME}")).json()
    assert after["problems"] == [] and after["modes"]["ceiling"]["r1_c1"] == "fixed"
    assert "search" not in (tmp_path / "designs" / f"{NAME}.json").read_text(encoding="utf-8")
