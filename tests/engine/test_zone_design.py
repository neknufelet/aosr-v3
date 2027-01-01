"""設計設定（#1083）：每一區三種做法，跟著方案存、讀、封存、還原；對不上的寫入拒收、讀出照實列。"""
from __future__ import annotations

import asyncio
import errno
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import httpx
import pytest
from starlette.requests import Request
from starlette.types import Message

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.jobs import JobManager, ResultMoveConflict
from aosr.gui.archive_delete import ArchiveDelete
from aosr.gui.scheme_archive import ArchivePackage, SchemeArchive
from aosr.gui import zone_design
from aosr.gui.zone_design import DesignHandlers, DesignSettings, mismatches, moved_zones, write_design, zone_places
from aosr.reporting.scheme import Scheme
from tests.engine._furniture_cases import reference_document
from tests.engine._surface_zone_cases import NEW, recut_ceiling, rectangle_document, zone_document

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


# ---- 原方案是誰指的那兩份紀錄（#2260） ----

def _pointed(root: Path, original: str, by: str) -> dict[str, bytes]:
    """存一份指著 ``original`` 的做法，``by`` 是人指的還是程式定的；回這份方案名下每一個檔的內容。"""
    write_design(root, DesignSettings.model_validate(_design({}) | {"original_scheme_id": original}),
                 Scheme.model_validate(rectangle_document() | {"scheme_id": NAME}), chosen=by == "person",
                 record=json.dumps({"程式定的": original}) if by == "program" else None)
    return _named_files(root)


def _named_files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob(f"{NAME}.json") if "archive" not in path.parts}


@pytest.mark.parametrize(("first_by", "second_by"), [("program", "person"), ("person", "program")])
def test_a_reused_name_never_keeps_or_gets_back_someone_elses_original(tmp_path: Path, first_by: str, second_by: str) -> None:
    """封存 A、同名新建另一份 A、再封存、救回第一份：原方案是誰指的跟著各自的方案走，兩個方向都不留給後來的，也不被後來的蓋掉。"""
    _jobs, archive = _archive_tools(tmp_path)
    records = {"person": f"designs/chosen-original/{NAME}.json", "program": f"gradient-originals/{NAME}.json"}
    first = _pointed(tmp_path, "room-a", first_by)
    assert records[first_by] in first and records[second_by] not in first
    package = archive.archive(NAME, [])
    assert set(package.paths) == set(first) and _named_files(tmp_path) == {}
    _write_scheme(tmp_path, recut_ceiling())
    second = _pointed(tmp_path, "room-b", second_by)
    assert records[second_by] in second and records[first_by] not in second
    later = archive.archive(NAME, [])
    archive.restore(package.package_id)
    assert _named_files(tmp_path) == first
    assert set(archive.archive(NAME, []).paths) == set(first)
    archive.restore(later.package_id)
    assert _named_files(tmp_path) == second
    last = archive.archive(NAME, []).package_id
    ArchiveDelete(archive).package(last)  # 永久刪掉的也連紀錄一起，不留在別處
    assert not (archive.packages_dir / last).exists() and _named_files(tmp_path) == {}


@pytest.mark.parametrize("by", ["person", "program"])
@pytest.mark.parametrize("linked", ["folder", "file"])
def test_a_record_that_leads_outside_is_neither_written_nor_moved(tmp_path: Path, by: str, linked: str) -> None:
    """記原方案是誰指的那個位置是連結、連到網頁資料夾外面：存做法、封存、救回都拒收，外面那個檔與自己的檔一個位元組都不動。"""
    data, outside = tmp_path / "data", tmp_path / "outside"
    data.mkdir()
    outside.mkdir()
    _jobs, archive = _archive_tools(data)
    record = data / (f"designs/chosen-original/{NAME}.json" if by == "person" else f"gradient-originals/{NAME}.json")
    bare = archive.archive(NAME, []).package_id  # 沒有紀錄的一包，等一下救不回來
    _write_scheme(data, rectangle_document())
    target = outside / f"{NAME}.json"
    target.write_text("外面的檔", encoding="utf-8")
    if linked == "folder":
        record.parent.symlink_to(outside, target_is_directory=True)
    else:
        record.parent.mkdir(parents=True)
        record.symlink_to(target)
    before = _named_files(data)
    with pytest.raises(ValueError, match="是連結"):
        _pointed(data, "room-a", by)
    with pytest.raises(ValueError, match="是連結"):
        archive.archive(NAME, [])
    (data / "schemes" / f"{NAME}.json").unlink()
    with pytest.raises(ValueError, match="是連結"):
        archive.restore(bare)
    _write_scheme(data, rectangle_document())
    assert _named_files(data) == before and target.read_text(encoding="utf-8") == "外面的檔" and list(outside.iterdir()) == [target]


def test_the_pages_refuse_to_save_through_a_linked_record_folder(tmp_path: Path) -> None:
    """從網頁存（單獨存做法、跟方案一起存）、封存、救回也一樣：不回 200，方案與做法都沒換、沒搬。"""
    _run(tmp_path / "data", lambda client: _linked_saves(tmp_path, client))


async def _linked_saves(tmp_path: Path, client: httpx.AsyncClient) -> None:
    data, outside = tmp_path / "data", tmp_path / "outside"
    outside.mkdir()
    _write_scheme(data, rectangle_document())
    assert (await client.put(f"/api/designs/{NAME}", json=_design({}))).status_code == 200
    package, folder = (await client.post(f"/api/schemes/{NAME}/archive", json={})).json()["package_id"], data / "designs" / "chosen-original"
    folder.symlink_to(outside, target_is_directory=True)
    restored = await client.post(f"/api/archive/packages/{package}/restore", json={})
    assert restored.status_code == 400 and "是連結" in restored.json()["error"] and not _named_files(data), restored.text
    folder.unlink()
    assert (await client.post(f"/api/archive/packages/{package}/restore", json={})).status_code == 200
    folder.symlink_to(outside, target_is_directory=True)
    before, body = _named_files(data), _design({}) | {"original_scheme_id": "room-a"}
    alone = await client.put(f"/api/designs/{NAME}", json=body)
    together = await client.put(f"/api/schemes/{NAME}", json=recut_ceiling() | {
        "scheme_id": NAME, "zone_design": {"settings": body, "version": None}})
    for answer in (alone, together, await client.post(f"/api/schemes/{NAME}/archive", json={})):
        assert answer.status_code == 400 and "是連結" in answer.json()["error"], answer.text
    assert _named_files(data) == before and not list(outside.iterdir())


def test_a_leftover_record_stops_a_restore_instead_of_joining_it(tmp_path: Path) -> None:
    """方案已經不在、原位卻還留著它的紀錄：救回會接到不是自己的那一份，要停下講明，包與原位都不動。"""
    _jobs, archive = _archive_tools(tmp_path)
    package = archive.archive(NAME, [])
    left = tmp_path / "gradient-originals" / f"{NAME}.json"
    left.parent.mkdir()
    left.write_text("{}", encoding="utf-8")
    with pytest.raises(ResultMoveConflict, match="原本的房間"):
        archive.restore(package.package_id)
    assert _named_files(tmp_path) == {f"gradient-originals/{NAME}.json": b"{}"}
    left.unlink()
    archive.restore(package.package_id)
    assert set(_named_files(tmp_path)) == {f"schemes/{NAME}.json"}


@pytest.mark.parametrize("kept", ["{}", "{", "[]", "null", '{"original_scheme_id": null}', '{"original_scheme_id": "room-b"}', None])
def test_a_mark_that_cannot_be_trusted_is_refused_not_guessed(tmp_path: Path, kept: str | None) -> None:
    """「人指的」記號空的、缺欄、壞掉、寫的是別份、打不開（None）：停下講明，不當成人指的、也不當成程式指的。沒有記號才是程式指的。"""
    assert zone_design.chosen_original(tmp_path, NAME, "room-a") is False
    mark = tmp_path / zone_design.chosen_relative(NAME)
    mark.parent.mkdir(parents=True)
    if kept is None:
        mark.mkdir()
    else:
        mark.write_text(kept, encoding="utf-8")
    with pytest.raises(zone_design.OriginalRecordRefused, match="原本的房間"):
        zone_design.chosen_original(tmp_path, NAME, "room-a")
    if kept is not None:
        mark.write_text('{"original_scheme_id": "room-a"}', encoding="utf-8")
        assert zone_design.chosen_original(tmp_path, NAME, "room-a") is True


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


@pytest.mark.parametrize("cut", [OSError, SystemExit])
def test_a_design_saved_alone_and_cut_off_before_its_places_reads_back_as_one_version(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: type[BaseException]) -> None:
    """第二步 g1 2-14／第五步 5b 5-10（單獨存做法那一半）：單獨存做法先換做法檔、再換分區位置那一檔。換位置那一下失敗
    （OSError），或行程在那一下停掉（SystemExit：不走任何收尾），重開網頁之後兩份要是同一次存的：都是原本的，或都是這次的。
    修前做法已經換成新的、位置還是舊的（之後讀的人照舊位置判，新做法被當成移過的區拿掉）。
    方案先在別處重切過（天花板兩區對調，做法寫到的 r0_c0 沒動），這一次的位置跟原本的不同，看得出哪一份換了。"""
    for folder in ("schemes", "designs"):
        (tmp_path / folder).mkdir()
    _write_scheme(tmp_path, rectangle_document())
    write_design(tmp_path, DesignSettings.model_validate(_design({"ceiling": {"r0_c0": {"mode": "search"}}})),
                 Scheme.model_validate(rectangle_document() | {"scheme_id": NAME}))
    files = [tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    _write_scheme(tmp_path, recut_ceiling())
    real_replace = zone_design._replace

    def places_cut_off(path: Path, text: str) -> None:
        if path == files[1]:
            raise cut("考卷：換分區位置那一下斷掉")
        real_replace(path, text)

    monkeypatch.setattr(zone_design, "_replace", places_cut_off)
    with pytest.raises(cut):
        write_design(tmp_path, DesignSettings.model_validate(_design({"ceiling": {"r0_c0": {"mode": "keep_original"}}})),
                     Scheme.model_validate(recut_ceiling() | {"scheme_id": NAME}))
    monkeypatch.setattr(zone_design, "_replace", real_replace)
    _run(tmp_path, _reads)  # 重開網頁（照建網頁那一條路再起一台）讀一次
    changed = [file.read_bytes() != earlier for file, earlier in zip(files, before, strict=True)]
    assert changed in ([False, False], [True, True]), f"做法與分區位置不是同一次存的（兩份各換了沒）：{changed}"


async def _reads(client: httpx.AsyncClient) -> None:
    assert (await client.get(f"/api/designs/{NAME}")).status_code == 200


def test_a_design_saved_alone_after_another_tab_recut_its_zone_is_refused(tmp_path: Path) -> None:
    """第五步 5b 5-11 單獨存做法那一半＝第二步 g1 2-03：甲讀到做法與它的版本，乙只把同名的區重切到牆上別處、存了方案
    （做法沒動、做法版本不變），甲接著帶原本那一版單獨存做法。甲的做法是對舊切法講的：要 409、檔不動。
    修前只核做法版本，伺服器照現在的方案把位置蓋成新的，「這區移過」從此查不出來。"""
    _run(tmp_path, lambda client: _recut_then_saved_alone(tmp_path, client))


async def _recut_then_saved_alone(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    assert (await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "search"}}}))).status_code == 200
    opened = cast(str, (await client.get(f"/api/designs/{NAME}")).json()["version"])
    files = [tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    _write_scheme(tmp_path, recut_ceiling())  # 乙只存了方案
    late = await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "keep_original"}}}),
                            headers={"If-Match": opened})
    assert late.status_code == 409, late.text
    assert [file.read_bytes() for file in files] == before


def _whole_wall_rectangle() -> Scheme:
    """x0 切成三塊矩形，其中一塊（1 × 1 公尺）的代號剛好叫 whole_wall；其餘五面照舊整面一區。"""
    document = zone_document() | {"scheme_id": NAME}
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    material = zones["x0"][0]["material"]
    zones["x0"] = [{"area": "rectangle", "id": key, "u_m": list(u), "v_m": list(v), "material": material}
                   for key, u, v in (("whole_wall", (0.0, 1.0), (0.0, 1.0)), ("fill_a", (1.0, 4.0), (0.0, 3.0)),
                                     ("fill_b", (0.0, 1.0), (1.0, 3.0)))]
    return Scheme.model_validate(document)


def test_a_whole_wall_recut_into_a_rectangle_named_whole_wall_counts_as_moved() -> None:
    """第五步 5b 5-13：x0 原本整面一區、存了交給搜尋與 7 公分上限；改切成三塊、其中一塊 1 × 1 公尺的矩形剛好叫 whole_wall。
    整面的做法不准照名字套到那一小塊：要列成移過的區。修前位置紀錄只記矩形、整面沒有位置，兩邊都要有才比，回 []（也沒有對不上）。
    反過來（叫 whole_wall 的矩形改回整面）也一樣。舊的位置檔可能整面牆都沒記（六面整面固定阻抗的方案沒有位置可記），照樣要看得出。"""
    whole = Scheme.model_validate(zone_document() | {"scheme_id": NAME})
    cut = _whole_wall_rectangle()
    settings = DesignSettings.model_validate({"scheme_id": NAME, "zones": {"x0": {"whole_wall": {"mode": "search", "max_depth_m": 0.07}}}})
    assert mismatches(settings, cut) == []  # 前提：名字對得上，只有位置看得出換了
    assert moved_zones(settings, cut, zone_places(whole)) == [("x0", "whole_wall")]
    assert moved_zones(settings, whole, zone_places(cut)) == [("x0", "whole_wall")]
    assert moved_zones(settings, whole, zone_places(whole)) == [] and moved_zones(settings, cut, zone_places(cut)) == []


def test_a_broken_places_file_is_rebuilt_when_the_design_is_saved_alone(tmp_path: Path) -> None:
    """第五步 5b 5-11 單獨存做法那一條的後續（協調方 12-04）：分區位置檔壞了（讀不出來），單獨存做法不准回 400 叫人找助理
    （老闆會卡住）。照收、照現在的方案重建位置檔；壞掉的那份先在同一個資料夾另存備份（後綴 .broken-<時間>），回覆帶一句白話。
    修前（加了移過核對之後）讀位置檔那一下丟錯，整支回 400。"""
    _run(tmp_path, lambda client: _broken_places(tmp_path, client))


async def _broken_places(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    assert (await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "search"}}}))).status_code == 200
    places = tmp_path / "designs" / "places" / f"{NAME}.json"
    stamped = places.read_bytes()
    places.write_text("{壞掉的", encoding="utf-8")
    saved = await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "keep_original"}}}))
    assert saved.status_code == 200, saved.text
    assert places.read_bytes() == stamped  # 照現在的方案重建
    backups = sorted(places.parent.glob(f"{NAME}.json.broken-*"))
    assert [backup.read_text(encoding="utf-8") for backup in backups] == ["{壞掉的"]
    assert cast(str, saved.json()["notice"]).startswith("分區位置檔壞了，已經照現在的方案重建"), saved.text
    assert str(tmp_path) not in saved.text
    assert (await client.get(f"/api/designs/{NAME}")).json()["modes"]["ceiling"]["r1_c1"] == "keep_original"


def test_a_broken_places_file_is_read_as_no_record_and_left_untouched(tmp_path: Path) -> None:
    """讀做法遇到壞掉的分區位置檔（協調方 12-04）：讀取不准回 400 把人卡住，也不准動檔——當成沒有位置紀錄照讀，回覆帶一句白話
    「位置檔壞了，存一次就會重建」；壞檔內容與檔名原封不動、不多出備份。備份與重建留給下一次存做法（接著單獨存一次就重建、留下備份）。
    修前讀位置檔那一下丟錯，整支回 400。"""
    _run(tmp_path, lambda client: _broken_places_read(tmp_path, client))


async def _broken_places_read(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    assert (await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "search"}}}))).status_code == 200
    places = tmp_path / "designs" / "places" / f"{NAME}.json"
    stamped = places.read_bytes()
    places.write_text("{壞掉的", encoding="utf-8")
    listing = sorted(path.name for path in places.parent.iterdir())
    read = await client.get(f"/api/designs/{NAME}")
    assert read.status_code == 200, read.text
    assert read.json()["notice"] == "位置檔壞了，存一次就會重建"
    assert read.json()["modes"]["ceiling"]["r1_c1"] == "search"
    assert places.read_text(encoding="utf-8") == "{壞掉的" and sorted(path.name for path in places.parent.iterdir()) == listing
    saved = await client.put(f"/api/designs/{NAME}", json=read.json()["design"])
    assert saved.status_code == 200, saved.text
    assert places.read_bytes() == stamped
    assert [backup.read_text(encoding="utf-8") for backup in places.parent.glob(f"{NAME}.json.broken-*")] == ["{壞掉的"]


def test_a_design_save_that_cannot_put_the_design_back_keeps_the_halfway_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查第 1 條（單獨存做法那一半）：做法檔換好 → 分區位置那一檔因磁碟滿寫不進去 → 舊做法也寫不回去（同一個原因）。
    這時「換到一半」紀錄要留著：清出空間重開網頁時才照它把兩份放回原本的。修前放不回原本的也照樣刪掉紀錄，
    之後再也沒有辦法恢復一致（做法是新的一份、位置是舊的一份）。"""
    for folder in ("schemes", "designs"):
        (tmp_path / folder).mkdir()
    _write_scheme(tmp_path, rectangle_document())
    write_design(tmp_path, DesignSettings.model_validate(_design({"ceiling": {"r0_c0": {"mode": "search"}}})),
                 Scheme.model_validate(rectangle_document() | {"scheme_id": NAME}))
    files = [tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    _write_scheme(tmp_path, recut_ceiling())
    real_replace, real_put = zone_design._replace, zone_design._put_bytes
    full = errno.ENOSPC

    def places_full(path: Path, text: str) -> None:
        if path == files[1]:
            raise OSError(full, os.strerror(full), str(path))
        real_replace(path, text)

    def design_full(path: Path, raw: bytes) -> None:
        if path == files[0]:
            raise OSError(full, os.strerror(full), str(path))
        real_put(path, raw)

    monkeypatch.setattr(zone_design, "_replace", places_full)
    monkeypatch.setattr(zone_design, "_put_bytes", design_full)
    with pytest.raises(OSError):
        write_design(tmp_path, DesignSettings.model_validate(_design({"ceiling": {"r0_c0": {"mode": "keep_original"}}})),
                     Scheme.model_validate(recut_ceiling() | {"scheme_id": NAME}))
    monkeypatch.setattr(zone_design, "_replace", real_replace)
    monkeypatch.setattr(zone_design, "_put_bytes", real_put)
    journal = tmp_path / zone_design.SAVING_DIR / f"{NAME}.json"
    assert journal.is_file(), "放不回原本的時候「換到一半」紀錄被刪掉了：重開網頁也救不回一致"
    zone_design.restore_unfinished_swaps(tmp_path)
    assert [file.read_bytes() for file in files] == before, "重開之後沒有照紀錄放回原本的"
    assert not journal.exists()


def test_begin_swaps_refuses_when_a_halfway_record_is_already_left(tmp_path: Path) -> None:
    """新乙複查高：begin_swaps 是咽喉點——這一份方案的「換到一半」紀錄已經在（還沒放回原本的）就拒絕，不覆蓋也不刪。
    修前用同一個檔名把留著的紀錄蓋成現在混版的位元組（gradient_jobs.set_baseline、gradient_follow.adopt 這兩條寫入路
    不看紀錄、直接呼叫 write_design）。"""
    (tmp_path / "designs").mkdir()
    design = tmp_path / "designs" / f"{NAME}.json"
    design.write_text("{}", encoding="utf-8")
    journal, _ = zone_design.begin_swaps(tmp_path, NAME, [design])
    record = journal.read_bytes()
    # 兩次呼叫之間把目標檔改成別的內容：紀錄若被重蓋，位元組就會不一樣（把檢查挪到寫紀錄之後的「先蓋再丟」也抓得到）。
    design.write_text('{"changed": 1}', encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        zone_design.begin_swaps(tmp_path, NAME, [design])
    assert zone_design.UNFINISHED_WORDS in str(refused.value), str(refused.value)
    assert journal.read_bytes() == record, "留著的還原紀錄被蓋掉了"
    assert design.read_bytes() == b'{"changed": 1}', "做法檔被寫了"


def test_a_design_saved_alone_after_another_tab_kept_the_same_design_but_recut_the_zone_is_refused(tmp_path: Path) -> None:
    """審查第 3 條：甲讀到做法與它的版本、也讀到那時方案是哪一版；乙把同名的區重切到牆上別處，再把「內容不變的做法」存一次
    （做法位元組不變、做法版本不變，位置紀錄換成新切法的）。甲帶原本那兩版單獨存做法：甲的做法是對舊切法講的，要 409、檔不動。
    修前只核做法版本（沒變），位置紀錄又跟現在的方案一致（moved_zones 回空），舊做法就套到新位置。
    沒帶方案那一版的呼叫（命令列、舊呼叫端）照舊不核。"""
    _run(tmp_path, lambda client: _recut_with_the_same_design(tmp_path, client))


async def _recut_with_the_same_design(tmp_path: Path, client: httpx.AsyncClient) -> None:
    _write_scheme(tmp_path, rectangle_document())
    first = await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "search"}}}))
    assert first.status_code == 200, first.text
    opened = (await client.get(f"/api/designs/{NAME}")).json()
    files = [tmp_path / "designs" / f"{NAME}.json", tmp_path / "designs" / "places" / f"{NAME}.json"]
    before = [file.read_bytes() for file in files]
    # 乙：把天花板兩區對調，連同內容不變的做法一起存（網頁實際存檔那一條路：PUT /api/schemes 帶 zone_design）
    same = await client.put(f"/api/schemes/{NAME}", json=recut_ceiling() | {
        "scheme_id": NAME, "zone_design": {"settings": _design({"ceiling": {"r1_c1": {"mode": "search"}}}),
                                              "version": opened["version"]}})
    assert same.status_code == 200, same.text
    assert files[0].read_bytes() == before[0] and files[1].read_bytes() != before[1]  # 前提：做法版本沒變、位置換了
    late = await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "keep_original"}}}),
                            headers={"If-Match": opened["version"], "Scheme-Version": opened["scheme_version"]})
    assert late.status_code == 409, f"甲的做法是對舊切法講的，卻存進去了：{late.text}"
    assert [file.read_bytes() for file in files] == before[:1] + [files[1].read_bytes()]
    alone = await client.put(f"/api/designs/{NAME}", json=_design({"ceiling": {"r1_c1": {"mode": "keep_original"}}}),
                            headers={"If-Match": opened["version"]})
    assert alone.status_code == 200, alone.text  # 沒帶方案那一版：照舊不核
