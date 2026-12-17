"""01 搜房型三項並排要的後端資料（#1995）：對照席、真牆曲線、逐條早反射都照存檔給；舊存檔照舊、讀的人一個位元都不寫。

答案由考卷自己讀 JSON 存檔，不拿被考的函式或清單當答案。"""
from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.room_search import room_curve, room_rows
from aosr.search.run import SearchStatus
from aosr.search.stage_one_nearby import OutsideFolder
from aosr.search.stage_one_refine_record import read_stage_one_refined_result
from aosr.search.stage_one_trial import adoption_scheme, real_walls_scheme
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine._stage_one_refine_cases import doored_project, legacy_refined, pool, snapshot
from tests.engine._three_axis_room_cases import THREE_AXIS_JOB, install_job, three_axis_store
from tests.engine.test_search_stage_one_refine import refine


class Seat(TypedDict):
    trial_number: int
    roles: list[str]


class Selection(TypedDict):
    candidates: list[Seat]


class Summary(TypedDict):
    selection: Selection


class RealWalls(TypedDict):
    state: str
    reason: str


class Placed(TypedDict):
    room_m: dict[str, float]


class Row(TypedDict):
    """`/rooms` 的一列，只寫這裡會看的欄位。"""

    trial: int
    axes: dict[str, float] | None
    roles: list[str]
    real_walls: RealWalls | None
    pareto: dict[str, object] | None
    rank: int | None
    placed: Placed
    problem: NotRequired[str]


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SearchStore]:
    with pytest.MonkeyPatch.context() as patch:
        yield three_axis_store(tmp_path_factory.mktemp("three-axis"), patch)


def _summary(folder: Path) -> Summary:
    raw: Summary = json.loads((folder / "stage_one_refine.json").read_bytes())
    return raw


def _rows(document: dict[str, object], key: str) -> list[Row]:
    rows = document.get(key)
    assert isinstance(rows, list), f"回覆裡沒有 {key}"
    return rows


def _main(line: object) -> object:
    """一條「兩支一起」的主位曲線；沒有這條就紅在這裡。"""
    assert isinstance(line, dict), "回覆裡沒有這條曲線"
    return line["main"]


def _state(row: Row) -> str:
    assert row["real_walls"] is not None
    return row["real_walls"]["state"]


def _levels(path: Path) -> list[list[float]]:
    """兩支喇叭在主位的能量逐頻點相加再換 dB。"""
    curves = json.loads(path.read_bytes())["curves"]
    frequencies = curves[0]["primary"]["frequencies_hz"]
    energies = [curve["primary"]["fem_energy"] for curve in curves]
    return [[f, 10 * math.log10(sum(values))] for f, values in zip(frequencies, zip(*energies, strict=True), strict=True)]


def test_contrast_rooms_are_listed_apart_and_never_in_the_finalists(saved: SearchStore) -> None:
    shown, summary = room_rows(saved.path), _summary(saved.path)
    top = {seat["trial_number"] for seat in summary["selection"]["candidates"] if "top_n" in seat["roles"]}
    rest = {seat["trial_number"] for seat in summary["selection"]["candidates"]} - top
    assert len(top) == 5 and rest, "這一場要有對照席才考得到"
    assert {row["trial"] for row in _rows(shown, "rooms")} == top
    others = _rows(shown, "others")
    assert {row["trial"] for row in others} == rest
    assert shown["three_axis"] is True and shown["front_wall"] == "x0"
    for row in others:
        raw = json.loads(saved.refine_result_path(row["trial"]).read_bytes())
        assert row["axes"] == {key: raw["three_axis"][f"axis_{key}"] for key in ("low", "mid", "seat")}
        assert row["roles"] and all("對照" in role for role in row["roles"])
        assert row["real_walls"] is None and row["pareto"] is None and row["rank"] is None
        assert row["placed"]["room_m"] == raw["scheme"]["scene"]["room_m"]
    json.dumps(shown, allow_nan=False)


def test_curve_reply_carries_the_real_wall_line_and_each_reflection(saved: SearchStore) -> None:
    before = snapshot(saved)
    states = {row["trial"]: _state(row) for row in _rows(room_rows(saved.path), "rooms")}
    assert set(states.values()) == {"scored", "failed"}
    for trial, state in states.items():
        got = room_curve(saved.path, trial)
        stem = saved.refine_result_path(trial).name
        assert _main(got["together"]) == [pytest.approx(point) for point in _levels(saved.refine_result_path(trial))]
        if state == "failed":
            assert got["real_together"] is None
        else:
            assert _main(got["real_together"]) == [pytest.approx(point) for point in _levels(saved.refine_dir / f"refined-real-walls-{stem}")]
            assert _main(got["real_together"]) != _main(got["together"])
        kept = json.loads((saved.refine_dir / f"refined-early-reflections-{stem}").read_bytes())["advisory"]["paths"]
        assert kept and got["reflections"] == kept
    other = _rows(room_rows(saved.path), "others")[0]["trial"]
    got = room_curve(saved.path, other)
    assert got["together"] and got["real_together"] is None and got["reflections"] is None
    assert snapshot(saved) == before


@pytest.mark.parametrize("prefix", ["refined-real-walls-", "refined-early-reflections-"])
def test_a_lost_attachment_does_not_take_the_main_curve_down(saved: SearchStore, tmp_path: Path, prefix: str) -> None:
    folder = tmp_path / saved.path.name
    shutil.copytree(saved.path, folder)
    store = SearchStore.open(folder)
    trial = next(row["trial"] for row in _rows(room_rows(folder), "rooms") if _state(row) == "scored")
    (store.refine_dir / f"{prefix}{store.refine_result_path(trial).name}").unlink()
    got = room_curve(folder, trial)
    assert _main(got["together"])
    lost, kept = ("real_together", "reflections") if prefix == "refined-real-walls-" else ("reflections", "real_together")
    assert got[lost] is None and got[kept]


def test_old_single_score_folder_is_marked_as_such(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = [(8, 1., 5., .5), (2, 2., 8., .6)]
    store = pool(tmp_path, monkeypatch, legacy, legacy=True, project=doored_project())
    legacy_refined(store, monkeypatch, legacy)
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=8, best_score=1.).model_dump_json())
    before = snapshot(store)
    shown = room_rows(store.path)
    assert shown["three_axis"] is False and shown["others"] == [] and [row["axes"] for row in _rows(shown, "rooms")] == [None, None]
    got = room_curve(store.path, 8)
    assert got["together"] and got["real_together"] is None and got["reflections"] is None
    assert snapshot(store) == before


# ---- 檔不見、壞掉、連到外面（#1998 第 1 輪審查第 2 項）----

def _copied(saved: SearchStore, root: Path) -> SearchStore:
    """複製一份來弄壞，共用的那一場不動。"""
    shutil.copytree(saved.path, root / saved.path.name)
    return SearchStore.open(root / saved.path.name)


def _damage(path: Path, how: str, outside: Path) -> None:
    """``missing`` 搬走、``broken`` 截斷、``linked`` 內容一個位元都沒換，只是改成連到資料夾外面。"""
    if how == "broken":
        path.write_bytes(path.read_bytes()[:40])
        return
    shutil.move(path, outside)
    if how == "linked":
        path.symlink_to(outside)


def _spoken(value: object) -> Iterator[str]:
    """回覆裡每一句寫給人看的原因（problem、reason），不管在第幾層。"""
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in ("problem", "reason") and isinstance(inner, str):
                yield inner
            else:
                yield from _spoken(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _spoken(inner)


def _seat_trial(store: SearchStore, seat: str) -> int:
    """``best``＝搜尋第一名（它同時是決賽、也是頁面最上面那張圖要的）、``finalist``＝另一間真牆有算成的決賽房、``contrast``＝對照席。"""
    best = cast(int, json.loads(store.status_path.read_bytes())["best_trial"])
    shown = room_rows(store.path)
    scored = [row["trial"] for row in _rows(shown, "rooms") if _state(row) == "scored"]
    assert best in scored
    return {"best": best, "finalist": next(trial for trial in scored if trial != best), "contrast": _rows(shown, "others")[0]["trial"]}[seat]


def _candidate(store: SearchStore, trial: int) -> Path:
    return store.scheme_path_for(store.candidate_path(trial))


def _refined(store: SearchStore, trial: int) -> Path:
    return store.refine_result_path(trial)


@pytest.mark.parametrize("how", ["missing", "broken", "linked"])
@pytest.mark.parametrize("which", [_candidate, _refined], ids=["candidate", "refined"])
@pytest.mark.parametrize("seat", ["contrast", "finalist", "best"])
def test_a_room_whose_file_is_gone_broken_or_linked_away_says_so_without_any_path(
        saved: SearchStore, tmp_path: Path, seat: str, which: Callable[[SearchStore, int], Path], how: str) -> None:
    """真的走網址問：那一間講讀不到、不給擺位，別間照給；回覆裡沒有這台機器的路徑，原因裡連檔名、資料夾名、系統原文都沒有。"""
    data = tmp_path / "data"
    store = SearchStore.open(install_job(saved.path, data))
    trial, outside = _seat_trial(store, seat), tmp_path / "outside.json"
    path = which(store, trial)
    _damage(path, how, outside)
    kept = outside.read_bytes() if outside.exists() else b""
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data)), base_url="http://localhost") as client:
        reply = client.get(f"/api/search-jobs/{THREE_AXIS_JOB}/rooms")
        refused = client.get(f"/api/search-jobs/{THREE_AXIS_JOB}/rooms/{trial}")
    assert reply.status_code == 200, reply.text
    rows = {row["trial"]: row for row in (*_rows(reply.json(), "rooms"), *_rows(reply.json(), "others"))}
    assert "placed" not in rows[trial] and "讀不" in rows[trial]["problem"], rows[trial]
    assert all("placed" in row for number, row in rows.items() if number != trial)
    assert refused.status_code == 409
    for text in (reply.text, refused.text):
        assert str(tmp_path) not in text and "/tmp" not in text and "Errno" not in text
    said = [*_spoken(reply.json()), refused.json()["error"]]
    # 「不可估：」後面是計分的原因代號，不是檔名。
    assert [text for text in said if re.search(r"[A-Za-z]{2,}|[/\\]", text) and not text.startswith("不可估：")] == []
    if outside.exists():
        assert outside.read_bytes() == kept and path.is_symlink() == (how == "linked")


@pytest.mark.parametrize("name", ["candidates", "verification"])
def test_a_whole_folder_linked_outside_shows_no_room_from_there(saved: SearchStore, tmp_path: Path, name: str) -> None:
    """候選或細算整個資料夾連到外面：清單照回，一間都不拿外面的來畫，原因裡也沒有資料夾的名字。"""
    store, outside = _copied(saved, tmp_path / "copy"), tmp_path / "outside"
    _damage(store.path / name, "linked", outside)
    shown = room_rows(store.path)
    rows = [*_rows(shown, "rooms"), *_rows(shown, "others")]
    assert rows and all("placed" not in row and row["problem"] for row in rows)
    assert [text for text in _spoken(shown) if re.search(r"[A-Za-z]{2,}|[/\\]", text) and not text.startswith("不可估：")] == []


def test_reasons_that_already_read_well_are_left_alone(saved: SearchStore) -> None:
    """控制組：本來就是白話的原因一個字都不改。"""
    reasons = [row["real_walls"]["reason"] for row in _rows(room_rows(saved.path), "rooms") if row["real_walls"] and _state(row) == "failed"]
    assert reasons == ["真牆重算沒算成：考卷造的失敗"]


@pytest.mark.parametrize("layer", ["file", "folder"])
@pytest.mark.parametrize("read", [read_stage_one_refined_result, real_walls_scheme, adoption_scheme])
def test_each_shared_reader_refuses_a_candidate_linked_outside(
        saved: SearchStore, tmp_path: Path, read: Callable[[SearchStore, int], object], layer: str) -> None:
    """內容一模一樣、只是候選檔或整個候選資料夾連到外面：每一個讀檔點自己就要拒收，不靠別處先擋。"""
    store, outside = _copied(saved, tmp_path / "copy"), tmp_path / "outside"
    trial = _rows(room_rows(store.path), "others")[0]["trial"]
    read(store, trial)
    path = _candidate(store, trial)
    _damage(path if layer == "file" else path.parent, "linked", outside)
    with pytest.raises(OutsideFolder):
        read(store, trial)


def test_refined_result_linked_outside_is_refused(saved: SearchStore, tmp_path: Path) -> None:
    store, outside = _copied(saved, tmp_path / "copy"), tmp_path / "outside.json"
    trial = _rows(room_rows(store.path), "others")[0]["trial"]
    _damage(_refined(store, trial), "linked", outside)
    with pytest.raises(OutsideFolder):
        read_stage_one_refined_result(store, trial)


def test_old_single_score_result_linked_outside_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """舊的單一總分存檔直接讀細算結果裡的方案，那一份連到外面也不讀。"""
    legacy = [(8, 1., 5., .5), (2, 2., 8., .6)]
    store = pool(tmp_path, monkeypatch, legacy, legacy=True, project=doored_project())
    legacy_refined(store, monkeypatch, legacy)
    adoption_scheme(store, 8)
    _damage(_refined(store, 8), "linked", tmp_path / "outside.json")
    with pytest.raises(OutsideFolder):
        adoption_scheme(store, 8)


def test_refining_again_never_writes_through_a_linked_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """控制組：細算結果連到外面，再細算一次也不准把新結果寫到外面那一份（拒讀之後改成重算，就會順著連結寫出去）。"""
    rows = [(3, 1., 5., .5), (4, 2., 8., .6), (8, 3., 8., 1.2)]
    store, outside = pool(tmp_path, monkeypatch, rows, top_n=2), tmp_path / "outside.json"
    refine(store, search.FakeCompute(store, monkeypatch))
    _damage(_refined(store, 3), "linked", outside)
    before, made = outside.read_bytes(), outside.stat().st_mtime_ns
    refine(store, search.FakeCompute(store, monkeypatch))
    assert (outside.read_bytes(), outside.stat().st_mtime_ns) == (before, made) and not list(tmp_path.glob("outside-scheme*"))
