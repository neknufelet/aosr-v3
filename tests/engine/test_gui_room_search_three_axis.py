"""01 搜房型三項並排要的後端資料（#1995）：對照席、真牆曲線、逐條早反射都照存檔給；舊存檔照舊、讀的人一個位元都不寫。

答案由考卷自己讀 JSON 存檔，不拿被考的函式或清單當答案。"""
from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

import pytest

from aosr.gui.room_search import room_curve, room_rows
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore
from tests.engine._stage_one_refine_cases import doored_project, legacy_refined, pool, snapshot
from tests.engine._three_axis_room_cases import three_axis_store


class Seat(TypedDict):
    trial_number: int
    roles: list[str]


class Selection(TypedDict):
    candidates: list[Seat]


class Summary(TypedDict):
    selection: Selection


class RealWalls(TypedDict):
    state: str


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
