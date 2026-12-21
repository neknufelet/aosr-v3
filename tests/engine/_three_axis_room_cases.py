"""01 三項並排那一頁的考卷資料（#1995）：一場真的走完「搜尋 → 細算 → 真牆對照 → 附近擺位 → 早反射」的搜房型資料夾。

能量用考卷的假計算，房間、門窗、材料全部自己編。一場裡湊齊畫面要分得出的各種樣子：決賽 5 間＋對照席、
後牆兩角切掉、認得出的門與窗、認不出是不是門窗的一塊板、真牆重算失敗的一間、附近擺位有一組不可估。"""
from __future__ import annotations

import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import jax
import pytest

from aosr.config.paths import config_path
from aosr.geometry.plan_walls import PlanFrame
from aosr.geometry.shoebox import Point, Wall
from aosr.materials.library import FixedEntry, builtin_entries, fixed_surface
from aosr.reporting.scheme import Scheme
from aosr.search.run import ComputeFailed
from aosr.search.settings import SearchSettings
from aosr.search.stage_one_selection import select_stage_one_candidates
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._scheme_cache import shared_json
from tests.engine._search_room_loop_cases import layout_for
from tests.engine.test_gui_input_room_section_browser import ROOM, _write
from tests.engine.test_search_stage_one_refine import refine
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

THREE_AXIS_JOB = "8" * 32
BOARD = {"kind": "constant_impedance", "impedance_pa_s_m": 9123.0}  # 內建庫沒有這一筆：認不出是不是門窗


def _opening(entry_id: str) -> dict[str, object]:
    entry = next(item for item in builtin_entries() if item.id == entry_id)
    assert isinstance(entry, FixedEntry)
    return fixed_surface(entry).model_dump(mode="json")


def three_axis_project(*, cut_m: float = 0.5) -> Scheme:
    """前牆是 x0：左牆（y0）一扇落地木門、右牆（yL）一扇窗、後牆（xL）一塊認不出的板；後牆兩角各切 ``cut_m``。"""
    from aosr.physics.zone_fill import Box, fill_wall
    project = stage.scheme()
    walls, room = project.scene.impedance_pa_s_per_m_by_wall, project.scene.room_m
    assert walls is not None
    base: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": next(iter(walls.values()))}
    boxes = {"y0": (room.Lx, Box("side_door", (2.2, 3.1), (0.0, 2.1)), _opening("door_wood_solid")),
             "yL": (room.Lx, Box("side_window", (2.0, 3.4), (0.8, 2.0)), _opening("glass_single_3mm")),
             "xL": (room.Ly, Box("show_board", (1.6, 2.4), (0.6, 1.6)), BOARD)}
    zones: dict[str, list[dict[str, object]]] = {wall: [{"area": "whole_wall", "material": base}] for wall in walls}
    for wall, (length, box, material) in boxes.items():
        filled = fill_wall(wall, length, room.Lz, [box], min_side_m=0.0)
        assert not filled.problems, filled.problems
        zones[wall] = [{"area": "rectangle", "id": item.id, "u_m": list(item.u_m), "v_m": list(item.v_m),
                        "material": material if item.id == box.id else base} for item in filled.zones]
    none, cut = {"along_end_m": 0.0, "along_side_m": 0.0}, {"along_end_m": cut_m, "along_side_m": cut_m}
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    document = project.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    document["scene"]["surface_zones_by_wall"] = zones
    if cut_m:
        document["scene"]["plan"] = {"front_wall": "x0", "left": side, "right": side, "front_left": none, "front_right": none,
                                     "back_left": cut, "back_right": cut,
                                     "corner_materials": {name: {"material": base} for name in ("back_left", "back_right")}}
    return Scheme.model_validate(document)


def _placed_plan_slices(*, frame: PlanFrame, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
                        wall_impedances: Mapping[str, float | None], frequencies_hz: tuple[float, ...], density_kg_m3: float,
                        sound_speed_m_s: float, frequency_indices: Sequence[int], zones: object = None,
                        **_: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """切角房也用長方形那一支替身的能量（不真的求解）：照擺位變，換回真牆數字也跟空殼分得出。"""
    worst = max(value for value in wall_impedances.values() if value is not None)  # 分了區的那一面沒有單一阻抗
    return search.placed_slices(room=frame.room, candidates=candidates, wall_impedances=dict.fromkeys(Wall, worst), frequencies_hz=frequencies_hz,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, frequency_indices=frequency_indices, partitions=zones)


def three_axis_store(root: Path, monkeypatch: pytest.MonkeyPatch, *, cut_m: float = 0.5) -> SearchStore:
    """決賽 5 間、第 2 間真牆重算失敗、第 1 間附近擺位有一組不可估。"""
    from aosr.reporting import fem_slices
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _placed_plan_slices)
    project = three_axis_project(cut_m=cut_m)
    source = search.make_store(root / "source", budget=24, layout=layout_for())
    settings = SearchSettings.model_validate(source.settings.model_dump(mode="json") | {"purpose": project.purpose,
        "stage_one_refine": {"top_n": 5, "far_control_min_front_distance_m": .8,
                             "area_control_max_spread": 0.9, "area_control_min_difference": 0.001}})
    store = SearchStore.create(root / "searches", project=project, settings=settings, identity=source.identity,
                               versions={"python": "test", "numpy": "test", "optuna": "test"})
    with jax.enable_x64():  # 門窗是實測阻抗表，換算要雙精度；只在造資料這一段開
        search.run(store, search.FakeCompute(store, monkeypatch))
        chosen = select_stage_one_candidates(store, registry_path=config_path("quality_targets.toml"))
        first, second = (seat.trial_number for seat in chosen.candidates[:2])
        refine(store, search.FakeCompute(store, monkeypatch, real_error={second: ComputeFailed("考卷造的失敗")},
                                         nearby_unavailable=frozenset({(first, "spacing")})))
    return store


def shared_three_axis_store(tmp_path_factory: pytest.TempPathFactory, worker_id: str, *, cut_m: float = 0.5) -> Path:
    """共用的唯讀三軸搜房資料夾：同一次 pytest 同一個 ``cut_m`` 只造一次，平行工人共用。"""
    root = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    key = f"three-axis-store-v1-cut{cut_m}"
    directory = root / key

    def produce() -> str:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        with pytest.MonkeyPatch.context() as patch:
            store = three_axis_store(directory, patch, cut_m=cut_m)
        return json.dumps({"store_path": str(store.path)})

    payload = cast(dict[str, str], json.loads(shared_json(tmp_path_factory, worker_id, key, produce)))
    return Path(payload["store_path"])


def install_job(folder: Path, data_dir: Path, *, job_id: str = THREE_AXIS_JOB) -> Path:
    """把造好的那一場複製一份，掛在 ROOM 這一份方案底下（網頁的工作檔照 search_jobs.py 的格式）。"""
    target = data_dir / "searches" / folder.name
    shutil.copytree(folder, target)
    store = SearchStore.open(target)
    # 使用者的方案就是開跑那一份（門窗、切角、斜牆材料都在），耳高對齊那一場，採用那一間時才跟真的一樣。
    document = store.project.model_copy(update={"scheme_id": ROOM}).model_dump(mode="json")
    points = document["receiver_set"]["points"]
    lift = store.settings.layout.ear_height_m - next(point for point in points if point["role"] == "primary")["position_m"][2]
    for point in points:
        point["position_m"][2] += lift
    _write(data_dir, document)
    job = data_dir / "search-jobs" / job_id
    (job / "steps").mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"schema_version": "aosr.gui.search_job.v1", "job_id": job_id, "scheme_id": ROOM,
                                              "created_at": time.time(), "stage_one": True, "steps": []}), encoding="utf-8")
    (job / "search.id").write_text(folder.name + "\n", encoding="utf-8")
    return target
