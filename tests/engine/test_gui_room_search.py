"""01「確認，開始搜房型」的後端（#1342）：整間房的第一階段設定照進階參數清單補齊、過開始擺位搜尋同一道檢查、開跑。

答案照考卷自己讀的方案與進階參數清單算，不拿受測那一支的中間值。
"""
from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path

import pytest

from aosr.gui.params_view import advanced_default
import threading

from aosr.config.paths import config_path
from aosr.config.representative_speakers import load_representative_speakers
from aosr.gui.app import TEMPLATES, repo_root
from aosr.gui.input_setup import on_hard_walls
from aosr.gui.room_search import RoomSearchRefused, room_rows, room_search_settings, stage_one_snapshot
from aosr.gui.search_jobs import SearchJobs, SettingsRefused
from aosr.gui.wall_words import front_wall_guess
from aosr.materials.construction_models import ConstantImpedance
from aosr.reporting.scheme import Scheme
from aosr.scoring.stage_one_low_frequency_contract import StageOneSpeakerCurves
from aosr.scoring.receiver_set import primary_cross
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_gradient_jobs import FakeLauncher

NAME = "room"

DAY = datetime.date(2026, 11, 30)
RANGE = {"Lx": {"low": 5.0, "high": 6.5}}


def ready_project() -> Scheme:
    """存著的樣子：指向性聲源、帶家具（存著的方案本來就會有），座位是主位加六方向、六面同一個阻抗。"""
    project = flow_project("floor")
    walls = project.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    value = next(iter(walls.values()))
    scene = project.scene.model_copy(update={"impedance_pa_s_per_m_by_wall": dict.fromkeys(walls, value)})
    return Scheme.model_validate(project.model_dump(mode="json") | {
        "scene": scene.model_dump(mode="json"), "source_model": "product_default",
        "receiver_set": primary_cross(primary_position_m=project.receiver_set.primary.position_m,
                                      offset_m=0.1).model_dump(mode="json")})


def _jobs(tmp_path: Path, launcher: FakeLauncher | None = None, project: Scheme | None = None) -> SearchJobs:
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{NAME}.json").write_text((project or ready_project()).model_dump_json(), encoding="utf-8")
    return SearchJobs(tmp_path, launcher=launcher or FakeLauncher(), engine_commit="c" * 40,
                      capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")


def test_whole_room_spans_follow_the_largest_room_and_registry_defaults() -> None:
    project = ready_project()
    body = room_search_settings(project, {"room_range": RANGE}, today=DAY)
    room = project.scene.room_m
    front = front_wall_guess(project)
    depth, width = (6.5, room.Ly) if front in ("x0", "xL") else (room.Lx, room.Ly)
    low = advanced_default("room_search.min_distance_m")
    layout = body["layout"]
    assert isinstance(layout, dict)
    assert layout["front_wall"] == front
    assert layout["front_distance_m"] == {"low": low, "high": depth}
    assert layout["spacing_m"] == {"low": low, "high": width}
    assert layout["listening_distance_m"] == {"low": low, "high": depth}
    assert layout["ear_height_m"] == project.receiver_set.primary.position_m[2]
    assert layout["room_range"] == RANGE
    assert "keep_out" not in layout and "speaker_areas" not in layout  # 實際限制到 02 才加
    assert body["stage"] == "stage_one_fem_only"
    assert body["seed"] == 20261130
    assert "search_time_budget_s" not in body  # 老闆 11-30：照題數停，不設時間上限
    assert body["budget"] == advanced_default("room_search.budget")
    assert body["convergence_run"] == advanced_default("room_search.convergence_run")
    assert body["stage_one_refine"] == {
        "top_n": advanced_default("room_search.top_n"),
        "far_control_min_front_distance_m": advanced_default("room_search.far_control_m"),
        "area_control_max_spread": advanced_default("room_search.area_spread"),
        "area_control_min_difference": advanced_default("room_search.area_difference")}
    for key in ("batch_size", "max_workers"):
        assert body[key] == advanced_default(f"search.{key}")


def test_room_search_starts_with_48_random_rooms_and_placement_search_keeps_12(tmp_path: Path) -> None:
    """起點隨機題數（#1977，老闆 2026-12-16；共用搜尋流程紙第十一節第 4 條）：01 搜房型 48，02 搜擺位照舊 12。"""
    body = room_search_settings(ready_project(), {"room_range": RANGE}, today=DAY)
    assert body["n_startup_trials"] == advanced_default("room_search.n_startup_trials") == 48
    assert advanced_default("search.n_startup_trials") == 12
    jobs = _jobs(tmp_path)
    view = jobs.room_search(NAME, {"room_range": RANGE})
    saved = json.loads((jobs.root / str(view["job_id"]) / "settings.json").read_text(encoding="utf-8"))
    assert saved["n_startup_trials"] == 48  # 真的交給搜尋程式的那一份


def test_budget_typed_beside_the_button_wins_and_bad_values_are_refused() -> None:
    body = room_search_settings(ready_project(), {"room_range": RANGE, "budget": 400}, today=DAY)
    assert body["budget"] == 400
    for bad in (0, 1.5, "150", True):
        with pytest.raises(RoomSearchRefused, match="最多幾題"):
            room_search_settings(ready_project(), {"room_range": RANGE, "budget": bad}, today=DAY)


CUSTOM = {"front_distance_m": {"low": 0.4, "high": 1.6}, "spacing_m": {"low": 2.8, "high": 9.0},
          "listening_distance_m": {"low": 1.8, "high": 2.6}, "base_angle_deg": {"low": 55.0, "high": 65.0}}


def test_custom_mode_searches_its_own_ranges_cut_to_the_largest_room() -> None:
    """老闆 12-05「多一個自訂模式」：01 自訂的四個範圍照送去搜（不再照工作／聆聽那張表）；上限仍裁到房間最大那一邊。
    考卷自編的範圍，房間最寬那一邊照方案。"""
    project = ready_project()
    layout = room_search_settings(project, {"room_range": RANGE, "custom_ranges": CUSTOM}, today=DAY)["layout"]
    assert isinstance(layout, dict)
    room = project.scene.room_m
    width = room.Ly if front_wall_guess(project) in ("x0", "xL") else room.Lx
    assert layout["front_distance_m"] == CUSTOM["front_distance_m"]
    assert layout["listening_distance_m"] == CUSTOM["listening_distance_m"]
    assert layout["base_angle_deg"] == CUSTOM["base_angle_deg"]
    assert width < 9.0  # 這一題要真的裁到：上限比房間寬
    assert layout["spacing_m"] == {"low": 2.8, "high": width}


def test_a_custom_low_end_equal_to_the_room_is_refused_before_the_search_settings() -> None:
    """下限剛好等於房間那一邊：裁完上下限一樣，以前放過去、到搜尋設定才用英文擋下（審 #1681 自訂模式第 4 條）。"""
    project = ready_project()
    room = project.scene.room_m
    width = room.Ly if front_wall_guess(project) in ("x0", "xL") else room.Lx
    custom = CUSTOM | {"spacing_m": {"low": width, "high": width + 1}}
    with pytest.raises(RoomSearchRefused, match="最寬只有"):
        room_search_settings(project, {"room_range": RANGE, "custom_ranges": custom}, today=DAY)


@pytest.mark.parametrize(("change", "words"), [
    ({"spacing_m": {"low": 3.0, "high": 3.0}}, "喇叭間距"),          # 一樣（固定）不收：搜尋要有寬度
    ({"front_distance_m": {"low": 0.0, "high": 1.0}}, "喇叭離前牆"),
    ({"base_angle_deg": {"low": 50.0, "high": 190.0}}, "夾角"),
    ({"listening_distance_m": {"low": "1", "high": 2.0}}, "座位離喇叭"),
    ({"listening_distance_m": None}, "座位離喇叭"),
    ({"spacing_m": {"low": 9.0, "high": 12.0}}, "這個房型範圍最寬.*把範圍改小"),  # 下限比房間還寬：開不了
    ({"spacing_m": {"low": True, "high": 2.0}}, "喇叭間距"),
    ({"spacing_m": {"low": 1.0, "high": math.inf}}, "喇叭間距"),
    ({"spacing_m": {"low": 1.0, "high": 10 ** 400}}, "喇叭間距"),  # float 裝不下：擋下，不是伺服器出錯
    ({"spacing_m": {"low": 1.0, "high": 2.0, "x": 1}}, "喇叭間距"),
    ({"tilt": {"low": 1.0, "high": 2.0}}, "認不得的格子"),
])
def test_custom_ranges_that_cannot_be_searched_are_refused_by_name(change: dict[str, object], words: str) -> None:
    with pytest.raises(RoomSearchRefused, match=words):
        room_search_settings(ready_project(), {"room_range": RANGE, "custom_ranges": CUSTOM | change}, today=DAY)


@pytest.mark.parametrize("body", [{}, {"room_range": {}}, {"room_range": {"min_floor_area_m2": 20}}, []])
def test_fixed_room_is_refused_with_the_other_button(body: object) -> None:
    with pytest.raises(RoomSearchRefused, match="確認，算這間房"):
        room_search_settings(ready_project(), body, today=DAY)


def test_a_new_room_without_speakers_searches_with_the_representative_bookshelf(tmp_path: Path) -> None:
    """01 只放空間（老闆 12-01）：喇叭在 02 設，01 看不到喇叭那幾格。開新房間（參考房、六面一般硬牆）還沒設喇叭就按搜房型，
    不准叫人「先選喇叭」（Astra 審 01 只放空間第 1 條）：開跑那一份照 02 勾喇叭設定的同一組補代表書架、放腳架；存著的方案不動。"""
    loaded = json.loads((repo_root() / "blueprint" / TEMPLATES["reference"]).read_text(encoding="utf-8"))
    fresh = on_hard_walls(Scheme.model_validate(loaded))
    assert fresh.speaker_setup is None
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, fresh)
    view = jobs.room_search(NAME, {"room_range": RANGE})
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    cabinet = load_representative_speakers(config_path("representative_speakers.toml")).bookshelf.cabinet_fields_m()
    assert snapshot["speaker_setup"] == {"kind": "bookshelf", "mount": "stand", "representative": True, "cabinet": cabinet}
    stored = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    assert stored.get("speaker_setup") is None  # 存著的方案不動
    assert len(launcher.launched) == 1


def test_room_search_passes_the_search_start_checks_and_launches(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    view = jobs.room_search(NAME, {"room_range": RANGE})
    assert view["stage_one"] is True
    folder = jobs.root / str(view["job_id"])
    snapshot = json.loads((folder / "scheme.json").read_text(encoding="utf-8"))
    assert snapshot["source_model"] == "omnidirectional" and not snapshot.get("furniture")
    stored = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    assert stored["source_model"] == "product_default" and stored["furniture"]  # 存著的方案不動
    # 牆面用這間房自己的（老闆 12-04）：開跑那一份的六面跟存著的一模一樣。
    assert snapshot["scene"]["impedance_pa_s_per_m_by_wall"] == stored["scene"]["impedance_pa_s_per_m_by_wall"]
    assert "surface_zones_by_wall" not in snapshot["scene"]
    saved = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    assert saved["stage"] == "stage_one_fem_only"
    assert saved["layout"]["room_range"]["Lx"] == RANGE["Lx"]
    assert saved["stage_one_refine"]["top_n"] == advanced_default("room_search.top_n")
    assert len(launcher.launched) == 1


def test_fixed_room_never_launches(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    with pytest.raises(SettingsRefused, match="確認，算這間房"):
        jobs.room_search(NAME, {})
    assert not launcher.launched


def test_desk_mount_is_refused_before_anything_runs(tmp_path: Path) -> None:
    with pytest.raises(RoomSearchRefused, match="桌面"):
        stage_one_snapshot(flow_project("desk"))
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, flow_project("desk"))
    with pytest.raises(SettingsRefused, match="桌面"):
        jobs.room_search(NAME, {"room_range": RANGE})
    assert not launcher.launched


def test_rooms_before_refine_is_an_empty_list(tmp_path: Path) -> None:
    from aosr.search.settings import SearchSettings
    from aosr.search.store import SearchIdentity, SearchStore
    from aosr.reporting.evaluation import purpose_settings
    jobs = _jobs(tmp_path)
    view = jobs.room_search(NAME, {"room_range": RANGE})
    folder = jobs.root / str(view["job_id"])
    project = Scheme.model_validate_json((folder / "scheme.json").read_text(encoding="utf-8"))
    settings = SearchSettings.model_validate_json((folder / "settings.json").read_text(encoding="utf-8"))
    store = SearchStore.create(jobs.searches, project=project, settings=settings, versions={"python": "t", "optuna": "t", "numpy": "t"},
        identity=SearchIdentity("phys-test", "calc-test", purpose_settings(config_path("quality_targets.toml"), project.purpose)))
    (folder / "search.id").write_text(store.search_id + "\n", encoding="utf-8")
    empty = {"rooms": [], "asked": 0, "budget": settings.budget, "best": None,
             "ear_height_m": settings.layout.ear_height_m,  # 01 換了模式後比對用（Astra 審 #1557 第 1 條）
             "best_trial": None, "finished": 0, "remaining_s": None, "refine": None}  # 頁底進度條：還沒算完一題就不估
    assert room_rows(store.path) == empty
    served = jobs.rooms(str(view["job_id"]))
    elapsed = served.pop("elapsed_s")
    assert isinstance(elapsed, int) and elapsed >= 0  # 跑了多久照伺服器的鐘
    assert served == empty


def test_rooms_after_refine_list_top_seats_in_refine_order_with_their_own_numbers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import room_curve
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch)
    raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
    ranks = {seat["trial_number"]: seat["refine_rank"] for seat in raw["results"]}
    top = sorted((seat["trial_number"] for seat in raw["selection"]["candidates"] if "top_n" in seat["roles"]),
                 key=lambda number: ranks[number])
    shown = room_rows(store.path)
    rows = shown["rooms"]
    assert isinstance(rows, list)
    status = json.loads(store.status_path.read_bytes())
    best = json.loads(store.candidate_path(status["best_trial"]).read_bytes())["scheme"]["scene"]["room_m"]
    assert (shown["asked"], shown["budget"]) == (status["asked"], store.settings.budget)
    # 頁底「細算 k／n 間」：入選的每一間（前幾名加對照）都細算完了。
    assert shown["refine"] == {"done": len(raw["selection"]["candidates"]), "total": len(raw["selection"]["candidates"])}
    assert shown["finished"] == status["computed"] + status["illegal"] + len(status.get("timed_out", []))
    best_shown = shown["best"]
    assert isinstance(best_shown, dict) and best_shown["room_m"] == best
    assert [row["trial"] for row in rows] == top  # 對照不列
    front = store.settings.layout.front_wall
    for row in rows:
        result = json.loads(store.refine_result_path(row["trial"]).read_bytes())
        room = result["scheme"]["scene"]["room_m"]
        x, y, z = next(point for point in result["scheme"]["receiver_set"]["points"] if point["role"] == "primary")["position_m"]
        parts = {item["name"]: item["value_db"] for item in result["score"]["components"]}
        assert row["room_m"] == [room["Lx"], room["Ly"], room["Lz"]]
        assert row["placed"]["room_m"] == room
        assert row["placed"]["speakers"] == result["scheme"]["speakers"]
        assert row["placed"]["primary_m"] == [x, y, z]
        assert row["placed"]["receivers"] == {point["receiver_id"]: point["position_m"]
                                              for point in result["scheme"]["receiver_set"]["points"]}
        assert row["principal_db"] == parts["own_line_ripple_rms_db"]
        assert row["seat_from_front_m"] == {"x0": x, "xL": room["Lx"] - x, "y0": y, "yL": room["Ly"] - y}[front]
    curve = room_curve(store.path, top[0])["curves"]
    assert isinstance(curve, list) and {item["role"] for item in curve} == {"left", "right"}
    result = json.loads(store.refine_result_path(top[0]).read_bytes())
    assert len(curve[0]["points"]) == len(result["curves"][0]["primary"]["frequencies_hz"])
    with pytest.raises(RoomSearchRefused, match="沒有細算結果"):
        room_curve(store.path, 10 ** 6)


def _together_db(raw: dict[str, object], direction: str | None) -> list[float | None]:
    """考卷自己算：兩支喇叭在那一點的能量相加再換 dB（主位是 direction None）；有一支沒值就是 None。"""
    speakers = raw["curves"]
    assert isinstance(speakers, list)
    columns = [speaker["primary"]["fem_energy"] if direction is None else
               next(seat for seat in speaker["surrounding"] if seat["direction_relative_to_primary"] == direction)["fem_energy"]
               for speaker in speakers]
    out: list[float | None] = []
    for energies in zip(*columns, strict=True):
        total = sum(energies) if all(value is not None for value in energies) else None
        out.append(10 * math.log10(total) if total is not None and total > 0 else None)
    return out


def _flat(points: list[list[float]]) -> list[float]:
    return [value for point in points for value in point]


def _expected_together(raw: dict[str, object]) -> dict[str, list[list[float]]]:
    """主位（鍵 main）與周圍 6 點各自兩支一起的聲級；某一支沒值的頻點不列。"""
    speakers = raw["curves"]
    assert isinstance(speakers, list)
    frequencies = speakers[0]["primary"]["frequencies_hz"]
    return {name: [[f, level] for f, level in zip(frequencies, _together_db(raw, direction), strict=True) if level is not None]
            for name, direction in [("main", None), *((d, d) for d in ("front", "back", "left", "right", "up", "down"))]}


def _got_together(shown: dict[str, object]) -> dict[str, list[list[float]]]:
    together = shown["together"]
    assert isinstance(together, dict)
    return {"main": together["main"], **{seat["direction"]: seat["points"] for seat in together["seats"]}}


def test_refine_count_survives_status_rewritten_after_refine(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch)
    refine_path = store.path / "stage_one_refine.json"
    total = len(json.loads(refine_path.read_bytes())["selection"]["candidates"])
    # 外圈下結論重寫 status.json、修改時間比摘要晚，也不能把這一輪的細算進度抹掉。
    later = refine_path.stat().st_mtime + 10
    os.utime(store.status_path, (later, later))
    assert room_rows(store.path)["refine"] == {"done": total, "total": total}


def test_refine_count_ignores_leftover_summary_while_search_running(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch)
    # 防回退：正式流程裡搜尋還在跑時不會有細算摘要，這題守的是「state 是 running 就不讀摘要」那一行別被拿掉。
    status = json.loads(store.status_path.read_bytes())
    status["state"] = "running"
    store.status_path.write_bytes(json.dumps(status).encode("utf-8"))
    assert room_rows(store.path)["refine"] is None


def test_refined_room_curve_also_gives_main_and_six_seats_with_both_speakers_together(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import room_curve
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch)
    rows = room_rows(store.path)["rooms"]
    assert isinstance(rows, list)
    trial = rows[0]["trial"]
    assert isinstance(trial, int)
    raw = json.loads(store.refine_result_path(trial).read_bytes())
    got = _got_together(room_curve(store.path, trial))
    want = _expected_together(raw)
    assert got.keys() == want.keys()
    for name, points in want.items():
        assert len(got[name]) == len(points) > 0
        assert _flat(got[name]) == pytest.approx(_flat(points), abs=1e-9)


def test_best_curve_during_search_draws_the_scored_trial_and_how_much_better_than_the_previous_best(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import best_curve
    from aosr.search import ledger
    from tests.engine.test_stage_one_shortlist import _finished
    store = _finished(tmp_path, monkeypatch, budget=6)
    rows = ledger.read_for(store).rows
    scored = [row for row in rows if row.outcome == "scored" and row.score is not None]
    assert len(scored) >= 2
    for row in scored:
        shown = best_curve(store.path, row.trial_number)
        raw = json.loads(store.candidate_path(row.trial_number).read_bytes())
        parts = {item["name"]: item["value_db"] for item in raw["score"]["components"]}
        assert shown["trial"] == row.trial_number
        assert (shown["principal_db"], shown["robustness_db"]) == (parts["own_line_ripple_rms_db"], parts["seat_robustness_rms_db"])
        curves = shown["curves"]
        assert isinstance(curves, list)
        assert {curve["role"] for curve in curves} == {"left", "right"}
        got = _got_together(shown)
        for name, points in _expected_together(raw).items():
            assert _flat(got[name]) == pytest.approx(_flat(points), abs=1e-9)
        earlier = [other.score for other in rows
                   if other.trial_number < row.trial_number and other.outcome == "scored" and other.score is not None]
        if not earlier:
            assert shown["gain"] is None  # 第一個有分數的沒有「上一個第一名」
        else:
            previous = min(earlier)
            assert row.score is not None
            assert shown["gain"] == pytest.approx((previous - row.score) / previous)
    unscored = next((row.trial_number for row in rows if row.outcome != "scored"), 10 ** 6)
    with pytest.raises(RoomSearchRefused, match="還沒有分數"):
        best_curve(store.path, unscored)


def _speaker(name: str, main: list[float | None], seat: dict[str, list[float | None]],
             frequencies: tuple[float, ...] = (20.0, 30.0, 40.0)) -> StageOneSpeakerCurves:
    others = [{"receiver_id": f"{name}-{direction}", "direction_relative_to_primary": direction, "report_id": f"r-{direction}",
               "frequencies_hz": list(frequencies), "fem_energy": seat.get(direction, [1.0] * len(frequencies))}
              for direction in ("front", "back", "left", "right", "up", "down")]
    return StageOneSpeakerCurves.model_validate({
        "speaker_id": name, "surrounding": others,
        "primary": {"receiver_id": "main", "direction_relative_to_primary": None, "report_id": "r-main",
                    "frequencies_hz": list(frequencies), "fem_energy": main}})


def test_together_adds_both_speakers_energy_and_drops_points_one_speaker_lacks() -> None:
    """兩支不一樣大（只用一支、或把 dB 平均的寫法這裡會錯）；某一支沒值、非正的頻點不給，不拿另一支補。"""
    from aosr.gui.room_search import _together
    left = _speaker("L", [1.0, 2.0, 1.0], {"front": [3.0, None, 4.0]})
    right = _speaker("R", [3.0, 2.0, 1.0], {"front": [1.0, 5.0, -1.0]})
    shown = _together([left, right])
    seats = shown["seats"]
    assert isinstance(seats, list)
    rows = {"main": shown["main"], **{row["direction"]: row["points"] for row in seats}}
    assert _flat(rows["main"]) == pytest.approx([20.0, 10 * math.log10(4.0), 30.0, 10 * math.log10(4.0), 40.0, 10 * math.log10(2.0)])
    assert _flat(rows["front"]) == pytest.approx([20.0, 10 * math.log10(4.0)])
    assert _flat(rows["back"]) == pytest.approx([20.0, 10 * math.log10(2.0), 30.0, 10 * math.log10(2.0), 40.0, 10 * math.log10(2.0)])
    other_axis = _speaker("R", [3.0, 2.0, 1.0], {}, frequencies=(20.0, 30.0, 50.0))
    with pytest.raises(RoomSearchRefused, match="頻率軸不一樣"):
        _together([left, other_axis])


def test_stage_one_uses_each_faces_own_initial_material(tmp_path: Path) -> None:
    """老闆 12-04（取代 11-30 選 B）：01 每一面各選的初始材質，第一階段開跑那一份照用，六面各是各的。"""
    project = ready_project()
    walls = project.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    mixed = {wall: value * (index + 1) for index, (wall, value) in enumerate(walls.items())}
    project = project.model_copy(update={"scene": project.scene.model_copy(update={"impedance_pa_s_per_m_by_wall": mixed})})
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, project)
    view = jobs.room_search(NAME, {"room_range": RANGE})
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert snapshot["scene"]["impedance_pa_s_per_m_by_wall"] == mixed
    stored = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    assert stored["scene"]["impedance_pa_s_per_m_by_wall"] == mixed
    assert len(launcher.launched) == 1


def _cut_room_with_a_side_door(tmp_path: Path, front_side: float = 0.4) -> Scheme:
    """前牆在 x0、左側牆 y0 有一扇 0.9 m 寬的門；固定前切角較長時把門放在後端。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry
    project = ready_project()
    document = project.model_dump(mode="json")
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    front_cut = {"along_end_m": 0.4, "along_side_m": front_side}
    back_cut = {"along_end_m": 0.4, "along_side_m": 0.0 if front_side > 1.0 else 0.4}
    document["scene"]["plan"] = {
        "front_wall": "x0", "left": side, "right": side,
        "front_left": front_cut, "front_right": front_cut, "back_left": back_cut, "back_right": back_cut,
        "corner_materials": {name: {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}
                             for name in (("front_left", "front_right") if front_side > 1.0 else
                                          ("front_left", "front_right", "back_left", "back_right"))}}
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    material = library.fixed_surface(door_entry).model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    plain = {"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}
    if front_side > 1.0:
        document["scene"]["room_m"]["Lx"] = 6.5  # 原方案放得下；搜尋下限 6.0 才放不下固定切角與門。
    length, height = float(document["scene"]["room_m"]["Lx"]), project.scene.room_m.Lz
    door_start = length - 1.0 if front_side > 1.0 else 1.0
    door_end = door_start + 0.9
    filler = plain["material"]
    document["scene"]["surface_zones_by_wall"] = {
        **{wall: [plain] for wall in ("x0", "xL", "yL", "floor", "ceiling")},
        "y0": [{"area": "rectangle", "id": "door", "u_m": [door_start, door_end],
                "v_m": [0.0, 2.1], "material": material},
               {"area": "rectangle", "id": "left", "u_m": [0.0, door_start], "v_m": [0.0, height], "material": filler},
               {"area": "rectangle", "id": "right", "u_m": [door_end, length], "v_m": [0.0, height], "material": filler},
               {"area": "rectangle", "id": "above", "u_m": [door_start, door_end], "v_m": [2.1, height], "material": filler}]}
    return Scheme.model_validate(document)


def _cut_plan_range(low: float = 0.4) -> dict[str, object]:
    # 兩格各一份：共用一個字典時只寫一格也會讓兩格的斷言都過（sol 複查）。
    return {"front_corner_side_m": {"low": low, "high": 3.0}, "back_corner_side_m": {"low": low, "high": 3.0}}


def test_plan_ranges_go_into_stage_one_settings(tmp_path: Path) -> None:
    project = _cut_room_with_a_side_door(tmp_path)
    ranges = _cut_plan_range()
    body = room_search_settings(project, {
        "room_range": {"Lx": {"low": 6.0, "high": 7.0}, "plan": ranges}}, today=DAY)
    layout = body["layout"]
    assert isinstance(layout, dict)
    # 切角範圍進設定（上限照 H4 縮到門放得下），送來的請求不被改。
    assert ranges == _cut_plan_range()
    assert layout["room_range"]["plan"] == {key: {"low": 0.4, "high": pytest.approx(2.55)} for key in ranges}

    # 有平面時，平面記的前牆必須跟主位推定的一樣，不能讓搜尋前後用了不同方向。
    wrong = project.model_dump(mode="json")
    wrong["scene"]["plan"]["front_wall"] = "xL"
    with pytest.raises(RoomSearchRefused, match="前牆"):
        room_search_settings(Scheme.model_validate(wrong), {
            "room_range": {"Lx": {"low": 6.0, "high": 7.0}, "plan": ranges}}, today=DAY)


def test_only_plan_ranges_still_search(tmp_path: Path) -> None:
    from aosr.gui.room_search import room_search_request
    ranges = _cut_plan_range()
    body, caps = room_search_request(_cut_room_with_a_side_door(tmp_path), {"room_range": {"plan": ranges}}, today=DAY)
    layout = body["layout"]
    assert isinstance(layout, dict)
    assert set(layout["room_range"]) == {"plan"}  # 長寬高全固定、只搜切角
    assert set(caps) <= set(ranges)


def test_placed_row_carries_the_plan(tmp_path: Path) -> None:
    from aosr.gui.room_search import placed
    project = _cut_room_with_a_side_door(tmp_path)
    plan = project.scene.plan
    assert plan is not None
    assert placed(project.model_dump(mode="json"))["plan"] == plan.model_dump(mode="json")
    assert placed(ready_project().model_dump(mode="json"))["plan"] is None


def test_placed_row_carries_surface_zones_and_full_plan(tmp_path: Path) -> None:
    """採用切角房要帶回那一間自己挪好的門窗分區與完整平面（含斜牆材質）；長方形兩者皆為 None。"""
    from aosr.gui.room_search import placed
    project = _cut_room_with_a_side_door(tmp_path)
    plan = project.scene.plan
    assert plan is not None and plan.corner_materials
    result = placed(project.model_dump(mode="json"))
    assert result["plan"] == plan.model_dump(mode="json")
    assert result["surface_zones_by_wall"] == project.scene.model_dump(mode="json")["surface_zones_by_wall"]
    plain = placed(ready_project().model_dump(mode="json"))
    assert plain["plan"] is None
    assert plain["surface_zones_by_wall"] is None


def test_cut_ranges_shrink_to_keep_the_door(tmp_path: Path) -> None:
    body = room_search_settings(_cut_room_with_a_side_door(tmp_path), {
        "room_range": {"Lx": {"low": 6.0, "high": 7.0}, "plan": _cut_plan_range()}}, today=DAY)
    assert "plan_caps" not in body
    layout = body["layout"]
    assert isinstance(layout, dict)
    plan = layout["room_range"]["plan"]
    for key in ("front_corner_side_m", "back_corner_side_m"):
        assert plan[key]["high"] == pytest.approx(2.55)


def test_cut_range_with_no_room_for_the_door_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RoomSearchRefused,
                       match=r"^門窗太寬，左右側牆切不了這麼多角：最多 2\.55 公尺$"):
        room_search_settings(_cut_room_with_a_side_door(tmp_path), {
            "room_range": {"Lx": {"low": 6.0, "high": 7.0}, "plan": _cut_plan_range(low=2.6)}}, today=DAY)


def test_fixed_cut_that_alone_leaves_no_room_for_the_door_is_refused(tmp_path: Path) -> None:
    project = _cut_room_with_a_side_door(tmp_path, front_side=5.2)
    with pytest.raises(RoomSearchRefused,
                       match=r"^門窗太寬，左右側牆切不了這麼多角：固定切角已占 5\.2 公尺，只剩 5\.1 公尺$"):
        room_search_settings(project, {"room_range": {
            "Lx": {"low": 6.0, "high": 7.0},
            "plan": {"back_corner_side_m": {"low": 0.0, "high": 1.0}}}}, today=DAY)


def test_room_search_launches_with_shrunk_plan_and_returns_only_the_caps(tmp_path: Path) -> None:
    project = _cut_room_with_a_side_door(tmp_path, front_side=5.2)
    document = project.model_dump(mode="json")
    document["scene"]["plan"]["corner_materials"] = {}
    document["scene"].pop("surface_zones_by_wall")
    document["scene"]["impedance_pa_s_per_m_by_wall"] = ready_project().scene.impedance_pa_s_per_m_by_wall
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, Scheme.model_validate(document))
    view = jobs.room_search(NAME, {"room_range": {
        "Lx": {"low": 6.0, "high": 7.0},
        "plan": {"back_corner_side_m": {"low": 0.0, "high": 3.0}}}})
    assert view["plan_caps"] == {"back_corner_side_m": pytest.approx(0.8)}
    saved = json.loads((jobs.root / str(view["job_id"]) / "settings.json").read_text(encoding="utf-8"))
    assert "plan_caps" not in saved
    plan = saved["layout"]["room_range"]["plan"]
    assert plan["back_corner_side_m"]["high"] == pytest.approx(0.8)
    assert len(launcher.launched) == 1


def test_snapshot_keeps_the_slanted_walls_own_initial_material() -> None:
    """老闆 12-04：01 給斜牆的初始材質跟進第一階段（取代 #1453 回頭審的「斜牆跟六面同一個阻抗」）；切角照留。"""
    from aosr.reporting.stage_one_result import check_stage_one_prerequisites
    cut = {"along_end_m": 0.4, "along_side_m": 0.4}
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    project = ready_project()
    document = project.model_dump(mode="json")
    document["scene"]["plan"] = {
        "front_wall": front_wall_guess(project), "left": side, "right": side, "front_left": none, "front_right": none,
        "back_left": cut, "back_right": none,
        "corner_materials": {"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}}}
    snapshot = stage_one_snapshot(Scheme.model_validate(document))
    plan = snapshot.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)
    assert plan.back_left.along_end_m == 0.4
    check_stage_one_prerequisites(snapshot)


def _mode(name: str) -> Scheme:
    """按過 01／02 那顆工作／聆聽模式鈕的樣子（同一支快捷：耳高、書桌或沙發加茶几）。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gui.input_setup import InputEdit, edit_input
    request = InputEdit.model_validate({"scheme": ready_project().model_dump(mode="json"), "action": "shortcut", "value": name})
    return Scheme.model_validate(edit_input(request, load_capabilities(config_path("capabilities.toml")),
                                            load_directivity_defaults(config_path("directivity_defaults.toml"))))


def _mode_table() -> dict[str, dict[str, dict[str, float]]]:
    import tomllib
    with (repo_root() / "src" / "aosr" / "gui" / "listening_modes.toml").open("rb") as handle:
        return tomllib.load(handle)


@pytest.mark.parametrize("name", ["working", "listening"])
def test_room_search_looks_for_speakers_and_seat_inside_the_mode_ranges(name: str) -> None:
    """老闆 12-03：01 一開始就選工作／聆聽模式，搜房型找喇叭和座位照那個模式的範圍（跟 02 同一張表），
    不再從 0.05 m 搜到房間最大那一邊；超出房間最大那一邊的裁掉，夾角也照模式。"""
    project = _mode(name)
    wide = {"Lx": {"low": 5.0, "high": 6.5}, "Ly": {"low": 4.0, "high": 5.0}}
    layout = room_search_settings(project, {"room_range": wide}, today=DAY)["layout"]
    assert isinstance(layout, dict)
    table = _mode_table()[name]
    largest = {"x0": 6.5, "xL": 6.5, "y0": 5.0, "yL": 5.0}[front_wall_guess(project)]
    across = 5.0 if largest == 6.5 else 6.5
    def clipped(key: str, high: float) -> dict[str, float]:
        return {"low": table[key]["low"], "high": min(table[key]["high"], high)}
    assert layout["front_distance_m"] == clipped("front_distance_m", largest)
    assert layout["spacing_m"] == clipped("spacing_m", across)
    assert layout["listening_distance_m"] == clipped("listening_distance_m", largest)
    assert layout["base_angle_deg"] == table["base_angle_deg"]
    assert layout["ear_height_m"] == project.receiver_set.primary.position_m[2]


def test_room_search_mode_wider_than_the_widest_room_is_refused_in_plain_words() -> None:
    """聆聽模式喇叭間距至少 2 m：房型範圍最寬都不到就先擋，講白話，不讓它跑一整輪全是不合法的題。"""
    project = _mode("listening")
    front = front_wall_guess(project)
    across = "Ly" if front in ("x0", "xL") else "Lx"
    narrow = {"Lx": {"low": 1.5, "high": 1.8}, "Ly": {"low": 1.5, "high": 1.8}}
    assert getattr(project.scene.room_m, across) > 1.8
    with pytest.raises(RoomSearchRefused, match="聆聽模式.*喇叭間距"):
        room_search_settings(project, {"room_range": narrow}, today=DAY)


def test_a_mode_room_search_passes_the_search_start_checks_and_saves_the_mode_ranges(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, _mode("working"))
    view = jobs.room_search(NAME, {"room_range": RANGE})
    saved = json.loads((jobs.root / str(view["job_id"]) / "settings.json").read_text(encoding="utf-8"))
    table = _mode_table()["working"]
    assert saved["layout"]["spacing_m"]["low"] == table["spacing_m"]["low"]
    assert saved["layout"]["base_angle_deg"] == table["base_angle_deg"]
    assert len(launcher.launched) == 1


def test_listening_mode_refuses_a_room_too_short_for_wall_gap_plus_seat_distance() -> None:
    """Astra 審 #1557 第 8 條：聆聽模式喇叭離前牆至少 0.5、座位再往後至少 1.5，房型範圍最長不到 2.0 就一定放不下，先擋。"""
    project = _mode("listening")
    table = _mode_table()["listening"]
    least = table["front_distance_m"]["low"] + table["listening_distance_m"]["low"]
    depth, across = ("Lx", "Ly") if front_wall_guess(project) in ("x0", "xL") else ("Ly", "Lx")
    short = {depth: {"low": least - 0.2, "high": least - 0.1}, across: {"low": 4.0, "high": 5.0}}
    with pytest.raises(RoomSearchRefused, match="喇叭離前牆加座位離喇叭"):
        room_search_settings(project, {"room_range": short}, today=DAY)


def test_an_uncut_corner_does_not_use_up_the_back_wall(tmp_path: Path) -> None:
    """後角沿後牆固定 0.4、沿側牆 0：引擎當沒切，不占後牆；房寬 1.0 m（前角真切占 0.8）、後端內推 0～0.2 不用縮（sol 複查）。"""
    project = _cut_room_with_a_side_door(tmp_path)
    document = project.model_dump(mode="json")
    document["scene"]["plan"]["back_left"] = document["scene"]["plan"]["back_right"] = {"along_end_m": 0.4, "along_side_m": 0.0}
    document["scene"]["plan"]["corner_materials"] = {
        name: material for name, material in document["scene"]["plan"]["corner_materials"].items()
        if name.startswith("front")}
    body = room_search_settings(Scheme.model_validate(document), {"room_range": {
        "Ly": {"low": 1.0, "high": 4.0}, "plan": {"side_back_inset_m": {"low": 0.0, "high": 0.2}}}}, today=DAY)
    layout = body["layout"]
    assert isinstance(layout, dict)
    assert layout["room_range"]["plan"] == {"side_back_inset_m": {"low": 0.0, "high": 0.2}}


def test_a_range_shrunk_down_to_its_low_end_is_refused(tmp_path: Path) -> None:
    """縮完剛好等於下限：引擎的範圍要下限小於上限，這裡就白話拒收，不送出 low＝high（sol 複查）。"""
    with pytest.raises(RoomSearchRefused, match=r"^門窗太寬，左右側牆切不了這麼多角：最多 2\.55 公尺$"):
        room_search_settings(_cut_room_with_a_side_door(tmp_path), {
            "room_range": {"Lx": {"low": 6.0, "high": 7.0}, "plan": _cut_plan_range(low=2.55)}}, today=DAY)


def test_room_search_with_a_side_door_launches_with_the_shrunk_plan(tmp_path: Path) -> None:
    """帶側牆門窗的切角房真的開得起來（H3 拿掉擋之後）：前角固定 0.4、後角沿側牆搜 0～3；
    深 6.0 − 門 0.9 − 前角 0.4 ＝ 後角最多 4.7，沒超過就不縮、回應沒有 plan_caps 那一格（sol 複查第 9 條）。"""
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, _cut_room_with_a_side_door(tmp_path))
    view = jobs.room_search(NAME, {"room_range": {
        "Lx": {"low": 6.0, "high": 7.0}, "plan": {"back_corner_side_m": {"low": 0.0, "high": 3.0}}}})
    assert view["plan_caps"] == {}
    saved = json.loads((jobs.root / str(view["job_id"]) / "settings.json").read_text(encoding="utf-8"))
    plan = saved["layout"]["room_range"]["plan"]
    assert plan["back_corner_side_m"] == {"low": 0.0, "high": 3.0}
    assert all(plan[key] is None for key in plan if key != "back_corner_side_m")  # 其餘格照方案平面
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert any(zone.get("id") == "door" for zone in snapshot["scene"]["surface_zones_by_wall"]["y0"])
    assert len(launcher.launched) == 1


def test_a_cut_range_that_never_cuts_is_refused(tmp_path: Path) -> None:
    """長寬高全固定、原方案沒有平面，只給前角沿側牆 0.4～1.0（沿前牆是 0）：每題都沒切、搜同一間房，開跑前白話拒收（sol 複查）。"""
    with pytest.raises(RoomSearchRefused, match="切角範圍搜不出不同的房間"):
        room_search_settings(ready_project(), {"room_range": {
            "plan": {"front_corner_side_m": {"low": 0.4, "high": 1.0}}}}, today=DAY)


def test_room_search_with_a_side_door_shrinks_both_cut_ranges_and_launches(tmp_path: Path) -> None:
    """帶門、長寬高全固定、前後角沿側牆各 0.4～3：經 room_search 兩格都縮到 2.55、寫進設定、快照留門、開跑一次（sol 複查）。"""
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher, _cut_room_with_a_side_door(tmp_path))
    view = jobs.room_search(NAME, {"room_range": {"plan": _cut_plan_range()}})
    assert view["plan_caps"] == {"front_corner_side_m": pytest.approx(2.55), "back_corner_side_m": pytest.approx(2.55)}
    saved = json.loads((jobs.root / str(view["job_id"]) / "settings.json").read_text(encoding="utf-8"))
    plan = saved["layout"]["room_range"]["plan"]
    for key in ("front_corner_side_m", "back_corner_side_m"):
        assert plan[key] == {"low": 0.4, "high": pytest.approx(2.55)}
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert any(zone.get("id") == "door" for zone in snapshot["scene"]["surface_zones_by_wall"]["y0"])
    assert len(launcher.launched) == 1


def _mounted_layer(wall_material: dict[str, object]) -> dict[str, object]:
    return {
        "kind": "mounted_on_wall",
        "layers": [{
            "kind": "porous", "thickness_m": 0.04, "flow_resistivity_pa_s_m2": 17000.0,
            "model": "komatsu", "material_class": "fibrous",
        }],
        "wall": wall_material,
    }


def _zoned_user_scheme(*, with_plan: bool) -> Scheme:
    """有門、有 03 帶貼層分區、有整面貼層、且可選切角與使用者自選斜牆材質的使用者完整方案。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry
    from aosr.physics.zone_fill import Box, fill_wall

    project = ready_project()
    document = project.model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    length, width, height = 6.0, 4.0, 3.0
    document["scene"]["room_m"] = {"Lx": length, "Ly": width, "Lz": height}
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    mounted = _mounted_layer(filler)
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")

    def build_wall(wall: str, w: float, h: float, boxes: list[tuple[str, tuple[float, float], tuple[float, float], dict[str, object]]]) -> list[dict[str, object]]:
        placed = [Box(zone_id, u_m, v_m) for zone_id, u_m, v_m, _ in boxes]
        filled = fill_wall(wall, w, h, placed, min_side_m=0.0)
        assert not filled.problems, filled.problems
        mats = {zone_id: mat for zone_id, _, _, mat in boxes}
        return [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
                 "material": mats.get(box.id, filler)} for box in filled.zones]

    door_u = (1.0, 1.9) if with_plan else (4.8, 5.7)
    y0_zones = build_wall("y0", length, height, [
        ("door", door_u, (0.0, 2.1), door_mat),
        ("panel_side", (2.6, 4.0), (0.5, 2.0), mounted),
    ])
    x0_zones = build_wall("x0", width, height, [
        ("front_panel", (0.8, 2.2), (0.5, 2.0), mounted),
    ])
    plain = {"area": "whole_wall", "material": filler}
    document["scene"]["surface_zones_by_wall"] = {
        "x0": x0_zones,
        "xL": [{"area": "whole_wall", "material": mounted}],
        "y0": y0_zones,
        "yL": [plain],
        "floor": [plain],
        "ceiling": [plain],
    }
    if with_plan:
        side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
        cut = {"along_end_m": 0.4, "along_side_m": 0.4}
        document["scene"]["plan"] = {
            "front_wall": "x0", "left": side, "right": side,
            "front_left": cut, "front_right": cut, "back_left": cut, "back_right": cut,
            "corner_materials": {
                "front_left": {"material": filler},
                "front_right": {"material": filler},
                "back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 54321.0}},
                "back_right": {"material": filler},
            },
        }
    return Scheme.model_validate(document)


def test_adopt_cut_room_keeps_zones_layers_ids_and_user_corner_material() -> None:
    """(a) 切角候選採用到有門、有 03 帶貼層分區、有自選斜牆材質的方案：門挪到候選位置，03 分區與貼層與自選材質與代號都在。"""
    from aosr.gui.room_search import adopt_room
    from aosr.materials.library import builtin_entries
    from aosr.reporting.stage_one_walls import refit_walls

    user = _zoned_user_scheme(with_plan=True)
    snap = stage_one_snapshot(user, library=builtin_entries())
    target_plan = snap.scene.plan
    assert target_plan is not None
    # 候選把前角沿側牆拉到 1.5（推著門從 1.0–1.9 移到 1.5–2.4），後角留著 0.6；前右／後右同樣對稱。
    cand_plan = target_plan.model_copy(update={
        "front_left": target_plan.front_left.model_copy(update={"along_side_m": 1.5}),
        "front_right": target_plan.front_right.model_copy(update={"along_side_m": 1.5}),
        "back_left": target_plan.back_left.model_copy(update={"along_side_m": 0.6}),
        "back_right": target_plan.back_right.model_copy(update={"along_side_m": 0.6}),
        "corner_materials": None,
    })
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"plan": cand_plan})})
    cand, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))

    from aosr.physics.report_surfaces import RectangleZone

    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.surface_zones_by_wall is not None
    y0 = {zone.id: zone for zone in adopted.scene.surface_zones_by_wall["y0"] if isinstance(zone, RectangleZone)}
    cand_door = next(zone for zone in (candidate.scene.surface_zones_by_wall or {})["y0"]
                     if isinstance(zone, RectangleZone) and zone.id == "door")
    assert y0["door"].u_m == pytest.approx(cand_door.u_m)
    assert y0["door"].u_m == pytest.approx((1.5, 2.4))
    assert y0["panel_side"].u_m == pytest.approx((2.6, 4.0))
    assert y0["panel_side"].v_m == pytest.approx((0.5, 2.0))
    assert y0["panel_side"].material.kind == "mounted_on_wall"

    x0 = {zone.id: zone for zone in adopted.scene.surface_zones_by_wall["x0"] if isinstance(zone, RectangleZone)}
    assert x0["front_panel"].u_m == pytest.approx((0.8, 2.2))
    assert x0["front_panel"].material.kind == "mounted_on_wall"
    assert adopted.scene.surface_zones_by_wall["xL"][0].material.kind == "mounted_on_wall"

    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=54321.0)
    assert set(adopted.scene.plan.corner_materials) >= {"front_left", "back_left"}


def test_adopt_rectangle_room_moves_only_openings_and_keeps_other_zones() -> None:
    """(b) 長方形候選：除了挪過的門窗，每一個分區原樣；固定六面阻抗也保留原阻抗。"""
    from aosr.geometry.shoebox import Room
    from aosr.gui.room_search import adopt_room
    from aosr.materials.library import builtin_entries
    from aosr.reporting.stage_one_walls import refit_walls

    user = _zoned_user_scheme(with_plan=False)
    snap = stage_one_snapshot(user, library=builtin_entries())
    smaller = Room(5.5, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": smaller})})
    cand, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))

    from aosr.physics.report_surfaces import RectangleZone

    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.plan is None
    assert adopted.scene.room_m == smaller
    assert adopted.scene.surface_zones_by_wall is not None
    assert user.scene.surface_zones_by_wall is not None
    # x0、xL、yL 的尺寸沒變也沒有門：每一個分區完全原樣。
    assert adopted.scene.surface_zones_by_wall["x0"] == user.scene.surface_zones_by_wall["x0"]
    assert adopted.scene.surface_zones_by_wall["xL"] == user.scene.surface_zones_by_wall["xL"]
    assert adopted.scene.surface_zones_by_wall["yL"] == user.scene.surface_zones_by_wall["yL"]
    y0 = {zone.id: zone for zone in adopted.scene.surface_zones_by_wall["y0"] if isinstance(zone, RectangleZone)}
    assert y0["door"].u_m == pytest.approx((4.6, 5.5))
    assert y0["panel_side"].u_m == pytest.approx((2.6, 4.0))
    assert y0["panel_side"].v_m == pytest.approx((0.5, 2.0))
    assert y0["panel_side"].material.kind == "mounted_on_wall"

    # 固定六面阻抗的方案採用候選後，六面阻抗原樣保留。
    fixed_user = ready_project()
    fixed_room = Room(5.8, fixed_user.scene.room_m.Ly, fixed_user.scene.room_m.Lz)
    fixed_cand = fixed_user.model_copy(update={"scene": fixed_user.scene.model_copy(update={"room_m": fixed_room})})
    fixed_adopted = adopt_room(fixed_user, fixed_cand, library=builtin_entries())
    assert fixed_adopted.scene.surface_zones_by_wall is None
    assert fixed_adopted.scene.impedance_pa_s_per_m_by_wall == fixed_user.scene.impedance_pa_s_per_m_by_wall


def test_adopt_room_door_position_matches_candidate_snapshot() -> None:
    """(c) 採用回來的門位置等於候選快照裡那扇門的位置（同時變長寬與切角也對得上）。"""
    from aosr.geometry.shoebox import Room
    from aosr.gui.room_search import adopt_room
    from aosr.materials.library import builtin_entries
    from aosr.reporting.stage_one_walls import refit_walls

    user = _zoned_user_scheme(with_plan=True)
    snap = stage_one_snapshot(user, library=builtin_entries())
    assert snap.scene.plan is not None
    new_room = Room(5.6, 4.2, snap.scene.room_m.Lz)
    new_plan = snap.scene.plan.model_copy(update={
        "front_left": snap.scene.plan.front_left.model_copy(update={"along_side_m": 1.3}),
        "front_right": snap.scene.plan.front_right.model_copy(update={"along_side_m": 1.3}),
        "back_left": snap.scene.plan.back_left.model_copy(update={"along_end_m": 0.0, "along_side_m": 0.0}),
        "back_right": snap.scene.plan.back_right.model_copy(update={"along_end_m": 0.0, "along_side_m": 0.0}),
        "corner_materials": None,
    })
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": new_room, "plan": new_plan})})
    cand, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))

    from aosr.physics.report_surfaces import RectangleZone

    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.surface_zones_by_wall is not None and candidate.scene.surface_zones_by_wall is not None
    adopted_door = next(z for z in adopted.scene.surface_zones_by_wall["y0"]
                        if isinstance(z, RectangleZone) and z.id == "door")
    cand_door = next(z for z in candidate.scene.surface_zones_by_wall["y0"]
                     if isinstance(z, RectangleZone) and z.id == "door")
    assert adopted_door.u_m == cand_door.u_m
    assert adopted_door.v_m == cand_door.v_m
    # H7 #1446：使用者先挑好的後角材質即使候選沒切後角也留在方案裡（不再被 plan_corners 拿掉）。
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert user.scene.plan is not None and user.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["back_left"] == user.scene.plan.corner_materials["back_left"]
    assert adopted.scene.plan.corner_materials["back_right"] == user.scene.plan.corner_materials["back_right"]


def test_placed_carries_exact_wall_segments(tmp_path: Path) -> None:
    """審查第 4 條：placed() 回傳伺服器算好的四面直牆對應（wall_segments），長方形為 None。"""
    from aosr.gui.room_search import placed

    project = _cut_room_with_a_side_door(tmp_path)
    result = placed(project.model_dump(mode="json"))
    segments = result["wall_segments"]
    assert isinstance(segments, dict)
    assert set(segments) == {"x0", "xL", "y0", "yL"}
    # x0 前牆 0.4 角切：y 從 3.6 到 0.4（逆時針）
    assert segments["x0"] == [pytest.approx([0.0, 3.6]), pytest.approx([0.0, 0.4])]
    assert segments["y0"] == [pytest.approx([0.4, 0.0]), pytest.approx([5.6, 0.0])]
    assert placed(ready_project().model_dump(mode="json"))["wall_segments"] is None
