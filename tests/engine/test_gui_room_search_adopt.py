"""採用候選房正式路由與平面中文牆名考卷（從 test_gui_room_search.py 拆出，守 1000 行上限）。"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.geometry.shoebox import Room
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.problem_text import plain_problems
from aosr.gui.room_search import RoomSearchRefused, adopt_room, stage_one_snapshot
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import builtin_entries
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from aosr.reporting.validation import SchemeProblem
from tests.engine.test_gui_room_search import _zoned_user_scheme
from tests.engine.test_stage_one_shortlist import _finished

JOB_ID = "a" * 32


def _setup_real_adopt_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user: Scheme,
    candidate: Scheme,
    *,
    design: DesignSettings | None = None,
) -> tuple[TestClient, str, int]:
    """建立含真實 SearchStore 細算檔、方案檔與可選設計設定檔的 GUI app，走正式 /adopt 路由。"""
    data_dir = tmp_path / "data"
    schemes_dir = data_dir / "schemes"
    schemes_dir.mkdir(parents=True, exist_ok=True)
    (schemes_dir / f"{user.scheme_id}.json").write_text(user.model_dump_json(), encoding="utf-8")
    if design is not None:
        (data_dir / "designs").mkdir(parents=True, exist_ok=True)
        write_design(data_dir, design, user)

    from aosr.config.frequency_axis import LowFrequencyAxis
    from aosr.reporting.stage_one_walls import OWN_WALLS_TEXT
    from aosr.search.store import refine_scheme_id

    store = _finished(tmp_path / "work", monkeypatch, budget=3, top_n=1)
    refine_raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
    trial = int(refine_raw["results"][0]["trial_number"])
    # 讓候選檔與細算結果檔用完全一致的方案（同 refine_run._job 的驗法）
    cand_scheme_path = store.scheme_path_for(store.candidate_path(trial))
    cand_scheme_path.write_text(candidate.model_dump_json(), encoding="utf-8")
    refined_scheme = Scheme.model_validate(candidate.model_dump(mode="json") | {
        "scene": candidate.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION}).model_dump(mode="json"),
        "scheme_id": refine_scheme_id(store.search_id, trial),
    })
    refine_path = store.refine_result_path(trial)
    result_doc = json.loads(refine_path.read_bytes())
    result_doc["scheme"] = refined_scheme.model_dump(mode="json")
    result_doc["wall_assumption_text"] = OWN_WALLS_TEXT
    refine_path.write_text(json.dumps(result_doc), encoding="utf-8")
    # 改過候選 scheme 後清掉 comparison_identity 讓 stage_one_shortlist 讀得到此細算結果
    refine_raw["comparison_identity"] = None
    (store.path / "stage_one_refine.json").write_text(json.dumps(refine_raw), encoding="utf-8")

    target = data_dir / "searches" / store.path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(store.path), str(target))

    job_dir = data_dir / "search-jobs" / JOB_ID
    (job_dir / "steps").mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps({
        "schema_version": "aosr.gui.search_job.v1",
        "job_id": JOB_ID,
        "scheme_id": user.scheme_id,
        "created_at": time.time(),
        "stage_one": True,
        "steps": [],
    }), encoding="utf-8")
    (job_dir / "search.id").write_text(store.path.name + "\n", encoding="utf-8")
    return TestClient(create_app(GuiSettings(engine_commit="c" * 40, data_dir=data_dir)), base_url="http://localhost"), JOB_ID, trial


def _cut_candidate(user: Scheme, *, front_side: float = 1.5, back_side: float = 0.6) -> Scheme:
    """從使用者方案的第一階段快照產生一個真實經 refit_walls 算出的切角候選。"""
    snap = stage_one_snapshot(user, library=builtin_entries())
    plan = snap.scene.plan
    assert plan is not None
    cand_plan = plan.model_copy(update={
        "front_left": plan.front_left.model_copy(update={"along_side_m": front_side}),
        "front_right": plan.front_right.model_copy(update={"along_side_m": front_side}),
        "back_left": plan.back_left.model_copy(update={"along_side_m": back_side}),
        "back_right": plan.back_right.model_copy(update={"along_side_m": back_side}),
        "corner_materials": None,
    })
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"plan": cand_plan})})
    cand, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    return Scheme.model_validate(cand.model_dump(mode="json"))


def test_adopt_route_preserves_zones_layers_custom_auto_and_corner_material(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """正式採用路由：有門、03 帶貼層分區、有自訂准用清單與深度的 autoN、自選斜牆材質 → 全部保留，門落在候選 u_m。"""
    base_user = _zoned_user_scheme(with_plan=True)
    user_doc = base_user.model_dump(mode="json")
    # 找右邊 4.0–6.0 那一塊補滿區，改叫 auto9（仍符合 autoN），並給它自訂准用清單與深度上限。
    y0_list = cast(list[dict[str, object]], user_doc["scene"]["surface_zones_by_wall"]["y0"])
    target_auto = next(z for z in y0_list if str(z.get("id", "")).startswith("auto") and cast(list[float], z["u_m"])[0] >= 3.9)
    target_auto["id"] = "auto9"
    user = Scheme.model_validate(user_doc)
    assert user.scene.surface_zones_by_wall is not None
    custom_auto = next(z for z in user.scene.surface_zones_by_wall["y0"]
                       if isinstance(z, RectangleZone) and z.id == "auto9")
    design = DesignSettings(
        scheme_id=user.scheme_id,
        zones={"y0": {custom_auto.id: ZoneDesign(mode="search", allowed=("por_50",), max_depth_m=0.12)}},
    )
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design)

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert response.status_code == 200, response.text
    adopted = response.json()
    y0_out = {zone["id"]: zone for zone in adopted["surface_zones_by_wall"]["y0"] if zone.get("area") == "rectangle"}
    cand_door = next(z for z in (candidate.scene.surface_zones_by_wall or {})["y0"]
                     if isinstance(z, RectangleZone) and z.id == "door")
    assert y0_out["door"]["u_m"] == pytest.approx(list(cand_door.u_m))
    assert y0_out["panel_side"]["u_m"] == pytest.approx([2.6, 4.0])
    assert y0_out["panel_side"]["v_m"] == pytest.approx([0.5, 2.0])
    assert y0_out["panel_side"]["material"]["kind"] == "mounted_on_wall"
    # 有自訂准用清單與深度的 autoN：代號與座標原樣留著，不被重編或刪掉。
    assert custom_auto.id in y0_out
    assert y0_out[custom_auto.id]["u_m"] == pytest.approx(list(custom_auto.u_m))
    assert y0_out[custom_auto.id]["v_m"] == pytest.approx(list(custom_auto.v_m))
    # 使用者自選斜牆材質仍在（後左角仍切到）。
    assert adopted["plan"]["corner_materials"]["back_left"]["material"] == {
        "kind": "constant_impedance", "impedance_pa_s_m": 54321.0
    }


def test_adopt_route_refuses_door_overlapping_03_zone_without_deleting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """門窗挪過去蓋到 03 分區：不裁切、不刪分區，走正式路由回 4xx 白話錯誤。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry
    from aosr.physics.zone_fill import Box, fill_wall

    base = _zoned_user_scheme(with_plan=True)
    doc = base.model_dump(mode="json")
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    mounted: dict[str, object] = {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.04, "flow_resistivity_pa_s_m2": 17000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": filler,
    }
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    # 03 分區緊貼門右側 (2.0–3.0)；切角把門推到 1.5–2.4 會跟 panel_side 重疊。
    placed = [Box("door", (1.0, 1.9), (0.0, 2.1)), Box("panel_side", (2.0, 3.0), (0.5, 2.0))]
    filled = fill_wall("y0", 6.0, 3.0, placed, min_side_m=0.0)
    assert not filled.problems
    mats = {"door": door_mat, "panel_side": mounted}
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
         "material": mats.get(box.id, filler)}
        for box in filled.zones
    ]
    user = Scheme.model_validate(doc)
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate)

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert 400 <= response.status_code < 500
    assert "重疊" in response.json()["error"]


def test_adopt_route_refuses_mismatched_ids_bad_type_and_drops_optional_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1b：方案名／工作 id 對不上、scheme 型別錯均拒（4xx 白話）；長方形帶選填 null 的圓孔板會先清理再驗（200）。"""
    user = _zoned_user_scheme(with_plan=False)
    snap = stage_one_snapshot(user, library=builtin_entries())
    smaller = Room(5.5, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": smaller})})
    cand, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate)
    doc = user.model_dump(mode="json")

    # (a) 工作 id 對不上
    r1 = client.post(f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
                     json={"scheme_id": user.scheme_id, "job_id": "b" * 32, "scheme": doc})
    assert 400 <= r1.status_code < 500
    assert r1.json().get("error")

    # (b) scheme_id 對不上
    r2 = client.post(f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
                     json={"scheme_id": "other-room", "job_id": job_id, "scheme": doc})
    assert 400 <= r2.status_code < 500
    assert r2.json().get("error")

    # (c) scheme 裡面的 scheme_id 跟工作不同
    other_doc = copy.deepcopy(doc)
    other_doc["scheme_id"] = "other-room"
    r3 = client.post(f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
                     json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": other_doc})
    assert 400 <= r3.status_code < 500
    assert r3.json().get("error")

    # (d) scheme 型別錯誤（不准退回讀磁碟）
    r4 = client.post(f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
                     json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": "not-a-dict"})
    assert 400 <= r4.status_code < 500
    assert r4.json().get("error")

    # (e) 長方形表單帶選填 null（圓孔板非長方格的 hole_spacing_2_m: None）：先跑 drop_optional_nulls，應該 200 過。
    perf_doc = copy.deepcopy(doc)
    perf_layer: dict[str, object] = {
        "kind": "perforated", "thickness_m": 0.012,
        "hole_diameter_m": 0.008, "hole_spacing_m": 0.02, "hole_pattern": "square",
        "hole_spacing_2_m": None,
        "backing_fabric_surface_mass_kg_m2": None,
        "backing_fabric_flow_resistance_pa_s_m": None,
    }
    air_layer: dict[str, object] = {"kind": "air", "thickness_m": 0.05}
    perf_doc["scene"]["surface_zones_by_wall"]["yL"] = [{
        "area": "whole_wall",
        "material": {"kind": "assembly", "backing": "rigid", "layers": [perf_layer, air_layer]},
    }]
    r5 = client.post(f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
                     json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": perf_doc})
    assert r5.status_code == 200, r5.text


def test_adopt_corner_materials_no_wall_base_fallback_when_fills_inconsistent() -> None:
    """1c：側牆補滿區材質不一致時不走 _wall_base 後備，斜牆材質只照 plan_corners，不一致由驗證報。"""
    user = _zoned_user_scheme(with_plan=False)
    doc = user.model_dump(mode="json")
    # 故意把 y0 上兩塊 autoN 補滿區改成不同固定阻抗，讓 plan_corners._base 拒補。
    y0_list = cast(list[dict[str, object]], doc["scene"]["surface_zones_by_wall"]["y0"])
    auto_zones = [z for z in y0_list if str(z.get("id", "")).startswith("auto")]
    assert len(auto_zones) >= 2
    auto_zones[1]["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 2222.0}
    inconsistent_user = Scheme.model_validate(doc)

    # 切角候選切到前左與後左（y0 側），沒有給 corner_materials。
    cut_user = _zoned_user_scheme(with_plan=True)
    candidate = _cut_candidate(cut_user, front_side=0.6, back_side=0.6)
    with pytest.raises(RoomSearchRefused, match="斜牆要自己給材質"):
        adopt_room(inconsistent_user, candidate, library=builtin_entries())


def test_plan_shortfall_and_corner_messages_use_chinese_wall_names(tmp_path: Path) -> None:
    """平面牆短於與斜牆角名訊息都要用中文牆名，不印英文 front／back／left／right／front_left。"""
    user = _zoned_user_scheme(with_plan=True)
    doc = user.model_dump(mode="json")
    # 4.0 m 寬的前牆兩端各切 1.9 m → 前牆剩 0.200 m（短於 0.5 m）。
    doc["scene"]["plan"]["front_left"] = {"along_end_m": 1.9, "along_side_m": 0.6}
    doc["scene"]["plan"]["front_right"] = {"along_end_m": 1.9, "along_side_m": 0.6}
    client = TestClient(create_app(GuiSettings(engine_commit="c" * 40, data_dir=tmp_path)), base_url="http://localhost")
    reply = client.post("/api/plan", json=doc)
    assert reply.status_code == 422
    texts = [str(item["text"]) for item in reply.json()["problems"]]
    joined = "\n".join(texts)
    assert "前牆 剩 0.200 m" in joined, texts
    assert "front 剩" not in joined, texts

    # 四面直牆與四個斜牆角名翻譯完整性
    problems = (
        SchemeProblem("scene", "房間平面有牆短於 0.5 m：front 剩 0.200 m、back 剩 0.100 m、left 剩 0.300 m、right 剩 0.400 m"),
        SchemeProblem("scene", "這幾個角沒有切（或斜牆短於 0.5 m 當沒切），不能給斜牆材質：front_left、back_right"),
        SchemeProblem("scene", "側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：front_right、back_left"),
    )
    rows = plain_problems(problems, doc)
    msgs = [str(row["message"]) for row in rows]
    assert msgs[0] == "房間平面有牆短於 0.5 m：前牆 剩 0.200 m、後牆 剩 0.100 m、左側牆 剩 0.300 m、右側牆 剩 0.400 m"
    assert "前左角斜牆" in msgs[1] and "後右角斜牆" in msgs[1] and "front_left" not in msgs[1]
    assert "前右角斜牆" in msgs[2] and "後左角斜牆" in msgs[2] and "back_left" not in msgs[2]


def test_adopt_room_longer_keeps_untouched_wall_byte_identical_and_never_merges_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 ①（1a）：房間變長、沒門窗也沒挪的牆：長度沒變者逐位元一樣，長度變者不合併 autoN 分區。"""
    base = _zoned_user_scheme(with_plan=False)
    doc = base.model_dump(mode="json")
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    # xL（尺寸 4.0×3.0，房間變長 Lx 6.0→6.8 時尺寸沒變）：兩塊一般 autoN，沒門窗也沒挪。
    doc["scene"]["surface_zones_by_wall"]["xL"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto2", "u_m": [2.0, 4.0], "v_m": [0.0, 3.0], "material": filler},
    ]
    # yL（尺寸 6.0×3.0 → 6.8×3.0）與 floor（6.0×4.0 → 6.8×4.0）：全是一般 autoN、沒有門窗。
    doc["scene"]["surface_zones_by_wall"]["yL"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 3.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto2", "u_m": [3.0, 6.0], "v_m": [0.0, 3.0], "material": filler},
    ]
    doc["scene"]["surface_zones_by_wall"]["floor"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 3.0], "v_m": [0.0, 4.0], "material": filler},
        {"area": "rectangle", "id": "auto2", "u_m": [3.0, 6.0], "v_m": [0.0, 4.0], "material": filler},
    ]
    user = Scheme.model_validate(doc)
    orig_doc = user.model_dump(mode="json")

    snap = stage_one_snapshot(user, library=builtin_entries())
    longer = Room(6.8, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": longer})})
    cand, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))

    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate)
    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": orig_doc},
    )
    assert response.status_code == 200, response.text
    adopted = response.json()
    zones_out = adopted["surface_zones_by_wall"]

    # 長度沒變、門窗也沒挪的 xL：採用前後逐位元一樣（byte-identical）。
    assert json.dumps(zones_out["xL"], sort_keys=True) == json.dumps(
        orig_doc["scene"]["surface_zones_by_wall"]["xL"], sort_keys=True
    )
    # 長度變長、沒門窗也沒挪的 yL 與 floor：絕不把 auto1／auto2 合併成整面一區或單一 auto1。
    for wall in ("yL", "floor"):
        wall_zones = zones_out[wall]
        assert [z["area"] for z in wall_zones] == ["rectangle", "rectangle"], f"{wall} 的 autoN 被合併：{wall_zones}"
        assert [z["id"] for z in wall_zones] == ["auto1", "auto2"], f"{wall} 的 autoN 代號變了：{wall_zones}"
        assert wall_zones[0]["u_m"] == pytest.approx([0.0, 3.0])
        assert wall_zones[1]["u_m"] == pytest.approx([3.0, 6.8])


def test_adopt_route_from_rectangle_with_auto1_door_fills_corner_materials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 ②（1a／1c）：原門代號叫 auto1，從長方形採用新切角候選 → 照材料種類認門、斜牆材質補上、路由回 200。"""
    base = _zoned_user_scheme(with_plan=False)
    doc = base.model_dump(mode="json")
    y0_list = cast(list[dict[str, object]], doc["scene"]["surface_zones_by_wall"]["y0"])
    # 把原本的門改名成 auto1，其餘原本叫 auto1 的補滿區往後讓位成 auto9。
    for zone in y0_list:
        if zone["id"] == "auto1":
            zone["id"] = "auto9"
    for zone in y0_list:
        if zone["id"] == "door":
            zone["id"] = "auto1"
    user = Scheme.model_validate(doc)

    # 從切角候選套到這間長方形方案：y0 側前左與後左斜牆必須自動補上 y0 補滿區材質（1200.0）。
    cut_seed = _zoned_user_scheme(with_plan=True)
    candidate = _cut_candidate(cut_seed, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate)
    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert response.status_code == 200, response.text
    adopted = response.json()
    corners = adopted["plan"]["corner_materials"]
    expected_base = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    assert corners["front_left"]["material"] == expected_base
    assert corners["back_left"]["material"] == expected_base
    y0_out = {z["id"]: z for z in adopted["surface_zones_by_wall"]["y0"] if z.get("area") == "rectangle"}
    assert "auto1" in y0_out
    # 長方形方案原門在 [4.8, 5.7]，受後角 0.6 m（直牆到 5.4）往前推成 [4.5, 5.4]。
    assert y0_out["auto1"]["u_m"] == pytest.approx([4.5, 5.4])
    assert y0_out["panel_side"]["material"]["kind"] == "mounted_on_wall"


def _two_adjacent_custom_auto_scheme() -> tuple[Scheme, DesignSettings]:
    """建立含門與兩塊相鄰同材質、各自有設計設定的 autoN 分區方案（y0: 6.0×3.0）。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    base = _zoned_user_scheme(with_plan=True)
    doc = base.model_dump(mode="json")
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [1.0, 1.9], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 1.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto2", "u_m": [1.0, 1.9], "v_m": [2.1, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto3", "u_m": [1.9, 3.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto7", "u_m": [3.0, 4.5], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto8", "u_m": [4.5, 6.0], "v_m": [0.0, 3.0], "material": filler},
    ]
    user = Scheme.model_validate(doc)
    design = DesignSettings(
        scheme_id=user.scheme_id,
        zones={"y0": {
            "auto7": ZoneDesign(mode="search"),
            "auto8": ZoneDesign(mode="keep_original"),
        }},
    )
    return user, design


def test_adopt_keeps_adjacent_same_material_auto_zones_with_settings_when_door_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 B（1a）：門被挪的那面牆上有兩塊相鄰同材質、各自有設計設定的 autoN → 採用後兩塊都在、代號與設定都在。"""
    user, design = _two_adjacent_custom_auto_scheme()
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design)

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert response.status_code == 200, response.text
    adopted = response.json()
    y0_out = {zone["id"]: zone for zone in adopted["surface_zones_by_wall"]["y0"] if zone.get("area") == "rectangle"}
    assert y0_out["door"]["u_m"] == pytest.approx([1.5, 2.4])
    assert "auto7" in y0_out and "auto8" in y0_out, f"相鄰有設定的 autoN 被合併或重編：{sorted(y0_out)}"
    assert y0_out["auto7"]["u_m"] == pytest.approx([3.0, 4.5])
    assert y0_out["auto7"]["v_m"] == pytest.approx([0.0, 3.0])
    assert y0_out["auto8"]["u_m"] == pytest.approx([4.5, 6.0])
    assert y0_out["auto8"]["v_m"] == pytest.approx([0.0, 3.0])
    # 設計設定的代號與內容都仍對應得到採用後的兩塊分區。
    assert set(design.zones["y0"]).issubset(y0_out)
    assert design.zones["y0"]["auto7"].mode == "search"
    assert design.zones["y0"]["auto8"].mode == "keep_original"


def test_adopt_corner_never_takes_mounted_auto1_when_base_zones_named_left_right() -> None:
    """考卷 C（採用路）：底牆格叫 left／right、唯一 auto1 是 03 貼層區 → 採用補出的斜牆材質是底牆，不是貼層。"""
    base = _zoned_user_scheme(with_plan=False)
    doc = base.model_dump(mode="json")
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    mounted: dict[str, object] = {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.04, "flow_resistivity_pa_s_m2": 17000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": filler,
    }
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 4.0], "v_m": [0.0, 3.0], "material": mounted},
        {"area": "rectangle", "id": "right", "u_m": [4.0, 6.0], "v_m": [0.0, 3.0], "material": filler},
    ]
    user = Scheme.model_validate(doc)
    cut_seed = _zoned_user_scheme(with_plan=True)
    candidate = _cut_candidate(cut_seed, front_side=0.6, back_side=0.6)
    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    back_left_mat = adopted.scene.plan.corner_materials["back_left"].material
    assert back_left_mat.kind != "mounted_on_wall"
    assert back_left_mat == ConstantImpedance(kind="constant_impedance", impedance_pa_s_m=1200.0)


def test_adopt_route_refuses_door_overlapping_user_split_plain_auto_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 B：門將被挪到的位置有使用者自己切開的 autoN（無設定、同材質切成兩塊）→ /adopt 白話拒絕、中文牆名、原檔未改。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    base = _zoned_user_scheme(with_plan=True)
    doc = base.model_dump(mode="json")
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    # 原空白區 [1.9, 6.0] 被使用者在 2.15 m 切開成兩塊同材質、無設定的 auto3／auto4；門挪到 [1.5, 2.4] 會蓋到它們。
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [1.0, 1.9], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 1.0], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto2", "u_m": [1.0, 1.9], "v_m": [2.1, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto3", "u_m": [1.9, 2.15], "v_m": [0.0, 3.0], "material": filler},
        {"area": "rectangle", "id": "auto4", "u_m": [2.15, 6.0], "v_m": [0.0, 3.0], "material": filler},
    ]
    user = Scheme.model_validate(doc)
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate)
    scheme_path = tmp_path / "data" / "schemes" / f"{user.scheme_id}.json"
    before_bytes = scheme_path.read_bytes()

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert 400 <= response.status_code < 500, response.text
    error_text = str(response.json()["error"])
    assert "左牆" in error_text and "y0" not in error_text and "left" not in error_text, error_text
    assert "切開" in error_text, error_text
    assert scheme_path.read_bytes() == before_bytes


def _longer_cut_candidate(user: Scheme, *, new_lx: float = 6.8) -> Scheme:
    """從使用者方案產生一個變長且帶切角的真實候選（經 refit_walls 挪門）。"""
    snap = stage_one_snapshot(user, library=builtin_entries())
    cut_seed = _zoned_user_scheme(with_plan=True)
    seed_plan = cut_seed.scene.plan
    assert seed_plan is not None
    cand_plan = seed_plan.model_copy(update={
        "front_left": seed_plan.front_left.model_copy(update={"along_side_m": 0.6}),
        "front_right": seed_plan.front_right.model_copy(update={"along_side_m": 0.6}),
        "back_left": seed_plan.back_left.model_copy(update={"along_side_m": 0.6}),
        "back_right": seed_plan.back_right.model_copy(update={"along_side_m": 0.6}),
        "corner_materials": None,
    })
    longer = Room(new_lx, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": longer, "plan": cand_plan})})
    cand, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    return Scheme.model_validate(cand.model_dump(mode="json"))


def test_adopt_longer_room_never_copies_03_replaced_impedance_into_gaps_or_corners() -> None:
    """考卷 C1：側牆只有門＋03 指定固定阻抗區 → 採用較長房間絕不把該阻抗補進新空隙或斜牆；沒一般底材就拒絕。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    replaced_imp: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 7777.0}
    plain_base: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}

    # (a) 側牆只有門＋一塊 03 指定固定阻抗（帶 replaced_entry），完全沒有一般底材 → 採用較長切角房必拒，不拿 7777 補空隙或斜牆。
    doc_only = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    doc_only["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 5.0], "v_m": [0.0, 3.0], "material": replaced_imp},
        {"area": "rectangle", "id": "door", "u_m": [5.0, 6.0], "v_m": [0.0, 3.0], "material": door_mat},
    ]
    user_only = Scheme.model_validate(doc_only)
    design_only = DesignSettings(
        scheme_id=user_only.scheme_id,
        zones={"y0": {"auto1": ZoneDesign(mode="fixed", replaced_entry="concrete_100")}},
    )
    cand_only = _longer_cut_candidate(user_only)
    with pytest.raises(RoomSearchRefused):
        adopt_room(user_only, cand_only, library=builtin_entries(), settings=design_only)

    # (b) 側牆有一般底材（left）＋一塊 03 取代原牆的區（auto1，search＋replaced_entry）＋門 → 新空隙與斜牆皆取一般底材 1200，不是 7777。
    doc_mix = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    doc_mix["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, 3.0], "material": plain_base},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 5.0], "v_m": [0.0, 3.0], "material": replaced_imp},
        {"area": "rectangle", "id": "door", "u_m": [5.0, 6.0], "v_m": [0.0, 3.0], "material": door_mat},
    ]
    user_mix = Scheme.model_validate(doc_mix)
    design_mix = DesignSettings(
        scheme_id=user_mix.scheme_id,
        zones={"y0": {"auto1": ZoneDesign(mode="search", replaced_entry="concrete_100")}},
    )
    cand_mix = _longer_cut_candidate(user_mix)
    adopted = adopt_room(user_mix, cand_mix, library=builtin_entries(), settings=design_mix)
    assert adopted.scene.surface_zones_by_wall is not None
    y0_zones = [z for z in adopted.scene.surface_zones_by_wall["y0"] if isinstance(z, RectangleZone)]
    new_gaps = [z for z in y0_zones if z.id not in {"left", "auto1", "door"}]
    assert new_gaps, f"預期門往外挪後有新空隙：{y0_zones}"
    assert all(z.material == ConstantImpedance(impedance_pa_s_m=1200.0) for z in new_gaps)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)
