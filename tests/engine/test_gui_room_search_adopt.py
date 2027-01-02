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
from aosr.geometry.report_surfaces import RectangleZone
from aosr.scoring.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from aosr.reporting.validation import SchemeProblem
from aosr.search.store import SearchStore
from tests.engine._scheme_cache import shared_json
from tests.engine.test_gui_room_search import _zoned_user_scheme
from tests.engine.test_stage_one_shortlist import _finished

JOB_ID = "a" * 32


def shared_adopt_search_template(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, int]:
    """共用的唯讀搜尋模板（budget=3, top_n=1）：同一次 pytest 只造一次，平行工人共用。"""
    root = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    key = "adopt-search-template-b3-t1-v1"
    directory = root / key
    def produce() -> str:
        if directory.exists(): shutil.rmtree(directory)
        directory.mkdir(parents=True)
        with pytest.MonkeyPatch.context() as patch:
            store = _finished(directory, patch, budget=3, top_n=1)
        trial = int(json.loads((store.path / "stage_one_refine.json").read_bytes())["results"][0]["trial_number"])
        return json.dumps({"store_path": str(store.path), "trial": trial})
    payload = cast(dict[str, str | int], json.loads(shared_json(tmp_path_factory, worker_id, key, produce)))
    return Path(str(payload["store_path"])), int(payload["trial"])


@pytest.fixture(scope="module")
def adopt_template(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, int]:
    return shared_adopt_search_template(tmp_path_factory, worker_id)


def adopt_from(monkeypatch: pytest.MonkeyPatch, store: SearchStore, trial: int, candidate: Scheme) -> None:
    """採用與 3D 的來源是從帳本重建的真牆方案（#1966）；重建對不對由 test_search_stage_one_pareto.py 考，這裡換成各題自己要的
    候選，只考套用。兩個入口各自取用這一支，都要換到。"""
    search_id = store.search_id

    def adoption_scheme(opened: SearchStore, number: int) -> Scheme:
        assert (opened.search_id, number) == (search_id, trial)
        return candidate
    for module in ("aosr.search.stage_one_trial", "aosr.gui.room_search"):
        monkeypatch.setattr(f"{module}.adoption_scheme", adoption_scheme)


def _setup_real_adopt_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user: Scheme,
    candidate: Scheme,
    *,
    design: DesignSettings | None = None,
    template: tuple[Path, int] | None = None,
) -> tuple[TestClient, str, int]:
    """建立含真實 SearchStore 細算檔、方案檔與可選設計設定檔的 GUI app，走正式 /adopt 路由。"""
    data_dir = tmp_path / "data"
    schemes_dir = data_dir / "schemes"
    schemes_dir.mkdir(parents=True, exist_ok=True)
    (schemes_dir / f"{user.scheme_id}.json").write_text(user.model_dump_json(), encoding="utf-8")
    if design is not None:
        (data_dir / "designs").mkdir(parents=True, exist_ok=True)
        write_design(data_dir, design, user)

    (data_dir / "searches").mkdir(parents=True, exist_ok=True)
    if template is None:
        store = _finished(tmp_path / "work", monkeypatch, budget=3, top_n=1)
        trial = int(json.loads((store.path / "stage_one_refine.json").read_bytes())["results"][0]["trial_number"])
        shutil.move(str(store.path), str(data_dir / "searches" / store.path.name))
    else:
        template_path, trial = template
        target = data_dir / "searches" / template_path.name
        shutil.copytree(template_path, target)
        store = SearchStore.open(target)
    adopt_from(monkeypatch, store, trial, candidate)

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
    plan = snap.scene.plan or _zoned_user_scheme(with_plan=True).scene.plan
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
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
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design, template=adopt_template)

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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """門窗挪過去蓋到 03 分區：不裁切、不刪分區，走正式路由回 4xx 白話錯誤。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry
    from aosr.geometry.zone_fill import Box, fill_wall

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
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, template=adopt_template)

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert 400 <= response.status_code < 500
    assert "重疊" in response.json()["error"]


def test_adopt_route_refuses_mismatched_ids_bad_type_and_drops_optional_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """1b：方案名／工作 id 對不上、scheme 型別錯均拒（4xx 白話）；長方形帶選填 null 的圓孔板會先清理再驗（200）。"""
    user = _zoned_user_scheme(with_plan=False)
    snap = stage_one_snapshot(user, library=builtin_entries())
    smaller = Room(5.5, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": smaller})})
    cand, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    candidate = Scheme.model_validate(cand.model_dump(mode="json"))
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, template=adopt_template)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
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

    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, template=adopt_template)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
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

    # 從這間長方形方案搜出切角候選：y0 側前左與後左斜牆必須自動補上 y0 補滿區材質（1200.0）。
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, template=adopt_template)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """考卷 B（1a）：門被挪的那面牆上有兩塊相鄰同材質、各自有設計設定的 autoN → 採用後兩塊都在、代號與設定都在。"""
    user, design = _two_adjacent_custom_auto_scheme()
    candidate = _cut_candidate(user, front_side=1.5, back_side=0.6)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design, template=adopt_template)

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
    candidate = _cut_candidate(user, front_side=0.6, back_side=0.6)
    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    back_left_mat = adopted.scene.plan.corner_materials["back_left"].material
    assert back_left_mat.kind != "mounted_on_wall"
    assert back_left_mat == ConstantImpedance(kind="constant_impedance", impedance_pa_s_m=1200.0)


def test_adopt_route_refuses_door_overlapping_user_split_plain_auto_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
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
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, template=adopt_template)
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


def _longer_cut_candidate(
    user: Scheme, *, new_lx: float = 6.8, settings: DesignSettings | None = None
) -> Scheme:
    """從使用者方案產生一個變長且帶切角的真實候選（經 refit_walls 挪門）。"""
    snap = stage_one_snapshot(user, library=builtin_entries(), settings=settings)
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
    cand_mix = _longer_cut_candidate(user_mix, settings=design_mix)
    adopted = adopt_room(user_mix, cand_mix, library=builtin_entries(), settings=design_mix)
    assert adopted.scene.surface_zones_by_wall is not None
    y0_zones = [z for z in adopted.scene.surface_zones_by_wall["y0"] if isinstance(z, RectangleZone)]
    new_gaps = [z for z in y0_zones if z.id not in {"left", "auto1", "door"}]
    assert new_gaps, f"預期門往外挪後有新空隙：{y0_zones}"
    assert all(z.material == ConstantImpedance(impedance_pa_s_m=1200.0) for z in new_gaps)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)


def test_adopt_route_uses_keep_original_base_over_first_plain_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """考卷 C1（第八輪）：right（1600）排第一、left 設「保留初始材質」（1200）、側牆有門 → 正式 /adopt 採用較長切角房，
    新空隙 autoN 與斜牆材質都取 1200（跟 01／搜房型一致，不因 right 排第一存成 1600）。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    other_plain: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1600.0}
    keep_base: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}

    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "right", "u_m": [2.0, 5.0], "v_m": [0.0, 3.0], "material": other_plain},
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, 3.0], "material": keep_base},
        {"area": "rectangle", "id": "door", "u_m": [5.0, 6.0], "v_m": [0.0, 3.0], "material": door_mat},
    ]
    user = Scheme.model_validate(doc)
    design = DesignSettings(
        scheme_id=user.scheme_id,
        zones={"y0": {"left": ZoneDesign(mode="keep_original")}},
    )
    candidate = _longer_cut_candidate(user, settings=design)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design, template=adopt_template)

    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert response.status_code == 200, response.text
    adopted = response.json()
    y0_out = [zone for zone in adopted["surface_zones_by_wall"]["y0"] if zone.get("area") == "rectangle"]
    new_gaps = [zone for zone in y0_out if zone["id"] not in {"left", "right", "door"}]
    assert new_gaps, f"預期門往外挪後有新空隙 autoN：{y0_out}"
    assert all(zone["material"] == keep_base for zone in new_gaps), f"新空隙用了錯底材：{new_gaps}"
    corners = adopted["plan"]["corner_materials"]
    assert corners["back_left"]["material"] == keep_base, f"後左斜牆用了錯底材：{corners['back_left']}"
    assert corners["front_left"]["material"] == keep_base, f"前左斜牆用了錯底材：{corners['front_left']}"


def _two_material_side_wall(delta_m: float) -> tuple[Scheme, Scheme, DesignSettings]:
    """側牆依序是「保留初始材質」left（1200）、auto8（1600）、auto9（1200）、門靠尾端；候選照搜房型真的那條路做：
    快照 → 長度改 ``delta_m`` 的長方形 → refit_walls 挪門（同 _longer_cut_candidate）。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = library.fixed_surface(door_entry).model_dump(mode="json")
    low: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    high: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1600.0}
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    room = doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 1.0], "v_m": [0.0, height], "material": low},
        {"area": "rectangle", "id": "auto8", "u_m": [1.0, 3.0], "v_m": [0.0, height], "material": high},
        {"area": "rectangle", "id": "auto9", "u_m": [3.0, length - 1.0], "v_m": [0.0, height], "material": low},
        {"area": "rectangle", "id": "door", "u_m": [length - 1.0, length], "v_m": [0.0, height], "material": door_mat},
    ]
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, zones={"y0": {"left": ZoneDesign(mode="keep_original")}})
    snap = stage_one_snapshot(user, library=builtin_entries(), settings=design)
    resized = Room(length + delta_m, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": resized})})
    moved, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    return user, Scheme.model_validate(moved.model_dump(mode="json")), design


def test_adopt_keeps_zones_protected_regardless_of_the_gap_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """sol 審第八輪：補新空隙用哪個底材，不能連帶改變哪些既有分區可拆。採用較短的長方形房，門挪到會壓到 auto9
    → 照第七輪保護 auto9、白話拒絕，不准把 auto9 當空白補滿拆掉重補。"""
    user, candidate, design = _two_material_side_wall(-0.5)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design, template=adopt_template)
    before = (tmp_path / "data" / "schemes" / f"{user.scheme_id}.json").read_bytes()
    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert 400 <= response.status_code < 500, response.text
    assert "蓋到" in response.text
    assert (tmp_path / "data" / "schemes" / f"{user.scheme_id}.json").read_bytes() == before


def test_adopt_longer_room_refuses_a_wall_with_two_blank_materials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]
) -> None:
    """sol 審第八輪：同一份方案採用長 0.5 m 的房，門往後挪；側牆空白有兩種材質（auto8 是 1600、初始材質是 1200），
    重補分不清用哪一種 → 白話拒絕、方案檔一個位元都不動，不准把 auto8 的 1600 靜默改成 1200。"""
    user, candidate, design = _two_material_side_wall(0.5)
    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design, template=adopt_template)
    before = (tmp_path / "data" / "schemes" / f"{user.scheme_id}.json").read_bytes()
    response = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert 400 <= response.status_code < 500, response.text
    assert "兩種材質" in response.text
    assert (tmp_path / "data" / "schemes" / f"{user.scheme_id}.json").read_bytes() == before


def _door_material() -> dict[str, object]:
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    return cast(dict[str, object], library.fixed_surface(door_entry).model_dump(mode="json"))


def _impedance_at(zones: object, u: float, v: float) -> float | str:
    """牆上 (u, v) 那一點落在哪一區、那一區是什麼材料（固定阻抗回數字，其他回種類）。"""
    for zone in cast(list[RectangleZone], zones):
        if zone.u_m[0] < u < zone.u_m[1] and zone.v_m[0] < v < zone.v_m[1]:
            material = zone.material
            return material.impedance_pa_s_m if isinstance(material, ConstantImpedance) else material.kind
    raise AssertionError(f"({u}, {v}) 沒有分區蓋到")


@pytest.mark.parametrize("delta_l", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize("delta_h", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize("door_top", [2.0, None])
def test_adopt_two_blank_materials_never_saves_a_point_with_another_material(
    delta_l: float, delta_h: float, door_top: float | None
) -> None:
    """sol 審第八輪之後：側牆有「保留初始材質」1200 與空白補滿 1600 兩種，門挪來挪去、房間變高變矮變長變短。
    每一種都只准兩種結果：白話拒絕；或存下來的牆，原牆範圍內（扣掉新舊門）每一點的材料都跟原本那一點一樣，
    原本是門的地方補 1200（搜尋用的初始材質）。門頂 None 是落地到頂的門（sol 那個例子：房間變高，門被往上挪）。"""
    low: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    high: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1600.0}
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    room = doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    old = [
        RectangleZone.model_validate({"area": "rectangle", "id": "left", "u_m": [0.0, 1.0], "v_m": [0.0, height],
                                      "material": low}),
        RectangleZone.model_validate({"area": "rectangle", "id": "auto8", "u_m": [1.0, length - 1.0],
                                      "v_m": [0.0, height], "material": high}),
        RectangleZone.model_validate({"area": "rectangle", "id": "door", "u_m": [length - 1.0, length],
                                      "v_m": [0.0, door_top or height], "material": _door_material()}),
    ]
    if door_top is not None:
        old.append(RectangleZone.model_validate({"area": "rectangle", "id": "auto10", "u_m": [length - 1.0, length],
                                                 "v_m": [door_top, height], "material": high}))
    doc["scene"]["surface_zones_by_wall"]["y0"] = [zone.model_dump(mode="json") for zone in old]
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, zones={"y0": {"left": ZoneDesign(mode="keep_original")}})
    snap = stage_one_snapshot(user, library=builtin_entries(), settings=design)
    resized = Room(length + delta_l, snap.scene.room_m.Ly, height + delta_h)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": resized})})
    moved, short = refit_walls(projected, snap, plan_searched=False)
    if short > 0.0:
        # 到頂的門在變矮的房間放不下：搜房型本來就不會交出這一間，沒有可採用的候選。
        assert door_top is None and delta_h < 0.0
        return
    candidate = Scheme.model_validate(moved.model_dump(mode="json"))
    try:
        adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    except RoomSearchRefused:
        return
    new_door = next(zone for zone in (candidate.scene.surface_zones_by_wall or {})["y0"]
                    if isinstance(zone, RectangleZone) and zone.id == "door")
    saved = (adopted.scene.surface_zones_by_wall or {})["y0"]
    steps_u = int(round((length + delta_l) / 0.1))
    steps_v = int(round((height + delta_h) / 0.1))
    for i in range(steps_u):
        for j in range(steps_v):
            u, v = 0.05 + 0.1 * i, 0.05 + 0.1 * j
            if new_door.u_m[0] < u < new_door.u_m[1] and new_door.v_m[0] < v < new_door.v_m[1]:
                continue
            got = _impedance_at(saved, u, v)
            if u > length or v > height:
                assert got in (1200.0, 1600.0), (u, v, got)
                continue
            was = _impedance_at(old, u, v)
            assert got == (1200.0 if was == "measured_impedance" else was), (u, v, was, got)


def test_adopt_refuses_when_corner_would_save_another_material_than_the_search_used() -> None:
    """sol 審第八輪之後＋三層統一：側牆「保留初始材質」1200、門在中間、兩邊空白補滿 1600；
    (a) 統一優先序後，採用斜牆存成 1200（跟搜尋算分與 01 一致，不再存成 1600）；
    (b) 若搜尋後把保留初始材質那一塊改成 1500 再採用，仍因與算分用的 1200 不同而被白話拒絕。"""
    low: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    high: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1600.0}
    changed: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1500.0}
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    room = doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 1.0], "v_m": [0.0, height], "material": low},
        {"area": "rectangle", "id": "auto8", "u_m": [1.0, 2.5], "v_m": [0.0, height], "material": high},
        {"area": "rectangle", "id": "door", "u_m": [2.5, 3.5], "v_m": [0.0, height], "material": _door_material()},
        {"area": "rectangle", "id": "auto9", "u_m": [3.5, length], "v_m": [0.0, height], "material": high},
    ]
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, zones={"y0": {"left": ZoneDesign(mode="keep_original")}})
    candidate = _longer_cut_candidate(user, new_lx=length, settings=design)
    corners = candidate.scene.plan.corner_materials if candidate.scene.plan is not None else None
    assert corners is not None and corners["front_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)

    adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["front_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)
    assert adopted.scene.plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=1200.0)

    doc["scene"]["surface_zones_by_wall"]["y0"][0]["material"] = changed
    mutated_user = Scheme.model_validate(doc)
    with pytest.raises(RoomSearchRefused, match="斜牆"):
        adopt_room(mutated_user, candidate, library=builtin_entries(), settings=design)


def test_adopt_twice_on_a_single_blank_material_wall_never_refuses_its_own_fills() -> None:
    """sol 審第八輪找碴第 6 條：側牆只有一種空白材質（1200）、門不到頂。先採用長 0.5 m 的房（門往後挪、補出新空隙），
    再從那一份採用四角各切 0.6 的房（門挪回來）：兩次都要成功，不准把上一次自動補的區當成使用者自己切的而拒絕。"""
    from aosr.geometry.zone_fill import Box, fill_wall

    low: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    room = doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    door: dict[str, object] = {"area": "rectangle", "id": "door", "u_m": [length - 1.0, length], "v_m": [0.0, 2.0],
                               "material": _door_material()}
    filled = fill_wall("左側牆", length, height, [Box("door", (length - 1.0, length), (0.0, 2.0))], min_side_m=0.0)
    assert not filled.problems
    doc["scene"]["surface_zones_by_wall"]["y0"] = [door, *(
        {"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m), "material": low}
        for box in filled.zones if box.id in filled.filled_ids)]
    user = Scheme.model_validate(doc)

    snap = stage_one_snapshot(user, library=builtin_entries())
    longer = Room(length + 0.5, snap.scene.room_m.Ly, snap.scene.room_m.Lz)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": longer})})
    moved, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    first = adopt_room(user, Scheme.model_validate(moved.model_dump(mode="json")), library=builtin_entries())

    candidate = _longer_cut_candidate(first, new_lx=length + 0.5)
    first_door = next(zone for zone in (first.scene.surface_zones_by_wall or {})["y0"]
                      if isinstance(zone, RectangleZone) and zone.id == "door")
    cand_door = next(zone for zone in (candidate.scene.surface_zones_by_wall or {})["y0"]
                     if isinstance(zone, RectangleZone) and zone.id == "door")
    assert cand_door.u_m != first_door.u_m
    second = adopt_room(first, candidate, library=builtin_entries())
    saved = (second.scene.surface_zones_by_wall or {})["y0"]
    assert all(zone.material == ConstantImpedance(impedance_pa_s_m=1200.0)
               for zone in saved if isinstance(zone, RectangleZone) and zone.id != "door")


def _with_candidate_fills(candidate: Scheme, wall: str, update: dict[str, object]) -> Scheme:
    """把候選那一面牆的補滿區改掉，模擬「搜尋算分那一間」跟現在採用挑的不一樣。"""
    doc = candidate.model_dump(mode="json")
    for zone in doc["scene"]["surface_zones_by_wall"][wall]:
        if zone.get("area") == "rectangle" and str(zone["id"]).startswith("auto"):
            zone.update(update)
    return Scheme.model_validate(doc)


def test_adopt_refuses_new_gaps_unlike_the_walls_the_search_scored() -> None:
    """sol 最後複查第 1 條：候選那一間的側牆補滿用 7777 算分（例如搜尋之後改了 03 的設定），採用挑的初始材質卻是 1200；
    門挪出的新空隙不准存成沒算過的 1200，白話拒絕、請重新搜尋。"""
    user = _zoned_user_scheme(with_plan=False)
    candidate = _with_candidate_fills(_longer_cut_candidate(user), "y0",
                                      {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 7777.0}})
    with pytest.raises(RoomSearchRefused, match="重新搜尋"):
        adopt_room(user, candidate, library=builtin_entries())


@pytest.mark.parametrize("new_lx", [6.8, 6.0])
def test_adopt_compares_scattering_by_value_not_by_its_source_text(new_lx: float) -> None:
    """sol 最後複查第 2 條：側牆只有一種空白底材，03 貼層背後的原牆跟它同阻抗、同散射數值，只有散射的出處文字不同；
    搜尋的斜牆帶貼層背後那一筆、採用從空白區補。算的是同一面牆，不准因為出處文字不同就拒絕。房長 6.0 時後角把門推開、
    走重補那條路（sol 第二次最後複查）。"""
    from aosr.materials.scattering import MaterialScattering

    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    for zone in doc["scene"]["surface_zones_by_wall"]["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {"value": 0.1, "source": "甲"}
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, zones={"y0": {"panel_side": ZoneDesign(
        mode="keep_original", mounted_wall_scattering=MaterialScattering(value=0.1, source="丙"))}})
    candidate = _longer_cut_candidate(user, new_lx=new_lx, settings=design)
    plan = candidate.scene.plan
    assert plan is not None and plan.corner_materials is not None
    scored = plan.corner_materials["front_left"].scattering
    assert scored is not None and scored.source == "丙"
    adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None


def _rectangle_candidate(user: Scheme, room: Room) -> Scheme:
    snap = stage_one_snapshot(user, library=builtin_entries())
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"room_m": room})})
    moved, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    return Scheme.model_validate(moved.model_dump(mode="json"))


def test_adopt_taller_room_keeps_a_03_layer_that_grows_with_the_wall() -> None:
    """sol 第二次最後複查：房間加高、門不動，貼到天花板的 03 貼層照 01 調整尺寸跟著加高；那不是採用補出的空白，
    不准拿去跟搜尋的空白底材比而拒絕。"""
    from aosr.geometry.zone_fill import Box, fill_wall
    from tests.engine.test_gui_room_search import _mounted_layer

    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    room = doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    filler: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    fixed = {"door": ((4.8, 5.7), (0.0, 2.1), _door_material()), "panel": ((2.6, 4.0), (0.5, height), _mounted_layer(filler))}
    filled = fill_wall("y0", length, height, [Box(key, u, v) for key, (u, v, _m) in fixed.items()], min_side_m=0.0)
    assert not filled.problems
    doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
         "material": fixed[box.id][2] if box.id in fixed else filler} for box in filled.zones]
    user = Scheme.model_validate(doc)
    candidate = _rectangle_candidate(user, Room(length, user.scene.room_m.Ly, height + 0.5))
    adopted = adopt_room(user, candidate, library=builtin_entries())
    panel = next(zone for zone in (adopted.scene.surface_zones_by_wall or {})["y0"]
                 if isinstance(zone, RectangleZone) and zone.id == "panel")
    assert panel.material.kind == "mounted_on_wall"


def test_adopt_refuses_new_gaps_unlike_a_candidate_scored_with_six_fixed_impedances() -> None:
    """sol 第二次最後複查：候選用六面固定阻抗格式（舊的搜尋，每面 7777 算分），採用補出的新空隙是 1200 → 白話拒絕，
    不能因為候選沒有分區就跳過比對。"""
    user = _zoned_user_scheme(with_plan=False)
    candidate = _rectangle_candidate(user, Room(6.8, user.scene.room_m.Ly, user.scene.room_m.Lz))
    doc = candidate.model_dump(mode="json")
    doc["scene"].pop("surface_zones_by_wall")
    doc["scene"]["impedance_pa_s_per_m_by_wall"] = {wall: 7777.0 for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}
    with pytest.raises(RoomSearchRefused, match="重新搜尋"):
        adopt_room(user, Scheme.model_validate(doc), library=builtin_entries())


@pytest.mark.parametrize("new_lx", [6.8, 6.0])
def test_adopt_treats_a_missing_scattering_as_the_default_value(new_lx: float) -> None:
    """sol 第三次最後複查：側牆空白明填散射 0.1，03 貼層背後的原牆沒填（引擎用預設 0.1）；算起來一樣，
    門挪或不挪都不准因為「一個有填、一個沒填」就拒絕。"""
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    for zone in doc["scene"]["surface_zones_by_wall"]["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {"value": 0.1, "source": "甲"}
    user = Scheme.model_validate(doc)
    candidate = _longer_cut_candidate(user, new_lx=new_lx)
    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None


def test_adopt_shorter_wall_never_checks_blank_fills_that_only_shrank() -> None:
    """sol 第三次最後複查：門窗原地、房間變矮，一般空白只被裁短、沒有多出任何面積；就算候選算分用的空白是別的材料，
    也不是採用新補的，不准拿去比而拒絕。"""
    user = _zoned_user_scheme(with_plan=False)
    candidate = _rectangle_candidate(user, Room(user.scene.room_m.Lx, user.scene.room_m.Ly, user.scene.room_m.Lz - 0.2))
    candidate = _with_candidate_fills(candidate, "y0",
                                      {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 7777.0}})
    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.room_m.Lz == pytest.approx(user.scene.room_m.Lz - 0.2)


def test_stage_one_snapshot_accepts_uncut_corner_material() -> None:
    """H7 搜房型：方案沒切的角帶使用者挑的材料（全零平面或只切前角卻預選後角），stage_one_snapshot 建得起來且保留挑選。"""
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    pick = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 54321.0}}
    doc = _zoned_user_scheme(with_plan=False).model_dump(mode="json")
    doc["scene"]["plan"] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": zero, "front_right": zero, "back_left": zero, "back_right": zero,
        "corner_materials": {"front_left": pick},
    }
    snap = stage_one_snapshot(Scheme.model_validate(doc), library=builtin_entries())
    assert snap.scene.plan is not None and snap.scene.plan.corner_materials is not None
    assert snap.scene.plan.corner_materials["front_left"].material == ConstantImpedance(impedance_pa_s_m=54321.0)


def test_adopt_rectangular_candidate_preserves_user_corner_materials() -> None:
    """H7 搜房型：採用沒切角的長方形候選（candidate.scene.plan is None）時，使用者挑好的斜牆材料改存成全零平面＋corner_materials。"""
    from aosr.gui.room_search import adopt_placed

    user = _zoned_user_scheme(with_plan=True)
    assert user.scene.plan is not None and user.scene.plan.corner_materials is not None
    rect_user = _zoned_user_scheme(with_plan=False)
    candidate = _rectangle_candidate(rect_user, Room(5.6, rect_user.scene.room_m.Ly, rect_user.scene.room_m.Lz))
    assert candidate.scene.plan is None

    adopted = adopt_room(user, candidate, library=builtin_entries())
    plan = adopted.scene.plan
    assert plan is not None
    assert plan.front_wall == user.scene.plan.front_wall
    assert (plan.left.front_inset_m, plan.left.back_inset_m, plan.right.front_inset_m, plan.right.back_inset_m) == (0.0,) * 4
    assert all((getattr(plan, name).along_end_m, getattr(plan, name).along_side_m) == (0.0, 0.0)
               for name in ("front_left", "front_right", "back_left", "back_right"))
    assert plan.corner_materials == user.scene.plan.corner_materials

    placed = adopt_placed(user, candidate, library=builtin_entries())
    assert placed["plan"] == plan.model_dump(mode="json")
