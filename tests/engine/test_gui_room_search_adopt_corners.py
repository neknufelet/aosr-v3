"""採用候選房斜牆挑選與核對考卷（H7 第五輪，獨立成檔守 1000 行上限）。"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from pydantic import TypeAdapter

from aosr.geometry.shoebox import Room
from aosr.gui.material_editor import user_library_path
from aosr.gui.room_search import RoomSearchRefused, adopt_room, stage_one_snapshot
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.materials import library
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import FixedEntry, LibraryEntry, builtin_entries, dump_user_library
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from tests.engine._input_page_steps import no_autosave, press_save, wait_settled
from tests.engine._input_step import in_step
from tests.engine.test_gui_archive import _bundle
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_input_room_section_browser import _opened
from tests.engine.test_gui_room_search import _zoned_user_scheme
from tests.engine.test_gui_room_search_adopt import JOB_ID, _cut_candidate, _setup_real_adopt_app
from tests.engine.test_stage_one_shortlist import _finished

Doc = dict[str, object]
SIDE_4000: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
PICK_9500: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 9500.0}
PICK_9500_ID = "slanted_pick_9500_test"
PICK_9500_LABEL = "手選斜牆 9500（考卷）"


def _front_cut_user_4000(scheme_id: str = "adopt-front-cut") -> Scheme:
    """左側牆有門＋底材 4000、切前角（0.8 m）的方案；前左斜牆自動補成 4000。"""
    doc = cast(Doc, _zoned_user_scheme(with_plan=False).model_dump(mode="json"))
    doc["scheme_id"] = scheme_id
    scene = cast(Doc, doc["scene"])
    room = cast(dict[str, float], scene["room_m"])
    length, height = float(room["Lx"]), float(room["Lz"])
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door = cast(Doc, library.fixed_surface(door_entry).model_dump(mode="json"))
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": dict(SIDE_4000)}]
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": door},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": dict(SIDE_4000)},
        {"area": "rectangle", "id": "auto2", "u_m": [3.0, length], "v_m": [0.0, height], "material": dict(SIDE_4000)},
        {"area": "rectangle", "id": "auto3", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": dict(SIDE_4000)},
    ]
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    scene["plan"] = {
        "front_wall": "x0", "left": dict(side), "right": dict(side),
        "front_left": {"along_end_m": 0.8, "along_side_m": 0.8},
        "front_right": {"along_end_m": 0.8, "along_side_m": 0.8},
        "back_left": dict(zero), "back_right": dict(zero),
        "corner_materials": {"front_left": {"material": dict(SIDE_4000)}},
    }
    return Scheme.model_validate(doc)


def _write_pick_9500_library(data_dir: Path) -> None:
    raw = [{
        "id": PICK_9500_ID, "label": PICK_9500_LABEL, "provenance": "literature",
        "source": "考卷自編", "links": [], "notes": [], "kind": "fixed", "material": PICK_9500,
    }]
    entries = TypeAdapter(tuple[LibraryEntry, ...]).validate_python(raw)
    user_library_path(data_dir).write_text(dump_user_library(entries), encoding="utf-8")


def _with_ear_height(scheme: Scheme, ear_height_m: float) -> Scheme:
    """把方案主位與六方向點的高度平移到搜尋設定的耳高，讓 01 採用按鈕對得上模式耳高。"""
    doc = copy.deepcopy(scheme.model_dump(mode="json"))
    dz = ear_height_m - scheme.receiver_set.primary.position_m[2]
    for point in cast(list[Doc], cast(Doc, doc["receiver_set"])["points"]):
        pos = cast(list[float], point["position_m"])
        pos[2] = round(pos[2] + dz, 6)
    return Scheme.model_validate(doc)


def _seed_finished_search(
    data_dir: Path, work_dir: Path, monkeypatch: pytest.MonkeyPatch,
    user: Scheme, candidate: Scheme, design: DesignSettings | None = None,
) -> tuple[str, int]:
    """把真實 SearchStore 細算結果與方案、設計檔放進 data_dir（給真瀏覽器測試用）。"""
    from aosr.config.frequency_axis import LowFrequencyAxis
    from aosr.reporting.stage_one_walls import OWN_WALLS_TEXT
    from aosr.search.store import refine_scheme_id

    store = _finished(work_dir, monkeypatch, budget=3, top_n=1)
    ear_h = store.settings.layout.ear_height_m
    user = _with_ear_height(user, ear_h)
    candidate = _with_ear_height(candidate, ear_h)
    (data_dir / "schemes").mkdir(parents=True, exist_ok=True)
    (data_dir / "schemes" / f"{user.scheme_id}.json").write_text(user.model_dump_json(), encoding="utf-8")
    if design is not None:
        (data_dir / "designs").mkdir(parents=True, exist_ok=True)
        write_design(data_dir, design, user)

    refine_raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
    trial = int(refine_raw["results"][0]["trial_number"])
    store.scheme_path_for(store.candidate_path(trial)).write_text(candidate.model_dump_json(), encoding="utf-8")
    refined = Scheme.model_validate(candidate.model_dump(mode="json") | {
        "scene": candidate.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION}).model_dump(mode="json"),
        "scheme_id": refine_scheme_id(store.search_id, trial),
    })
    refine_path = store.refine_result_path(trial)
    result_doc = json.loads(refine_path.read_bytes())
    result_doc["scheme"] = refined.model_dump(mode="json")
    result_doc["wall_assumption_text"] = OWN_WALLS_TEXT
    refine_path.write_text(json.dumps(result_doc), encoding="utf-8")
    refine_raw["comparison_identity"] = None
    (store.path / "stage_one_refine.json").write_text(json.dumps(refine_raw), encoding="utf-8")

    target = data_dir / "searches" / store.path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(store.path), str(target))
    job_dir = data_dir / "search-jobs" / JOB_ID
    (job_dir / "steps").mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps({
        "schema_version": "aosr.gui.search_job.v1", "job_id": JOB_ID,
        "scheme_id": user.scheme_id, "created_at": time.time(), "stage_one": True, "steps": [],
    }), encoding="utf-8")
    (job_dir / "search.id").write_text(store.path.name + "\n", encoding="utf-8")
    return JOB_ID, trial


def test_adopt_refuses_unsaved_corner_pick_and_leaves_scheme_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser,
) -> None:
    """H7 第五輪紅考卷 5（sol 第 2 條）：磁碟上 picked_corners=[]、候選前左用側牆 4000 算分；
    畫面把前左改成 9500 還沒存就按採用 → 白話拒絕、方案檔不動（不准把 9500 換回 4000 存成挑的）。"""
    user = _front_cut_user_4000("adopt-unsaved-pick")
    design = DesignSettings(scheme_id=user.scheme_id, picked_corners=())
    candidate = _cut_candidate(user, front_side=0.8, back_side=0.0)
    assert candidate.scene.plan is not None and candidate.scene.plan.corner_materials is not None
    assert candidate.scene.plan.corner_materials["front_left"].material.model_dump(mode="json") == SIDE_4000

    # (a) 正式 /adopt 路由帶畫面上還沒存的 scheme（前左 9500）與 zone_design（picked_corners=["front_left"]）
    client, job_id, trial = _setup_real_adopt_app(tmp_path / "api", monkeypatch, user, candidate, design=design)
    api_scheme_path = tmp_path / "api" / "data" / "schemes" / f"{user.scheme_id}.json"
    before_api = api_scheme_path.read_bytes()
    unsaved_doc = copy.deepcopy(user.model_dump(mode="json"))
    cast(Doc, cast(Doc, unsaved_doc["scene"]["plan"])["corner_materials"])["front_left"] = {"material": dict(PICK_9500)}
    reply = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={
            "scheme_id": user.scheme_id, "job_id": job_id, "scheme": unsaved_doc,
            "zone_design": {
                "settings": {"schema_version": "aosr.zone_design.v1", "scheme_id": user.scheme_id,
                             "zones": {}, "picked_corners": ["front_left"]},
                "version": None,
            },
        },
    )
    assert 400 <= reply.status_code < 500, reply.text
    assert "前左斜牆" in reply.json()["error"] and "重新搜尋" in reply.json()["error"]
    assert api_scheme_path.read_bytes() == before_api

    # (b) 真瀏覽器：畫面把前左改成 9500、趕在存檔前按「用第 1 間」→ 拒絕、停在原頁、方案檔與設計檔不動
    data_dir = tmp_path / "web"
    _seed_finished_search(data_dir, tmp_path / "work", monkeypatch, user, candidate, design)
    _write_pick_9500_library(data_dir)
    web_scheme_path = data_dir / "schemes" / f"{user.scheme_id}.json"
    web_design_path = data_dir / "designs" / f"{user.scheme_id}.json"
    before_scheme = web_scheme_path.read_bytes()
    before_design = web_design_path.read_bytes()

    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, user.scheme_id)
        no_autosave(page)
        expect(page.locator("#to-step-02")).to_have_text("用第 1 間，下一步")
        in_step(page, '#initial-materials .initial-row[data-group="front_left"]').click()
        page.locator("#initial-materials .initial-pick button").filter(has_text=PICK_9500_LABEL).click()
        expect(in_step(page, '#initial-materials .initial-row[data-group="front_left"]')).to_contain_text(PICK_9500_LABEL)

        page.locator("#to-step-02").click()
        expect(page.locator("#messages")).to_contain_text("前左斜牆")
        expect(page.locator("#messages")).to_contain_text("重新搜尋")
        assert page.evaluate("location.pathname") == "/"
        assert web_scheme_path.read_bytes() == before_scheme
        assert web_design_path.read_bytes() == before_design
        assert watched.page_errors == []


def test_adopt_uncut_candidate_drops_plan_when_no_corners_are_picked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H7 第五／六輪：原房切了前角、沒挑任何角（picked_corners=[]），採用沒切角的候選 → 保留全零平面但不帶自動補的斜牆材料；
    原房本來沒有平面（長方形）時才存成沒有平面。"""
    from aosr.gui.plan_corners import plan_has_shape

    user = _front_cut_user_4000("adopt-uncut-empty-picks")
    design = DesignSettings(scheme_id=user.scheme_id, picked_corners=())
    snap = stage_one_snapshot(user, library=builtin_entries(), settings=design)
    projected = snap.model_copy(update={
        "scene": snap.scene.model_copy(update={"room_m": Room(6.4, snap.scene.room_m.Ly, snap.scene.room_m.Lz), "plan": None}),
    })
    moved, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    candidate = Scheme.model_validate(moved.model_dump(mode="json"))

    adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert adopted.scene.plan is not None
    assert not plan_has_shape(adopted.scene.plan, adopted.scene.room_m)
    assert adopted.scene.plan.corner_materials is None

    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design)
    reply = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert reply.status_code == 200, reply.text
    reply_plan = cast(Doc, reply.json()["plan"])
    assert reply_plan is not None and "corner_materials" not in reply_plan

    box_doc = copy.deepcopy(user.model_dump(mode="json"))
    cast(Doc, box_doc["scene"]).pop("plan", None)
    box_user = Scheme.model_validate(box_doc)
    assert adopt_room(box_user, candidate, library=builtin_entries(), settings=design).scene.plan is None


def _whole_wall_scattering_pair(
    scheme_id: str,
    corner_scattering: Doc | None,
) -> tuple[Scheme, Scheme, DesignSettings]:
    """建 sol 散射例子的方案與候選：左側牆整面 4000＋材料散射 0.4、場景左牆散射 0.2，切前角 0.8 m。"""
    doc = cast(Doc, _zoned_user_scheme(with_plan=False).model_dump(mode="json"))
    doc["scheme_id"] = scheme_id
    scene = cast(Doc, doc["scene"])
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": dict(SIDE_4000)}]
    zones["y0"] = [{
        "area": "whole_wall",
        "material": dict(SIDE_4000),
        "scattering": {"value": 0.4, "source": "考卷左牆材料散射"},
    }]
    scene["scattering_by_wall"] = {"y0": 0.2}
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    cut = {"along_end_m": 0.8, "along_side_m": 0.8}
    corner_entry: Doc = {"material": dict(SIDE_4000)}
    if corner_scattering is not None:
        corner_entry["scattering"] = corner_scattering
    scene["plan"] = {
        "front_wall": "x0", "left": dict(side), "right": dict(side),
        "front_left": dict(cut), "front_right": dict(cut),
        "back_left": dict(zero), "back_right": dict(zero),
        "corner_materials": {"front_left": corner_entry},
    }
    user = Scheme.model_validate(doc)
    cand_doc = copy.deepcopy(doc)
    cast(Doc, cast(Doc, cand_doc["scene"])["plan"]).pop("corner_materials", None)
    candidate = stage_one_snapshot(Scheme.model_validate(cand_doc), library=builtin_entries())
    design = DesignSettings(scheme_id=scheme_id, picked_corners=("front_left",))
    return user, candidate, design


def test_adopt_cut_candidate_on_legacy_box_in_new_tab_keeps_autofill_unpicked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser,
) -> None:
    """H7 第六輪紅考卷 1：舊長方形方案（無平面、無 picked_corners）在新分頁直接採用前角切 0.8 m 候選，
    伺服器自動補前左 4000；採用後設計設定 picked_corners 必須是 []，側牆改 6000 再存 → 前左變 6000。"""
    base_cut = _front_cut_user_4000("adopt-legacy-box-new-tab")
    rect_doc = copy.deepcopy(base_cut.model_dump(mode="json"))
    cast(Doc, rect_doc["scene"]).pop("plan", None)
    user = Scheme.model_validate(rect_doc)
    candidate = _cut_candidate(base_cut, front_side=0.8, back_side=0.0)
    data_dir = tmp_path / "web"
    _seed_finished_search(data_dir, tmp_path / "work", monkeypatch, user, candidate, design=None)

    scheme_path = data_dir / "schemes" / f"{user.scheme_id}.json"
    design_path = data_dir / "designs" / f"{user.scheme_id}.json"
    assert not design_path.exists()

    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, user.scheme_id)
        no_autosave(page)
        expect(page.locator("#to-step-02")).to_have_text("用第 1 間，下一步")
        with page.expect_request(lambda req: "/search-start?" in req.url):
            page.locator("#to-step-02").click()
        assert design_path.is_file()
        saved_design = cast(Doc, json.loads(design_path.read_text(encoding="utf-8")))
        assert saved_design["picked_corners"] == []

        page.goto(base, wait_until="domcontentloaded")
        _opened(page, user.scheme_id)
        no_autosave(page)
        page.evaluate("""() => {
          for (const zone of scheme.scene.surface_zones_by_wall.y0) {
            if (zone.id?.startsWith('auto')) zone.material = {kind: 'constant_impedance', impedance_pa_s_m: 6000};
          }
          markStale();
        }""")
        press_save(page)
        wait_settled(page)
        stored = cast(Doc, json.loads(scheme_path.read_text(encoding="utf-8")))
        corners = cast(dict[str, Doc], cast(Doc, cast(Doc, stored["scene"])["plan"])["corner_materials"])
        assert corners["front_left"]["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}
        assert watched.page_errors == []


def test_adopt_accepts_picked_corner_without_scattering_when_effective_scattering_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H7 第六輪紅考卷 2a：候選前左沿用整面左側牆 4000＋材料散射 0.4、場景左牆散射 0.2；
    使用者手選同樣 4000、斜牆未填散射 → 引擎兩邊都用 0.4，採用必須成功。"""
    user, candidate, design = _whole_wall_scattering_pair("adopt-scattering-match", corner_scattering=None)
    adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["front_left"].material == ConstantImpedance(impedance_pa_s_m=4000.0)
    assert adopted.scene.plan.corner_materials["front_left"].scattering is None

    client, job_id, trial = _setup_real_adopt_app(tmp_path, monkeypatch, user, candidate, design=design)
    reply = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert reply.status_code == 200, reply.text


def test_adopt_refuses_picked_corner_when_effective_scattering_differs() -> None:
    """H7 第六輪紅考卷 2b（反例）：候選前左 4000＋0.4，手選 4000＋散射 0.1 → 實際散射真的不同，仍要白話拒絕。"""
    user, candidate, design = _whole_wall_scattering_pair(
        "adopt-scattering-mismatch",
        corner_scattering={"value": 0.1, "source": "考卷手選散射"},
    )
    with pytest.raises(RoomSearchRefused) as caught:
        adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert "前左斜牆" in str(caught.value)
    assert "重新搜尋" in str(caught.value)


def test_adopt_accepts_equal_band_and_scalar_scattering_on_slanted_wall() -> None:
    """矩形填區的逐頻散射與場景單值相同時，採用手選斜牆不要求重搜。"""
    doc = copy.deepcopy(_front_cut_user_4000("adopt-equal-scattering-formats").model_dump(mode="json"))
    scene = cast(Doc, doc["scene"])
    scene["scattering_by_wall"] = {"y0": 0.4}
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for zone in zones["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {"bands": [
                {"frequency_hz": 125.0, "value": 0.4},
                {"frequency_hz": 4000.0, "value": 0.4},
            ], "source": "考卷矩形填區"}
    bands = cast(Doc, zones["y0"][1]["scattering"])
    corner = cast(Doc, cast(Doc, scene["plan"])["corner_materials"])
    cast(Doc, corner["front_left"])["scattering"] = copy.deepcopy(bands)
    candidate = stage_one_snapshot(Scheme.model_validate(doc), library=builtin_entries())
    cast(Doc, corner["front_left"])["scattering"] = {"value": 0.4, "source": "考卷手選斜牆"}
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, picked_corners=("front_left",))

    adopted = adopt_room(user, candidate, library=builtin_entries(), settings=design)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["front_left"].scattering is not None
    assert adopted.scene.plan.corner_materials["front_left"].scattering.value == 0.4


def test_adopt_refuses_corner_scattering_difference_on_dense_reflection_axis() -> None:
    """候選用單值 0.4，手選斜牆在頻帶鏡像法使用的 1000 Hz 為 0.9，採用須拒絕。"""
    user, candidate, design = _whole_wall_scattering_pair(
        "adopt-dense-reflection-scattering-mismatch",
        corner_scattering={"bands": [
            {"frequency_hz": 999.5, "value": 0.4},
            {"frequency_hz": 1000.0, "value": 0.9},
            {"frequency_hz": 1000.5, "value": 0.4},
        ], "source": "考卷手選斜牆"},
    )
    with pytest.raises(RoomSearchRefused, match="前左斜牆.*重新搜尋"):
        adopt_room(user, candidate, library=builtin_entries(), settings=design)


def test_readopt_computed_zero_plan_scheme_succeeds_without_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser, result: SchemeResult,
) -> None:
    """H7 第六輪紅考卷 3：已算過的全零平面方案（picked_corners=[]）原樣再採用同尺寸同擺位全零候選，
    必須保留全零平面、存檔不回 409、方案檔位元組不變。"""
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    doc = copy.deepcopy(_front_cut_user_4000("computed-zero-plan").model_dump(mode="json"))
    cast(Doc, doc["scene"])["plan"] = {
        "front_wall": "x0", "left": dict(side), "right": dict(side),
        "front_left": dict(zero), "front_right": dict(zero),
        "back_left": dict(zero), "back_right": dict(zero),
    }
    user = Scheme.model_validate(doc)
    design = DesignSettings(scheme_id=user.scheme_id, picked_corners=())
    candidate = stage_one_snapshot(user, library=builtin_entries(), settings=design)
    assert candidate.scene.plan is not None and candidate.scene.plan.corner_materials is None

    data_dir = tmp_path / "web"
    _seed_finished_search(data_dir, tmp_path / "work", monkeypatch, user, candidate, design=design)
    scheme_path = data_dir / "schemes" / f"{user.scheme_id}.json"
    saved_user = Scheme.model_validate(json.loads(scheme_path.read_text(encoding="utf-8")))
    _bundle(data_dir, result.model_copy(update={"scheme": saved_user}), "d" * 32)
    before_bytes = scheme_path.read_bytes()

    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, user.scheme_id)
        no_autosave(page)
        page.wait_for_function("name => finishedNames.has(name)", arg=user.scheme_id)
        expect(page.locator("#to-step-02")).to_have_text("用第 1 間，下一步")
        with page.expect_response(
            lambda res: res.request.method == "PUT" and res.url.endswith(f"/api/schemes/{user.scheme_id}"),
        ) as put_info:
            page.locator("#to-step-02").click()
        assert put_info.value.status == 200, f"預期 200，實際 {put_info.value.status}：{put_info.value.text()}"
        page.wait_for_url("**/search-start**")
        assert scheme_path.read_bytes() == before_bytes
        assert watched.page_errors == []
