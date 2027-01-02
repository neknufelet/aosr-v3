"""03 貼什麼的主畫面是可以轉的 3D 房間（#1342 定稿，zone_3d.js）：點一塊＝打開那一面的正視圖並選它（設計稿 IA03b）；
天花與靠近的兩面牆預設不畫、兩顆鈕打開；換面在右欄的小俯視圖（#2099）：「全部」是 3D、每一面一格；標頭「展開圖」換回四面牆攤開的那張圖，選哪一種記在這台瀏覽器。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, Route, expect
import pytest

from tests.engine._input_page_steps import open_example_scheme
from tests.engine._input_step import show_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def _open_face_row(page: Page, wall: str | None) -> None:
    page.locator("#zone-list-by-wall").click()
    page.locator(f"#zone-face-row-{wall}").click()


def test_the_3d_room_picks_a_zone_and_remembers_the_view(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()  # 考卷外殼先記成攤平（test_gui_browser._open）；這一題換回 3D
        picture = page.locator("#zone-3d")
        expect(picture).to_be_visible()
        expect(page.locator("#zone-map")).to_have_count(0)
        zones = picture.locator("polygon.zv3-zone")
        expect(zones.and_(page.locator("[data-wall=floor]"))).not_to_have_count(0)
        expect(zones.and_(page.locator("[data-wall=ceiling]"))).to_have_count(0)
        shown = len({wall for wall in zones.evaluate_all("nodes => nodes.map(node => node.dataset.wall)")})
        assert shown == 3  # 地板＋遠的兩面牆
        page.locator("#zone-3d-ceiling").click()
        expect(page.locator("#zone-3d-ceiling")).to_have_attribute("aria-pressed", "true")
        expect(zones.and_(page.locator("[data-wall=ceiling]"))).not_to_have_count(0)
        page.locator("#zone-3d-near").click()
        walls = {wall for wall in zones.evaluate_all("nodes => nodes.map(node => node.dataset.wall)")}
        assert walls == {"x0", "xL", "y0", "yL", "floor", "ceiling"}
        page.locator("#zone-3d-near").click()  # 全打開時天花與近牆擋在最前面：收回去，點遠的那一面
        page.locator("#zone-3d-ceiling").click()
        wall = zones.and_(page.locator(":not([data-wall=floor]):not([data-wall=ceiling])")).first
        name = wall.get_attribute("data-wall")
        wall.click()  # 點 3D 上一塊＝打開那一面的正視圖（設計稿 IA03b）並選那一塊
        expect(page.locator("#zone-panel")).to_be_visible()
        face = page.locator("#zone-face-map")
        expect(face.locator(f".zv-zone[data-wall={name}][data-selected=true]")).not_to_have_count(0)
        expect(picture).to_have_count(0)
        expect(page.locator("#zone-head #zone-tab-cut")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#zone-page-close")).to_be_visible()
        page.locator("#zone-tab-all").click()  # 回 3D：選的那一塊放掉
        expect(picture).to_be_visible()
        expect(picture.locator("polygon[data-selected=true]")).to_have_count(0)
        expect(page.locator("#zone-tab-all")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#zone-head #zone-tab-cut, #zone-keys #zone-page-close")).to_have_text(["切區", "尺寸表"])
        _open_face_row(page, name)  # 右欄每一面那一列也打開那一面，不選區
        expect(face).to_be_visible()
        expect(page.locator("#zone-panel")).to_have_count(0)
        expect(page.locator(f"#zone-tab-{name}")).to_have_attribute("aria-pressed", "true")
        page.locator("#zone-tab-floor").press("Enter")  # 右欄那一格也換面；按完焦點留在那一格（鍵盤接著換）
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "地板正視")
        expect(page.locator("#zone-tab-floor")).to_be_focused()
        page.locator("#zone-tab-all").click()
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#zone-3d")).to_be_visible()
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("#zone-3d")).to_have_count(0)
        assert watched.page_errors == []


def _canvas(picture: Locator) -> tuple[float, float]:
    """3D 畫布現在多寬多高（#2099 起填滿固定的那一格，不再固定 898×560）：從圖自己的 viewBox 讀。"""
    wide, high = cast(list[float], picture.evaluate("svg => [svg.viewBox.baseVal.width, svg.viewBox.baseVal.height]"))
    return wide, high


def _cut_floor_schemes() -> tuple[object, object]:
    """回傳（整片地板貼層的切角房, 同房型純固定阻抗）：3×2 m 房切 0.6×0.6 m 後左角。"""
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.geometry.report_plan import RoomPlan
    from aosr.scoring.scheme import Scheme
    from tests.engine._zone_result_cases import mounted
    from tests.engine._zoned_report_cases import small_scheme

    origin = small_scheme(zoned=True)
    zones = origin.scene.surface_zones_by_wall
    assert zones is not None
    floor_mat = zones["floor"][0].material
    assert isinstance(floor_mat, ConstantImpedance)
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": none, "front_right": none,
        "back_left": {"along_end_m": 0.6, "along_side_m": 0.6}, "back_right": none,
    })
    plain_doc = origin.model_dump(mode="json")
    plain_doc["scheme_id"] = "cut-floor"
    plain_doc["scene"]["room_m"] = {"Lx": 3.0, "Ly": 2.0, "Lz": 1.5}
    plain_doc["scene"]["plan"] = plan.model_dump(mode="json")
    plain = Scheme.model_validate(plain_doc)
    treated_doc = plain.model_dump(mode="json")
    treated_doc["scene"]["surface_zones_by_wall"]["floor"] = [
        {"area": "whole_wall", "material": mounted(floor_mat).model_dump(mode="json")}]
    return Scheme.model_validate(treated_doc), plain


def _project_3d(room: dict[str, float], pt: tuple[float, float, float], width: float, height: float) -> tuple[float, float]:
    import math

    yaw, pitch = -2.35, 0.55
    c = (room["Lx"] / 2, room["Ly"] / 2, room["Lz"] / 2)

    def turn(p: tuple[float, float, float]) -> tuple[float, float]:
        dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        return (dx * math.cos(yaw) - dy * math.sin(yaw),
                (dx * math.sin(yaw) + dy * math.cos(yaw)) * math.sin(pitch) + dz * math.cos(pitch))

    corners = [turn((room["Lx"] if i & 4 else 0.0, room["Ly"] if i & 2 else 0.0, room["Lz"] if i & 1 else 0.0))
               for i in range(8)]
    us, vs = [p[0] for p in corners], [p[1] for p in corners]
    scale = 0.9 * min(width / (max(us) - min(us)), height / (max(vs) - min(vs)))
    mu, mv = (max(us) + min(us)) / 2, (max(vs) + min(vs)) / 2
    u, v = turn(pt)
    return width / 2 + (u - mu) * scale, height / 2 - (v - mv) * scale


def _check_cut_result_page(page: object, base: str, built_json: dict[str, object]) -> None:
    import json
    from typing import cast
    from playwright.sync_api import Page, Route
    from tests.engine.test_gui_browser import RUN_ID

    current = cast(Page, page)
    zones_reply = {"zoned": True, "rows": [], "notes": [], "state": "none", "state_text": "",
                   "can_start": False, "auto_start": False, "running": False, "baseline_run_id": None,
                   "baseline_result_url": None, "improvement": None, "build": built_json}

    def send_zones(route: Route) -> None:
        route.fulfill(status=200, content_type="application/json", body=json.dumps(zones_reply, ensure_ascii=False))

    current.route(f"**/api/results/{RUN_ID}/zones", send_zones)
    current.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
    expect(current.locator("#result-room polygon.rs-patch[data-wall=floor]")).to_have_count(1)
    current.wait_for_function(
        "() => (document.querySelector('#result-room polygon.rs-patch[data-wall=floor]')?.getAttribute('points')"
        " || '').trim().split(/\\s+/).length === 5"
    )
    result_points = current.locator("#result-room polygon.rs-patch[data-wall=floor]").get_attribute("points") or ""
    assert len(result_points.split()) == 5, result_points


def test_cut_corner_floor_patch_clips_to_outline_in_zone_3d_and_result(
        tmp_path: Path, browser: Browser) -> None:
    """4a 07：3×2 m 切 0.6×0.6 m 角、整片地板貼層，03 分區 3D 與結果頁色塊照切角裁切，切掉的角點不到地板。"""
    from typing import cast
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.gui.build_list import build_list
    from aosr.gui.zone_result import derive_baseline
    from aosr.materials.library import builtin_entries
    from aosr.scoring.scheme import Scheme
    from tests.engine.test_gui_browser import _save
    from tests.engine.test_stage_two_plan_room import _run

    raw_treated, raw_plain = _cut_floor_schemes()
    scheme, plain = cast(Scheme, raw_treated), cast(Scheme, raw_plain)
    built = build_list(derive_baseline(scheme), scheme, builtin_entries())
    assert built is not None and len(built.rows) == 1
    # 結果檔存同房型純固定阻抗（免雙精度子行程），分區附表直接餵真實 build_list 產物給結果頁畫圖。
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / "cut-floor.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    _save(tmp_path, _run(plain, load_capabilities(config_path("capabilities.toml"))))
    room = {"Lx": 3.0, "Ly": 2.0, "Lz": 1.5}
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(f"{base}/?scheme=cut-floor", wait_until="networkidle")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()
        picture = page.locator("#zone-3d")
        expect(picture).to_be_visible()
        page.wait_for_function(
            "() => (document.querySelector('#zone-3d polygon.zv3-zone[data-wall=floor]')?.getAttribute('points')"
            " || '').trim().split(/\\s+/).length === 5"
        )
        floor_points = picture.locator("polygon.zv3-zone[data-wall=floor]").get_attribute("points") or ""
        assert len(floor_points.split()) == 5, floor_points
        # 點 (2.9, 0.1, 0) 在切角外：不應選到地板區。
        box = picture.bounding_box()
        assert box is not None
        wide, high = _canvas(picture)
        vx, vy = _project_3d(room, (2.9, 0.1, 0.0), wide, high)
        page.mouse.click(box["x"] + box["width"] * vx / wide, box["y"] + box["height"] * vy / high)
        expect(picture).to_be_visible()
        expect(page.locator("#zone-face-map")).to_have_count(0)
        _check_cut_result_page(page, base, built.model_dump(mode="json"))
        assert watched.page_errors == []
    patch = built.rows[0].patches[0]
    poly = getattr(patch, "polygon_m", None)
    assert poly is not None and len(poly) == 5
    pts_2d = {(round(p[0], 3), round(p[1], 3)) for p in poly}
    assert (2.4, 0.0) in pts_2d and (3.0, 0.6) in pts_2d and (3.0, 0.0) not in pts_2d


def test_inset_side_wall_zone_in_3d_follows_true_wall_endpoints(tmp_path: Path, browser: Browser) -> None:
    """4a 07（斜邊端點）：左牆前端內推 0.4 m（真端點 (0,0.4)–(3,0)），03 分區 3D 畫法與點選都照真端點。"""
    from aosr.geometry.report_plan import RoomPlan
    from aosr.scoring.scheme import Scheme
    from tests.engine._zoned_report_cases import small_scheme

    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan = RoomPlan.model_validate({
        "front_wall": "x0",
        "left": {"front_inset_m": 0.4, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": none, "front_right": none, "back_left": none, "back_right": none,
    })
    doc = small_scheme(zoned=True).model_dump(mode="json")
    doc["scheme_id"] = "inset-left"
    doc["scene"]["room_m"] = {"Lx": 3.0, "Ly": 2.0, "Lz": 1.5}
    doc["scene"]["plan"] = plan.model_dump(mode="json")
    scheme = Scheme.model_validate(doc)
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / "inset-left.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    room = {"Lx": 3.0, "Ly": 2.0, "Lz": 1.5}
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(f"{base}/?scheme=inset-left", wait_until="networkidle")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        page.wait_for_function("() => typeof shownPlan !== 'undefined' && shownPlan?.outline?.length === 4 && shownPlan.outline[0][1] === 0.4")
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()
        picture = page.locator("#zone-3d")
        expect(picture).to_be_visible()
        expect(picture.locator("polygon.zv3-zone[data-wall=y0]")).to_have_count(1)
        wide, high = _canvas(picture)
        expected = " ".join(
            f"{x:.1f},{y:.1f}"
            for x, y in (_project_3d(room, pt, wide, high)
                         for pt in ((0.0, 0.4, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 1.5), (0.0, 0.4, 1.5)))
        )
        got = picture.locator("polygon.zv3-zone[data-wall=y0]").get_attribute("points") or ""
        assert got == expected, (got, expected)
        box = picture.bounding_box()
        assert box is not None
        # 點 (0.05, 0.05, 1.45) 落在舊外框左牆上緣內、但被左牆內推裁掉（投影也在真左牆上方外）：不應點中左牆。
        ox, oy = _project_3d(room, (0.05, 0.05, 1.45), wide, high)
        page.mouse.click(box["x"] + box["width"] * ox / wide, box["y"] + box["height"] * oy / high)
        expect(picture).to_be_visible()
        expect(page.locator("#zone-face-map")).to_have_count(0)
        # 點 (1.5, 0.2, 0.75) 落在真正的斜左牆面上：會打開左牆正視圖。
        ix, iy = _project_3d(room, (1.5, 0.2, 0.75), wide, high)
        page.mouse.click(box["x"] + box["width"] * ix / wide, box["y"] + box["height"] * iy / high)
        expect(page.locator("#zone-face-map .zv-zone[data-wall=y0][data-selected=true]")).not_to_have_count(0)
        assert watched.page_errors == []


def test_zero_area_point_touch_zone_is_not_created_or_focusable_in_zone_3d(tmp_path: Path, browser: Browser) -> None:
    """4a 07（零面積）：切角線 x−y=2.5、分區 x=2.75–3 與 y=0–0.25 只碰到一點，03 3D 不建多邊形、不能 Tab 進去選。"""
    from aosr.geometry.report_plan import RoomPlan
    from aosr.scoring.scheme import Scheme
    from tests.engine._zoned_report_cases import small_scheme

    origin = small_scheme(zoned=True)
    zones = origin.scene.surface_zones_by_wall
    assert zones is not None
    floor_mat = zones["floor"][0].material.model_dump(mode="json")
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan = RoomPlan.model_validate({
        "front_wall": "x0",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": none, "front_right": none,
        "back_left": {"along_end_m": 0.5, "along_side_m": 0.5}, "back_right": none,
    })
    doc = origin.model_dump(mode="json")
    doc["scheme_id"] = "zero-area"
    doc["scene"]["room_m"] = {"Lx": 3.0, "Ly": 2.0, "Lz": 1.5}
    doc["scene"]["plan"] = plan.model_dump(mode="json")
    doc["scene"]["surface_zones_by_wall"]["floor"] = [
        {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.75], "v_m": [0.0, 0.25], "material": floor_mat},
        {"area": "rectangle", "id": "z2", "u_m": [2.75, 3.0], "v_m": [0.0, 0.25], "material": floor_mat},
        {"area": "rectangle", "id": "z3", "u_m": [0.0, 2.75], "v_m": [0.25, 2.0], "material": floor_mat},
        {"area": "rectangle", "id": "z4", "u_m": [2.75, 3.0], "v_m": [0.25, 2.0], "material": floor_mat},
    ]
    scheme = Scheme.model_validate(doc)
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / "zero-area.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(f"{base}/?scheme=zero-area", wait_until="networkidle")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        page.wait_for_function("() => typeof shownPlan !== 'undefined' && shownPlan?.outline?.length === 5")
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()
        picture = page.locator("#zone-3d")
        expect(picture).to_be_visible()
        expect(picture.locator("polygon.zv3-zone[data-wall=floor][data-zone=z1]")).to_have_count(1)
        expect(picture.locator("polygon.zv3-zone[data-wall=floor][data-zone=z2]")).to_have_count(0)
        floor_keys = set(picture.locator("polygon.zv3-zone[data-wall=floor]").evaluate_all(
            "nodes => nodes.map(node => node.dataset.zone)"))
        assert floor_keys == {"z1", "z3", "z4"}
        focusable = picture.locator('[tabindex="0"][data-wall=floor][data-zone=z2]')
        expect(focusable).to_have_count(0)
        assert watched.page_errors == []


def _build_lists_for_fake_wall_test(
        monkeypatch: pytest.MonkeyPatch) -> tuple[object, dict[str, object], dict[str, object], dict[str, object]]:
    from typing import cast
    from aosr.gui.build_list import build_list
    from aosr.gui.zone_result import Baseline, BaselineZone, derive_baseline
    from aosr.materials.library import builtin_entries
    from aosr.geometry.report_plan import RoomPlan
    from aosr.scoring.scheme import Scheme
    from tests.engine._zone_result_cases import mounted, original_x0

    raw_treated, raw_plain = _cut_floor_schemes()
    plain = cast(Scheme, raw_plain)
    plain_doc = plain.model_dump(mode="json")
    none, cut = {"along_end_m": 0.0, "along_side_m": 0.0}, {"along_end_m": 0.6, "along_side_m": 0.6}
    plain_doc["scene"]["plan"] = {
        "front_wall": "x0",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": cut, "front_right": cut, "back_left": none, "back_right": none,
    }
    plain_doc["scene"]["surface_zones_by_wall"]["x0"] = [
        {"area": "rectangle", "id": "a", "u_m": [0.0, 0.4], "v_m": [0.0, 1.5],
         "material": mounted(original_x0()).model_dump(mode="json")},
        {"area": "rectangle", "id": "b", "u_m": [0.4, 2.0], "v_m": [0.0, 1.5],
         "material": original_x0().model_dump(mode="json")},
    ]
    front_cut = Scheme.model_validate(plain_doc)
    clipped_baseline = Baseline(
        front_cut,
        (BaselineZone("x0", "a", (0.0, 0.4), (0.0, 1.5), mounted(original_x0()), original_x0(),
                      "unwrapped", area_m2=0.0, area_known=False),),
        None,
    )
    built_clipped = build_list(clipped_baseline, front_cut, builtin_entries())
    assert built_clipped is not None and built_clipped.rows[0].patches[0].polygon_m == ()

    rect_doc = cast(Scheme, raw_treated).model_dump(mode="json")
    rect_doc["scene"]["plan"] = None
    rect_scheme = Scheme.model_validate(rect_doc)
    built_rect = build_list(derive_baseline(rect_scheme), rect_scheme, builtin_entries())
    assert built_rect is not None and "polygon_m" not in built_rect.model_dump_json()

    def _broken_walls(self: RoomPlan, room: object) -> object:
        raise ValueError("幾何不可用")

    with monkeypatch.context() as ctx:
        ctx.setattr(RoomPlan, "plan_walls", _broken_walls)
        unavailable_baseline = Baseline(
            front_cut,
            (BaselineZone("x0", "b", (0.6, 1.4), (0.0, 1.5), mounted(original_x0()), original_x0(),
                          "unwrapped", area_m2=0.0, area_known=False),),
            None,
        )
        built_unavailable = build_list(unavailable_baseline, front_cut, builtin_entries())
    assert built_unavailable is not None and built_unavailable.rows[0].patches[0].polygon_m == ()
    return plain, built_clipped.model_dump(mode="json"), built_unavailable.model_dump(mode="json"), built_rect.model_dump(mode="json")


def test_clipped_or_unavailable_zone_does_not_draw_fake_box_patch_in_result_summary(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """裁空（如前牆 y=0.6–1.4 而分區 y=0–0.4）或幾何不可用時結果頁 3D 不畫假牆；長方形房仍照舊畫且不帶 polygon_m。"""
    import json
    from typing import cast
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.scoring.scheme import Scheme
    from tests.engine.test_gui_browser import RUN_ID, _save
    from tests.engine.test_stage_two_plan_room import _run

    raw_plain, clipped_json, unavailable_json, rect_json = _build_lists_for_fake_wall_test(monkeypatch)
    plain = cast(Scheme, raw_plain)
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / "cut-floor.json").write_text(plain.model_dump_json(), encoding="utf-8")
    _save(tmp_path, _run(plain, load_capabilities(config_path("capabilities.toml"))))

    def _visit_with_build(page: Page, base: str, built_json: dict[str, object]) -> None:
        zones_reply = {"zoned": True, "rows": [], "notes": [], "state": "none", "state_text": "",
                       "can_start": False, "auto_start": False, "running": False, "baseline_run_id": None,
                       "baseline_result_url": None, "improvement": None, "build": built_json}

        def send_zones(route: Route) -> None:
            route.fulfill(status=200, content_type="application/json", body=json.dumps(zones_reply, ensure_ascii=False))

        page.unroute(f"**/api/results/{RUN_ID}/zones")
        page.route(f"**/api/results/{RUN_ID}/zones", send_zones)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
        expect(page.locator("#result-room line.rs-edge").first).to_be_visible()

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _visit_with_build(page, base, clipped_json)
        expect(page.locator("#result-room polygon.rs-patch")).to_have_count(0)
        _visit_with_build(page, base, unavailable_json)
        expect(page.locator("#result-room polygon.rs-patch")).to_have_count(0)
        _visit_with_build(page, base, rect_json)
        expect(page.locator("#result-room polygon.rs-patch[data-wall=floor]")).to_have_count(1)
        assert watched.page_errors == []
