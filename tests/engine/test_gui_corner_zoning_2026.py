"""#2026 第三棒：03 頁斜牆分區的後端（派工單 a–i）、切斜牆與縮放兩支請求、散射說明，加沒分區與整面斜牆的對照組。

示範房在 ``_corner_zoning_2026_room``（前牆兩角各切 0.9 公尺、左右牆散射 0.35／0.55，房間與材料都是考卷自編，
不是客戶資料）。切好分區的方案不經 03 頁的切法也建得出來（逐位同 03 頁實切，見第一題），舊程式（608cacfcf）一樣讀得進；
這一輪新加的模組只在考卷裡面匯入，舊程式收集得到每一題、紅在那一題的行為上。

對照組（沒分區、01 給了整面斜牆材料的舊方案）的釘值在 608cacfcf 實跑抄下，這一支在舊程式也要綠。
斜牆實測表那一題（a、b、c）借 ``test_corner_zone_measured_report_2026`` 的方案走完整條管線（只注入低頻能量）。
"""
from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr import runtime
from aosr.config.capabilities import load_capabilities
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.build_list import build_list
from aosr.gui.construction_notes_view import construction_notes
from aosr.gui.gradient_plan import GradientRequest, plan_search
from aosr.gui.measured_view import build_measured_view
from aosr.gui.plan_corners import fill_corner_materials
from aosr.gui.reference_only import scheme_walls
from aosr.gui.room_words import treated_words
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_areas import draft_zone_areas, zone_areas
from aosr.gui.zone_design import DesignSettings, effective_modes, read_design, write_design, zone_keys, zone_places
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.gui.zone_limits import zone_words
from aosr.gui.zone_result import derive_baseline, zone_rows
from aosr.gui.zone_symmetry import pair_zones
from aosr.materials.library import builtin_entries
from aosr.physics.report_plan import RoomPlan, corner_widths
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_three_plan import checked_corner_ties
from tests.engine._bonded_backing_cases import MELAMINE_BONDED, STEEL_2_5MM
from tests.engine._corner_zoning_2026_room import (LOW_BOX, SIDE_BOX, WHOLE, ZONED, Ends, Front, corner_design, document,
                                                   treated_document, wool, write_demo, zoned_document)
from tests.engine._plan_page import plan_page
from tests.engine.test_corner_zone_measured_report_2026 import _constant, _corner_zoned, _second_table
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _jobs
from tests.engine.test_measured_impedance import measured
from tests.engine.test_stage_two_plan_room import _run

Doc = dict[str, object]
SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
FRONTS: tuple[Front, ...] = ("x0", "xL", "y0", "yL")
# 給人看的字裡不能出現的程式代號（角名、子圖層名、自動補滿的區代號、整面一區的鍵、外框牆名）。
INTERNAL = ("front_", "back_", "@", "auto1", "whole_wall", "x0", "xL", "y0", "yL", "corner")


def _scene(doc: Doc) -> dict[str, object]:
    return cast(dict[str, object], doc["scene"])


def _plan(doc: Doc) -> dict[str, object]:
    return cast(dict[str, object], _scene(doc)["plan"])


def _cells(doc: Doc, corner: str) -> list[dict[str, object]]:
    return cast(dict[str, list[dict[str, object]]], _plan(doc)["corner_zones"])[corner]


def _walls(doc: Doc) -> dict[str, list[dict[str, object]]]:
    return cast(dict[str, list[dict[str, object]]], _scene(doc)["surface_zones_by_wall"])


def _widths(doc: Doc) -> dict[str, float]:
    return corner_widths(RoomPlan.model_validate(_plan(doc)), Room(**cast(dict[str, float], _scene(doc)["room_m"])))


def _treated(front: Front = "x0", ends: Ends = "front") -> Doc:
    return treated_document(front, ends)


def _design(ends: Ends = "front") -> DesignSettings:
    return DesignSettings.model_validate(corner_design(ends))


def _same(first: str, second: str) -> str | None:
    """配對時兩區的設定一律當作一樣（這幾題只看切法與位置）。"""
    return None


def _plain(text: str) -> None:
    assert text and not any(code in text for code in INTERNAL), text


def _client(folder: Path) -> TestClient:
    write_demo(folder)
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=folder)), base_url="http://127.0.0.1")


def _post(client: TestClient, path: str, body: object) -> tuple[int, dict[str, object]]:
    reply = client.post(path, json=body)
    return reply.status_code, cast(dict[str, object], reply.json())


# ---- 設計設定、面積、配對（a–i 共用的那幾格與 d、e） ----

@pytest.mark.parametrize("lined", [False, True])
@pytest.mark.parametrize(("right_flow", "right_mode", "paired"), [(None, "search", True), (10888.0, "search", False), (None, "fixed", False)],
                         ids=["同代號同實料", "同代號異實料", "單側固定"])
def test_corner_zones_pair_only_when_the_piece_behind_is_really_the_same(lined: bool, right_flow: float | None, right_mode: str, paired: bool) -> None:
    """左右斜牆各一區，背後記的是同一個材料代號（#2260）：方案裡存的那一塊真的一樣才綁；流阻不同就各自調，跟六面同一條規則。
    前面有沒有貼著上一次的都一樣。"""
    from aosr.gui.gradient_plan import library_depth_targets
    from tests.engine import _opening_cases as cases

    doc, design = _treated(), _design().model_dump(mode="json")
    for corner in ("front_left", "front_right"):
        zone, item, piece = _cells(doc, corner)[1], design["zones"][corner]["auto1"], cases.surface(cases.PANEL)
        if corner == "front_right" and right_flow is not None:
            cast(list[Doc], piece["layers"])[0]["flow_resistivity_pa_s_m2"] = right_flow
        zone["material"] = cases.mounted(cases.OTHER_PANEL, piece) if lined else piece
        item.update(backing_wall=cases.PLAIN, backing_entry=cases.PANEL, max_depth_m=0.4)
    if right_mode == "fixed":
        design["zones"]["front_right"]["auto1"] = {"mode": "fixed"}
    targets = library_depth_targets(SETTINGS, [])
    plan = plan_search(Scheme.model_validate(doc), DesignSettings.model_validate(design), GradientRequest(mount="on_wall"), SETTINGS,
                       frozenset(targets.fixed), depth_targets=targets)
    assert plan.ties == ((("front_left@auto1", "front_right@auto1"),) if paired else ())
    assert plan.max_depths["front_left@auto1"] == pytest.approx(0.35)


def test_design_lists_each_corner_zone_and_unset_ones_stay_fixed(tmp_path: Path) -> None:
    """切了分區的斜牆每一區一格（鍵是角名、區代號照方案），接在六面後面；沒設的照方案固定；兩角的做法存得進去、
    讀得回來；位置紀錄也收斜牆（換方案時才認得出哪一區搬過）。"""
    doc = zoned_document()
    scheme = Scheme.model_validate(doc)
    keys = zone_keys(scheme)
    assert list(keys)[-2:] == ["front_left", "front_right"]
    assert keys["front_left"] == keys["front_right"] == ["z1", "auto1"]
    modes = effective_modes(DesignSettings(scheme_id=ZONED), scheme)
    assert modes["front_left"] == modes["front_right"] == {"z1": "fixed", "auto1": "fixed"}
    (tmp_path / "designs").mkdir()
    write_design(tmp_path, _design(), scheme)
    saved = read_design(tmp_path, ZONED)
    assert saved is not None and saved.zones["front_right"]["auto1"].mode == "search"
    only = DesignSettings.model_validate({"scheme_id": ZONED, "zones": {
        side: {"auto1": {"mode": "search"}} for side in ("front_left", "front_right")}})
    fixed = plan_search(scheme, only, GradientRequest(), SETTINGS).fixed_surfaces
    assert fixed["front_left@z1"] == fixed["front_right@z1"] == "scheme-material"
    width = _widths(doc)["front_left"]
    assert zone_places(scheme)["front_left"] == {"z1": [[0.0, width], [0.0, 1.2]], "auto1": [[0.0, width], [1.2, 2.8]]}


def test_corner_zone_areas_sit_under_the_corner_apart_from_side_wall_zones_with_the_same_ids() -> None:
    """面積記在（角名, 區代號）下：左牆也切出 z1、auto1 時，斜牆那兩區跟左牆同代號的區各算各的；兩區加起來是整面斜牆，
    左右牆整面少掉的正好是斜牆那一面（沒分區時斜牆跟著側牆算進那一面）。"""
    doc = zoned_document()
    _walls(doc)["y0"] = cast(list[dict[str, object]], cut_wall(doc, "y0", [CutBox(id="z1", u_m=(2.0, 3.0), v_m=(0.0, 1.0))])["zones"])
    areas = zone_areas(Scheme.model_validate(doc))
    whole = zone_areas(Scheme.model_validate(document()))
    widths = _widths(doc)
    for corner in ("front_left", "front_right"):
        assert areas[(corner, "z1")] == pytest.approx(widths[corner] * 1.2, abs=1e-9)
        assert areas[(corner, "auto1")] == pytest.approx(widths[corner] * 1.6, abs=1e-9)
    assert areas[("y0", "z1")] == pytest.approx(1.0, abs=1e-9)
    assert areas[("y0", "auto1")] == pytest.approx((2.0 - 0.9) * 2.8, abs=1e-9)
    left = sum(value for (wall, _), value in areas.items() if wall == "y0")
    assert whole[("y0", "whole_wall")] - left == pytest.approx(widths["front_left"] * 2.8, abs=1e-9)
    assert whole[("yL", "whole_wall")] - areas[("yL", "whole_wall")] == pytest.approx(widths["front_right"] * 2.8, abs=1e-9)
    draft = draft_zone_areas(doc)["front_right"]
    assert draft == {"z1": pytest.approx(widths["front_right"] * 1.2), "auto1": pytest.approx(widths["front_right"] * 1.6)}


def test_front_corners_pair_the_same_zone_and_different_cuts_are_told_plainly() -> None:
    """左右對稱：前左↔前右同一區配成一對（只配交給搜尋的區）；兩面切法不一樣不配，各講一句白話、不露代號。"""
    paired = pair_zones(Scheme.model_validate(_treated()), _design(), _same)
    assert [(pair.first, pair.second) for pair in paired.pairs] == [("front_left@auto1", "front_right@auto1")]
    assert not paired.missed
    odd = zoned_document()
    lower, upper = _cells(odd, "front_left")
    lower["v_m"], upper["v_m"] = [0.0, 1.0], [1.0, 2.8]
    apart = pair_zones(Scheme.model_validate(odd), _design(), _same)
    assert not apart.pairs
    assert [item.summary for item in apart.missed] == ["右前斜牆切法跟這一面不一樣，各自調", "左前斜牆切法跟這一面不一樣，各自調"]
    for item in apart.missed:
        _plain(item.summary)
        _plain(item.detail.replace("{first}", ""))


# ---- 第三階段計畫與工作清單（f、g） ----

@pytest.mark.parametrize("ends", ["front", "back"])
@pytest.mark.parametrize("front", FRONTS)
def test_stage_three_plan_lists_corner_zone_patches_with_checked_mirror_ties(front: Front, ends: Ends) -> None:
    """四面都當過前牆、前後兩端都切：斜牆分區照面片代號（角名@區代號）排在六面後面，固定的照方案材料、搜尋的帶深度上限；
    綁定表左右同一區一對，開跑前那一套斜牆檢查（``checked_corner_ties``）收下。"""
    scheme = Scheme.model_validate(_treated(front, ends))
    plan = plan_search(scheme, _design(ends), GradientRequest(), SETTINGS)
    left, right = f"{ends}_left", f"{ends}_right"
    patches = (f"{left}@z1", f"{left}@auto1", f"{right}@z1", f"{right}@auto1")
    assert plan.surfaces == ("floor", "ceiling", "x0", "xL", "y0", "yL", *patches)
    assert plan.modes[-4:] == ("fixed", "search", "fixed", "search")
    assert {key: value for key, value in plan.fixed_surfaces.items() if "@" in key} == {
        f"{left}@z1": "scheme-material", f"{right}@z1": "scheme-material"}
    assert plan.max_depths == {f"{left}@auto1": 0.15, f"{right}@auto1": 0.15}
    assert plan.ties == ((f"{left}@auto1", f"{right}@auto1"),)
    checked_corner_ties(scheme.scene.plan, scheme.scene.room_m, plan.ties)


def test_stage_three_preview_names_the_corner_walls(tmp_path: Path) -> None:
    """第三階段頁的預覽：牆名表多了切了分區的兩面斜牆，面片名照斜牆叫；沒分區的方案跟六面牆名逐字相同。"""
    write_demo(tmp_path)
    (tmp_path / "designs").mkdir()
    scheme = Scheme.model_validate_json((tmp_path / "schemes" / f"{ZONED}.json").read_text(encoding="utf-8"))
    write_design(tmp_path, _design(), scheme)
    names = cast(dict[str, str], plan_page(_jobs(tmp_path, FakeLauncher()), ZONED)["wall_names"])
    assert (names["front_left"], names["front_right"]) == ("左前斜牆", "右前斜牆")
    from aosr.gui.wall_words import face_words

    assert zone_words("front_left", "z1", face_words(scheme)) == "左前斜牆「z1」"
    plain = Scheme.model_validate(document())
    assert face_words(plain) == wall_words(plain)


# ---- 04 結果頁與施工清單、替身分格（h、i） ----

def test_result_rows_and_build_list_give_each_corner_zone_its_own_place() -> None:
    """04 逐區表每一區斜牆一列（位置、尺寸、面積），兩區面積加起來是整面斜牆；基準把貼棉那一區換回原牆、其餘照舊；
    施工清單一個做法一行，兩角下面那一區各一塊（u 是區寬、v 是那一區的高度）。"""
    treated = Scheme.model_validate(_treated())
    design = _design()
    baseline = derive_baseline(treated, settings=design)
    rows = [(row.wall, row.zone, row.place, row.size, row.area, row.mode)
            for row in zone_rows(baseline, design, treated) if "斜牆" in row.wall]
    lower = ("沿斜牆 0.00–1.27、高度 0.00–1.20", "1.27 × 1.20 m", "1.53 m²", "固定這一組材料")
    upper = ("沿斜牆 0.00–1.27、高度 1.20–2.80", "1.27 × 1.60 m", "2.04 m²", "交給搜尋")
    assert rows == [(wall, zone, *words) for wall in ("左前斜牆", "右前斜牆") for zone, words in (("z1", lower), ("auto1", upper))]
    assert [(item.corner, item.zone_id, item.design == item.baseline) for item in baseline.corners] == [
        ("front_left", "z1", False), ("front_left", "auto1", True), ("front_right", "z1", False), ("front_right", "auto1", True)]
    original = _walls(zoned_document())["y0"][0]["material"]
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_zones is not None
    assert all(cell.material.model_dump(mode="json") == original for cells in plan.corner_zones.values() for cell in cells)
    listing = build_list(baseline, treated, builtin_entries())
    assert listing is not None and [(row.where_text, row.area_text) for row in listing.rows] == [("左前斜牆、右前斜牆", "3.1 m²")]
    widths = _widths(zoned_document())
    assert [(patch.wall, patch.u_m, patch.v_m) for patch in listing.rows[0].patches] == [
        ("front_left", (0.0, widths["front_left"]), (0.0, 1.2)), ("front_right", (0.0, widths["front_right"]), (0.0, 1.2))]


# ---- 斜牆實測表：構造註記與實測段（a、b、c） ----

def _mixed() -> Scheme:
    """後左斜牆切 a、b 兩區（a 是實測表）、左牆也切同名的 a 區（另一張實測表）、後右斜牆 01 給整面實測表、右牆整面實測表。"""
    data = _corner_zoned(measured(), _constant(3600.0), side=True).model_dump(mode="json")
    data["scene"]["plan"]["corner_materials"] = {"back_right": {"material": _second_table()}}
    data["scene"]["surface_zones_by_wall"]["yL"] = [{"area": "whole_wall", "material": measured()}]
    return Scheme.model_validate(data)


@cache
def _mixed_result() -> SchemeResult:
    with runtime.double_precision():
        return _run(_mixed(), load_capabilities(config_path("capabilities.toml")))


def test_measured_corner_zone_reaches_the_result_page_notes_and_tables() -> None:
    """04 頁：斜牆那一區的實測表有自己的實測段（表頭寫「左後斜牆（a 區）」）、構造註記也照那一區的材料列；
    左牆同名 a 區、後右斜牆整面、右牆整面照舊各歸各的（對照）。都不露角名或子圖層名。"""
    result = _mixed_result()
    views = build_measured_view(result)
    assert views is not None
    heads = {view.wall_name: view.header_lines[0] for view in views}
    assert list(heads) == ["右牆", "右後斜牆", "左後斜牆（a 區）", "左牆（a 區）"]
    assert heads["左後斜牆（a 區）"].startswith("左後斜牆（a 區）：實測表涵蓋 100–1000 Hz；100 Hz 以下與 1000 Hz 以上是模型補值")
    assert heads["右後斜牆"].startswith("右後斜牆：實測表涵蓋 200–2000 Hz；")
    assert all(view.rows for view in views)
    notes = construction_notes(result)
    assert [line.split("：", 1)[0] for line in notes] == ["左牆（分區）模型補值", "右牆", "左後斜牆（a 區）", "右後斜牆"]
    assert notes[2] == ("左後斜牆（a 區）：模型補值：實測表涵蓋 100–1000 Hz，表外以底構造計算；"
                        "模型補值頻點 20–99.5 Hz、1000.5–11313.5 Hz")
    for line in (*notes, *heads, *heads.values()):
        _plain(line)


# ---- 03 頁切斜牆、01 改切角的兩支請求 ----

def test_cutting_a_corner_returns_its_zones_and_the_mirrored_twin(tmp_path: Path) -> None:
    """切一面沒動過的斜牆：分區照斜牆座標、補滿的那一區照側牆材料，跟示範房（不經這一支建的）逐位相同；開著「兩邊一起畫」
    對面那一角一起切。沒畫框（選整面）時整面變成一區蓋滿整面的矩形。"""
    with _client(tmp_path) as client:
        for box in (LOW_BOX, SIDE_BOX):
            status, reply = _post(client, "/api/corner-zone-cut", {
                "scheme": document(), "corner": "front_right", "boxes": [box.model_dump(mode="json")], "mirror": True})
            walls = cast(dict[str, dict[str, object]], reply["walls"])
            expected = zoned_document(box=box)
            assert status == 200 and "message" not in reply
            assert {corner: cut["zones"] for corner, cut in walls.items()} == {
                corner: _cells(expected, corner) for corner in ("front_right", "front_left")}
        status, reply = _post(client, "/api/corner-zone-cut", {"scheme": document(), "corner": "front_left", "boxes": []})
        width = _widths(document())["front_left"]
        zones = cast(list[dict[str, object]], cast(dict[str, dict[str, object]], reply["walls"])["front_left"]["zones"])
        assert status == 200 and [(zone["area"], zone["id"], zone["u_m"], zone["v_m"]) for zone in zones] == [
            ("rectangle", "auto1", [0.0, width], [0.0, 2.8])]


def test_corner_cuts_that_cannot_be_made_say_why_in_plain_words(tmp_path: Path) -> None:
    """切不成：窄條（附要畫紅虛線的位置）、這一角沒切出斜牆，都回一句白話；對面那一角寬度不一樣時只切這一面、講一句。"""
    with _client(tmp_path) as client:
        thin = {"scheme": document(), "corner": "front_right", "boxes": [{"id": "z1", "u_m": [0.1, 1.2], "v_m": [0.0, 1.0]}]}
        status, reply = _post(client, "/api/corner-zone-cut", thin)
        words = [cast(str, reply["error"])]
        assert status == 400 and words[0].startswith("補滿後會剩一條比最小邊 0.2 公尺還窄的窄條")
        assert len(cast(list[object], reply["thin"])) == 2
        status, reply = _post(client, "/api/corner-zone-cut", {"scheme": document(), "corner": "back_right", "boxes": []})
        words.append(cast(str, reply["error"]))
        assert status == 400 and words[1] == "這一角沒有切出斜牆，先在「房間方案輸入」把這一角切出來"
        uneven = document(ends="back")
        _plan(uneven)["back_left"] = {"along_end_m": 0.6, "along_side_m": 0.6}
        status, reply = _post(client, "/api/corner-zone-cut", {
            "scheme": uneven, "corner": "back_right", "boxes": [SIDE_BOX.model_dump(mode="json")], "mirror": True})
        assert status == 200 and list(cast(dict[str, object], reply["walls"])) == ["back_right"]
        words.append(cast(str, reply["message"]))
        assert words[2] == "左後斜牆跟這一面寬度不一樣，只切了右後斜牆"
        for text in words:
            _plain(text)


def test_changing_the_chamfer_or_height_rescales_or_drops_corner_zones(tmp_path: Path) -> None:
    """01 改切角、改房高：分區照比例縮放、外緣照樣貼齊；那一角不再切出斜牆的分區拿掉、講一句白話；都沒變回空的。"""
    with _client(tmp_path) as client:
        grown = zoned_document()
        _plan(grown)["front_left"] = {"along_end_m": 0.6, "along_side_m": 0.6}
        cast(dict[str, float], _scene(grown)["room_m"])["Lz"] = 3.0
        status, reply = _post(client, "/api/corner-zone-resize", grown)
        narrow, cut = _widths(grown)["front_left"], 1.2 * 3.0 / 2.8
        zones = cast(dict[str, dict[str, dict[str, list[float]]]], reply["zones"])
        assert status == 200 and reply["dropped"] == [] and "message" not in reply
        assert zones["front_left"] == {"z1": {"u_m": [0.0, narrow], "v_m": [0.0, pytest.approx(cut)]},
                                       "auto1": {"u_m": [0.0, narrow], "v_m": [pytest.approx(cut), 3.0]}}
        assert zones["front_right"]["auto1"]["v_m"] == [pytest.approx(cut), 3.0]
        gone = zoned_document()
        _plan(gone)["front_left"] = {"along_end_m": 0.0, "along_side_m": 0.0}
        assert _post(client, "/api/corner-zone-resize", gone) == (200, {
            "zones": {}, "dropped": ["front_left"], "message": "左前斜牆不再切出斜牆，那一面的分區拿掉了"})
        assert _post(client, "/api/corner-zone-resize", zoned_document()) == (200, {"zones": {}, "dropped": []})


# ---- 散射說明、房間文字、整面材質、參考專用 ----

def test_corner_scattering_words_follow_the_side_wall_unless_the_zone_brings_its_own(tmp_path: Path) -> None:
    """斜牆分區沒自帶散射時照那一側的側牆（不是產品預設 0.1）；自帶的照它自己；側牆也沒填才是一般值。沒切過的整面斜牆
    一樣講（記在整面那一格）。限制檢查的回覆帶這一份給 03 頁（舊程式這一份方案回 500）。"""
    with _client(tmp_path) as client:
        for doc, keys in ((document(), ["whole_wall"]), (zoned_document(), ["z1", "auto1"])):
            status, reply = _post(client, "/api/zone-limits", {"scheme": doc, "design": None})
            words = cast(dict[str, dict[str, str]], reply["corner_scattering"])
            assert status == 200 and reply["status"] == "checked" and list(words["front_right"]) == keys
    from aosr.gui.corner_zone_scattering import corner_scattering

    left, right = "散射 0.35（跟左牆一樣）", "散射 0.55（跟右牆一樣）"
    assert corner_scattering(zoned_document()) == {
        "front_left": {"z1": left, "auto1": left}, "front_right": {"z1": right, "auto1": right}}
    assert corner_scattering(document()) == {"front_left": {"whole_wall": left}, "front_right": {"whole_wall": right}}
    own = zoned_document()
    _cells(own, "front_right")[0]["scattering"] = {"value": 0.42, "source": "考卷自編"}
    assert corner_scattering(own)["front_right"] == {"z1": "散射 0.42（這一區的材料自帶）", "auto1": right}
    bare = zoned_document()
    del _scene(bare)["scattering_by_wall"]
    assert corner_scattering(bare)["front_left"] == {key: "散射 0.1（左牆沒填散射，用一般值）" for key in ("z1", "auto1")}


def test_room_words_whole_corner_material_and_reference_only_see_corner_zones() -> None:
    """房間文字照六面的寫法數斜牆貼了幾塊；分了區的斜牆不再補整面材質；斜牆某一區是「鋼板直接貼在棉上」也點名那面斜牆。"""
    assert treated_words(Scheme.model_validate(_treated())) == "貼了吸音材料：左前斜牆 1 塊、右前斜牆 1 塊"
    assert treated_words(Scheme.model_validate(zoned_document())) == "牆面都是原樣，沒貼吸音材料"
    filled = cast(Doc, fill_corner_materials(zoned_document()))
    assert _plan(filled).get("corner_materials") is None
    assert _plan(filled)["corner_zones"] == _plan(zoned_document())["corner_zones"]
    bonded = zoned_document()
    _cells(bonded, "front_left")[1]["material"] = {"kind": "mounted_on_wall", "wall": _walls(bonded)["y0"][0]["material"],
                                                   "layers": [STEEL_2_5MM, MELAMINE_BONDED]}
    assert scheme_walls(Scheme.model_validate(bonded)) == ["左前斜牆"]
    assert scheme_walls(Scheme.model_validate(zoned_document())) == []


# ---- 對照組：沒分區、整面斜牆的舊方案（舊程式也綠） ----

def _old_corner() -> Doc:
    """01 給了右前斜牆整面材料（貼棉）的舊方案：沒有斜牆分區。"""
    doc = document()
    _plan(doc)["corner_materials"] = {"front_right": {"material": wool(doc)}}
    return doc


def _whole_plan(doc: Doc) -> tuple[object, ...]:
    design = DesignSettings.model_validate({"scheme_id": WHOLE, "zones": {"xL": {"whole_wall": {"mode": "search", "max_depth_m": 0.1}}}})
    plan = plan_search(Scheme.model_validate(doc), design, GradientRequest(), SETTINGS)
    return plan.surfaces, plan.modes, plan.max_depths, plan.ties


@pytest.mark.parametrize("case", ["plain", "old"])
def test_rooms_without_corner_zones_keep_their_six_walls(case: str) -> None:
    """沒分區的切角房、01 給了整面斜牆材料的舊方案：區清單、位置、面積、房間文字、第三階段計畫、04 表與
    施工清單都跟舊程式（608cacfcf 實跑抄下）一樣。"""
    doc = document() if case == "plain" else _old_corner()
    scheme = Scheme.model_validate(doc)
    walls = ("floor", "ceiling", "x0", "xL", "y0", "yL")
    assert zone_keys(scheme) == {wall: ["whole_wall"] for wall in walls}
    assert zone_places(scheme) == {wall: {} for wall in walls}
    side = 16.723818177180195 if case == "plain" else 13.159999999999997
    assert draft_zone_areas(doc)["yL"] == {"whole_wall": pytest.approx(side, abs=1e-12)}
    assert treated_words(scheme) == ("牆面都是原樣，沒貼吸音材料" if case == "plain" else "貼了吸音材料：右前斜牆整面")
    assert _whole_plan(doc) == (walls, ("fixed", "fixed", "fixed", "search", "fixed", "fixed"), {"xL": 0.1}, ())
    design = DesignSettings(scheme_id=WHOLE)
    baseline = derive_baseline(scheme, settings=design)
    assert [row.area for row in zone_rows(baseline, design, scheme)][-2:] == ["16.72 m²", "16.72 m²" if case == "plain" else "13.16 m²"]
    listing = build_list(baseline, scheme, builtin_entries())
    assert (None if listing is None else [(row.where_text, row.area_text) for row in listing.rows]) == (
        None if case == "plain" else [("右前斜牆", "3.6 m²")])
    kept = _plan(cast(Doc, fill_corner_materials(doc))).get("corner_materials")
    assert kept is None if case == "plain" else sorted(cast(dict[str, object], kept)) == ["front_right"]
