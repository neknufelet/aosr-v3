"""非長方形房間：整塊裁到平面外的分區，材料算不出來時兩條路都點名那一區，跟區的先後無關（#1454 回頭審）。

宣告了的分區照長方體那一路一樣要算得出來（材料錯了就報錯），不因為它在平面外就悄悄略過；以前的毛病是
它排第一時路徑表那一路拿它當整面牆的墊位、報成「y0」，排第二時有限元素那一路報成「floor」，都不是那一區。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.reporting.fem_slices import _checked_fem_inputs
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._surface_zone_cases import NEW, zone_document
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan

# 小松模型流阻 1000 低於手動試算下限（考卷行程沒開雙精度時也一樣算不出來）。
BAD = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "thickness_m": 0.05, "model": "komatsu", "material_class": "fibrous",
     "flow_resistivity_pa_s_m2": 1000.0, "flow_resistivity_source": "density_table"}]}
GOOD = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _scheme(out_first: bool) -> Scheme:
    """左牆（y0）到 x 5.2 就轉成斜牆；寫在 5.3–6.0 的 out 整塊在平面外。"""
    document = zone_document() | {"scheme_id": "clipped-out"}
    zones = cast(dict[str, object], cast(dict[str, object], document["scene"])[NEW])
    cells = [{"area": "rectangle", "id": "out", "u_m": [5.3, 6.0], "v_m": [0.0, 3.0], "material": BAD},
             {"area": "rectangle", "id": "in", "u_m": [0.0, 5.3], "v_m": [0.0, 3.0], "material": GOOD}]
    zones["y0"] = cells if out_first else cells[::-1]
    return _with_plan(Scheme.model_validate(document),
                      _plan(back_left=BACK_CUT, corner_materials={"back_left": {"material": GOOD}}))


PASTED_100MM: dict[str, object] = {"kind": "mounted_on_wall", "layers": [{"kind": "air", "thickness_m": 0.10}], "wall": GOOD}


def _outside_ceiling(material: dict[str, object]) -> Scheme:
    """左後角切掉 0.8×0.8 公尺（back_left）：天花上 x 5.6–6.0、y 0–0.2 那一小塊 a 整塊在房間殼外（面積 0）；
    其餘兩塊 b、c 把天花蓋滿。a 放 `material`，b、c 是原牆。"""
    document = zone_document() | {"scheme_id": "clipped-out"}
    zones = cast(dict[str, object], cast(dict[str, object], document["scene"])[NEW])
    zones["ceiling"] = [{"area": "rectangle", "id": "a", "u_m": [5.6, 6.0], "v_m": [0.0, 0.2], "material": material},
                        {"area": "rectangle", "id": "b", "u_m": [0.0, 5.6], "v_m": [0.0, 4.0], "material": GOOD},
                        {"area": "rectangle", "id": "c", "u_m": [5.6, 6.0], "v_m": [0.2, 4.0], "material": GOOD}]
    return _with_plan(Scheme.model_validate(document),
                      _plan(back_left=BACK_CUT, corner_materials={"back_left": {"material": GOOD}}))


def test_a_zone_fully_outside_the_room_does_not_block_the_search() -> None:
    """逐塊審主線第五步 Astra 5b 5-09：完全在房間外（面積 0）的區照樣能擋整件搜尋。修前那一區貼了 10 cm、上限 5 cm，
    開跑計畫就拒收；修後面積 0 的區不算數，不因它拒收。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(PASTED_100MM)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search"}}, "ceiling": {"a": {"mode": "fixed", "max_depth_m": 0.05}}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    plan_search(scheme, design, GradientRequest(), settings, pair=False)


@pytest.mark.parametrize("unusable", ["floor_only", "catalog", "unknown", "backing_mount", "request_depth"])
def test_a_zero_area_search_zone_with_an_unusable_candidate_does_not_block(unusable: str) -> None:
    """5-09：房外的 ceiling@a 不參與候選、面別、型錄、背材與開跑深度檢查；房內仍有正常搜尋區。"""
    from pydantic import TypeAdapter
    from aosr.config.material_gradient import MOUNT_RIGID, load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import LibraryEntry
    from tests.engine._construction_cases import construction

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    entry: LibraryEntry = TypeAdapter(LibraryEntry).validate_python(construction("rigid", "floor", id="panel", label="地板專用板"))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    targets = library_depth_targets(settings, [entry])
    candidate = {"floor_only": "panel", "catalog": "gypsum_double_13mm_stud", "unknown": "missing"}.get(unusable, "panel")
    outside: dict[str, object] = {"mode": "search", "allowed": ["none", candidate]}
    request = GradientRequest()
    if unusable in {"backing_mount", "request_depth"}:
        outside.update(allowed=["glass_wool_48k"], backing_entry="panel", backing_wall=GOOD)
        request = (GradientRequest(mount=MOUNT_RIGID) if unusable == "backing_mount" else
                   GradientRequest(max_depths={"ceiling": {"a": 0.08}}))
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}}, "ceiling": {"a": outside}}})
    refusal = None
    try:
        plan_search(scheme, design, request, settings, frozenset(targets.fixed), depth_targets=targets, pair=False)
    except PlanRefused as error:
        refusal = error
    assert refusal is None, str(refusal)


def test_a_zero_area_search_zone_keeps_its_own_mode_in_the_plan() -> None:
    """面積為零只略過檢查，開跑預覽仍要保留使用者設定的搜尋做法。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "allowed": ["glass_wool_48k"]}}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    plan = plan_search(scheme, design, GradientRequest(), settings, pair=False)

    assert plan.modes[plan.surfaces.index("ceiling@a")] == "search"
    assert "ceiling@a" not in plan.fixed_surfaces


@pytest.mark.parametrize("hung", [False, True])
def test_the_engine_lays_out_what_the_page_planned_around_a_zero_area_zone(hung: bool) -> None:
    """#2243：頁面把房外那一區照樣記成搜尋（上一題），引擎收到同一份計畫要排得出整間：那一區沒有切面、也不換材料，
    房裡那面照搜。修前預覽放行，計算一開始就停在「不在房間殼裡，不能有切面」。那一區貼了 10 公分的材料也一樣。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.geometry.patch_keys import surface_id
    from aosr.gradient.direct_cuts import wall_cuts
    from aosr.gradient.direct_plan import planned
    from aosr.gradient.result_documents import StartRequest
    from aosr.gui.gradient_plan import GradientRequest, plan_search
    from aosr.gui.zone_design import DesignSettings
    from aosr.reporting.scheme_coordinates import scheme_slab_room

    scheme = _outside_ceiling(PASTED_100MM if hung else GOOD)
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "allowed": ["glass_wool_48k"], "max_depth_m": 0.2}}}})
    path = config_path("material_gradient.toml")
    plan = plan_search(scheme, design, GradientRequest(), load_material_gradient_settings(path), pair=False)
    assert plan.modes[plan.surfaces.index("ceiling@a")] == "search"
    setup = planned(scheme, StartRequest(
        input_version="v", scheme_path="", purpose=scheme.purpose, settings_path=str(path), capabilities_path=str(config_path("capabilities.toml")),
        presets=plan.presets, mount=plan.request.mount, fixed_surfaces=plan.fixed_surfaces, max_depths=plan.max_depths,
        allowed_targets=plan.allowed, ties=plan.ties, ranges=plan.ranges))
    cuts = wall_cuts(setup)
    room = scheme_slab_room(setup.room.scheme, cuts.slabs, frequencies_hz=(50.0,), source_version="v")
    assert [surface_id(patch.key) for patch in room.patches if patch.layer is None] == ["ceiling@a"]
    assert list(setup.starts) == ["x0"] and {surface_id(key) for key, (places, _) in cuts.slabs.items() if places} == {"x0"}


def test_a_lining_on_a_zone_with_no_wall_in_the_room_is_left_alone() -> None:
    """房外那一區不會搜：上面貼著的不當成要換掉的舊貼層，連同房裡一起貼著、要搜的那一面時，只拆房裡那一面（#2260）。"""
    from aosr.gui.gradient_plan import wall_start
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(PASTED_100MM)
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search"}}, "ceiling": {"a": {"mode": "search"}}}})
    assert wall_start(scheme, design) == (scheme, design)
    document = scheme.model_dump(mode="json")
    zone, = document["scene"]["surface_zones_by_wall"]["x0"]
    wall, zone["material"] = zone["material"], {**PASTED_100MM, "wall": zone["material"]}
    lined = type(scheme).model_validate(document)
    found = wall_start(lined, design)[0].model_dump(mode="json")["scene"]["surface_zones_by_wall"]
    assert found["x0"][0]["material"] == wall and found["ceiling"] == document["scene"]["surface_zones_by_wall"]["ceiling"]


@pytest.mark.parametrize("switch", ["on", "off"])
@pytest.mark.parametrize("inside", [False, True], ids=["房裡沒貼", "房裡也貼著"])
def test_a_lining_outside_the_room_does_not_stop_a_mirrored_search(tmp_path: Path, switch: str, inside: bool) -> None:
    """房外兩塊天花（左右各一、互為鏡像）貼著一層又設成搜尋，前牆左右兩塊在房裡（#2260）：左右對稱開著關著都開得了，跟房外沒貼的
    那一份同一組參數；房外的原樣留在快照、不配對，前牆照樣配成一對。要搜的全在房外時，照講房外那個原因。"""
    from aosr.gui.zone_design import DesignSettings
    from tests.engine._direct_gui_cases import _direct_room, _direct_serve
    from tests.engine._zone_symmetry_room import searching

    def room(lined: bool) -> Scheme:
        document = zone_document() | {"scheme_id": "clipped-out"}
        # 借來的房間喇叭與座位偏左 10 公分，移到正中，左右才照得出鏡像。
        for speaker in cast(dict[str, dict[str, float]], document["speakers"]).values():
            speaker["y"] += 0.1
        for point in cast(list[dict[str, list[float]]], cast(dict[str, object], document["receiver_set"])["points"]):
            point["position_m"][1] += 0.1
        zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
        out = PASTED_100MM if lined else GOOD
        cells = [("a", (5.6, 6.0), (0.0, 0.2), out), ("d", (5.6, 6.0), (3.8, 4.0), out), ("b", (0.0, 5.6), (0.0, 4.0), GOOD),
                 ("c", (5.6, 6.0), (0.2, 3.8), GOOD)]
        zones["ceiling"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": v, "material": material} for name, u, v, material in cells]
        zones["x0"] = [{"area": "rectangle", "id": name, "u_m": u, "v_m": (0.0, 3.0), "material": PASTED_100MM if inside and name == "l" else GOOD}
                       for name, u in (("l", (0.0, 2.0)), ("r", (2.0, 4.0)))]
        return _with_plan(Scheme.model_validate(document), _plan(back_left=BACK_CUT, back_right=BACK_CUT, corner_materials={
            corner: {"material": GOOD} for corner in ("back_left", "back_right")}))

    def asked(zones: dict[str, list[str]]) -> DesignSettings:
        return DesignSettings.model_validate(searching(zones, scheme_id="clipped-out", **({} if switch == "on" else {"left_right_symmetry": "off"})))

    plans = []
    for lined in (True, False):
        with _direct_serve(_direct_room(tmp_path / str(lined), room(lined), asked({"x0": ["l", "r"], "ceiling": ["a", "d"]}))) as page:
            answer = page.plan("clipped-out")
            assert answer.status_code == 200, answer.text
            job_id = page.start(answer.json()).json()["job_id"]
            plans.append(json.loads((page.data_dir / "gradient" / job_id / "job.json").read_bytes())["plan"])
            kept = json.loads((page.data_dir / "gradient" / job_id / "scheme.json").read_bytes())["scene"][NEW]
            assert kept["ceiling"] == room(lined).model_dump(mode="json")["scene"][NEW]["ceiling"]
            assert [zone["material"]["kind"] for zone in kept["x0"]] == ["constant_impedance"] * 2
    assert plans[0] == plans[1] and plans[0].get("ties") == ([["x0@l", "x0@r"]] if switch == "on" else None)
    with _direct_serve(_direct_room(tmp_path / "nothing", room(True), asked({"ceiling": ["a", "d"]}))) as page:
        refused = page.plan("clipped-out")
        assert refused.status_code == 400 and "沒有一區可以搜" in refused.json()["error"]["message"], refused.text
        assert "左右對稱" not in refused.json()["error"]["message"]


@pytest.mark.parametrize("switch", ["on", "off"])
def test_a_lining_on_a_zone_too_narrow_to_hold_it_is_still_named(tmp_path: Path, switch: str) -> None:
    """切角只留一絲在房裡、貼著一層的搜尋區（#2260 不放寬）：左右對稱開著關著都照舊點名太窄拒收，不說成對稱的問題。"""
    from aosr.gui.zone_design import DesignSettings
    from tests.engine._direct_gui_cases import _direct_room, _direct_serve
    from tests.engine._zone_symmetry_room import searching
    from tests.engine.test_direct_slanted_and_corner_walls import CLOTH_70MM, NARROW, _cut_room

    cut, wall, cells = NARROW["tail"]
    scheme = _cut_room({wall: cells}, {f"{wall}@out": CLOTH_70MM}, cut=cut)
    design = searching({wall: ["in", "out"]}, scheme_id=scheme.scheme_id, **({} if switch == "on" else {"left_right_symmetry": "off"}))
    with _direct_serve(_direct_room(tmp_path / "data", scheme, DesignSettings.model_validate(design))) as page:
        refused = page.plan(scheme.scheme_id)
    said = refused.json()["error"]["message"]
    assert refused.status_code == 400 and "「out」" in said and "在房間裡太窄" in said and "左右對稱" not in said, said


def test_a_zero_area_search_zone_does_not_hand_its_range_to_the_engine() -> None:
    """房外搜尋區的範圍不交給命令列重核，房內搜尋區的範圍照帶。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.depth_fit import ZoneRange
    from aosr.gui.gradient_plan import GradientRequest, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    ranged = {"mode": "search", "allowed": ["glass_wool_48k"],
              "ranges": {"glass_wool_48k": {"porous_m": [0.05, 0.1]}}}
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": ranged}, "ceiling": {"a": ranged}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    plan = plan_search(scheme, design, GradientRequest(), settings, pair=False)

    assert "ceiling@a" not in plan.ranges
    assert plan.ranges["x0"] == {"glass_wool_48k": ZoneRange(porous_m=(0.05, 0.1))}


def test_a_zero_area_search_zone_keeps_its_allowed_list() -> None:
    """房外搜尋區仍照原准用清單走，不能讓替身誤判成走得到全部家族。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient.start_config import reachable_families
    from aosr.gui.gradient_plan import GradientRequest, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "allowed": ["glass_wool_48k"]}}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    plan = plan_search(scheme, design, GradientRequest(family="glass_wool_24k"), settings, pair=False)

    assert plan.allowed.get("ceiling@a") == ("glass_wool_48k",)
    search_surfaces = [surface for surface, mode in zip(plan.surfaces, plan.modes, strict=True) if mode == "search"]
    assert reachable_families(settings, search_surfaces, plan.allowed) == {"glass_wool_48k"}
    assert plan.presets[plan.surfaces.index("ceiling@a")] == "glass_wool_48k_50mm_gap50"


@pytest.mark.parametrize("keep_family", [True, False])
def test_a_zero_area_zone_list_with_a_deleted_code_does_not_reach_the_engine(keep_family: bool) -> None:
    """房外搜尋區拿掉材料庫已刪的代號；清空後改用照面別濾過的預設清單。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings
    from aosr.gui.zone_targets import default_candidates

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    given = ["glass_wool_48k", "old_board"] if keep_family else ["old_board"]
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "allowed": given}}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    targets = library_depth_targets(settings, [])
    plan = None
    refusal = None
    try:
        plan = plan_search(scheme, design, GradientRequest(), settings, frozenset(targets.fixed), depth_targets=targets, pair=False)
    except PlanRefused as error:
        refusal = error

    assert refusal is None, str(refusal)
    assert plan is not None
    allowed = plan.allowed["ceiling@a"]
    assert "old_board" not in allowed
    assert "fixed:old_board" not in allowed
    assert "glass_wool_48k" in allowed
    if not keep_family:
        assert allowed == default_candidates(targets, "ceiling")


def test_a_zero_area_zone_list_does_not_add_a_product_its_family_covers() -> None:
    """房外搜尋區同時選家族與同族成品時，成品不另變成固定材料候選。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, library_depth_targets, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    member = settings.family_by_id("glass_wool_48k").template_preset
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "allowed": ["glass_wool_48k", member]}}}})
    targets = library_depth_targets(settings, [])
    plan = plan_search(scheme, design, GradientRequest(), settings, frozenset(targets.fixed), depth_targets=targets, pair=False)

    allowed = plan.allowed["ceiling@a"]
    assert not any(target.startswith("fixed:") for target in allowed)
    assert "glass_wool_48k" in allowed


def test_a_zero_area_zone_does_not_hand_over_a_fixed_product_too_deep_for_it() -> None:
    """房外區即使勾了比上限深的獨立固定成品，也只把家族交給引擎。"""
    from pydantic import TypeAdapter
    from aosr.config.construction_presets import load_construction_presets
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import LibraryEntry, fixed_surface
    from tests.engine._construction_cases import construction

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    entry: LibraryEntry = TypeAdapter(LibraryEntry).validate_python(construction(
        "rigid", "ceiling_build", id="deep_panel", label="獨立固定成品", product=True,
        layers=[{"kind": "air", "thickness_m": 0.10}]))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    assert all(entry.id != family.id and entry.id not in family.presets for family in settings.family)
    entries = [entry]
    targets = library_depth_targets(settings, entries)
    fixed_ids = frozenset((*(preset.id for preset in load_construction_presets(config_path("construction_presets.toml"))),
                           *(item.id for item in entries if fixed_surface(item) is not None)))
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "max_depth_m": 0.05, "allowed": ["glass_wool_48k", entry.id]}}}})
    plan = None
    refusal = None
    try:
        plan = plan_search(scheme, design, GradientRequest(), settings, fixed_ids, depth_targets=targets, pair=False)
    except PlanRefused as error:
        refusal = error

    assert refusal is None, str(refusal)
    assert plan is not None
    allowed = plan.allowed["ceiling@a"]
    assert not any(target.startswith("fixed:") for target in allowed), allowed
    assert "glass_wool_48k" in allowed


def test_a_zero_area_zone_with_only_fixed_products_does_not_block() -> None:
    """房外區只勾固定成品時，改交照面別濾過的預設清單，不能因為排不出起點擋開跑。"""
    from pydantic import TypeAdapter
    from aosr.config.construction_presets import load_construction_presets
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
    from aosr.gui.zone_areas import draft_zone_areas
    from aosr.gui.zone_design import DesignSettings
    from aosr.gui.zone_targets import default_candidates
    from aosr.materials.library import LibraryEntry, fixed_surface
    from tests.engine._construction_cases import construction

    scheme = _outside_ceiling(GOOD)
    assert draft_zone_areas(scheme.model_dump(mode="json"))["ceiling"]["a"] == 0.0
    entry: LibraryEntry = TypeAdapter(LibraryEntry).validate_python(construction(
        "rigid", "ceiling_build", id="deep_panel", label="獨立固定成品", product=True,
        layers=[{"kind": "air", "thickness_m": 0.10}]))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    entries = [entry]
    targets = library_depth_targets(settings, entries)
    fixed_ids = frozenset((*(preset.id for preset in load_construction_presets(config_path("construction_presets.toml"))),
                           *(item.id for item in entries if fixed_surface(item) is not None)))
    design = DesignSettings.model_validate({"scheme_id": "clipped-out", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k"]}},
        "ceiling": {"a": {"mode": "search", "max_depth_m": 0.05, "allowed": [entry.id]}}}})
    plan = None
    refusal = None
    try:
        plan = plan_search(scheme, design, GradientRequest(), settings, fixed_ids, depth_targets=targets, pair=False)
    except PlanRefused as error:
        refusal = error

    assert refusal is None, str(refusal)
    assert plan is not None
    assert plan.allowed["ceiling@a"] == default_candidates(targets, "ceiling")


def test_a_vpr_zone_fully_outside_the_room_is_not_marked_reference_only() -> None:
    """同一條的另一半：只在面積 0 的那一區放「鋼板直接貼在棉上」的構造，結果不該標成「VPR 只能參考」。"""
    from aosr.gui.reference_only import scheme_walls
    from tests.engine._bonded_backing_cases import BONDED_VPR

    assert scheme_walls(_outside_ceiling(BONDED_VPR)) == []


@pytest.mark.parametrize("out_first", [True, False])
def test_clipped_zone_with_a_bad_material_is_named_on_both_lanes(capabilities: CapabilityTable, out_first: bool) -> None:
    """抓：錯誤訊息點名整面牆（y0）或別的牆（floor），使用者找不到是哪一區。"""
    scheme = _scheme(out_first)
    with pytest.raises(ValueError, match="^y0 分區 out："):
        _checked_fem_inputs(scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    with pytest.raises(ValueError, match="y0 分區 out："):
        _run(scheme, capabilities)
