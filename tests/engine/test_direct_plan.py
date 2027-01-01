"""#2208 M2：一場直解搜尋的設定與切面——每一片從哪裡開始、換得到什麼、要切在哪裡，收不下的點名哪一片。

答案全部手算：產品棉的厚度是 50／100／150／200 mm、總深上限 300 mm、薄層至少 20 mm、有空腔的至少三片薄層。
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, FabricLayer, Layer, MountedOnWall, PorousLayer, SurfaceMaterial,
)
from tests.engine import _direct_case as case
from tests.engine._old_job_case import Record

if TYPE_CHECKING:
    from aosr.gradient.direct_cuts import WallCuts
    from aosr.gradient.direct_plan import SearchSetup
    from aosr.gradient.result_documents import StartRequest
    from aosr.reporting.scheme import Scheme

START = "glass_wool_48k_50mm_gap50"
WALL = ConstantImpedance(impedance_pa_s_m=case.WALLS[Wall.X0])
WOOL = case.wool()
CLOTH = FabricLayer(surface_mass_kg_m2=0.2, flow_resistance_pa_s_m=300.0)
FULL = (0.05, 0.10, 0.15, 0.20, 0.30)


def _scheme(zones: Mapping[str, SurfaceMaterial] | None = None) -> Scheme:
    """公開小房；``zones`` 換掉前牆那兩區的材料，沒給就是裸牆。"""
    from aosr.reporting.scheme import scheme_from_document

    document = json.loads(json.dumps(case.scheme_document(bare=True)))
    for zone in cast("dict[str, list[Record]]", document["scene"]["surface_zones_by_wall"])["x0"]:
        material = (zones or {}).get(str(zone["id"]))
        if material is not None:
            zone["material"] = material.model_dump(mode="json")
    return scheme_from_document(document)


def _request(scheme: Scheme, *, searched: Mapping[str, str | None] | None = None, **changes: object) -> StartRequest:
    """``searched``：交給搜尋的片從哪個構造開始（None 是從原本的牆）；其餘照方案。"""
    from aosr.gradient.result_documents import StartRequest

    starts = {"x0@a": START} if searched is None else dict(searched)
    fields: Record = {
        "input_version": "v-a", "scheme_path": "scheme.json", "purpose": scheme.purpose,
        "settings_path": str(config_path("material_gradient.toml")), "capabilities_path": str(config_path("capabilities.toml")),
        "presets": tuple(starts.get(name) for name in case.NAMES), "mount": "on_wall",
        "fixed_surfaces": {name: "scheme-material" for name in case.NAMES if name not in starts}}
    return StartRequest.model_validate(fields | changes)


def _setup(scheme: Scheme | None = None, **changes: object) -> SearchSetup:
    from aosr.gradient.direct_plan import planned

    scheme = scheme or _scheme()
    return planned(scheme, _request(scheme, **changes))  # type: ignore[arg-type]  # expires=2027-12-31 reason=``searched`` 與請求的其他格同一包轉交，型別由請求自己核


def _cuts(setup: SearchSetup) -> tuple[dict[str, tuple[float, ...]], WallCuts]:
    from aosr.gradient.direct_cuts import wall_cuts

    found = wall_cuts(setup)
    return {setup.room.names[key]: cuts for key, (cuts, _) in found.slabs.items() if cuts}, found


def _near(found: Mapping[str, tuple[float, ...]], hand: Mapping[str, tuple[float, ...]]) -> bool:
    return found.keys() == hand.keys() and all(found[name] == pytest.approx(hand[name], abs=1e-12) for name in hand)


# ---- 兩邊各寫一份的常數與判法要一直相同 ----

def test_the_light_side_copies_of_the_mesh_rules_stay_equal() -> None:
    from aosr.geometry import slab_room_mesh
    from aosr.gradient import direct_cuts

    assert (direct_cuts.MIN_SLAB_M, direct_cuts.CAVITY_SLABS) == (slab_room_mesh.MIN_SLAB_THICKNESS_M, slab_room_mesh.MIN_CAVITY_SLABS)


BONDED = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=16000.0, material_class="fibrous", frame_compression_modulus_pa=2e5, frame_loss_factor=0.1)
BOARD = BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=0.0)


@pytest.mark.parametrize(("layers", "cloth"), [
    ((CLOTH, WOOL, AirLayer(thickness_m=0.07)), {0.12}), ((WOOL, CLOTH, AirLayer(thickness_m=0.07)), {0.07}),
    ((WOOL, AirLayer(thickness_m=0.05)), set()), ((WOOL, CLOTH), set()), ((CLOTH, BOARD, AirLayer(thickness_m=0.07)), set()),
    ((BOARD, BONDED), set())],
    ids=["布在最外面", "布在棉後面", "沒有布", "布貼著牆", "布後面有板", "有板黏著的棉"])
def test_only_cloth_inside_a_volume_lining_needs_a_cut(layers: tuple[Layer, ...], cloth: set[float]) -> None:
    """布要切面托住的條件跟材料那一支同一個判法：整塊照體積算才是；有板的整塊看前表面。"""
    from aosr.gradient.direct_cuts import cloth_depths
    from aosr.materials.volume_coefficients import is_volume_lining

    found = cloth_depths(layers)
    assert sorted(found) == pytest.approx(sorted(cloth))
    if any(isinstance(layer, BoardLayer) for layer in layers):
        assert not is_volume_lining(MountedOnWall(layers=layers, wall=WALL)) and not found


# ---- 切面 ----

def test_the_searched_zone_is_cut_at_every_product_thickness_and_the_cap() -> None:
    """搜得到三種棉、空腔 0～250 mm：每一種產品厚度一個面，加上總深上限；空腔調得動的那一片記在案。"""
    setup = _setup()
    found, cuts = _cuts(setup)
    assert _near(found, {"x0@a": FULL}) and not cuts.cloth
    assert {setup.room.names[key] for key in cuts.cavity} == {"x0@a"}
    assert setup.starts == {"x0@a": START} and setup.placed.keys() == set(case.NAMES) - {"x0@a"}


@pytest.mark.parametrize(("cap", "hand"), [
    (0.08, (0.025, 0.05, 0.08)),  # 兩個面隔 30 mm，只有兩片：最厚那一片 50 mm 再對分
    (0.12, (0.05, 0.10, 0.12)),
    (0.055, (0.02, 0.04, 0.06)),  # 上限要放得下三片 20 mm，往深處挪 5 mm；50 mm 那一面離它太近不留
    (0.30, FULL)], ids=["80 mm", "120 mm", "55 mm", "照家族"])
def test_a_shallower_cap_still_leaves_three_slabs_for_the_cavity(cap: float, hand: tuple[float, ...]) -> None:
    found, _ = _cuts(_setup(max_depths={"x0@a": cap}))
    assert _near(found, {"x0@a": hand})


def test_neighbouring_zones_share_one_set_of_cuts() -> None:
    """隔壁區已經貼了 30 mm 棉、背後 60 mm 空腔：它的兩個面跟著進來，搜尋那一區的面避開 20 mm 以內的，兩區逐一對齊；
    空腔不調也一樣至少三片：最厚的那一片（60 mm 空腔）對分。"""
    lined = MountedOnWall(layers=(case.wool().model_copy(update={"thickness_m": 0.03}), AirLayer(thickness_m=0.06)), wall=WALL)
    setup = _setup(_scheme({"b": lined}))
    found, cuts = _cuts(setup)
    # 兩個上限（300、90 mm）先定；其餘由深到淺：200、150 留下，100 離 90 太近不留，60 留下，50 離 60 太近不留。
    assert _near(found, {"x0@b": (0.03, 0.06, 0.09), "x0@a": (0.03, 0.06, 0.09, 0.15, 0.20, 0.30)})
    assert {setup.room.names[key] for key in cuts.cavity} == {"x0@a", "x0@b"}


@pytest.mark.parametrize(("wool_m", "air_m", "hand"), [
    (0.03, 0.06, (0.03, 0.06, 0.09)),  # 空腔對分
    (0.05, 0.10, (0.05, 0.10, 0.15)),
    (0.03, 0.09, (0.045, 0.09, 0.12)),  # 差一片就只對分，不多切
    (0.04, 0.0, (0.04,)),  # 沒有空腔：照舊一片
    (0.025, 0.025, (0.025, 0.05, 0.07)),  # 兩片都薄到不能再分：材料的兩個面不動，前面多留 20 mm 空氣
    (0.03, 0.03, (0.03, 0.06, 0.08)),
    (0.01, 0.015, (0.025, 0.045, 0.065))], ids=["30+60", "50+100", "30+90", "只有棉", "25+25", "30+30", "10+15"])
def test_a_fixed_lining_with_a_cavity_gets_three_slabs_too(wool_m: float, air_m: float, hand: tuple[float, ...]) -> None:
    """不搜的那一區也貼著帶空腔的材料：一樣至少三片、一樣記在案，原本收得下的淺貼材照樣收得下；交給網格的切面就是這一份。"""
    from aosr.geometry.slab_room_mesh import MIN_CAVITY_SLABS

    layers: tuple[Layer, ...] = (case.wool().model_copy(update={"thickness_m": wool_m}), *((AirLayer(thickness_m=air_m),) if air_m else ()))
    setup = _setup(_scheme({"b": MountedOnWall(layers=layers, wall=WALL)}), searched={"xL": None}, allowed_targets={"xL": ("none",)})
    found, cuts = _cuts(setup)
    assert _near(found, {"x0@b": hand}) and (len(hand) >= MIN_CAVITY_SLABS or not air_m)
    assert {setup.room.names[key] for key in cuts.cavity} == ({"x0@b"} if air_m else set())
    cap, = (limit for places, limit in cuts.slabs.values() if places)
    assert cap == pytest.approx(hand[-1])


def test_a_thin_fixed_cavity_beside_a_searched_zone_keeps_everyone_aligned() -> None:
    """隔壁區的淺貼材放不下三片：往房間多留的那一刀兩區都有；搜尋那一區自己的面一個不少。"""
    lined = MountedOnWall(layers=(case.wool().model_copy(update={"thickness_m": 0.025}), AirLayer(thickness_m=0.025)), wall=WALL)
    found, _ = _cuts(_setup(_scheme({"b": lined})))
    assert _near(found, {"x0@b": (0.025, 0.05, 0.07), "x0@a": (0.025, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30)})


def test_the_mesh_input_carries_the_fixed_cavity_on_its_list() -> None:
    """切面、上限與「可能有空腔」的名冊一路交到網格那一支；那一支自己再核一次至少三片。"""
    import jax

    from aosr.geometry.patch_keys import surface_id
    from aosr.gradient.direct_start import search_plan
    from tests.engine._direct_case import mounted

    scheme = _scheme({"b": mounted()})
    with jax.enable_x64(True):
        plan = search_plan(scheme, _request(scheme), source_version="v")
    assert {surface_id(key) for key in plan.rules.cavity_zones} == {"x0@a", "x0@b"} and all(len(cuts) >= 3 for cuts in plan.cuts_m.values())


def test_a_fixed_cloth_keeps_its_place_and_two_close_cloths_are_refused_by_name() -> None:
    from aosr.gradient.direct_plan import UnsupportedDirectScheme

    def cloth(gap: float) -> MountedOnWall:
        return MountedOnWall(layers=(CLOTH, AirLayer(thickness_m=gap)), wall=WALL)
    setup = _setup(_scheme({"b": cloth(0.07)}))
    found, cuts = _cuts(setup)
    # 布在 70 mm 先定；100、50 離它 30、20 mm，剛好夠遠，都留下。布後面 70 mm 空腔只有兩片，最厚那一片（50 mm）再對分。
    assert _near(found, {"x0@b": (0.025, 0.05, 0.07), "x0@a": (0.025, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30)})
    assert {setup.room.names[key] for key in cuts.cloth} == {"x0@b"}
    both = _setup(_scheme({"a": cloth(0.085), "b": cloth(0.07)}), searched={"xL": START})
    with pytest.raises(UnsupportedDirectScheme, match="85 mm.*15 mm|70 mm.*15 mm") as caught:
        _cuts(both)
    assert caught.value.surface in ("x0@a", "x0@b")


def test_rigid_mount_is_only_an_impedance_and_cuts_nothing() -> None:
    """剛背裝法的樣板是牆面阻抗：整間房一個切面都沒有，也沒有深度可以碰到喇叭。"""
    found, cuts = _cuts(_setup(mount="rigid"))
    assert found == {} and not cuts.cavity and not cuts.cloth and all(cap == 0.0 for _, cap in cuts.slabs.values())


# ---- 換得到什麼、收不下什麼 ----

def test_what_a_zone_can_reach_follows_its_list_its_cap_and_its_ranges() -> None:
    from aosr.gradient.direct_plan import reachable_targets

    assert reachable_targets(_setup()) == {"x0@a": ("glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none")}
    listed = _setup(allowed_targets={"x0@a": ("glass_wool_48k", "none")})
    assert reachable_targets(listed) == {"x0@a": ("glass_wool_48k", "none")}
    # 上限 60 mm 之下，可調範圍寫死 100 mm 起跳的那一族放不下，不算換得到。
    ranges = {"x0@a": {"glass_wool_24k": {"thicknesses_m": (0.10, 0.20)}}}
    try:
        tight = _setup(max_depths={"x0@a": 0.06}, ranges=ranges)
    except ValueError as error:
        assert "glass_wool_24k" in str(error)
    else:
        assert "glass_wool_24k" not in reachable_targets(tight)["x0@a"]


@pytest.mark.parametrize(("zones", "changes", "said"), [
    (None, {"presets": (START,)}, "7 片"),
    (None, {"materials_path": "x.json"}, "一起給"), (None, {"allowed_targets": {"x0@a": ("glass_wool_24k",)}}, "glass_wool_48k")],
    ids=["起跑清單片數不對", "快照沒給摘要", "起跑的不在准用清單"])
def test_setups_that_cannot_run_are_refused_with_a_reason(zones: dict[str, SurfaceMaterial] | None, changes: Record, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        _setup(_scheme(zones), **changes)


OLD_LINING = MountedOnWall(layers=(case.wool(9000.0),), wall=WALL)


def _with_scattering(scheme: Scheme, **zones: float) -> Scheme:
    """前牆那幾區各自帶散射係數（採用過的那一區帶的是貼層的）。"""
    document = scheme.model_dump(mode="json")
    for zone in document["scene"]["surface_zones_by_wall"]["x0"]:
        if zone["id"] in zones:
            zone["scattering"] = {"value": zones[zone["id"]], "source": "考卷自編"}
    return type(scheme).model_validate(document)


@pytest.mark.parametrize("changes", [
    {}, {"searched": {"x0@a": None}, "allowed_targets": {"x0@a": ("glass_wool_24k", "none")}, "max_depths": {"x0@a": 0.12}}],
    ids=["從材料開始", "從原牆開始"])
def test_a_lined_search_zone_starts_from_the_wall_behind_it(changes: Record) -> None:
    """要搜的那一區已經貼著一層（採用過的方案，#2260）：起點、底牆、候選、切面、評分用的方案都跟從沒貼過的那一份相同；
    不搜的那一區貼著的原樣留著；交進去的方案沒被改。"""
    fixed = case.mounted(8000.0)
    lined = _with_scattering(_scheme({"a": OLD_LINING, "b": fixed}), a=0.9, b=0.4)
    before = lined.model_dump_json()
    found, bare = _setup(lined, **changes), _setup(_with_scattering(_scheme({"b": fixed}), b=0.4), **changes)
    assert found == bare and _cuts(found) == _cuts(bare)
    assert found.room.kept[(Wall.X0, "a")] == WALL and found.placed["x0@b"] == fixed
    assert lined.model_dump_json() == before


def test_a_whole_wall_lining_comes_off_the_same_way() -> None:
    """整面一區的牆也一樣：右牆整面貼著、要搜，換回那一面原牆，別的面不動。"""
    lined = _scheme().model_dump(mode="json")
    zone, = lined["scene"]["surface_zones_by_wall"]["yL"]
    zone["material"] = MountedOnWall(layers=(case.wool(),), wall=ConstantImpedance.model_validate(zone["material"])).model_dump(mode="json")
    assert _setup(type(_scheme()).model_validate(lined), searched={"yL": START}) == _setup(searched={"yL": START})


def test_only_one_lining_ever_comes_off_and_nothing_goes_on_top_of_one() -> None:
    """貼層背後還是貼層的材料根本寫不出來；繞過拆牆那一步、直接拿還貼著的房間排設定，照舊點名拒收；剛背裝法不拆，原樣保留。"""
    from aosr.gradient.direct_plan import UnsupportedDirectScheme, checked_room, product_tables, search_setup, snapshot_materials

    with pytest.raises(ValueError):
        MountedOnWall.model_validate({"layers": OLD_LINING.model_dump()["layers"], "wall": OLD_LINING.model_dump()})
    lined = _scheme({"a": OLD_LINING})
    capabilities, directivity = product_tables(config_path("capabilities.toml"))
    room, asked = checked_room(lined, capabilities=capabilities, directivity=directivity, purpose=lined.purpose), _request(lined)
    with pytest.raises(UnsupportedDirectScheme, match="已經貼著材料，不能再貼一層") as refused:
        search_setup(room, asked, snapshot_materials(asked))
    assert refused.value.surface == "x0@a"
    assert _setup(lined, mount="rigid").room.kept[(Wall.X0, "a")] == OLD_LINING


def test_steps_and_fixed_targets_of_this_run_reach_the_settings() -> None:
    """命令列另給的步數進設定；准用清單裡的整塊固定材料接進構造清單，跟產品設定檔本身無關。"""
    from aosr.config.material_gradient import fixed_target

    target = fixed_target("glass_wool_48k_100mm")
    setup = _setup(max_steps=7, allowed_targets={"x0@a": ("glass_wool_48k", target)})
    assert setup.settings.descent.max_steps == 7 and target in {item.id for item in setup.table}
    assert _setup().settings.descent.max_steps != 7


def test_a_user_material_snapshot_becomes_a_family(tmp_path: Path) -> None:
    """網頁材料庫的快照：可最佳化材料變成多一族，摘要不對就不收。"""
    import hashlib

    from aosr.materials.library import OptimizableEntry, ThicknessSpec
    from aosr.materials.search_library import snapshot_bytes

    entry = OptimizableEntry(id="user_wool", label="自編棉", provenance="model", source="考卷自編", porous=case.wool(), porous_thickness=ThicknessSpec(
        adjustable=True, range_m=(0.05, 0.10), choices_m=(0.05, 0.10), initial_m=0.05),
        cavity=ThicknessSpec(adjustable=True, range_m=(0.0, 0.08), initial_m=0.05), kind="optimizable")
    content = snapshot_bytes((entry,))
    path = tmp_path / "materials.json"
    path.write_bytes(content)
    given: Record = {"materials_path": str(path), "materials_sha256": hashlib.sha256(content).hexdigest(), "allowed_targets": {"x0@a": ("user_wool",)}}
    setup = _setup(None, searched={"x0@a": "user_wool"}, **given)
    assert setup.settings.family_by_id("user_wool").thicknesses_m == (0.05, 0.10)
    found, _ = _cuts(setup)
    assert _near(found, {"x0@a": (0.05, 0.10, 0.18)})
    with pytest.raises(ValueError):
        _setup(None, searched={"x0@a": "user_wool"}, **{**given, "materials_sha256": "0" * 64})


# ---- 不能連續調的格 ----

@pytest.mark.parametrize(("layers", "variables", "stuck"), [
    ((WOOL, AirLayer(thickness_m=0.05)), ("layer1.thickness_m", "layer2.thickness_m"), ()),
    ((CLOTH, WOOL, AirLayer(thickness_m=0.05)), ("layer2.thickness_m", "layer3.thickness_m"), ("layer2.thickness_m", "layer3.thickness_m"))],
    ids=["棉與空腔都能調", "布前面一動就離開切面"])
def test_cells_that_cannot_move_smoothly_are_named_not_refused(layers: tuple[Layer, ...], variables: tuple[str, ...], stuck: tuple[str, ...]) -> None:
    from aosr.materials.slab_coefficients import frozen_variables

    found = frozen_variables(MountedOnWall(layers=layers, wall=WALL), variables)
    assert tuple(found) == stuck and all(found.values())
    with pytest.raises(ValueError, match="沒有這一格"):
        frozen_variables(Assembly(layers=layers, backing="rigid"), ("layer9.thickness_m",))
