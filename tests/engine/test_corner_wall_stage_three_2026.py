"""#2026 第二棒：切角斜牆的分區（``front_left@a`` 這種）當第三階段梯度搜尋的可調面片，一路接到下降與寫回；左右對稱綁定端對端生效；斜牆分區沒自帶散射時照側牆的整面散射。

行程內的小題考面片清單、匯出、存讀、綁定、寫回與散射（下降一起走、寫回原區、搜尋用的散射、綁定進標頭走直接求解的計畫，#2216）；
合成小房、合成材料，不用任何真實房間資料。未切區的舊方案逐位不變另見 ``test_corner_wall_zoning_compat_2026.py``。
新功能的符號一律在考卷函式裡匯入：改動前的主線收得到這一支，逐題紅。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import pytest

from tests.engine import _corner_stage_three_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES

if TYPE_CHECKING:
    from aosr.gradient.direct_plan import SearchSetup
    from aosr.gradient.result_documents import StartRequest
    from aosr.reporting.scheme import Scheme


CORNER_KEYS = (("front_left", "a"), ("front_left", "b"), ("front_right", "a"), ("front_right", "b"))


# ---- 直接求解的計畫（#2216） ----

def _request(item: Scheme, tuned: Sequence[str], ties: tuple[tuple[str, str], ...] = ()) -> StartRequest:
    """``tuned`` 那幾片貼在原牆上、可調；其餘固定在方案材料。"""
    from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL
    from aosr.config.paths import config_path
    from aosr.geometry.patch_keys import surface_ids
    from aosr.gradient.result_documents import StartRequest
    from aosr.reporting.scheme_coordinates import scheme_patch_keys

    names = surface_ids(scheme_patch_keys(item))
    return StartRequest(
        input_version="v-corner", scheme_path="unused.json", purpose=item.purpose, settings_path=str(config_path("material_gradient.toml")),
        capabilities_path=str(config_path("capabilities.toml")), presets=tuple("glass_wool_48k_50mm_gap50" if name in tuned else None for name in names),
        mount=MOUNT_ON_WALL, fixed_surfaces={name: SCHEME_MATERIAL for name in names if name not in tuned}, ties=ties)


def _planned(item: Scheme, tuned: Sequence[str], ties: tuple[tuple[str, str], ...] = ()) -> SearchSetup:
    from aosr.gradient import direct_plan

    return direct_plan.planned(item, _request(item, tuned, ties))


# ---- 面片清單與面片代號 ----

def test_corner_zones_are_patches_after_the_frame_walls() -> None:
    """斜牆分區接在六面外框之後（角照前左前右後左後右、區照方案）；整面斜牆不是面片。代號「角名@區代號」。"""
    from aosr.gradient.boundary import is_corner_surface, patch_key, scheme_patch_keys, surface_ids
    from aosr.geometry.patch_keys import CornerWall

    keys = scheme_patch_keys(cases.mixed())
    assert surface_ids(keys) == cases.MIXED_SURFACES
    assert keys[-4:] == tuple((CornerWall(corner), zone) for corner, zone in CORNER_KEYS)
    assert patch_key("front_left@a") == (CornerWall("front_left"), "a")
    assert [is_corner_surface(name) for name in ("front_left@a", "back_right@b", "y0@a", "floor")] == [True, True, False, False]
    # 整面斜牆、空區代號、不認識的角名都不是面片代號。
    for name in ("front_left", "front_left@", "middle@a"):
        with pytest.raises(ValueError, match="面片代號不認識"):
            patch_key(name)


def test_zoned_corners_are_design_layers_and_only_whole_corners_stay_fixed() -> None:
    """匯出：斜牆分區每一區是設計圖層（子圖層名「角名.區代號」）；固定圖層只剩整面斜牆；四角都分區就沒有固定圖層。"""
    from aosr.geometry.patch_keys import CornerWall
    from aosr.reporting.fem_reduced_scheme import export_operators, scheme_fixed_rows

    item = cases.mixed()
    operators = export_operators(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    shell = operators.shell
    assert shell is not None
    assert shell.fixed_layers() == ("back_left", "back_right")
    assert {key: shell.patch_layers[key] for key in operators.patch_keys if isinstance(key[0], CornerWall)} == {
        (CornerWall(corner), zone): f"{corner}.{zone}" for corner, zone in CORNER_KEYS}
    assert sorted(scheme_fixed_rows(item)) == ["back_left", "back_right"]
    every = export_operators(cases.all_zoned(), capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert every.shell is not None and every.shell.fixed_layers() == ()
    assert sum(isinstance(key[0], CornerWall) for key in every.patch_keys) == 8


def test_start_materials_of_corner_zones_are_their_own_zone_materials() -> None:
    """起跑「保留原牆」的材料（貼原牆的背牆也是它）：斜牆每一區取那一區自己的材料，不是側牆、不是整面斜牆。"""
    from aosr.gradient import start_config
    from aosr.geometry.patch_keys import CornerWall

    item = cases.mixed()
    kept = start_config.scene_wall_materials(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert item.scene.plan is not None and item.scene.plan.corner_zones is not None
    zones = item.scene.plan.corner_zones
    assert sorted((corner, cell.id) for corner, cells in zones.items() for cell in cells) == sorted(CORNER_KEYS)
    for corner, cells in zones.items():
        for cell in cells:
            assert kept[(CornerWall(corner), cell.id)] == cell.material


def test_a_lined_corner_zone_starts_from_the_wall_behind_it() -> None:
    """斜牆分區貼著一層、要搜：換回那一區自己的原牆，跟從沒貼過的那一份同一組設定；隔壁不搜的那一區貼著的不動（#2260）。"""
    from aosr.geometry.patch_keys import CornerWall
    from aosr.materials.construction_models import MountedOnWall, PorousLayer

    item = cases.mixed()

    def lined(*zones: str) -> Scheme:
        document = item.model_dump(mode="json")
        for zone in document["scene"]["plan"]["corner_zones"]["front_left"]:
            if zone["id"] in zones:
                layer = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=16000.0, material_class="fibrous").model_dump(mode="json")
                zone["material"] = {"kind": "mounted_on_wall", "layers": [layer], "wall": zone["material"]}
        return type(item).model_validate(document)

    found = _planned(lined("a", "b"), ["front_left@a"])
    assert found == _planned(lined("b"), ["front_left@a"])
    assert isinstance(found.placed["front_left@b"], MountedOnWall)
    assert found.room.kept[(CornerWall("front_left"), "a")] == _planned(item, ["front_left@a"]).room.kept[(CornerWall("front_left"), "a")]


# ---- 左右對稱綁定 ----

def test_corner_ties_accept_mirrored_pairs_and_refuse_the_rest() -> None:
    """斜牆分區只准跟對面那一角的同一區成對；綁到的那一對要左右對稱（跟 ``corner_zone_ties`` 同一句）；只綁外框不受影響。"""
    from aosr.gradient.ties import parse_ties
    from aosr.reporting.stage_three_plan import checked_corner_ties, corner_zone_ties

    item = cases.mixed()
    plan, room = item.scene.plan, item.scene.room_m
    assert plan is not None
    ties = parse_ties(["front_left@a=front_right@a", "front_right@b=front_left@b"])
    checked_corner_ties(plan, room, ties)
    assert set(ties) == set(corner_zone_ties(plan, room))
    checked_corner_ties(plan, room, (("x0@a", "x0@b"),))
    for pair in (("front_left@a", "back_left@a"), ("front_left@a", "front_right@b"), ("front_left@a", "y0@a")):
        with pytest.raises(ValueError, match="斜牆分區只能跟對面那一角的同一區成對"):
            checked_corner_ties(plan, room, (pair,))
    uneven = cases.mixed("cs3-uneven", right_split_m=0.3)
    assert uneven.scene.plan is not None
    with pytest.raises(ValueError) as expected:
        corner_zone_ties(uneven.scene.plan, uneven.scene.room_m)
    with pytest.raises(ValueError) as refused:
        checked_corner_ties(uneven.scene.plan, uneven.scene.room_m, (("front_left@a", "front_right@a"),))
    assert str(refused.value) == str(expected.value) and "位置不對稱" in str(refused.value)
    checked_corner_ties(uneven.scene.plan, uneven.scene.room_m, ())
    front = cases.front_only_back_uneven()
    assert front.scene.plan is not None
    checked_corner_ties(front.scene.plan, front.scene.room_m, (("front_left@a", "front_right@a"),))
    with pytest.raises(ValueError, match="只有 back_left 分了區"):
        checked_corner_ties(front.scene.plan, front.scene.room_m, (("back_left@a", "back_right@a"),))
    with pytest.raises(ValueError, match="綁定表點名了斜牆分區，這一份方案卻沒有斜牆"):
        checked_corner_ties(None, room, (("front_left@a", "front_right@a"),))


def test_corner_tie_naming_a_missing_zone_is_refused() -> None:
    """兩角對稱、但綁定點名的區代號方案裡沒有：點名拒收，不悄悄略過。"""
    from aosr.reporting.stage_three_plan import checked_corner_ties

    item = cases.mixed()
    assert item.scene.plan is not None
    with pytest.raises(ValueError, match="方案的斜牆 front_left、front_right 沒有這一區"):
        checked_corner_ties(item.scene.plan, item.scene.room_m, (("front_left@c", "front_right@c"),))


# ---- 寫回 ----

def test_exported_materials_write_corner_zones_back_and_keep_everything_else() -> None:
    """匯出材料寫回 ``plan.corner_zones``：換了材料的區只換材料、點名的散射照換；其餘區、整面斜牆、外框分區照留。"""
    from aosr.gradient import start_config
    from aosr.reporting import scheme_coordinates
    from aosr.gradient.boundary import patch_key
    from aosr.materials.construction_models import ConstantImpedance

    item = cases.mixed()
    kept = start_config.scene_wall_materials(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    new = ConstantImpedance(kind="constant_impedance", impedance_pa_s_m=777.0)
    materials = {**kept, patch_key("front_right@b"): new}
    scene = scheme_coordinates.scene_with_materials(item.scene, materials)
    assert scene.plan is not None and item.scene.plan is not None
    after, before = scene.plan.corner_zones or {}, item.scene.plan.corner_zones or {}
    assert sorted(after) == sorted(before) == ["front_left", "front_right"]
    for corner in after:
        for cell, original in zip(after[corner], before[corner], strict=True):
            assert cell.model_dump(exclude={"material"}) == original.model_dump(exclude={"material"})
            assert cell.material == (new if (corner, cell.id) == ("front_right", "b") else original.material)
    assert scene.plan.corner_materials == item.scene.plan.corner_materials
    assert scene.surface_zones_by_wall is not None and item.scene.surface_zones_by_wall is not None
    assert scene.surface_zones_by_wall["y0"] == item.scene.surface_zones_by_wall["y0"]
    with pytest.raises(ValueError, match="匯出材料的面片清單與輸入方案不同"):
        scheme_coordinates.scene_with_materials(item.scene, materials | {patch_key("front_left@c"): new})


# ---- 散射 ----

class _Constants(NamedTuple):
    """``design_scattering`` 只讀的四格（六類常數的子集；一維散射每片一個數）。"""

    scattering_by_patch: np.ndarray
    fixed_scattering_source: np.ndarray
    union_frequencies_hz: np.ndarray
    report_indices: np.ndarray


def test_corner_zone_scattering_follows_its_side_wall_unless_the_material_brings_its_own() -> None:
    """斜牆分區換了材料又沒帶散射：照那一角對到的側牆整面散射（不是退回產品預設）；材料自帶散射照用自己的；
    外框分區照自己那一面（對照組）；保留原牆的片不動；沒給斜牆對側牆的表就停。"""
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.gradient.impedance_angles import design_scattering
    from aosr.materials.scattering import MaterialScattering
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
    from aosr.scoring.six_category_jax import SixCategoryConstants

    own = MaterialScattering(value=0.7, source="考卷自編")
    # 共用判法只讀這三格（換家族的 preset、自帶散射、面片代號），用最小替身不用建整份設計。
    designs = cast(list[SurfaceDesign], [
        SimpleNamespace(surface_id="y0@a", preset_id="wool", scattering=None),
        SimpleNamespace(surface_id="back_left@b", preset_id="wool", scattering=None),
        SimpleNamespace(surface_id="back_right@b", preset_id="wool", scattering=own),
        SimpleNamespace(surface_id="back_right@a", preset_id="wool", scattering=None),
        SimpleNamespace(surface_id="back_left@a", preset_id=None, scattering=None)])
    c = cast(SixCategoryConstants, _Constants(np.full(len(designs), 0.05), np.zeros(0, dtype=np.int64),
                                              np.asarray([500.0, 1000.0]), np.asarray([0, 1])))
    walls = {"y0": 0.36, "yL": 0.43}
    corners = {"back_left": "y0", "back_right": "yL"}
    patched = design_scattering(designs, c, scattering_by_wall=walls, corner_walls=corners)
    assert np.asarray(patched.scattering_by_patch).tolist() == [0.36, 0.36, 0.7, 0.43, 0.05]
    assert MATERIAL_SCATTERING_DEFAULT_S not in np.asarray(patched.scattering_by_patch).tolist()
    with pytest.raises(ValueError, match="斜牆分區 back_left@b 沒帶散射要照側牆的整面值"):
        design_scattering(designs, c, scattering_by_wall=walls)


def test_scheme_corner_walls_name_the_side_wall_of_each_zoned_corner() -> None:
    """方案的斜牆分區各對到哪一面外框側牆（同 #2026 第一棒斜牆繼承側牆散射的那一套）；沒分區是空的。"""
    from aosr.gradient.boundary import scheme_corner_walls

    assert scheme_corner_walls(cases.mixed()) == {"front_left": "y0", "front_right": "yL"}
    assert scheme_corner_walls(cases.six_scheme()) == {"back_left": "y0", "back_right": "yL"}
    assert scheme_corner_walls(cases.all_zoned()) == {"front_left": "y0", "front_right": "yL",
                                                      "back_left": "y0", "back_right": "yL"}


def test_an_adopted_corner_zone_starts_again_from_its_own_scattering(tmp_path: Path) -> None:
    """網頁把結果放進 04 再搜尋一次（#2260）：切了分區的斜牆跟六面同一套，第一輪貼上去時記住那一區原牆自己的散射，第二輪開跑放得回來。
    原本是一般硬牆面，貼一層之後拆得回來：提醒不把這一區點名成找不到原牆（六面還是硬牆面的照講）。"""
    from aosr.gui.zone_design import DesignSettings
    from aosr.reporting.scheme import Scheme
    from tests.engine._corner_zoning_2026_room import corner_design, treated_document
    from tests.engine._direct_gui_cases import _direct_exported, _direct_follow, _direct_jobs, _direct_press, _direct_recalculated, _direct_room
    from tests.engine._fake_launcher import FakeLauncher

    def corner(document: dict[str, object]) -> dict[str, object]:
        plan = cast(dict[str, object], cast(dict[str, object], document["scene"])["plan"])
        return next(zone for zone in cast(dict[str, list[dict[str, object]]], plan["corner_zones"])["front_left"] if zone["id"] == "auto1")

    scheme, launcher = Scheme.model_validate(treated_document("x0", "front")), FakeLauncher()
    document, own = scheme.model_dump(mode="json"), {"value": 0.42, "source": "考卷自填"}
    corner(document).update(scattering=own)
    wall = corner(document)["material"]
    lined = {"kind": "mounted_on_wall", "wall": wall, "layers": [
        {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}]}
    jobs = _direct_jobs(_direct_room(tmp_path / "data", Scheme.model_validate(document), DesignSettings.model_validate(corner_design("front"))), launcher)
    job_id = _direct_press(jobs, scheme.scheme_id)
    folder = _direct_recalculated(jobs, launcher, job_id)
    corner(document).update(material=lined, scattering={"value": 0.9, "source": "考卷自填"})
    _direct_exported(folder, scene=document["scene"])
    reply = _direct_follow(jobs).adopt(job_id)
    name, said = str(cast(dict[str, object], reply["adopted"])["scheme_id"]), str(reply["baseline_warning"])
    assert "地板 整面" in said and "右前斜牆 auto1" in said and "左前斜牆" not in said
    assert corner(json.loads((jobs.data_dir / "schemes" / f"{name}.json").read_bytes()))["material"] == lined
    started = corner(json.loads(jobs.inputs(name)[0]))
    assert (started["material"], started["scattering"]) == (wall, own)


@pytest.mark.parametrize("faces", ["zoned faces", "six numbers"])
def test_a_corner_zone_swapped_for_a_finished_product_is_named_after_adopting(tmp_path: Path, faces: str) -> None:
    """斜牆那一區貼著一層、沒指原方案，搜尋把它整塊換成指定成品（#2260 第 1 輪退修）：跟六面同一句點名，採用的回覆、之後的明細與下一輪的預覽
    都講；六面折成六個數字的房間也一樣。下一輪外面又貼一層，成品照樣不當原牆。"""
    from aosr.gui import gradient_direct
    from aosr.gui.material_editor import user_library_path
    from aosr.gui.zone_design import DesignSettings, read_design
    from aosr.materials import library
    from aosr.reporting.scheme import Scheme
    from tests.engine._corner_zoning_2026_room import corner_design, treated_document, wool
    from tests.engine._direct_gui_cases import _direct_exported, _direct_follow, _direct_jobs, _direct_press, _direct_recalculated, _direct_room
    from tests.engine._fake_launcher import FakeLauncher
    from tests.engine._library_entry_cases import _fixed

    document, launcher, entry = treated_document("x0", "front"), FakeLauncher(), _fixed()
    layer = wool(document)
    scene = cast(dict[str, object], document["scene"])
    if faces == "six numbers":
        zones = cast(dict[str, object], scene.pop("surface_zones_by_wall"))
        scene["impedance_pa_s_per_m_by_wall"] = dict.fromkeys(zones, 1646.4)
    corners = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], scene["plan"])["corner_zones"])
    searched = next(zone for zone in corners["front_left"] if zone["id"] == "auto1")
    product = entry.surface_material().model_dump(mode="json")
    searched["material"] = {**layer, "wall": searched["material"]}
    scheme = Scheme.model_validate(document)
    design = corner_design("front")
    cast(dict[str, dict[str, dict[str, object]]], design["zones"])["front_right"]["auto1"] = {"mode": "fixed"}
    data_dir = _direct_room(tmp_path / "data", scheme, DesignSettings.model_validate({**design, "left_right_symmetry": "off"}))
    user_library_path(data_dir).write_text(library.dump_user_library((entry,)), encoding="utf-8")
    jobs, name = _direct_jobs(data_dir, launcher), scheme.scheme_id
    follow, words = _direct_follow(jobs), f"左前斜牆 auto1「{entry.label}」"
    for turn, answer in enumerate((product, {**layer, "wall": product}), 1):
        before = str(gradient_direct.preview(jobs, name, gradient_direct.PlanParameters())["baseline_warning"])
        job_id = _direct_press(jobs, name)
        folder = _direct_recalculated(jobs, launcher, job_id)
        searched.update(material=answer, scattering=None)
        _direct_exported(folder, scene=json.loads(json.dumps(scene)))
        reply = follow.adopt(job_id)
        said, name = str(reply["baseline_warning"]), str(cast(dict[str, object], reply["adopted"])["scheme_id"])
        kept = read_design(data_dir, name)
        assert said.startswith("設計設定沒有指原方案") and words in said and follow.detail(job_id)["baseline_warning"] == said, turn
        assert kept is not None and kept.original_scheme_id is None and (words in before) is (turn == 2)


# ---- 探針：小房真的完整模型與替身 ----


def test_tied_corner_zones_step_together_and_free_ones_do_not() -> None:
    """同一個目標與起點：綁定 front_left@a=front_right@a 時每一步兩片的 θ 逐位相等；不綁時走開。目標是手寫的（每一片的斜率都不同），
    找法是產品直接求解用的那一套。"""
    from aosr.gradient.descent import baseline_theta, depth_limits, design_bounds, design_names, projected_descent
    from aosr.gradient.ties import tied_cells
    from tests.engine import _direct_engine_cases as case

    tie = ("front_left@a", "front_right@a")
    with case.doubles():
        setup = _planned(cases.mixed(), ("y0@a", *tie), ties=(tie,))
        assert setup.ties == (tie,)
        descent = setup.settings.descent.model_copy(update={"max_steps": 2})

        def steps(ties: tuple[tuple[str, str], ...]) -> list[list[str]]:
            walked = projected_descent(case.bowl_for(setup.designs).objective(), baseline_theta(setup.designs), design_bounds(setup.designs),
                                       descent, limits=depth_limits(setup.designs), tied_cells=tied_cells(setup.designs, ties))
            return [[float(step.theta[index]).hex() for index in cells] for step in walked.steps]

        cells = [index for index, name in enumerate(design_names(setup.designs)) if name.split(".")[0] in tie]
        assert len(cells) == 4
        tied, free = steps(setup.ties), steps(())
    assert len(tied) == len(free) >= 2
    assert all(row[:2] == row[2:] for row in tied) and tied[0] != tied[-1]
    assert tied[0] == free[0] and free[-1][:2] != free[-1][2:]


def test_endpoint_writes_tuned_corner_zones_back_on_the_original_zone_material() -> None:
    """選定的尺寸寫回方案：可調的 a 區貼原牆、背牆是那一區原本的材料、棉厚與空腔是選定的那一點；固定的 b 區材料不變；
    幾何、整面斜牆、外框分區照留，整份重讀得回來。"""
    from aosr.gradient.export_materials import materials_from_surfaces
    from aosr.materials.construction_models import AirLayer, MountedOnWall, PorousLayer
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.scheme_coordinates import scene_with_materials
    from tests.engine import _direct_engine_cases as case

    item = cases.mixed()
    with case.doubles():
        setup = _planned(item, ("y0@a", "front_left@a", "front_right@a"))
        theta = np.tile([0.1, 0.07], 3)  # 三片可調，每一片是（棉厚、空腔）
        scene = scene_with_materials(item.scene, materials_from_surfaces(setup.designs, theta, setup.settings))
    exported = Scheme.model_validate({**item.model_dump(mode="json"), "scene": scene.model_dump(mode="json")})
    assert exported.scene.plan is not None and item.scene.plan is not None
    before, after = item.scene.plan.corner_zones or {}, exported.scene.plan.corner_zones or {}
    assert sorted(after) == sorted(before) == ["front_left", "front_right"]
    for corner, cells in after.items():
        assert [cell.id for cell in cells] == ["a", "b"]
        for cell, original in zip(cells, before[corner], strict=True):
            assert cell.model_dump(exclude={"material"}) == original.model_dump(exclude={"material"})
        a, b = cells
        assert isinstance(a.material, MountedOnWall) and a.material.wall == before[corner][0].material
        wool, cavity = a.material.layers
        assert isinstance(wool, PorousLayer) and isinstance(cavity, AirLayer)
        assert (wool.thickness_m, cavity.thickness_m) == (0.1, 0.07) and b.material == before[corner][1].material
    assert exported.scene.plan.corner_materials == item.scene.plan.corner_materials
    zones, originals = (scene.surface_zones_by_wall or {} for scene in (exported.scene, item.scene))
    assert [zone.model_dump(exclude={"material"}) for zone in zones["y0"]] == [zone.model_dump(exclude={"material"}) for zone in originals["y0"]]
    assert isinstance(zones["y0"][0].material, MountedOnWall) and zones["y0"][1] == originals["y0"][1]
    assert all(zones[wall] == originals[wall] for wall in originals if wall != "y0")


# ---- 探針：六類鏈 ----


def test_search_scattering_of_tuned_corner_zones_is_the_side_wall_value() -> None:
    """搜尋真的用的散射（直接求解每一點評分拿的那一份）：可調斜牆 b 區是側牆整面值，不是產品預設；跟共用判法逐位相同。"""
    from aosr.gradient import direct_start
    from aosr.gradient.impedance_angles import design_scattering
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
    from tests.engine import _direct_engine_cases as case

    chosen = cases.six_scheme()
    side, corners = chosen.scene.scattering_by_wall or {}, {"back_left": "y0", "back_right": "yL"}
    with case.doubles():
        plan = direct_start.search_plan(chosen, _request(chosen, cases.SIX_TUNED), source_version="0" * 64)
        searched = np.asarray(direct_start._looks(plan, plan.designs).scattering)
        shared = np.asarray(design_scattering(plan.designs, plan.six, scattering_by_wall=side, corner_walls=corners).scattering_by_patch)
    names = [design.surface_id for design in plan.designs]
    first = dict(zip(names, searched.reshape(len(names), -1)[:, 0].tolist(), strict=True))
    assert first["back_left@b"] == side["y0"] and first["back_right@b"] == side["yL"]
    assert MATERIAL_SCATTERING_DEFAULT_S not in (first["back_left@b"], first["back_right@b"])
    assert searched.shape == shared.shape and searched.tobytes() == shared.tobytes()


def test_search_records_corner_ties_and_refuses_uneven_pairs(tmp_path: Path) -> None:
    """排計畫：綁定進主帳本的標頭與專案檔、下降平均兩片同一格；不綁是空的；後兩角不對稱時綁定照原句拒收，不綁照樣排得出來。"""
    from aosr.gradient import direct_start
    from aosr.gradient.descent import design_names
    from aosr.gradient.result_documents import DirectProject, direct_gradient_id
    from aosr.gradient.ties import tied_cells
    from tests.engine import _direct_engine_cases as case
    from tests.engine._direct_search_case import one_plan, written_project

    chosen = cases.six_scheme()
    with case.doubles():
        bound, free = (direct_start.search_plan(chosen, _request(chosen, cases.SIX_TUNED, ties), source_version="0" * 64)
                       for ties in ((cases.SIX_TIE,), ()))
        headers = [case.planned_header(plan) for plan in (bound, free)]
        with one_plan():
            project = written_project(tmp_path / "run")
        assert _planned(cases.six_scheme(0.5), cases.SIX_TUNED).ties == ()
        with pytest.raises(ValueError, match="左右對稱配對 back_left↔back_right：分區 a 位置不對稱"):
            _planned(cases.six_scheme(0.5), cases.SIX_TUNED, ties=(cases.SIX_TIE,))
    assert [header.ties for header in headers] == [(cases.SIX_TIE,), ()] and "ties" not in headers[1].model_dump(mode="json")
    names = design_names(bound.designs)
    assert [[names[first], names[second]] for first, second in tied_cells(bound.designs, headers[0].ties)] == [
        [f"back_left@b.{layer}", f"back_right@b.{layer}"] for layer in ("layer1.thickness_m", "layer2.thickness_m")]
    assert not tied_cells(free.designs, headers[1].ties)
    draft = project.model_copy(update={
        "presets": tuple(design.preset_id for design in bound.designs), "ties": bound.setup.ties, "fixed_surfaces": bound.setup.fixed,
        "boundary_patches": tuple((name.partition("@")[0], name.partition("@")[2]) for name in (design.surface_id for design in bound.designs)), "allowed_targets": {}})
    saved = DirectProject.model_validate(draft.model_dump(mode="json") | {"gradient_id": direct_gradient_id(draft)})
    assert saved.ties == (cases.SIX_TIE,) and saved.gradient_id != direct_gradient_id(saved.model_copy(update={"ties": ()}))
