"""安裝方式「貼在原牆上」接進第三階段梯度搜尋（#990 第二支）：設計的收拒、換樣板、終點匯出。

``mount``（安裝方式）每次搜尋一個值：``rigid`` 是原本的行為，``on_wall`` 是貼樣板的面新增層背後接那一面方案原本的牆。
"""
from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pytest


from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, Mount
from aosr.geometry.shoebox import Wall
from aosr.gradient import export_materials
from aosr.reporting import scheme_coordinates
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import template_rounds as rounds
from aosr.materials.construction_models import Assembly, ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.reporting.scheme import Scheme
from tests.engine._material_gradient_templates_probe import kept_walls
from tests.engine.test_material_gradient import CASES, DESCENT_CASE, _presets, _probe_point, _settings
from tests.engine.test_material_gradient_templates import KEPT, START, _surfaces
from tests.engine.test_scheme_model import _document


PRESETS: tuple[str | None, ...] = CASES[DESCENT_CASE]


# ---- 固定輸入 ----

def _control_kept() -> dict[str, SurfaceMaterial]:
    return {wall.wall_name(): ConstantImpedance(impedance_pa_s_m=12348.0 + index) for index, wall in enumerate(Wall.all())}


def _designs(mount: Mount, kept: dict[str, SurfaceMaterial] | None = None) -> tuple[surface_design.SurfaceDesign, ...]:
    return surface_design.wall_designs_from_presets(PRESETS, _settings(), _presets(), kept=kept or _control_kept(),
                                                     mount=mount)


# ---- 設計的收拒 ----

def test_surface_design_takes_the_wall_only_when_mounted_with_a_template() -> None:
    """抓原牆在不該收的地方被收下、或貼在原牆上卻沒有原牆：剛背帶原牆、不貼的面帶原牆、貼在原牆上沒有原牆、
    原牆缺那一面、原牆本身已是貼牆構造、不認識的安裝方式，一律拒收。"""
    rigid = _designs(MOUNT_RIGID)
    lined, plain = rigid[0], rigid[1]
    assert lined.material is not None and plain.material is None and plain.kept_material is not None
    wall = ConstantImpedance(impedance_pa_s_m=12348.0)
    with pytest.raises(ValueError, match="只有貼在原牆上"):
        surface_design.SurfaceDesign(**{**vars(lined), "backing_material": wall})
    with pytest.raises(ValueError, match="只有貼在原牆上"):
        surface_design.SurfaceDesign(**{**vars(plain), "mount": MOUNT_ON_WALL, "backing_material": wall})
    with pytest.raises(ValueError, match="要給那一面原本的牆"):
        surface_design.SurfaceDesign(**{**vars(lined), "mount": MOUNT_ON_WALL})
    with pytest.raises(ValueError, match="安裝方式只收"):
        surface_design.SurfaceDesign(**{**vars(lined), "mount": "glued"})
    missing = {name: material for name, material in _control_kept().items() if name != lined.surface_id}
    with pytest.raises(ValueError, match="方案原本的牆的材料清單沒有這一面"):
        _designs(MOUNT_ON_WALL, missing)
    with pytest.raises(ValueError, match="方案原本的牆的材料清單沒有這一面"):
        surface_design.wall_designs_from_presets(PRESETS, _settings(), _presets(), mount=MOUNT_ON_WALL)
    assert lined.material is not None
    nested = {**_control_kept(), lined.surface_id: MountedOnWall(layers=lined.material.layers, wall=wall)}
    with pytest.raises(ValueError, match="已經是貼在原牆上的構造"):
        _designs(MOUNT_ON_WALL, nested)
    with pytest.raises(ValueError, match="一次搜尋只有一種安裝方式"):
        surface_design.designs_mount((*_designs(MOUNT_ON_WALL)[:3], *rigid[3:]))


def test_surface_design_rejects_mounting_a_template_that_is_not_rigid_backed() -> None:
    """抓直接建構設計時繞過工廠的剛背檢查（審查不擋第 1 條）：貼在原牆上的地板設計換成背後是空氣的同一份樣板
    （``dataclasses.replace`` 重跑建構子，原牆照舊），設計本身就拒收；剛背的同一份設計照收（不改既有行為）。"""
    design = _designs(MOUNT_ON_WALL)[0]
    assert design.material is not None and design.material.backing == "rigid"
    air = Assembly.model_validate({**design.material.model_dump(), "backing": "air"})
    with pytest.raises(ValueError, match=re.escape(f"面 {design.surface_id} 的樣板背後不是剛背（air），不能改成貼在原牆上")):
        dataclasses.replace(design, material=air)
    rigid = _designs(MOUNT_RIGID)[0]
    assert dataclasses.replace(rigid, material=air).material == air


# ---- 換樣板：沿用這一次搜尋的安裝方式 ----

def _context(mount: Mount) -> rounds.TemplateContext:
    def never(_: tuple[surface_design.SurfaceDesign, ...]) -> descent.ChainObjective:
        raise AssertionError("這一題不該建目標")
    return rounds.TemplateContext(_settings(), _presets(), kept_walls(KEPT), never, mount)


@pytest.mark.parametrize("mount", (MOUNT_RIGID, MOUNT_ON_WALL))
def test_swap_keeps_the_mount_and_the_wall_behind(mount: Mount) -> None:
    """抓換樣板時安裝方式掉回剛背、或換過去的樣板背後接錯牆：從起點配置換一面到別的家族、把不貼的面換成家族、
    把貼的面換成不貼，換完每面安裝方式都等於這一次搜尋的；貼在原牆上時換過去的樣板背後是那一面原牆，剛背沒有原牆。"""
    context = _context(mount)
    designs = rounds.designs_for_surfaces(_surfaces(START), context)
    theta = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    kept = kept_walls(KEPT)
    for surface_id, target in (("x0", "glass_wool_24k"), ("floor", "glass_wool_48k"), ("ceiling", "none")):
        swapped, _ = rounds.swap(designs, np.asarray(theta), surface_id, target, context)
        assert {design.mount for design in swapped} == {mount}, surface_id
        design = next(item for item in swapped if item.surface_id == surface_id)
        if target == "none":
            assert design.material is None and design.backing_material is None and design.kept_material == kept[surface_id]
            continue
        assert design.material is not None and design.preset_id == rounds.preset_for_target(target, _settings())
        assert design.backing_material == (kept[surface_id] if mount == MOUNT_ON_WALL else None), surface_id


# ---- 終點匯出：貼樣板的面寫成貼牆構造，原牆是方案那一面 ----

def test_exported_materials_are_mounted_on_the_scheme_wall() -> None:
    """抓匯出時悄悄變回剛背：貼在原牆上的設計匯出、寫進方案、存成 JSON 讀回，貼樣板的面是貼牆構造、原牆等於那一面原本的牆、
    層的厚度與空腔照 θ；不貼的面是原牆本身。剛背同一組照舊是剛背多層構造。"""
    kept = _control_kept()
    designs = _designs(MOUNT_ON_WALL)
    theta = _probe_point(designs)
    materials = export_materials.materials_from_surfaces(designs, theta, _settings())
    scheme = Scheme.model_validate(_document())
    document = scheme.model_dump(mode="json")
    document["scene"] = scheme_coordinates.scene_with_materials(scheme.scene, materials).model_dump(mode="json")
    zones = Scheme.model_validate(json.loads(json.dumps(document))).scene.surface_zones_by_wall
    assert zones is not None
    rigid = export_materials.materials_from_surfaces(_designs(MOUNT_RIGID), theta, _settings())
    for wall, preset in zip(Wall.all(), PRESETS, strict=True):
        name, material = wall.wall_name(), zones[wall.wall_name()][0].material
        if preset is None:
            assert material == kept[name], name
            continue
        assert isinstance(material, MountedOnWall) and material.wall == kept[name], name
        reference = rigid[wall]
        assert isinstance(reference, Assembly) and reference.backing == "rigid"
        assert material.layers == reference.layers, name
