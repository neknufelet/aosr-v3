"""直解的斜牆分區（#2216）：全部固定要照這間房真正的片數判、散射跟側牆走、斜牆的角度進評分也進指紋、梯度走得過逐角阻抗。
檔尾是整塊落在切角外的分區（#2243）：不排切面、不佔換材名額，全部都在外面就講明不能搜；房間裡還有一條、卻窄到撐不起貼材的，
貼了有厚度的材料就跟正式 04 一樣拒收。

切角小房全部是考卷自己編的。只排計畫、算六類常數與評分，不切網格、不求解；聲壓是手寫的。
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final, NamedTuple, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, NONE_TARGET, SCHEME_MATERIAL, Mount
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import named_materials, surface_id, surface_ids
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli, direct_checks, direct_cuts, direct_plan, direct_start, folder_files
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.descent import baseline_theta, design_names
from aosr.gradient.direct_objective import DirectObjective, DirectScore, FourRoutes, MaterialState, ParameterMap, dense_pullback
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.gradient.fixed_surfaces import parse_fixed_surfaces
from aosr.gradient.formal_04 import formal_04
from aosr.gradient.impedance_angles import design_materials, design_scattering_overrides, four_route_impedances, route_evaluator
from aosr.gradient.result_documents import DirectProject, StartRequest, direct_gradient_id
from aosr.gradient.search_steps import template_header_for
from aosr.gradient.six_category_gpu import score_array_names
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.template_rules import alternatives, ranked, surfaces_of
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall
from aosr.materials.scattering import MaterialScattering
from aosr.reporting.scheme import Scheme
from aosr.reporting.scheme_coordinates import scene_with_materials, scheme_patch_keys
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring import _six_category_build, _six_category_plan
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants, constant_absorption_mask, six_category_costs
from tests.engine import _corner_stage_three_cases as cases
from tests.engine import _direct_engine_cases as case
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine._corner_zoning_cases import BACK_CUT, constant, plan_document, scheme as small_room
from tests.engine._direct_engine_cases import Record
from tests.engine._direct_search_case import one_plan, written_project
from tests.engine._directivity import DIRECTIVITY
from tests.engine._formal_case import context
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._hand_objective import HandObjective
from tests.engine._material_gradient_cases import DIFFERENCE_STEP, PURPOSE
from tests.engine._precision_contracts import contract_value

type Complex = NDArray[np.complex128]

GAP50, PLAIN24 = "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm"
FRAME: Final = Wall.wall_names()
ROOMS: Final[Mapping[str, Callable[[], Scheme]]] = {"one": cases.one_corner, "every": cases.all_zoned}
# 傳遞矩陣移植那把梯度尺：自動微分對中央差分。
GRADIENT_REL, GRADIENT_ABS = 5e-8, 2e-9
SIX_RULERS: Final = ("timbre_cost_jax_vs_python", "listening_area_cost_jax_vs_python", "reflections_cost_jax_vs_python",
                     "reverberation_cost_jax_vs_python", "channel_matching_cost_jax_vs_python", "stage_one_objective_jax_vs_python")


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    """雙精度；晚期反射的分格取粗（方房每面牆 2 格、切角房一格 3 公尺），這一支沒有一題考它的數值。"""
    with case.doubles(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2), patch.object(_six_category_plan, "SHELL_PATCH_EDGE_M", 3.0):
        yield


def _names(scheme: Scheme) -> tuple[str, ...]:
    return surface_ids(scheme_patch_keys(scheme))


def _asked(names: Sequence[str], tuned: Mapping[str, str], fixed: Sequence[str] = (), mount: Mount = MOUNT_ON_WALL) -> StartRequest:
    return StartRequest(
        input_version="v-corner", scheme_path="unused.json", purpose=PURPOSE, settings_path=str(config_path("material_gradient.toml")),
        capabilities_path=str(config_path("capabilities.toml")), presets=tuple(tuned.get(name) for name in names), mount=mount,
        fixed_surfaces=dict.fromkeys(fixed, SCHEME_MATERIAL))


def _constants(scheme: Scheme) -> SixCategoryConstants:
    _, pairs = checked_scheme_inputs(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    return build_constants(scheme, pair_inputs={key: item[1] for key, item in pairs.items()})


def _exported(setup: direct_plan.SearchSetup, designs: Sequence[SurfaceDesign]) -> Scheme:
    """照搜尋的設計寫回方案（跟終點匯出同一條），再整份重新驗過。"""
    scheme = setup.room.scheme
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, np.asarray(baseline_theta(designs)), setup.settings), scattering=scattering)
    return Scheme.model_validate({**scheme.model_dump(mode="json"), "scene": scene.model_dump(mode="json")})


# ---- 全部固定要照真正的片數判 ----

@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> DirectProject:
    with one_plan():
        return written_project(tmp_path_factory.mktemp("project") / "run")


def _documents(project: DirectProject, names: Sequence[str], fixed: Sequence[str]) -> list[tuple[type[BaseModel], str]]:
    """三種現行文件：專案檔、主帳本與換樣板帳本的標頭；面片都照 ``names``、固定 ``fixed`` 那幾片。數值是合成的。"""
    frozen, patches = dict.fromkeys(fixed, SCHEME_MATERIAL), tuple((name.partition("@")[0], name.partition("@")[2]) for name in names)
    draft = project.model_copy(update={"presets": (None,) * len(names), "fixed_surfaces": frozen, "boundary_patches": patches, "allowed_targets": {}})
    common: Record = case.direct_fields() | {
        "settings_fingerprint": "a" * 64, "score_constants": {"low_frequency_axis_weights": case.MAIN_AXES, "category_weights": case.weights()},
        "kept_digests": dict.fromkeys(names, "c" * 64), "fixed_surfaces": frozen, "boundary_patches": patches}
    cells = [[name, None] for name in names]
    main: Record = common | {"ledger_version": ledger.DIRECT_LEDGER_VERSION, "surfaces": cells, "variable_names": []}
    template: Record = common | {"ledger_version": templates.DIRECT_TEMPLATE_LEDGER_VERSION, "base_ledger_sha256": "d" * 64, "initial_surfaces": cells}
    return [(DirectProject, json.dumps(draft.model_dump(mode="json") | {"gradient_id": direct_gradient_id(draft)})),
            (ledger.MaterialGradientHeader, json.dumps(main)), (templates.TemplateHeader, json.dumps(template))]


def _kept(model: type[BaseModel], text: str, count: int) -> None:
    saved = model.model_validate_json(text)
    assert model.model_validate_json(saved.model_dump_json()) == saved and len(cast(Record, saved.model_dump()["fixed_surfaces"])) == count


@pytest.mark.parametrize("room", sorted(ROOMS))
def test_saved_documents_refuse_a_list_that_fixes_every_patch(project: DirectProject, room: str) -> None:
    """單角 8 片、四角 14 片全部固定：專案檔與兩本帳的標頭讀回都拒收；留一片可調的照收、寫出再讀相同。"""
    names = _names(ROOMS[room]())
    assert len(names) == {"one": 8, "every": 14}[room]
    for (model, left), (_, every) in zip(_documents(project, names, names[:-1]), _documents(project, names, names), strict=True):
        _kept(model, left, len(names) - 1)
        with pytest.raises(ValidationError, match="不能全部面片固定"):
            model.model_validate_json(every)


def test_saved_documents_judge_six_fixed_walls_by_the_patches_of_the_room(project: DirectProject) -> None:
    """六面外框全固定、還留一片斜牆分區可調：三種文件都照收；沒切斜牆的那一間同一份清單就是全部固定，拒收。"""
    names = _names(cases.one_corner())
    fixed = (*FRAME, "front_left@b")
    for (model, left), (_, box) in zip(_documents(project, names, fixed), _documents(project, FRAME, FRAME), strict=True):
        _kept(model, left, len(fixed))
        with pytest.raises(ValidationError, match="不能全部六面固定"):
            model.model_validate_json(box)


def test_a_frame_wall_name_covers_its_zones_when_judging_every_patch(project: DirectProject) -> None:
    """x0、y0 各切兩區又切前兩角的那一間（12 片）：六面牆名加四片斜牆分區共十個名字就是全部固定，解析與兩本帳的標頭當場拒收；
    少列一片斜牆分區都照收。專案檔只記片數，看不出牆名展成幾片，由排計畫時的展開拒收，不在這一題。"""
    names = _names(cases.mixed())
    assert len(names) == 12 and {"x0@a", "x0@b", "y0@a", "y0@b"} <= set(names)
    corners = tuple(name for name in names if name.partition("@")[0] not in FRAME)
    every, kept = (*FRAME, *corners), (*FRAME, *corners[:-1])
    assert parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in kept], surfaces=names) == dict.fromkeys(sorted(kept), SCHEME_MATERIAL)
    with pytest.raises(ValueError, match="不能全部面片固定"):
        parse_fixed_surfaces([f"{name}={SCHEME_MATERIAL}" for name in every], surfaces=names)
    for (model, left), (_, covered) in zip(_documents(project, names, kept)[1:], _documents(project, names, every)[1:], strict=True):
        _kept(model, left, len(kept))
        with pytest.raises(ValidationError, match="不能全部面片固定"):
            model.model_validate_json(covered)


def test_planning_a_search_refuses_every_patch_fixed() -> None:
    """四角那一間全部面片都固定，排計畫時拒收；留前左 a 區可調就排得出來，只有那一區有變數。"""
    scheme = cases.all_zoned()
    names = _names(scheme)
    with pytest.raises(ValueError, match="不能全部面片固定"):
        direct_plan.planned(scheme, _asked(names, {}, names))
    setup = direct_plan.planned(scheme, _asked(names, {"front_left@a": GAP50}, [name for name in names if name != "front_left@a"]))
    assert set(setup.starts) == {"front_left@a"} and design_names(setup.designs) == ("front_left@a.layer1.thickness_m", "front_left@a.layer2.thickness_m")


def test_the_command_reads_the_scheme_before_judging_six_fixed_walls(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """起跑清單超過六片時六面牆全固定還不能拒收，要先讀方案：方案不在就停在讀方案那一步；方案真的有斜牆分區就開得成。
    只給六片的照舊當場拒收，根資料夾都不建。"""
    scheme = cases.one_corner()
    path, names = tmp_path / "scheme.json", _names(scheme)
    path.write_text(scheme.model_dump_json(), encoding="utf-8")

    def attempt(where: Path, root: str, surfaces: Sequence[str], fixed: Sequence[str]) -> tuple[int, str]:
        listed = ",".join(GAP50 if name == "front_left@a" else "none" for name in surfaces)
        with case.in_process_command() as run:
            code = run("start", "--scheme", str(where), "--purpose", PURPOSE, "--root", str(tmp_path / root), "--input-version", "v-a", "--presets", listed,
                       "--mount", "on_wall", "--allowed", "front_left@a=glass_wool_48k", "--settings", str(case.small_settings(tmp_path / "settings.toml")),
                       *(item for name in fixed for item in ("--fixed-surface", f"{name}={SCHEME_MATERIAL}")))
        return code, capsys.readouterr().err

    fixed = (*FRAME, "front_left@b")
    code, told = attempt(tmp_path / "absent.json", "absent", names, fixed)
    assert code == cli.EXIT_FAILED and "absent.json" in told and "固定" not in told
    code, told = attempt(path, "real", names, fixed)
    assert code == 0, told
    (folder,) = case.search_folders(tmp_path / "real")
    assert set(json.loads((folder / folder_files.PROJECT_FILE).read_bytes())["fixed_surfaces"]) == set(fixed)
    code, told = attempt(path, "box", FRAME, FRAME)
    assert code == cli.EXIT_FAILED and "不能全部六面固定" in told and not (tmp_path / "box").exists()


# ---- 從開跑到匯出、重建 ----

@pytest.mark.parametrize("room", sorted(ROOMS))
def test_a_cut_room_goes_from_plan_to_export_and_back(room: str) -> None:
    """外框是六個固定阻抗、只有斜牆分區的兩間：排計畫 → 匯出 → 整份重讀 → 重建評分常數，片名與次序一路相同；
    只有前左 a 區換成貼在自己原牆上的材料，其他區的材料、每一區的座標與外框的數字都沒動。"""
    scheme = ROOMS[room]()
    names, tuned = _names(scheme), "front_left@a"
    fixed = ["front_left@b"] if room == "one" else [name for name in names if name != tuned]
    plan = direct_start.search_plan(scheme, _asked(names, {tuned: GAP50}, fixed), source_version="0" * 64)
    designs, setup = plan.designs, plan.setup
    assert tuple(design.surface_id for design in designs) == names == tuple(str(name) for name in plan.six.patch_ids)
    assert design_names(designs) == (f"{tuned}.layer1.thickness_m", f"{tuned}.layer2.thickness_m")
    assert [design.surface_id for design in designs if design.fixed_material_id is not None] == fixed
    walls = scheme.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None and [design.kept_material for design in designs[:6]] == [ConstantImpedance(impedance_pa_s_m=walls[name]) for name in FRAME]

    after = _exported(setup, designs)
    assert scheme.scene.plan is not None and after.scene.plan is not None
    before, written = ({f"{corner}@{zone.id}": zone for corner, zones in (one.scene.plan.corner_zones or {}).items() for zone in zones}
                       for one in (scheme, after) if one.scene.plan is not None)
    material = written[tuned].material
    assert isinstance(material, MountedOnWall) and material.wall == before[tuned].material
    assert {name for name in before if written[name] != before[name]} == {tuned}
    assert all(written[name].model_dump(exclude={"material"}) == before[name].model_dump(exclude={"material"}) for name in before)
    assert after.scene.impedance_pa_s_per_m_by_wall == walls and after.scene.surface_zones_by_wall is None
    again = direct_plan.checked_room(after, capabilities=CAPABILITIES, directivity=DIRECTIVITY, purpose=PURPOSE)
    assert tuple(again.names.values()) == names and dict(zip(names, again.kept.values(), strict=True))[tuned] == material
    assert tuple(str(name) for name in _constants(after).patch_ids) == names


# ---- 散射 ----

# 場景那面填的散射（四面互異）、兩面側牆整面材料自帶的、後右 a 區自帶的、換上的材料自帶的。
SCENE_SCATTERING: Final = {"floor": 0.11, "ceiling": 0.17, "x0": 0.21, "xL": 0.32, "y0": 0.43, "yL": 0.54}
Y0_OWN, YL_OWN, CORNER_OWN, NEW_OWN = 0.76, 0.61, 0.68, 0.83
CORNER_ZONES: Final = ("back_left@a", "back_left@b", "back_right@a", "back_right@b")
# 換哪幾片、換上的材料自帶散射的片、固定的片 → 四個斜牆分區該是多少。
COMBOS: Final[Mapping[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[float, ...]]]] = {
    "b": (("back_left@b",), (), (), (0.76, 0.76, 0.68, 0.61)),
    "y0": (("y0",), (), ("back_left@a",), (0.43, 0.43, 0.68, 0.61)),
    "y0_own": (("y0",), ("y0",), (), (0.83, 0.83, 0.68, 0.61)),
    "y0_b": (("y0", "back_left@b"), (), (), (0.43, 0.43, 0.68, 0.61)),
    "y0_own_b": (("y0", "back_left@b"), ("y0",), (), (0.83, 0.83, 0.68, 0.61)),
    "yL": (("yL",), (), (), (0.76, 0.76, 0.68, 0.54)),
}


@pytest.fixture(scope="module")
def scattered() -> direct_start.SearchPlan:
    """後兩角各切兩區的房間：四面牆在場景填互異的散射，兩面側牆整面材料與後右 a 區各自帶一個數。原牆全是固定阻抗。"""
    document = cases.six_scheme().model_dump(mode="json")
    scene = document["scene"]
    scene["scattering_by_wall"] = dict(SCENE_SCATTERING)
    for zone in scene["surface_zones_by_wall"]["x0"]:
        zone["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": cases.SAME}
    for zone, value in ((scene["surface_zones_by_wall"]["y0"][0], Y0_OWN), (scene["surface_zones_by_wall"]["yL"][0], YL_OWN),
                        (scene["plan"]["corner_zones"]["back_right"][0], CORNER_OWN)):
        zone["scattering"] = {"value": value, "source": "考卷自編"}
    scheme = Scheme.model_validate(document)
    return direct_start.search_plan(scheme, _asked(_names(scheme), {"y0": GAP50}, mount=MOUNT_RIGID), source_version="0" * 64)


@pytest.mark.parametrize("name", sorted(COMBOS))
def test_the_scattering_of_a_corner_zone_is_the_one_of_the_exported_scheme(scattered: direct_start.SearchPlan, name: str) -> None:
    """搜尋評分拿的整份散射，逐位等於匯出方案重建的那一份：沒自帶的斜牆分區跟它的側牆當下的值走，自帶的不被蓋；
    固定在方案材料的分區也跟著側牆換。"""
    tuned, own, fixed, expected = COMBOS[name]
    names = tuple(str(patch) for patch in scattered.six.patch_ids)
    setup = direct_plan.search_setup(scattered.setup.room, _asked(names, dict.fromkeys(tuned, GAP50), fixed, MOUNT_RIGID), scattered.setup.materials)
    given = MaterialScattering(value=NEW_OWN, source="考卷自編的材料")
    designs = tuple(replace(design, scattering=given) if design.surface_id in own else design for design in setup.designs)
    assert [design.surface_id for design in designs if design.fixed_material_id is not None] == list(fixed)
    searched = direct_start._looks(scattered, designs).scattering
    rebuilt = np.asarray(_constants(_exported(setup, designs)).scattering_by_patch, dtype=np.float64)
    assert searched.shape == rebuilt.shape and searched.tobytes() == rebuilt.tobytes(), (searched, rebuilt)
    first = dict(zip(names, rebuilt.reshape(len(names), -1)[:, 0].tolist(), strict=True))
    assert tuple(first[zone] for zone in CORNER_ZONES) == expected


# ---- 斜牆的角度進評分、進指紋、進梯度 ----

HARD_PA_S_M: Final = 411.6 * 500.0  # 很硬的牆：交接頻率停在上限，差分裡就沒有權重跟著材料動的那一份
WOOL_ZONE: Final = "back_right@a"
FRAME_ZONES: Final = ("x0@a", "x0@b")


class Slanted(NamedTuple):
    """後左整面斜牆、後右斜牆分兩區的房間；後右 a 區貼 24K 棉，只有它的厚度可調。"""

    plan: direct_start.SearchPlan
    objective: DirectObjective
    pressure: Complex
    routes: Callable[[jax.Array], tuple[tuple[jax.Array, ...], Callable[[Sequence[object]], NDArray[np.float64]]]]

    @property
    def six(self) -> SixCategoryConstants:
        return self.plan.six

    def at(self, thickness_m: float) -> tuple[Complex, ...]:
        found, _ = self.routes(jnp.asarray([thickness_m]))
        return tuple(np.asarray(route) for route in found)

    def material(self, routes: Sequence[Complex]) -> MaterialState:
        return MaterialState(tuple(design.surface_id for design in self.plan.designs), FourRoutes(*routes), self.six.scattering_by_patch,
                             np.asarray(constant_absorption_mask(design_materials(self.plan.designs), self.six.union_frequencies_hz)))

    def score(self, routes: Sequence[Complex], pressure: Complex | None = None, slope: Complex | None = None) -> DirectScore:
        given = self.pressure if pressure is None else pressure
        sweep = Sweep(tuple(self.six.fem_frequencies_hz.tolist()), tuple(str(name) for name in self.six.source_ids), self.objective._receivers, given,
                      () if slope is None else ("ripple",), slope)
        return self.objective.evaluate(sweep, self.material(routes), need_derivative=slope is not None)


class Sweep(NamedTuple):
    """合成的求解結果：欄位照 ``SweepResult`` 契約那幾格。"""

    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    pressure: Complex
    coefficient_keys: tuple[str, ...] = ()
    dp_dc: Complex | None = None
    model_id: str = "corner-room"
    model_digest: str = "digest-corner"
    version: str = "SweepResult.v1"


def _slanted_room(frame: Record, tuned: str) -> Slanted:
    """六類考卷那間小房切後兩角；``frame`` 是外框六面怎麼給（整面或分區），``tuned`` 那一區貼 24K 棉、厚度可調，其餘照原牆。"""
    document = six_cases.scheme_case("whole").model_dump(mode="json")
    hard: Record = {"kind": "constant_impedance", "impedance_pa_s_m": HARD_PA_S_M}
    cut, scene = {"along_end_m": 1.0, "along_side_m": 1.0}, document["scene"]
    zones: list[Record] = [{"area": "rectangle", "id": zone, "u_m": span, "v_m": [0.0, 2.6], "material": hard}
                           for zone, span in (("a", [0.0, 0.9]), ("b", [0.9, 2.0**0.5]))]
    scene["plan"] = plan_document(cuts={"back_left": cut, "back_right": cut}, corner_materials={"back_left": {"material": hard}},
                                  corner_zones={"back_right": zones})
    for field in ("surface_zones_by_wall", "impedance_pa_s_per_m_by_wall"):  # 兩種寫法只准給一種
        scene.pop(field, None)
    scene |= {**frame, "low_frequency_axis": "search_octave_24", "reflection_order_k": 1}
    scheme = Scheme.model_validate(document)
    plan = direct_start.search_plan(scheme, _asked(_names(scheme), {tuned: PLAIN24}), source_version="0" * 64)
    assert design_names(plan.designs) == (f"{tuned}.layer1.thickness_m",) and tuple(map(str, plan.six.fixed_patch_ids)) == ("back_left",)
    routes = route_evaluator(four_route_impedances(plan.designs, plan.six, air=plan.air, ranges=plan.ranges), plan.six)
    objective = DirectObjective(plan.six, receivers=tuple(point.receiver_id for point in scheme.receiver_set.points))
    return Slanted(plan, objective, _pressure(plan.six), cast("Callable[..., tuple[tuple[jax.Array, ...], Callable[..., NDArray[np.float64]]]]", routes))


@pytest.fixture(scope="module")
def slanted() -> Slanted:
    return _slanted_room({"impedance_pa_s_per_m_by_wall": dict.fromkeys(FRAME, HARD_PA_S_M)}, WOOL_ZONE)


@pytest.fixture(scope="module")
def zoned_frame() -> Slanted:
    """同一間斜牆房，外框的前牆 x0 也切兩區、兩區材料不同；貼棉、厚度可調的是外框那一區。"""
    walls: dict[str, list[Record]] = {name: [{"area": "whole_wall", "material": constant(HARD_PA_S_M)}] for name in FRAME}
    walls["x0"] = [{"area": "rectangle", "id": zone, "u_m": span, "v_m": [0.0, 2.6], "material": constant(value)}
                   for zone, span, value in (("a", [0.0, 0.9], HARD_PA_S_M), ("b", [0.9, 3.5], 0.6 * HARD_PA_S_M))]
    return _slanted_room({"surface_zones_by_wall": walls}, FRAME_ZONES[0])


def _pressure(c: SixCategoryConstants) -> Complex:
    """手寫的聲壓 [頻, 喇叭, 座位]：平滑、有起伏、含相位，每一格都不同。"""
    speakers, seats = c.direct_distances_m.shape
    x, s, r = np.meshgrid(np.log2(c.fem_frequencies_hz), np.arange(speakers), np.arange(seats), indexing="ij")
    level = 2.4 * np.sin((1.3 + 0.07 * r) * x + 0.23 * s) + 0.3 * r * x
    return np.asarray((1.0 + 0.4 * s + 0.25 * r) * 10.0 ** (level / 20.0) * np.exp(1j * (0.11 * r * x + 0.7 * s)), dtype=np.complex128)


def test_a_ledger_of_the_old_slanted_wall_rule_cannot_be_continued(slanted: Slanted, tmp_path: Path) -> None:
    """同一間斜牆房、同一組材料，只把評分常數換回舊規則（每片一個 0 度角）：指紋不同，舊規則那本帳拒收；同一套規則的照讀。"""
    c, plan = slanted.six, slanted.plan
    count = len(c.patch_ids)
    assert len(c.angles_deg) > count and np.any(c.angles_deg > 0.0)
    old = c._replace(bounce_angle=np.zeros_like(c.bounce_angle), angle_offsets=np.arange(count + 1), angles_deg=np.zeros(count), cosines=np.ones(count))
    model = ledger.DirectModel(case.MODEL_DIGEST, case.INPUT_VERSION, case.RESIDUAL_LIMIT, "mesh-hand", "physics-hand", tuple(plan.setup.room.names))
    before, now = (ledger.header_for(model, plan.designs, plan.setup.settings, objective_constants=constants, table=plan.setup.table,
                                     program_fingerprint=case.PROGRAM) for constants in (old, c))
    assert {name for name in type(now).model_fields if getattr(before, name) != getattr(now, name)} == {"objective_fingerprint"}
    path = case.direct_folder(tmp_path) / folder_files.LEDGER_FILE
    ledger.write_ledger(path, before, ())
    assert ledger.read_ledger(path, expected_header=before)[0] == before
    with pytest.raises(ValueError, match=r"^帳本標頭跟這一次對不上：\['objective_fingerprint'\]"):
        ledger.read_ledger(path, expected_header=now)


def test_the_slanted_wall_arrays_are_fed_when_the_score_runs(slanted: Slanted) -> None:
    """固定斜牆的五張表都在評分的輸入清單裡：分數跟把常數直接寫進程式的那一份在六類的尺之內；
    只換掉其中一張（早反射那一張），不重新編譯分數就變——沒被編成常數。"""
    c, objective = slanted.six, slanted.objective
    names = score_array_names(c)
    assert [name for name in names if name.startswith("fixed_")] == ["fixed_normal", "fixed_angles_deg", "fixed_cosines", "fixed_early", "fixed_late_alpha"]
    routes = slanted.at(0.1)
    found = slanted.score(routes)
    mask = jnp.asarray(slanted.material(routes).constant_material)
    fem, normal, early, paris = (jnp.asarray(route) for route in routes)
    pressure = jnp.asarray(np.moveaxis(slanted.pressure, 0, -1))
    built_in = jax.jit(lambda *given: six_category_costs(c, given[0], given[1], given[2], given[3], given[4], mask))(fem, normal, early, paris, pressure)
    fed, expected = (np.asarray(costs[:6], dtype=np.float64) for costs in (found.aux.categories, built_in))
    rulers = np.asarray([contract_value(name) for name in SIX_RULERS])
    rulers[5] *= max(abs(float(expected[5])), 1.0)  # 低頻那把是相對的，近零用 1 當分母
    assert np.all(np.isfinite(fed) & (np.abs(fed - expected) <= rulers)), (fed, expected)
    traces, place, arrays = objective.trace_counts, names.index("fixed_early"), objective._arrays
    with pytest.MonkeyPatch.context() as swap:
        swap.setattr(objective, "_arrays", tuple(array * 0.2 if index == place else array for index, array in enumerate(arrays)))
        moved = slanted.score(routes)
    assert objective.trace_counts == traces and abs(moved.objective_total - found.objective_total) > float(np.max(rulers))
    assert slanted.score(routes).objective_total == found.objective_total


def test_the_total_of_a_slanted_room_agrees_with_a_central_difference(slanted: Slanted) -> None:
    """總分對四路阻抗各自的大小、與對聲壓一個隨頻起伏的方向，偏導跟中央差分在梯度尺之內；交接頻率停在上限，差分才沒有另一份。"""
    routes, c = slanted.at(0.1), slanted.six
    ripple = slanted.pressure * np.sin(np.log2(c.fem_frequencies_hz))[:, None, None]
    score = slanted.score(routes, slope=ripple[..., None])
    assert bool(score.aux.categories.capped_by_upper_limit) and score.partials is not None
    frequencies, names = tuple(c.fem_frequencies_hz.tolist()), ("fem", "normal", "early", "paris", "ripple")
    slopes = [np.stack([route if index == place else np.zeros_like(route) for index in range(len(names))], axis=-1) for place, route in enumerate(routes)]
    pushed = np.zeros((len(frequencies), 1, len(names)), dtype=np.complex128)
    pushed[:, 0, 4] = 1.0
    automatic = score.partials.gradient(ParameterMap(frequencies, ("ripple",), names, pushed, dense_pullback(FourRoutes(*slopes)))).total

    def total(place: int, step: float) -> float:
        if place == 4:
            return slanted.score(routes, slanted.pressure + step * ripple).objective_total
        return slanted.score([route * (1.0 + step) if index == place else route for index, route in enumerate(routes)]).objective_total

    central = np.asarray([(total(place, DIFFERENCE_STEP) - total(place, -DIFFERENCE_STEP)) / (2.0 * DIFFERENCE_STEP) for place in range(len(names))])
    assert np.all(np.isfinite(automatic) & (np.abs(automatic - central) <= GRADIENT_ABS + GRADIENT_REL * np.abs(central))), (automatic, central)
    assert np.count_nonzero(np.abs(central) > GRADIENT_ABS) >= 3, central


def test_the_gradient_flows_through_the_impedance_at_each_angle(slanted: Slanted) -> None:
    """只餵「棉厚 → 逐入射角的阻抗 → 早反射」那一路：偏導不是零，跟只讓那一路動的中央差分在梯度尺之內。"""
    thickness = 0.1
    routes, pull = slanted.routes(jnp.asarray([thickness]))
    held = tuple(np.asarray(route) for route in routes)
    score = slanted.score(held, slope=np.zeros((*slanted.pressure.shape, 1), dtype=np.complex128))
    assert score.partials is not None and bool(score.aux.categories.capped_by_upper_limit)
    weights = [np.asarray(weight) if place == 2 else np.zeros_like(held[place]) for place, weight in enumerate(score.partials.d_routes)]
    automatic = float(pull(weights)[0]) * thickness
    step = DIFFERENCE_STEP * thickness

    def early_only(value: float) -> float:
        moved = slanted.at(value)
        return slanted.score([moved[2] if place == 2 else route for place, route in enumerate(held)]).objective_total

    central = (early_only(thickness + step) - early_only(thickness - step)) / (2.0 * step) * thickness
    tolerance = GRADIENT_ABS + GRADIENT_REL * abs(central)
    assert abs(automatic - central) <= tolerance and abs(automatic) > 1e3 * tolerance, (automatic, central)


def _only(room: Slanted, routes: Sequence[Complex], zone: str) -> FourRoutes:
    """四路阻抗只留 ``zone`` 那一片，其他片都是零；逐角那一路照它自己那幾個角的欄取。"""
    place = [str(name) for name in room.six.patch_ids].index(zone)
    columns = slice(*(int(edge) for edge in room.six.angle_offsets[place:place + 2]))
    kept = [np.zeros_like(route) for route in routes]
    for index, route in enumerate(routes):
        own = (slice(None), columns) if index == 2 else (slice(place, place + 1),)
        kept[index][own] = route[own]
    return FourRoutes(*kept)


def test_a_zoned_frame_wall_of_a_slanted_room_agrees_with_a_central_difference(zoned_frame: Slanted) -> None:
    """抓：斜牆房的外框牆也分區時，有一路或有一區斷了梯度（#2250，接回 #2216 拿掉的那間分區房）。四路阻抗各自的大小、聲壓的起伏，
    再加外框 x0 兩區各自單獨動四路：總分的偏導跟中央差分在同一把梯度尺之內，而且外框每一區真的影響總分；交接頻率停在上限。"""
    room, c = zoned_frame, zoned_frame.six
    assert [name for name in map(str, c.patch_ids) if "@" in name] == [*FRAME_ZONES, "back_right@a", "back_right@b"]
    routes = room.at(0.1)
    ripple = room.pressure * np.sin(np.log2(c.fem_frequencies_hz))[:, None, None]
    score = room.score(routes, slope=ripple[..., None])
    assert bool(score.aux.categories.capped_by_upper_limit) and score.partials is not None
    still = [np.zeros_like(route) for route in routes]
    moves = {name: FourRoutes(*(route if index == place else still[index] for index, route in enumerate(routes)))
             for place, name in enumerate(("fem", "normal", "early", "paris"))}
    moves |= {"ripple": FourRoutes(*still)} | {zone: _only(room, routes, zone) for zone in FRAME_ZONES}
    names, frequencies = tuple(moves), tuple(c.fem_frequencies_hz.tolist())
    pushed = np.zeros((len(frequencies), 1, len(names)), dtype=np.complex128)
    pushed[:, 0, names.index("ripple")] = 1.0
    slopes = FourRoutes(*(np.stack([np.asarray(move[place]) for move in moves.values()], axis=-1) for place in range(len(routes))))
    automatic = score.partials.gradient(ParameterMap(frequencies, ("ripple",), names, pushed, dense_pullback(slopes))).total

    def total(name: str, step: float) -> float:
        moved = [route + step * np.asarray(slope) for route, slope in zip(routes, moves[name], strict=True)]
        return room.score(moved, room.pressure + step * ripple if name == "ripple" else None).objective_total

    central = np.asarray([(total(name, DIFFERENCE_STEP) - total(name, -DIFFERENCE_STEP)) / (2.0 * DIFFERENCE_STEP) for name in names])
    assert np.all(np.isfinite(automatic) & (np.abs(automatic - central) <= GRADIENT_ABS + GRADIENT_REL * np.abs(central))), (names, automatic, central)
    seen = dict(zip(names, np.abs(central).tolist(), strict=True))
    assert all(seen[name] > 1e3 * GRADIENT_ABS for name in ("normal", "early", "paris", "ripple", *FRAME_ZONES)), seen


def test_the_gradient_reaches_the_wool_on_a_zone_of_the_frame(zoned_frame: Slanted) -> None:
    """外框 x0@a 貼的棉：厚度 → 四路阻抗 → 總分整條走產品的反傳，偏導不是零，跟中央差分在梯度尺之內。"""
    thickness = 0.1
    routes, pull = zoned_frame.routes(jnp.asarray([thickness]))
    score = zoned_frame.score([np.asarray(route) for route in routes], slope=np.zeros((*zoned_frame.pressure.shape, 1), dtype=np.complex128))
    assert score.partials is not None and bool(score.aux.categories.capped_by_upper_limit)
    automatic, step = float(pull(score.partials.d_routes)[0]) * thickness, DIFFERENCE_STEP * thickness
    above, below = (zoned_frame.score(zoned_frame.at(thickness + move)).objective_total for move in (step, -step))
    central = (above - below) / (2.0 * step) * thickness
    tolerance = GRADIENT_ABS + GRADIENT_REL * abs(central)
    assert abs(automatic - central) <= tolerance and abs(automatic) > 1e3 * tolerance, (automatic, central)


# ---- 整塊在切角外、房間裡沒有牆的分區（#2243） ----

WOOL48: Final = "glass_wool_48k"
PLAIN_WALL: Final = constant(5000.0)
# 離牆 7 公分的布：真的排進去就會多一個面、一塊布、一個空腔。
CLOTH_70MM: Final[Record] = {"kind": "mounted_on_wall", "wall": PLAIN_WALL, "layers": [
    {"kind": "fabric", "surface_mass_kg_m2": 0.2, "flow_resistance_pa_s_m": 200.0}, {"kind": "air", "thickness_m": 0.07}]}
type Cell = tuple[tuple[float, float], tuple[float, float]]
FLAT: Final[Mapping[str, Cell]] = {"out": ((2.8, 3.0), (0.0, 0.2)), "near": ((0.0, 2.8), (0.0, 2.0)), "in": ((2.8, 3.0), (0.2, 2.0))}


def _side(edge: float) -> Mapping[str, Cell]:
    """左牆切到 2.4 公尺就轉成斜牆；``edge`` 是最後一區從哪裡開始。"""
    return {"in": ((0.0, 1.2), (0.0, 1.5)), "near": ((1.2, edge), (0.0, 1.5)), "out": ((edge, 3.0), (0.0, 1.5))}


OUTSIDE: Final[Mapping[str, tuple[str, Mapping[str, Cell]]]] = {
    "side": ("y0", _side(2.4)), "sliver": ("y0", _side(2.39995)), "ceiling": ("ceiling", FLAT), "floor": ("floor", FLAT)}


def _strips(width: float) -> Mapping[str, Cell]:
    """左牆中間兩條窄帶緊挨著：前一條併進隔壁，後一條（``out``）併完還留在房間殼裡。"""
    return {"in": ((0.0, 1.2), (0.0, 1.5)), "thin": ((1.2, 1.2 + width), (0.0, 1.5)), "out": ((1.2 + width, 1.2 + 2 * width), (0.0, 1.5)),
            "near": ((1.2 + 2 * width, 3.0), (0.0, 1.5))}


# 房間裡看得到、卻窄到撐不起貼材的 ``out``：（切不切角, 哪一面, 怎麼分）。
NARROW: Final[Mapping[str, tuple[bool, str, Mapping[str, Cell]]]] = {
    "tail": (True, "y0", _side(2.39995)), "kept strip": (True, "y0", _strips(0.0002)),
    "ceiling": (True, "ceiling", {"out": ((0.0, 3.0), (0.0, 0.0001)), "near": ((0.0, 1.5), (0.0001, 2.0)), "in": ((1.5, 3.0), (0.0001, 2.0))}),
    "box": (False, "y0", {"in": ((0.0, 1.2), (0.0, 1.5)), "out": ((1.2, 1.20015), (0.0, 1.5)), "near": ((1.20015, 3.0), (0.0, 1.5))})}


def _cut_room(walls: Mapping[str, Mapping[str, Cell]], materials: Mapping[str, Record] | None = None, *, cut: bool = True) -> Scheme:
    """小房後左切一角；``walls`` 那幾面各分成這幾區，``materials`` 沒點名的都是同一種原牆。"""
    plan = plan_document(cuts={"back_left": BACK_CUT}, corner_materials={"back_left": {"material": PLAIN_WALL}}) if cut else plan_document()
    document = small_room("clipped", plan, zoned_walls=True).model_dump(mode="json")
    for wall, cells in walls.items():
        document["scene"]["surface_zones_by_wall"][wall] = [
            {"area": "rectangle", "id": zone, "u_m": u, "v_m": v, "material": (materials or {}).get(f"{wall}@{zone}", PLAIN_WALL)}
            for zone, (u, v) in cells.items()]
    return Scheme.model_validate(document)


def _searching(scheme: Scheme, starts: Mapping[str, str], **more: object) -> StartRequest:
    """只搜 ``starts`` 那幾片，其餘固定在方案的材料。"""
    names = _names(scheme)
    asked = _asked(names, starts, [name for name in names if name not in starts])
    return StartRequest.model_validate(asked.model_dump() | more)


def _limited(keys: Sequence[str]) -> Record:
    """這幾面（牆名或面片代號）的深度上限、准用清單與可調範圍。"""
    return {"max_depths": dict.fromkeys(keys, 0.12), "allowed_targets": dict.fromkeys(keys, (WOOL48, NONE_TARGET)),
            "ranges": dict.fromkeys(keys, {WOOL48: ZoneRange(porous_m=(0.05, 0.1))})}


def _cut_places(cuts: direct_cuts.WallCuts, wall: str) -> dict[str, tuple[tuple[float, ...], float]]:
    return {key[1]: found for key, found in cuts.slabs.items() if key[0].wall_name() == wall}


@pytest.mark.parametrize(("place", "whole"), [("ceiling", False), ("floor", True), ("side", True), ("sliver", False)])
def test_a_searched_zone_outside_the_room_plans_exactly_like_a_fixed_one(place: str, whole: bool) -> None:
    """切角外（或只剩 0.05 公釐、併進隔壁）那一區設成搜尋、帶著自己的上限、准用清單與範圍，寫牆名或寫面片都一樣：
    整份計畫與兩本帳的標頭，跟一開始就把它固定在原牆的那一份相同。"""
    wall, cells = OUTSIDE[place]
    scheme = _cut_room({wall: cells})
    out, near, rest = (f"{wall}@{zone}" for zone in ("out", "near", "in"))
    starts = {near: GAP50, rest: GAP50}
    found, same = (direct_start.search_plan(scheme, asked, source_version="0" * 64) for asked in (
        _searching(scheme, {**starts, out: GAP50}, **_limited([wall] if whole else [out, near, rest])),
        _searching(scheme, starts, **_limited([near, rest]))))
    assert [surface_id(patch.key) for patch in found.geometry.patches if patch.layer is None] == [out]
    assert found.cuts_m == {near: (0.05, 0.1, 0.12), rest: (0.05, 0.1, 0.12)} == same.cuts_m
    assert (found.geometry, found.rules, found.designs) == (same.geometry, same.rules, same.designs)
    assert found.setup.starts == starts and found.setup.fixed == same.setup.fixed and found.setup.fixed[out] == SCHEME_MATERIAL
    for given, wanted in ((found.setup.caps, same.setup.caps), (found.setup.allowed, same.setup.allowed), (found.setup.ranges, same.setup.ranges)):
        assert set(given) == {near, rest} and given == wanted
    main, other = case.planned_header(found), case.planned_header(same)
    second, second_other = (template_header_for(header, plan.setup.settings, plan.setup.room.kept, base_ledger_sha256="e" * 64,
                                                allowed=plan.setup.allowed, table=plan.setup.table) for header, plan in ((main, found), (other, same)))
    assert (main, second) == (other, second_other) and out in main.fixed_surfaces


@pytest.mark.parametrize(("place", "searched"), [("ceiling", True), ("floor", False), ("side", False), ("side", True)])
def test_a_deep_material_on_a_zone_outside_the_room_cuts_nothing(place: str, searched: bool) -> None:
    """切角外那一區貼著離牆 7 公分的布，不管設成固定還是搜尋：它沒有切面、沒有上限、不算有布、不算有空腔，隔壁也不多一個面；
    整間的切面跟那一區是原牆時逐位相同，喇叭與座位那一項前檢照樣核得過。"""
    wall, cells = OUTSIDE[place]
    out, near, rest = (f"{wall}@{zone}" for zone in ("out", "near", "in"))
    scheme, plain = _cut_room({wall: cells}, {out: CLOTH_70MM}), _cut_room({wall: cells})
    starts, caps = {near: GAP50, rest: GAP50}, {near: 0.12, rest: 0.12}
    plan = direct_start.search_plan(scheme, _searching(scheme, starts | ({out: GAP50} if searched else {}), max_depths=caps), source_version="0" * 64)
    cuts, clean = direct_cuts.wall_cuts(plan.setup), direct_cuts.wall_cuts(direct_plan.planned(plain, _searching(plain, starts, max_depths=caps)))
    assert _cut_places(cuts, wall) == {"out": ((), 0.0), "near": ((0.05, 0.1, 0.12), 0.12), "in": ((0.05, 0.1, 0.12), 0.12)}
    assert cuts == clean and not cuts.cloth and {surface_id(key) for key in cuts.cavity} == {near, rest}
    assert (plan.rules.cloth_zones, plan.rules.cavity_zones) == (cuts.cloth, cuts.cavity)
    read = cast(dict[str, float], direct_checks.placement_reading(plan.geometry, plan.reach())["max_depth_m"])
    assert out not in read and (read[near], read[rest]) == (0.12, 0.12)
    assert plan.setup.placed[out] == named_materials(plan.setup.room.kept)[out]


def _refused_as_narrow(scheme: Scheme, asked: StartRequest, name: str) -> None:
    with pytest.raises(direct_plan.UnsupportedDirectScheme, match="在房間裡太窄") as refused:
        direct_start.search_plan(scheme, asked, source_version="0" * 64)
    assert refused.value.surface == name and "有厚度的材料" in refused.value.text and name not in refused.value.text


@pytest.mark.parametrize("place", sorted(NARROW))
def test_a_deep_material_on_a_zone_too_narrow_to_hold_it_is_refused(place: str) -> None:
    """房間裡還有這一條、只是窄到撐不起貼材，牆上又貼著有厚度的材料：開跑前就點名拒收，不等搜完才被正式 04 退回來。
    固定不搜、交給搜尋（併掉的那幾種）、固定改放剛背的構造都一樣：終點還要拿原本的牆再算一份。"""
    cut, wall, cells = NARROW[place]
    scheme, out, starts = _cut_room({wall: cells}, {f"{wall}@out": CLOTH_70MM}, cut=cut), f"{wall}@out", {f"{wall}@in": GAP50}
    fixed = _searching(scheme, starts)
    _refused_as_narrow(scheme, fixed, out)
    _refused_as_narrow(scheme, fixed.model_copy(update={"fixed_surfaces": fixed.fixed_surfaces | {out: GAP50}}), out)
    if place != "kept strip":
        _refused_as_narrow(scheme, _searching(scheme, starts | {out: GAP50}), out)


@pytest.mark.parametrize("switch", ["on", "off"])
def test_a_lining_on_a_zone_too_narrow_to_hold_it_is_still_named(tmp_path: Path, switch: str) -> None:
    """切角只留一絲在房裡、貼著一層的搜尋區（#2260 不放寬）：左右對稱開著關著都照舊點名太窄拒收，不說成對稱的問題。"""
    from aosr.gui.zone_design import DesignSettings
    from tests.engine._direct_gui_cases import _direct_room, _direct_serve
    from tests.engine._zone_symmetry_room import searching

    cut, wall, cells = NARROW["tail"]
    scheme = _cut_room({wall: cells}, {f"{wall}@out": CLOTH_70MM}, cut=cut)
    design = searching({wall: ["in", "out"]}, scheme_id=scheme.scheme_id, **({} if switch == "on" else {"left_right_symmetry": "off"}))
    with _direct_serve(_direct_room(tmp_path / "data", scheme, DesignSettings.model_validate(design))) as page:
        refused = page.plan(scheme.scheme_id)
    said = refused.json()["error"]["message"]
    assert refused.status_code == 400 and "「out」" in said and "在房間裡太窄" in said and "左右對稱" not in said, said


@pytest.mark.parametrize("place", ["box", "tail"])
def test_the_formal_run_refuses_the_same_narrow_zone(place: str) -> None:
    """同一間房直接交給正式 04（長方形與切角各走各的路）：也是這一區、也是同一個原因。"""
    cut, wall, cells = NARROW[place]
    with pytest.raises(ValueError, match=rf"^分區 {wall}\.out 貼了有厚度的材料，但在這間房裡太窄"):
        formal_04(_cut_room({wall: cells}, {f"{wall}@out": CLOTH_70MM}, cut=cut), context())


def test_a_narrow_zone_left_in_the_room_is_not_searched_for_deep_materials() -> None:
    """窄區旁邊還有別條界線時，併完還留在房間殼裡：切得出網格、搜得下去，一換上有厚度的材料終點就拒收，所以開跑前先擋。
    只准不貼、或固定在原牆的照舊放行。"""
    scheme = _cut_room({"y0": _strips(0.0002)})
    starts = {"y0@in": GAP50}
    _refused_as_narrow(scheme, _searching(scheme, starts | {"y0@out": GAP50}), "y0@out")
    names = _names(scheme)
    bare = _searching(scheme, starts).model_copy(update={
        "fixed_surfaces": {name: SCHEME_MATERIAL for name in names if name not in ("y0@in", "y0@out")}, "allowed_targets": {"y0@out": (NONE_TARGET,)}})
    kept, searched = (direct_plan.planned(scheme, asked) for asked in (_searching(scheme, starts), bare))
    assert set(kept.starts) == {"y0@in"} and set(searched.starts) == {"y0@in", "y0@out"}
    assert not kept.room.absent & {"y0@out"} and direct_cuts.wall_cuts(kept) == direct_cuts.wall_cuts(searched)


@pytest.mark.parametrize("material", ["cloth on the wall", "rigid panel"])
@pytest.mark.parametrize("place", sorted(NARROW))
def test_a_narrow_zone_without_depth_is_merged_as_before(place: str, material: str) -> None:
    """只有布、或剛背的構造：正式 04 當成牆面阻抗、不佔房間，窄區照舊併進隔壁，整間的切面跟原牆那一份相同。"""
    layers = CLOTH_70MM["layers"]
    flat: Record = ({"kind": "mounted_on_wall", "wall": PLAIN_WALL, "layers": cast(list[Record], layers)[:1]} if material == "cloth on the wall"
                    else {"kind": "assembly", "backing": "rigid", "layers": layers})
    cut, wall, cells = NARROW[place]
    scheme, plain = (_cut_room({wall: cells}, {f"{wall}@out": one}, cut=cut) for one in (flat, PLAIN_WALL))
    found, same = (direct_cuts.wall_cuts(direct_plan.planned(one, _searching(one, {f"{wall}@in": GAP50}))) for one in (scheme, plain))
    assert found == same and _cut_places(found, wall)["out"] == ((), 0.0)


@pytest.mark.parametrize("place", sorted(OUTSIDE))
def test_the_cuts_skip_a_zone_outside_the_room_even_when_it_is_searched(place: str) -> None:
    """排切面那一支自己也認得：就算交進來的設定把切角外那一區當成要搜的，它還是不排、不動隔壁。"""
    wall, cells = OUTSIDE[place]
    scheme, out = _cut_room({wall: cells}), f"{wall}@out"
    setup = direct_plan.planned(scheme, _searching(scheme, {f"{wall}@in": GAP50}, max_depths={f"{wall}@in": 0.12}))
    loose = setup._replace(fixed={name: material for name, material in setup.fixed.items() if name != out})
    assert out in loose.starts and out not in setup.starts
    assert direct_cuts.wall_cuts(loose) == direct_cuts.wall_cuts(setup)


@pytest.mark.parametrize("material", ["plain", "pasted"])
def test_a_search_with_every_zone_outside_the_room_is_refused(material: str) -> None:
    """要搜的區全在切角外（天花與地板各一塊）：沒有東西可以換，當場講明是哪一區、為什麼；房裡再交一區給搜尋就排得出來。"""
    walls = {"floor": FLAT, "ceiling": FLAT}
    scheme = _cut_room(walls, {} if material == "plain" else {"ceiling@out": CLOTH_70MM})
    outside = {"floor@out": GAP50, "ceiling@out": GAP50}
    with pytest.raises(direct_plan.UnsupportedDirectScheme, match="在房間裡沒有牆面") as refused:
        direct_plan.planned(scheme, _searching(scheme, outside))
    assert refused.value.surface == "floor@out" and "沒有一區可以搜" in refused.value.text
    assert set(direct_plan.planned(scheme, _searching(scheme, {**outside, "y0": GAP50})).starts) == {"y0"}


def test_a_zone_outside_the_room_takes_no_seat_in_the_next_round() -> None:
    """換切角外那一區的材料，分數一點都不變：列進換材名單就會排在每一個變差的真候選前面、佔掉進重調的名額。
    名單與進重調的那幾個，都要跟一開始就把它固定的那一份相同。"""
    wall, cells = OUTSIDE["side"]
    scheme = _cut_room({wall: cells})
    out, near, rest = (f"{wall}@{zone}" for zone in ("out", "near", "in"))

    def objective(designs: Sequence[SurfaceDesign]) -> HandObjective:
        now = {design.surface_id: design.preset_id for design in designs}
        level = 19.0 if now[near] == PLAIN24 else 20.0 if now[near] == now[rest] == GAP50 else 21.0
        return HandObjective({0: ((0.0, level), (1.0, level))})

    def rounds_of(starts: Mapping[str, str]) -> tuple[list[tuple[str, str]], list[str]]:
        setup = direct_plan.planned(scheme, _searching(scheme, starts))
        context = rounds.TemplateContext(setup.settings, setup.table, named_materials(setup.room.kept), objective, setup.mount, setup.fixed,
                                         max_depths=setup.caps, allowed=setup.allowed, ties=setup.ties, ranges=setup.ranges or None)
        point = rounds.TemplatePoint(setup.designs, baseline_theta(setup.designs), 20.0, 20.0, ())
        listed = alternatives(surfaces_of(setup.designs), setup.settings, setup.fixed, setup.allowed, setup.caps, setup.ties)
        return list(listed), [one.candidate_id for one in ranked(rounds.quick_scores(point, context), setup.settings.templates.max_per_round)]

    starts = {near: GAP50, rest: GAP50}
    listed, picked = rounds_of({**starts, out: GAP50})
    assert (listed, picked) == rounds_of(starts)
    assert {surface for surface, _ in listed} == {near, rest} and len(listed) == 6
    assert picked == [f"{near}->glass_wool_24k", f"{rest}->glass_wool_24k", f"{rest}->glass_wool_96k"]


def test_a_pair_with_one_side_outside_the_room_is_refused_by_name() -> None:
    """左右成對、一邊整塊在切角外：不默默拆開，點名拒收。"""
    scheme = _cut_room({"y0": _side(2.4), "yL": _side(2.4)})
    pair = ("y0@out", "yL@out")
    with pytest.raises(ValueError, match="y0@out"):
        direct_plan.planned(scheme, _searching(scheme, dict.fromkeys((*pair, "y0@in"), GAP50), ties=(pair,)))


# 三區都在房裡：左邊那一區限深 12 公分、中間固定貼 7 公分的布、右邊那一區不限深。數字是修 #2243 之前的程式排的。
ALL_INSIDE: Final = {"in": ((0.025, 0.05, 0.07, 0.1, 0.12), 0.12), "near": ((0.025, 0.05, 0.07), 0.07),
                     "out": ((0.025, 0.05, 0.07, 0.1, 0.12, 0.15, 0.2, 0.3), 0.3)}


@pytest.mark.parametrize(("edge", "cut"), [(2.4, False), (2.2, False), (2.2, True)])
def test_a_room_with_every_zone_inside_is_cut_as_before(edge: float, cut: bool) -> None:
    """長方形房，與切了角但每一區都還有牆面的房間：切面、布與空腔照舊，沒有一區被當成在外面。"""
    scheme = _cut_room({"y0": _side(edge)}, {"y0@near": CLOTH_70MM}, cut=cut)
    setup = direct_plan.planned(scheme, _searching(scheme, {"y0@in": GAP50, "y0@out": GAP50}, max_depths={"y0@in": 0.12}))
    cuts = direct_cuts.wall_cuts(setup)
    assert set(setup.starts) == {"y0@in", "y0@out"} and setup.caps == {"y0@in": 0.12}
    assert _cut_places(cuts, "y0") == ALL_INSIDE
    assert {surface_id(key) for key in cuts.cloth} == {"y0@near"}
    assert {surface_id(key) for key in cuts.cavity} == {"y0@in", "y0@near", "y0@out"}
