"""一個面的設計（:class:`SurfaceDesign`）與「從 preset 組設計」那幾支：開跑那一組起跑配置的原料。

從 ``material_gradient`` 原樣搬出來（#1206 第 2 支修補；``material_gradient`` 照原名接出去）：這幾支只讀設定與材料資料、
不算數，網頁行程核左右對稱的綁定（``aosr.gui.gradient_plan``）要建同一組起跑配置，而網頁行程不准載入 JAX
（``test_web_process_never_imports_jax``）。所以這一檔**不准載入 JAX**，也不准載入會載入 JAX 的模組。

設計變數是每面棉板厚度（多孔層）與空腔深度（空氣層），家族另列的其他可調參數（#1564：板厚、槽寬、槽距、孔徑、孔距）
接在後面；變數名是樣板的 ``layer<層號>.<欄位>``（:func:`aosr.materials.variable_names.variable_name`）。
純函式，沒有命令列、沒有行程、不印東西。
"""
from __future__ import annotations

import itertools
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from pydantic import TypeAdapter, ValidationError

from aosr.config.material_gradient import (
    DEPTH_FIELD, EXTRA_FIELDS, MOUNT_ON_WALL, MOUNT_RIGID, MOUNTS, SCHEME_MATERIAL, WOOL_FIELDS, ExtraVariableSettings,
    FamilySettings, MaterialGradientSettings, Mount, is_fixed_target,
)
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, ConstantImpedance, Layer, MeasuredImpedance, MountedOnWall, PorousLayer, SurfaceMaterial,
)
from aosr.materials.library import cavity_layers, tuned_layer, untuned_depth_m, wool_layer
from aosr.materials.variable_names import variable_name
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import FixedCandidate, LibraryPreset, PresetMaterial

_THICKNESS = "thickness_m"
# 貼在原牆上時原牆收的型別（``MountedOnWall.wall``）：不收本身已是貼牆構造的材料（只有一層巢狀）。
# 用 type 陳述式：只是型別別名、不在模組層建材料（材料只有一個出生地，``test_material_flow``）。
type WallMaterial = Assembly | ConstantImpedance | MeasuredImpedance


@dataclass(frozen=True)
class ExtraSpec:
    """棉厚、空腔以外的一個設計變數（#1564）：樣板變數名、可空的產品規格（取規格用；空的是連續量）、算不算進總深度。
    盒界在 :class:`SurfaceDesign` 的 ``lower``／``upper`` 裡（接在棉厚、空腔之後）。"""

    name: str
    choices: tuple[float, ...] | None
    depth: bool


@dataclass(frozen=True)
class SurfaceDesign:
    """一個面的設計：樣板（沒有樣板是 None）、哪些樣板變數是設計變數、各自上下界、合法厚度與總深度上限、
    保留的原牆材料。

    ``variables`` 照「厚度、空腔」的順序，名字是樣板的 ``layer<層號>.<欄位>``；
    厚度界是合法厚度的最薄到最厚，空腔界是家族的空腔範圍（公尺）。
    ``material`` 是 None 時：``kept_material`` 有值就是「不貼、保留方案原本的牆」（整條鏈用這份材料的垂直入射阻抗，
    常數、沒有變數），兩個都 None 才是剛性面。有樣板的面不收 ``kept_material``。``preset_id`` 是 ``fixed:<代號>``
    （#1082 段 2-3b，換樣板整塊換成准用清單裡的固定材料）時也沒有樣板：``kept_material`` 就是那份固定材料（整塊、常數）。
    ``mount`` 是這一次搜尋的安裝方式（#990）；``backing_material`` 是貼在原牆上時那一面原本的牆，只在 ``on_wall``
    而且有樣板時必填，其他情況拒收。``material`` 仍是 preset 那份構造（終點照舊逐欄核身分）。
    """

    surface_id: str
    preset_id: str | None
    family_id: str | None
    material: Assembly | None
    variables: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    thickness_variable: str | None
    cavity_variable: str | None
    legal_thicknesses_m: tuple[float, ...]
    max_total_depth_m: float | None
    kept_material: SurfaceMaterial | None = None
    mount: Mount = MOUNT_RIGID
    backing_material: WallMaterial | None = None
    # 固定面保留材料庫 id（跟保留原牆分開記身分），材料本身仍走 kept_material。
    fixed_material_id: str | None = None
    # 使用者的面上限：不貼也保留，帳本與換家族不能遺失它；None 不改既有存檔。
    max_depth_m: float | None = None
    # 換上准用清單的固定材料時，材料庫那一筆自己帶的散射係數（#1400）：評分與匯出那一片都改用它
    # （Astra 補審 #1103 r2-N2＝#1121 r2-N4）。None＝這一片照方案場景原本的散射（保留原牆、樣板、沒帶散射的固定材料）。
    scattering: MaterialScattering | None = None
    # 留出評分將換過材料的片攤成無樣板 kept_material 時（#1841），用來標記這一片已經換成新材料（即使 preset_id 與 scattering 都為 None 也不沿用原區散射）。
    replaced_scattering: bool = False
    # 棉厚、空腔以外的設計變數（#1564），照家族列的順序接在 ``variables`` 的棉厚、空腔之後；舊家族是空的。
    extras: tuple[ExtraSpec, ...] = ()
    # 不是變數的層佔的深度（公尺，例如不調的開縫板）：總深度上限要扣掉它。舊家族只有棉與空腔，是 0。
    fixed_depth_m: float = 0.0
    # 被這一區的可調範圍或深度上限收窄之前，這一族原本的盒界（下界、上界，照 ``variables`` 的格序；#2162，``fixed_surfaces``
    # 的 ``narrowed_design``、``depth_fitted_design`` 記的；沒收窄過是 None）：起跑樣板本來合不合這一族照它判。只給起跑投影用，
    # 不是設計身分：不進比較，也不印進 repr（既有收據逐字照舊）。
    family_box: tuple[tuple[float, ...], tuple[float, ...]] | None = field(default=None, repr=False, compare=False)

    def original_box(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """這一族原本的盒界（:attr:`family_box`）；沒收窄過就是現在這一份。"""
        return self.family_box or (self.lower, self.upper)

    def __post_init__(self) -> None:
        if not self.surface_id.strip():
            raise ValueError("面代號不可空白")
        if self.mount not in MOUNTS:
            raise ValueError(f"面 {self.surface_id} 的安裝方式只收 {list(MOUNTS)}，收到 {self.mount!r}")
        if self.backing_material is not None and (self.material is None or self.mount != MOUNT_ON_WALL):
            raise ValueError(f"面 {self.surface_id} 只有貼在原牆上而且有樣板時才收原牆")
        if self.fixed_material_id is not None and (self.material is not None or self.kept_material is None):
            raise ValueError(f"固定面 {self.surface_id} 要用無樣板的保留材料")
        if self.material is None:
            if is_fixed_target(self.preset_id) and (self.kept_material is None or self.fixed_material_id is not None):
                raise ValueError(f"面 {self.surface_id} 換成固定材料 {self.preset_id}，要帶那份材料、而且不是固定面")
            if ((self.preset_id is not None and not is_fixed_target(self.preset_id)) or self.family_id is not None
                    or self.variables or self.lower
                    or self.upper or self.thickness_variable is not None or self.cavity_variable is not None
                    or self.legal_thicknesses_m or self.max_total_depth_m is not None or self.extras or self.fixed_depth_m):
                raise ValueError(f"沒有樣板的面 {self.surface_id} 不收 preset、變數、界或規格")
            return
        if self.kept_material is not None:
            raise ValueError(f"面 {self.surface_id} 有樣板構造，不收保留原牆的材料")
        if self.mount == MOUNT_ON_WALL and not isinstance(self.backing_material, (Assembly, ConstantImpedance, MeasuredImpedance)):
            raise ValueError(f"面 {self.surface_id} 貼在原牆上，要給那一面原本的牆（固定阻抗、實測阻抗表或多層構造）")
        if self.mount == MOUNT_ON_WALL and self.material.backing != "rigid":
            raise ValueError(f"面 {self.surface_id} 的樣板背後不是剛背（{self.material.backing}），不能改成貼在原牆上")
        kinds = _variable_kinds(self.material) | {extra.name: type(None) for extra in self.extras}
        unknown = [name for name in self.variables if name not in kinds]
        if unknown:
            raise ValueError(f"設計變數名樣板沒有：{unknown}；這個樣板可當設計變數的是 {sorted(kinds)}")
        wool = wool_layer(self.material.layers)
        if self.thickness_variable is None or wool is None or self.thickness_variable != variable_name(wool, _THICKNESS):
            raise ValueError(f"面 {self.surface_id} 的厚度變數必須是樣板裡最後一層多孔層的厚度")
        if self.cavity_variable is not None and self.cavity_variable not in {
                variable_name(index, _THICKNESS) for index in cavity_layers(self.material.layers)}:
            raise ValueError(f"面 {self.surface_id} 的空腔變數必須是樣板裡棉後面那一層空氣層的厚度")
        expected = (*(name for name in (self.thickness_variable, self.cavity_variable) if name is not None),
                    *(extra.name for extra in self.extras))
        if self.variables != expected:
            raise ValueError(f"面 {self.surface_id} 的設計變數必須照厚度、空腔、其他參數排：{list(expected)}")
        if len(self.lower) != len(self.variables) or len(self.upper) != len(self.variables):
            raise ValueError(f"面 {self.surface_id} 的上下界數目要等於設計變數數")
        if any(not np.isfinite(low) or not np.isfinite(high) or low > high
               for low, high in zip(self.lower, self.upper, strict=True)):
            raise ValueError(f"面 {self.surface_id} 的上下界必須有限且下界不大於上界")
        legal = self.legal_thicknesses_m
        if not legal or list(legal) != sorted(set(legal)) or self.max_total_depth_m is None:
            raise ValueError(f"面 {self.surface_id} 要有由薄到厚的合法厚度與總深度上限")
        if self.lower[0] != legal[0] or self.upper[0] != legal[-1]:
            raise ValueError(f"面 {self.surface_id} 的厚度界必須是合法厚度的最薄到最厚")
        self._check_extras(self.material)

    def _check_extras(self, material: Assembly) -> None:
        """其他可調參數（#1564）：樣板有那一格、下界大於 0（不准到零）、產品規格在盒界裡；不調的層深度非負有限。"""
        extra_names = _extra_names(material)
        if any(extra.name not in extra_names | _wool_names(material) for extra in self.extras):
            raise ValueError(f"面 {self.surface_id} 的其他可調參數樣板沒有：{[extra.name for extra in self.extras]}；"
                             f"這個樣板能另外調的是 {sorted(extra_names)}")
        if not np.isfinite(self.fixed_depth_m) or self.fixed_depth_m < 0.0:
            raise ValueError(f"面 {self.surface_id} 不調的層的深度要是非負有限數，收到 {self.fixed_depth_m}")
        first = len(self.variables) - len(self.extras)
        for extra, low, high in zip(self.extras, self.lower[first:], self.upper[first:], strict=True):
            if not low > 0.0:
                raise ValueError(f"面 {self.surface_id} 的 {extra.name} 下界要大於 0，不准到零，收到 {low}")
            if extra.choices is not None and (not extra.choices or any(not low <= value <= high for value in extra.choices)):
                raise ValueError(f"面 {self.surface_id} 的 {extra.name} 產品規格要在盒界 {(low, high)} 裡，收到 {extra.choices}")


# ---- 一串面：從 preset 組設計 ----

def _variable_kinds(material: Assembly) -> dict[str, type]:
    """這個樣板可當設計變數的名字 → 那一層的型別（只有多孔層與空氣層的厚度）。"""
    return {variable_name(index, _THICKNESS): type(layer)
            for index, layer in enumerate(material.layers, start=1) if isinstance(layer, PorousLayer | AirLayer)}


def _extra_names(material: Assembly) -> set[str]:
    """這個樣板能另外調的參數名（#1564）：棉與空氣以外的層，``EXTRA_FIELDS`` 裡有寫值的那幾格。"""
    return {variable_name(index, field) for index, layer in enumerate(material.layers, start=1)
            if not isinstance(layer, PorousLayer | AirLayer)
            for field in EXTRA_FIELDS if getattr(layer, field, None) is not None}


def _wool_names(material: Assembly) -> set[str]:
    """調厚度的那一層棉還能調的參數名（``WOOL_FIELDS``；只有直接求解的開跑程式會列，#2208）。"""
    wool = wool_layer(material.layers)
    return set() if wool is None else {variable_name(wool, field) for field in WOOL_FIELDS}


def layer_with_extras(layer: Layer, values: Mapping[str, float]) -> Layer:
    """終點匯出材料換其他可調參數（同材料庫的 :func:`~aosr.materials.library.tuned_layer`，板厚帶板重）。"""
    return tuned_layer(layer, values)


def _extra_specs(surface_id: str, preset_id: str, material: Assembly,
                 family: FamilySettings) -> tuple[tuple[ExtraSpec, ...], tuple[float, ...], tuple[float, ...]]:
    """家族列的其他可調參數 → 設計變數、下界、上界（#1564）。

    每一格要指得到樣板那一層有寫值的欄位、初值等於樣板寫的；每一層照它所有可調格的範圍角（全部高低組合）
    各建一次，都要是合法的層（例如縫寬要小於縫距、微孔孔徑不能超過分界）——下降只在盒界裡走，角上都合法、中間才不會走出去。"""
    specs: list[ExtraSpec] = []
    lower: list[float] = []
    upper: list[float] = []
    names = _extra_names(material)
    by_layer: dict[int, list[ExtraVariableSettings]] = {}
    for item in family.extra:
        name = variable_name(item.layer, item.field)
        if name not in names | _wool_names(material):
            raise ValueError(f"家族 {family.id} 的{item.words()}在構造 {preset_id} 裡沒有（只能調棉與空氣以外、有寫值的"
                             f" {list(EXTRA_FIELDS)}）；這個構造能另外調的是 {sorted(names)}")
        written = getattr(material.layers[item.layer - 1], item.field)
        if written != item.initial_m:
            raise ValueError(f"家族 {family.id} 的{item.words()}初值 {item.initial_m} 要等於構造 {preset_id} 寫的 {written}")
        specs.append(ExtraSpec(name, item.choices_m, item.counts_depth))
        lower.append(item.range_m[0])
        upper.append(item.range_m[1])
        by_layer.setdefault(item.layer, []).append(item)
    for index, items in by_layer.items():
        layer = material.layers[index - 1]
        for corner in itertools.product(*((item.range_m[0], item.range_m[1]) for item in items)):
            values = {item.field: value for item, value in zip(items, corner, strict=True)}
            try:
                tuned_layer(layer, values)
            except ValidationError as error:
                problem = "；".join(str(detail["msg"]) for detail in error.errors())
                raise ValueError(f"面 {surface_id} 的構造 {preset_id} 第 {index} 層在範圍的角上不合法（{values}）：{problem}；"
                                 "請把範圍收窄到每個角都做得出來") from error
    return tuple(specs), tuple(lower), tuple(upper)


def _fixed_depth(material: Assembly, extras: Sequence[ExtraSpec]) -> float:
    """不是變數的層（棉與空腔以外、板厚不調的）佔的深度（公尺）；舊家族只有棉與空腔，是 0.0。"""
    tuned = {extra.name for extra in extras if extra.depth}
    return untuned_depth_m(material.layers, {index for index in range(1, len(material.layers) + 1)
                                             if variable_name(index, DEPTH_FIELD) in tuned})


def wall_surface_ids() -> tuple[str, ...]:
    """替身那六面的面代號，照 ``Wall.all()`` 的順序；給今天只有六面的呼叫端用。"""
    return tuple(wall.wall_name() for wall in Wall.all())


def _surface_design(surface_id: str, preset_id: str, settings: MaterialGradientSettings,
                    presets: Mapping[str, PresetMaterial], *, mount: Mount = MOUNT_RIGID,
                    kept: Mapping[str, SurfaceMaterial] | None = None) -> SurfaceDesign:
    preset = presets.get(preset_id)
    if preset is None:
        raise ValueError(f"preset id 不認識：{preset_id}")
    family = settings.family_of(preset_id)
    if family is None:
        raise ValueError(f"preset {preset_id} 不在家族清單裡（設定檔 [[family]]）")
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    material = adapter.validate_python(preset.material)
    if not isinstance(material, Assembly):
        raise ValueError(f"preset {preset_id} 不是多層構造，沒有厚度可當設計變數")
    wool = wool_layer(material.layers)
    air = cavity_layers(material.layers)
    if wool is None or len(air) > 1:
        raise ValueError(f"preset {preset_id} 必須有棉板（調厚度的是最後一層棉）、最多一層空腔（板、布、前面不調的薄棉可以有，#1564）")
    thickness = variable_name(wool, _THICKNESS)
    cavity = variable_name(air[0], _THICKNESS) if air else None
    lower = [family.thicknesses_m[0]]
    upper = [family.thicknesses_m[-1]]
    if cavity is not None:
        lower.append(family.cavity_range_m[0])
        upper.append(family.cavity_range_m[1])
    extras, extra_lower, extra_upper = _extra_specs(surface_id, preset_id, material, family) if family.extra else ((), (), ())
    if _fixed_depth(material, extras) != family.fixed_depth_m:
        raise ValueError(f"家族 {family.id} 寫的不調的層深度 {family.fixed_depth_m} m 跟構造 {preset_id} 量的 "
                         f"{_fixed_depth(material, extras)} m 不同")
    return SurfaceDesign(
        surface_id=surface_id, preset_id=preset_id, family_id=family.id, material=material,
        variables=(*(name for name in (thickness, cavity) if name is not None), *(extra.name for extra in extras)),
        lower=(*lower, *extra_lower), upper=(*upper, *extra_upper), thickness_variable=thickness, cavity_variable=cavity,
        legal_thicknesses_m=family.thicknesses_m, max_total_depth_m=family.max_total_depth_m,
        mount=mount, backing_material=_backing(surface_id, material, mount, kept),
        extras=extras, fixed_depth_m=family.fixed_depth_m,
        # 使用者可最佳化材料自己帶的散射：放上它的那一片評分與匯出用它（逐塊審主線第二步高 2-04）；內建家族沒有這一格。
        scattering=preset.scattering if isinstance(preset, LibraryPreset) else None)


def absent_as_fixed[R](absent: Collection[str], fixed: Mapping[str, str], caps: Mapping[str, float],
                       allowed: Mapping[str, tuple[str, ...]], ranges: Mapping[str, R],
                       ) -> tuple[dict[str, str], dict[str, float], dict[str, tuple[str, ...]], dict[str, R]]:
    """交給搜尋、房間裡卻沒有牆面的片（``absent``）改成固定在方案的材料。固定的片不准有上限、清單與範圍，那三張表也拿掉它。
    四張表都要先展開到面片。命令列開跑（``direct_plan``）與網頁核左右對稱（``gradient_plan``）用這同一條（#2260）。"""
    gone = [name for name in absent if name not in fixed]

    def kept[V](table: Mapping[str, V]) -> dict[str, V]:
        return {name: value for name, value in table.items() if name not in gone}

    return {**fixed, **dict.fromkeys(gone, SCHEME_MATERIAL)}, kept(caps), kept(allowed), kept(ranges)


def _document_zones(document: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """方案文件（``Scheme.model_dump()``）裡每一區的那一格，鍵是面片代號：六面外框（整面一區就是牆名），接著切了分區的斜牆。"""
    scene = cast(Mapping[str, object], document["scene"])
    plan = cast(Mapping[str, object], scene.get("plan") or {})
    walls = [*cast(Mapping[str, Sequence[dict[str, object]]], scene.get("surface_zones_by_wall") or {}).items(),
             *cast(Mapping[str, Sequence[dict[str, object]]], plan.get("corner_zones") or {}).items()]
    return {f"{wall}@{zone['id']}" if zone["area"] == "rectangle" else str(wall): zone for wall, zones in walls for zone in zones}


def lined_surfaces(document: Mapping[str, object]) -> tuple[str, ...]:
    """方案文件裡已經貼著一層（貼在原牆上）的那幾片。"""
    return tuple(name for name, zone in _document_zones(document).items()
                 if cast(Mapping[str, object], zone["material"])["kind"] == "mounted_on_wall")


def take_linings_off(document: Mapping[str, object], walls: Mapping[str, MaterialScattering | None]) -> None:
    """就地改這一份方案文件：``walls`` 點名的片拆掉貼上去的那一層、換回背後那面原牆（#2260）；值是原牆自己的散射係數
    （貼著的時候那一片帶的是貼層的），None 是沒帶。只拆一層，沒點名的片一格都不動；點到沒貼東西的片就是程式接錯。"""
    zones = _document_zones(document)
    for name, scattering in walls.items():
        zones[name].update(material=cast(Mapping[str, object], zones[name]["material"])["wall"],
                           scattering=None if scattering is None else scattering.model_dump())


def _backing(surface_id: str, material: Assembly, mount: Mount,
             kept: Mapping[str, SurfaceMaterial] | None) -> WallMaterial | None:
    """貼在原牆上的面背後那面牆（``kept`` 那一面）；剛背 None。preset 不是剛背、缺原牆或原牆本身已是貼牆構造都拒收。"""
    if mount != MOUNT_ON_WALL:
        return None
    if material.backing != "rigid":
        raise ValueError(f"面 {surface_id} 的樣板背後不是剛背（{material.backing}），不能改成貼在原牆上")
    wall = None if kept is None else kept.get(surface_id)
    if wall is None:
        raise ValueError(f"面 {surface_id} 貼在原牆上，但方案原本的牆的材料清單沒有這一面")
    if isinstance(wall, MountedOnWall):
        raise ValueError(f"面 {surface_id} 方案原本的牆已經是貼在原牆上的構造，不能再貼一層")
    return wall


def design_template_material(design: SurfaceDesign) -> Assembly | MountedOnWall | None:
    """替身鏈建樣板、終點摘要用的構造（換 θ 之前）：剛背是 preset 那份 ``material``；貼在原牆上是
    ``MountedOnWall(layers=那份的層, wall=原牆)``；沒有樣板 None。"""
    if design.material is None:
        return None
    if design.mount != MOUNT_ON_WALL:
        return design.material
    assert design.backing_material is not None
    return MountedOnWall(layers=design.material.layers, wall=design.backing_material)


def designs_mount(designs: Sequence[SurfaceDesign]) -> Mount:
    """一串設計的安裝方式（每次搜尋一個值）；混了兩種拒收。"""
    found = {design.mount for design in designs}
    if len(found) != 1:
        raise ValueError(f"一次搜尋只有一種安裝方式，設計清單有 {sorted(found)}")
    return found.pop()


def _plain_design(surface_id: str, kept: Mapping[str, SurfaceMaterial] | None,
                  mount: Mount = MOUNT_RIGID) -> SurfaceDesign:
    """preset 是 None 的面：給了 ``kept`` 就是保留原牆（``kept`` 一定要有這一面），沒給才是剛性。"""
    if kept is None:
        return SurfaceDesign(surface_id, None, None, None, (), (), (), None, None, (), None, mount=mount)
    material = kept.get(surface_id)
    if material is None:
        raise ValueError(f"面 {surface_id} 不貼，但保留原牆的材料清單沒有這一面")
    return SurfaceDesign(surface_id, None, None, None, (), (), (), None, None, (), None, kept_material=material,
                         mount=mount)


def designs_from_presets(surfaces: Sequence[tuple[str, str | None]], settings: MaterialGradientSettings,
                         presets: Sequence[PresetMaterial], *,
                         kept: Mapping[str, SurfaceMaterial] | None = None,
                         mount: Mount = MOUNT_RIGID) -> tuple[SurfaceDesign, ...]:
    """一串（面代號, preset id 或 None）→ 每面的設計。面數不限，面代號不可重複。

    preset 是 None 的面：給了 ``kept``（面代號 → 方案原本的材料）就是「不貼、保留原牆」，``kept`` 缺這一面就拒收；
    沒給 ``kept`` 才是剛性面（合成題用）。有 preset 的面：剛背不看 ``kept``；``mount`` 是 ``on_wall`` 時背後接
    ``kept`` 那一面（缺就拒收）。
    """
    if not surfaces:
        raise ValueError("至少要有一個面")
    ids = [surface_id for surface_id, _ in surfaces]
    if len(set(ids)) != len(ids):
        raise ValueError(f"面代號重複：{ids}")
    by_id = {preset.id: preset for preset in presets}
    return tuple(
        _plain_design(surface_id, kept, mount) if preset_id is None
        else fixed_candidate_design(surface_id, preset_id, by_id, mount) if is_fixed_target(preset_id)
        else _surface_design(surface_id, preset_id, settings, by_id, mount=mount, kept=kept)
        for surface_id, preset_id in surfaces)


def fixed_candidate_design(surface_id: str, target: str, presets: Mapping[str, PresetMaterial],
                            mount: Mount) -> SurfaceDesign:
    """``fixed:<代號>``：整塊換成那份固定材料（構造清單裡同名那一筆，由准用清單接進來），沒有變數；整塊取代那一面的牆
    （不管安裝方式，材料本身就是完整的牆面）。清單裡沒有這一筆就拒收。"""
    preset = presets.get(target)
    if preset is None:
        raise ValueError(f"面 {surface_id} 的 {target} 不在這一場的固定材料清單裡（只能是准用清單列過的固定材料）")
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    return SurfaceDesign(surface_id, target, None, None, (), (), (), None, None, (), None,
                         kept_material=adapter.validate_python(preset.material), mount=mount,
                         scattering=preset.scattering if isinstance(preset, FixedCandidate) else None)


def wall_designs_from_presets(preset_ids: Sequence[str | None], settings: MaterialGradientSettings,
                              presets: Sequence[PresetMaterial], *,
                              kept: Mapping[str, SurfaceMaterial] | None = None,
                              mount: Mount = MOUNT_RIGID) -> tuple[SurfaceDesign, ...]:
    """今天的替身只有六面：照 ``Wall.all()`` 給六個 preset id（或 None），面代號是牆名；``kept``、``mount`` 同
    :func:`designs_from_presets`（鍵是牆名）。"""
    names = wall_surface_ids()
    if len(preset_ids) != len(names):
        raise ValueError(f"六面牆要給 {len(names)} 個 preset id（照 Wall.all()），收到 {len(preset_ids)} 個")
    return designs_from_presets(tuple(zip(names, preset_ids, strict=True)), settings, presets, kept=kept, mount=mount)
