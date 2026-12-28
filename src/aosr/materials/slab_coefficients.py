"""第三階段固定薄層直解的材料係數（#2208 A2）：一塊貼材與它的可調參數 → 每片薄層與牆面的複數係數、對參數的導數。

網格切一次就不動，貼材旁邊那幾片薄層的節點、非零位置全部固定，材料只換係數。求解那一支算的是
``A＝K−k²M＋Σ(jωρ·c)B＋Σ[(c法−1)S法＋(c切−1)S切−k²(c質−1)S質]``；這裡只交 ``c``。時間慣例 e^{+jωt}，複數從頭到尾不取共軛。

**交出去的單位。** ``slab:`` 三個係數沒有單位、空氣是 1。``wall:``、``cover:``、``side:``、``between:``、``corner:``、``cut:`` 都是
**導納 1/Z**（m/(Pa·s)）：``jωρ`` 由求解那一支乘（``CoefficientKind.ADMITTANCE``），這裡再乘一次就重複了。

**鍵。** 區名是不透明的字串（不准有冒號、直線、空白），片號由牆往房間從 0 起，切面 k 是第 k 片靠房間那一面：
``wall:<區>``、``slab:<區>:<片>:normal|tangent|mass``、``cover:<區>:<片>:<被蓋的區>``、``side:<區>:<片>``、
``between:<區甲>|<區乙>:<片>``（同一面牆緊鄰的兩區）、``corner:<區甲>:<片>|<區乙>:<片>``（兩面牆的薄層在牆角側面相接，
片號各寫各的）、``cut:<區>:<切面>``。輸出的次序就是 :class:`SlabLayout` 收到的那一份。「區」也包括沒有薄層的整面牆。

**三型**（分法同 04 的 ``plan_lining``，體積或挖掉照 ``volume_coefficients.is_volume_lining``）：

- 體積型：貼在原牆上，每層都是棉、空腔或布。片厚 H、棉長 w、空氣長 e：``a＝H/(e＋w/a_w)``、``b＝(e＋w·a_w)/H``、
  ``m＝(e＋w·m_w)/H``。寫成「離 1 差多少」，所以純空氣逐位是 1。牆面是原牆自己（加上直接貼著牆的布）。
- 活塞型：貼在原牆上，有一層是板。總深 d 以內的片 ``a＝1、b＝m＝0``，d 停在中間的那片 ``b＝m＝e/H``，牆面
  ``Z′＝Z目標−jωρd``。整塊的背襯（棉、空腔、布）已經在 ``Z目標`` 裡，不再當體積。佔滿的片側邊斷開；兩塊貼材相接的那道面
  （``between:``、``corner:``）任一邊佔滿就斷開。
- 牆面型：固定阻抗、實測表、多層構造（剛背、空氣背）、沒有深度的貼材。薄層全是空氣，牆面是 1/Z(f,0°)。

**布**是切面上的真跳躍：體積型裡的布只能待在切面上，不在切面上、或網格沒有預留 ``cut:`` 那一格，都停；沒有布的切面用
:data:`NO_CLOTH_ZS` 接回去。直接貼著原牆的布併進原牆阻抗。

**蓋住的地板、天花板**（``cover:``）：板材照佔比關掉，``(1−佔比)/Z``；棉與空腔底下照 04 保留原牆阻抗。``Z`` 是那一區貼上去之前的牆。

**導數分兩份，不重複算。** ``direct_derivatives`` 只放不經過界面位置的項（流阻、孔徑這類）；材料面在哪裡造成的那一份放
``interfaces``，位置 ``d(θ)＝offset＋Σ係數·θ``，每一片各一格斜率。厚度加多少、空腔減多少時前面那個面沒動，就只剩真的有動的面。
體積型的係數過切面連續，左右兩側的斜率是同一次求值的兩格；板材過切面側邊會從接著變成斷開，是**跳階**：離切面不到
:data:`CUT_CLEARANCE_M` 就把深度參數釘住（``held_parameters``、``DepthWindow.status＝"step"``），那幾欄是零、不列界面，
要換到別片用真的分數比，不給假的左斜率。

**能連續調的欄位**只有 :data:`CONTINUOUS_FIELDS` 那幾格（W0 逐格量過的白名單），其餘一律在建的時候停。
這一支只拿設定與材料；幾何、分區與切面由呼叫端用純資料交進來。
"""
from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, NamedTuple, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction import _layer_matrix, _porous_parameters, lining_volume_coefficients, surface_impedance
from aosr.materials.construction_diff import ConstructionTemplate, build_template, on_axis, surface_impedance_from_parameters
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, FabricLayer, Layer, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer,
    SlottedLayer, SurfaceMaterial, layer_depth_m,
)
from aosr.materials.variable_names import LINKED_MASS_FIELD, linked_mass, mass_per_thickness, variable_name
from aosr.materials.volume_coefficients import SheetImpedance, air_coefficients, fluid_coefficients, is_volume_lining

EDGE_TOL_M: Final = 1e-9  # 只用來認「剛好在切面上」（浮點加總誤差），不是物理容差
LINK_ZS: Final = 1e-3  # 接回去的側邊與交界（Pa·s/m）；W0 補驗定案
NO_CLOTH_ZS: Final = 1e-3  # 沒有布的切面（Pa·s/m）；同上
CUT_CLEARANCE_M: Final = 0.002  # 板材的總深離切面不到這麼多就不連續調
VERIFIED_DEPTH_M: Final = (0.05, 0.20)  # W0 驗過連續深度導數的總深範圍

_THICKNESS: Final = "thickness_m"
_SIGMA: Final = "flow_resistivity_pa_s_m2"
_BACKING: Final = "backing_fabric_flow_resistance_pa_s_m"
CONTINUOUS_FIELDS: Final[Mapping[type, tuple[str, ...]]] = {
    PorousLayer: (_THICKNESS, _SIGMA),
    AirLayer: (_THICKNESS,),
    PerforatedLayer: (_THICKNESS, "hole_diameter_m", "hole_spacing_m", _BACKING),
    SlottedLayer: (_THICKNESS, "slot_width_m", "slot_spacing_m", _BACKING),
    MicroPerforatedLayer: ("hole_diameter_m", "hole_spacing_m", LINKED_MASS_FIELD),
    FabricLayer: (LINKED_MASS_FIELD,),
    BoardLayer: (),
}
_SLOPED_MODELS: Final = ("komatsu", "miki")  # 導數有考卷守的多孔模型；其他模型只求值

ComplexArray: TypeAlias = NDArray[np.complex128]
FloatArray: TypeAlias = NDArray[np.float64]
SlabKind: TypeAlias = Literal["volume", "piston", "surface"]
CoefficientKindName: TypeAlias = Literal["stiffness", "mass", "admittance"]
EvaluationSide: TypeAlias = Literal["value", "left"]
SlopeSide: TypeAlias = Literal["left", "right"]
WindowStatus: TypeAlias = Literal["continuous", "step", "outside"]


def slab_kind(material: SurfaceMaterial) -> SlabKind:
    """這個材料走哪一型：不是貼在原牆上、或貼材沒有深度（只有布、沒寫板厚的薄板）當牆面。"""
    if not isinstance(material, MountedOnWall) or not math.fsum(layer_depth_m(layer) for layer in material.layers) > 0.0:
        return "surface"
    return "volume" if is_volume_lining(material) else "piston"


# ---- 版面：哪些區、切在哪裡、要哪些係數 ----

class _Key(NamedTuple):
    """拆開的一個鍵；``other`` 是相接的另一區或被蓋的那一區，``other_slice`` 只有兩塊貼材相接的那兩種有，``part`` 只有 ``slab:`` 有。"""

    family: str
    zone: str
    slice: int = -1
    part: str = ""
    other: str = ""
    other_slice: int = -1

    def slabs(self) -> tuple[tuple[str, int], ...]:
        """這一格屬於哪幾片：牆面沒有，兩塊貼材相接的那道面有兩片，其餘一片。"""
        if self.family == "wall":
            return ()
        own = (self.zone, self.slice)
        return (own,) if self.other_slice < 0 else (own, (self.other, self.other_slice))


_PARTS: Final[Mapping[str, CoefficientKindName]] = {"normal": "stiffness", "tangent": "stiffness", "mass": "mass"}
_SHAPES: Final[Mapping[str, int]] = {"wall": 2, "slab": 4, "cover": 4, "side": 3, "between": 3, "corner": 4, "cut": 3}


def _count(text: str) -> int | None:
    """正規寫法的非負整數；``01``、全形數字這種會跟別的鍵撞在同一格，不收。"""
    return int(text) if text.isdecimal() and str(int(text)) == text else None


def _parsed(key: str) -> _Key:
    pieces = key.split(":")
    family = pieces[0]
    if family == "corner" and len(pieces) == 4:  # 換成跟 between 同一個排法，只是多一個片號
        index_text, _, second = pieces[2].partition("|")
        pieces = [family, f"{pieces[1]}|{second}", index_text, pieces[3]]
    if _SHAPES.get(family) != len(pieces) or (family == "slab" and pieces[3] not in _PARTS) or any(
            _count(text) is None for text in (pieces[2:] if family == "corner" else pieces[2:3])):
        raise ValueError(f"不認得的係數鍵 {key!r}")
    if family == "wall":
        return _Key(family, pieces[1])
    index = int(pieces[2])
    if family in ("side", "cut", "slab"):
        return _Key(family, pieces[1], index, part=pieces[3] if family == "slab" else "")
    first, _, second = (pieces[1], "", pieces[3]) if family == "cover" else pieces[1].partition("|")
    if not second or first == second:
        raise ValueError(f"係數鍵 {key!r} 要寫兩個不同的區")
    if family == "cover":
        return _Key(family, first, index, other=second)
    return _Key(family, first, index, other=second, other_slice=index if family == "between" else int(pieces[3]))


@dataclass(frozen=True)
class SlabLayout:
    """固定網格交來的純資料：每一區由牆往房間的切面（公尺；沒有薄層的牆面是空的），與求解那一支的係數鍵次序。

    建的時候就核：鍵全部認得、不重複、區與片號對得上，每一區的牆面與每一片的三個係數都在，緊鄰兩區的那一片上下切面對齊。"""

    cuts_m: Mapping[str, tuple[float, ...]]
    coefficient_keys: tuple[str, ...]
    parsed: tuple[_Key, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        cuts = {zone: tuple(float(value) for value in own) for zone, own in self.cuts_m.items()}
        for zone, own in cuts.items():
            if not zone or any(mark in zone for mark in ":|") or any(letter.isspace() for letter in zone):
                raise ValueError(f"區名 {zone!r} 不能是空的，也不能有冒號、直線或空白")
            if not all(math.isfinite(value) for value in own) or any(low >= high for low, high in itertools.pairwise((0.0, *own))):
                raise ValueError(f"區 {zone} 的切面要是正的有限公尺、由牆往房間嚴格遞增：{own}")
        keys = tuple(self.coefficient_keys)
        if len(set(keys)) != len(keys):
            raise ValueError(f"係數鍵重複：{sorted({key for key in keys if keys.count(key) > 1})}")
        parsed = tuple(_parsed(key) for key in keys)
        faces = [tuple(sorted(item.slabs())) for item in parsed if item.other_slice >= 0]
        if len(set(faces)) != len(faces):
            raise ValueError(f"同一道相接的面重複列了兩次：{sorted({face for face in faces if faces.count(face) > 1})}")
        for key, item in zip(keys, parsed, strict=True):
            for zone in (item.zone, *((item.other,) if item.other else ())):
                if zone not in cuts:
                    raise ValueError(f"係數鍵 {key} 提到的區 {zone} 不在版面裡")
            for zone, index in item.slabs():
                if index >= len(cuts[zone]):
                    raise ValueError(f"係數鍵 {key}：區 {zone} 只有 {len(cuts[zone])} 片，沒有第 {index} 片")
            if item.family == "between":
                first, second = ((0.0, *cuts[zone])[index:index + 2] for zone, index in item.slabs())
                if any(abs(one - two) > EDGE_TOL_M for one, two in zip(first, second, strict=True)):
                    raise ValueError(f"係數鍵 {key}：緊鄰兩區的這一片沒有對齊，{first} 與 {second} m")
        needed = {f"wall:{zone}" for zone in cuts} | {
            f"slab:{zone}:{k}:{part}" for zone, own in cuts.items() for k in range(len(own)) for part in _PARTS}
        if missing := needed - set(keys):
            raise ValueError(f"係數鍵缺了 {sorted(missing)}")
        object.__setattr__(self, "cuts_m", MappingProxyType(cuts))
        object.__setattr__(self, "coefficient_keys", keys)
        object.__setattr__(self, "parsed", parsed)

    @property
    def coefficient_kinds(self) -> tuple[CoefficientKindName, ...]:
        """每個係數在求解那一支乘什麼，字串同它的 ``CoefficientKind``。"""
        return tuple(_PARTS[item.part] if item.family == "slab" else "admittance" for item in self.parsed)


@dataclass(frozen=True)
class SlabDesign:
    """一區的材料、給人看的材料名、要連續調的欄位（``layer<層號>.<欄位>``，層號從房間側的一起算）。"""

    material: SurfaceMaterial
    name: str
    variables: tuple[str, ...] = ()


# ---- 輸出 ----

class InterfaceSegment(NamedTuple):
    """材料面落在某一片時，係數對它位置的導數：只列會動的欄，``values`` 是 [頻率, 欄]。"""

    columns: tuple[int, ...]
    values: ComplexArray


class InterfaceDerivative(NamedTuple):
    """一個材料面：位置 ``offset_m＋Σ係數·θ[格號]``（``mapping``）與每一段的係數導數。

    體積型每一片一段，``cuts_m`` 是兩段之間的切面；板材只有目前那一片一段，``cuts_m`` 是空的。"""

    name: str
    mapping: tuple[tuple[int, float], ...]
    cuts_m: tuple[float, ...]
    segments: tuple[InterfaceSegment, ...]
    offset_m: float
    position_m: float

    def segment(self, side: SlopeSide) -> InterfaceSegment:
        """目前位置往薄（左）或往厚（右）走的那一段；不在切面上時兩邊同一段。"""
        return self.segments[sum(self.position_m > cut + EDGE_TOL_M if side == "left" else self.position_m >= cut - EDGE_TOL_M
                                 for cut in self.cuts_m)]


class InterfaceContribution(NamedTuple):
    """目標對一個材料面位置的分段斜率；欄位與次序同折點那一支的 ``InterfaceSlopes``，可以整組交過去。"""

    name: str
    mapping: tuple[tuple[int, float], ...]
    cuts_m: tuple[float, ...]
    slopes: tuple[float, ...]
    offset_m: float


class Contributions(NamedTuple):
    """目標的偏導：不經過界面的直接項（逐參數）與每個材料面的分段斜率。"""

    direct: FloatArray
    interfaces: tuple[InterfaceContribution, ...]


class ParameterLimit(NamedTuple):
    """其他參數不動時，一個深度參數在同一段連續區間裡能走的範圍（公尺；不含材料家族自己的範圍）。"""

    key: str
    low_m: float
    high_m: float


class DepthWindow(NamedTuple):
    """一塊貼材的總深現在能不能連續調。

    ``continuous``：在驗過的區間裡，總深可以在 ``low_m``～``high_m`` 連續走（板材只在自己那一片裡、離切面 2 mm；棉是整段）。
    ``step``：板材離切面太近，深度參數釘住，換片要用真的分數比。``outside``：沒跳階，但不在驗過的深度範圍裡；斜率照給、
    上下限收成目前值，要不要放行由呼叫端定。後兩種的上下限都等於目前值。"""

    zone: str
    kind: SlabKind
    status: WindowStatus
    depth_m: float
    low_m: float
    high_m: float
    parameter_limits: tuple[ParameterLimit, ...]


@dataclass(frozen=True, eq=False, kw_only=True)
class SweepCoefficients:
    """一次求值：``coefficients`` [頻率, 係數]、``direct_derivatives`` [頻率, 係數, 參數]，加上每個材料面的那一份。

    只求值時 ``direct_derivatives`` 是 None、``interfaces`` 是空的。``held_parameters`` 是這次被釘住的深度參數，它們的導數欄是零。
    導數對應的是 ``side＝"value"`` 那一組係數；``side＝"left"`` 只把板材剛好佔滿的那一片接回去，給跳階左側的值。"""

    frequencies_hz: tuple[float, ...]
    coefficient_keys: tuple[str, ...]
    coefficient_kinds: tuple[CoefficientKindName, ...]
    coefficients: ComplexArray
    side: EvaluationSide
    parameter_keys: tuple[str, ...]
    theta: tuple[float, ...]
    direct_derivatives: ComplexArray | None
    interfaces: tuple[InterfaceDerivative, ...]
    depth_windows: tuple[DepthWindow, ...]
    held_parameters: tuple[str, ...]

    def _direct(self) -> ComplexArray:
        if self.direct_derivatives is None:
            raise ValueError("這一次只求值，沒有導數；要導數就用 derivative=True 重算")
        return self.direct_derivatives

    def dc_dtheta(self, side: SlopeSide = "right") -> ComplexArray:
        """整份 ∂c/∂θ [頻率, 係數, 參數]：直接項加每個材料面往 ``side`` 那一段；``right`` 是深度變大那一側。"""
        total = self._direct().copy()
        for item in self.interfaces:
            segment = item.segment(side)
            for index, scale in item.mapping:
                total[:, segment.columns, index] += scale * segment.values
        return total

    @functools.cached_property
    def moving_coefficients(self) -> NDArray[np.bool_]:
        """哪幾個係數會隨參數動 [係數]：直接項、或任何一個材料面的任何一段，只要有一格不是零就算。

        要看全部分段，不能只看目前位置的左右兩側：:meth:`contributions` 每一段都給斜率，找法試走一步可能跨過好幾刀，每一段都用得到。"""
        moving: NDArray[np.bool_] = np.any(self._direct() != 0, axis=(0, 2))
        for item in self.interfaces:
            for part in item.segments:
                moving[list(part.columns)] |= np.any(part.values != 0, axis=0)
        moving.setflags(write=False)  # 請求與事後的檢查共用這一份，改得動就會兩邊一起漏
        return moving

    def contributions(self, d_objective: ComplexArray) -> Contributions:
        """目標對係數的偏導 [頻率, 係數]（``dJ＝Re Σ g·dc``，不取共軛）縮成直接項與每個材料面的分段斜率。"""
        direct = self._direct()
        if np.shape(d_objective) != self.coefficients.shape:
            raise ValueError(f"目標對係數的偏導形狀是 {np.shape(d_objective)}，要跟係數一樣 {self.coefficients.shape}")
        return Contributions(
            np.einsum("fk,fkp->p", d_objective, direct).real,
            tuple(InterfaceContribution(item.name, item.mapping, item.cuts_m, tuple(
                float(np.sum(d_objective[:, part.columns] * part.values).real) for part in item.segments), item.offset_m)
                for item in self.interfaces))


# ---- 一區的設定：型別、可調欄位、哪些欄位不准開 ----

@dataclass(frozen=True)
class _Variable:
    column: int
    layer_index: int  # 從房間側的一起算
    field: str
    name: str
    baseline: float
    mass_ratio: float | None  # 板厚帶著板重走時的「面密度 ÷ 板厚」


@dataclass(frozen=True)
class _Zone:
    """一區固定不變的部分。"""

    zone: str
    design: SlabDesign
    kind: SlabKind
    edges: tuple[float, ...]
    variables: tuple[_Variable, ...]
    slopes: Callable[[FloatArray], ComplexArray] | None  # 這一區的參數 → ∂Z目標/∂θ [頻率, 這一區的參數]；體積型沒有

    @property
    def label(self) -> str:
        return f"區 {self.zone}（材料 {self.design.name}）"


def _layers(material: SurfaceMaterial) -> tuple[Layer, ...]:
    return material.layers if isinstance(material, MountedOnWall | Assembly) else ()


def _refuse_design(design: SlabDesign, kind: SlabKind, chosen: Mapping[str, tuple[int, str]]) -> None:
    """白名單與防呆：任何一格不准連續調就說明原因。同一片板的板厚、板重互斥排在最前面，訊息自己一種。"""
    material, layers = design.material, _layers(design.material)
    for index in range(1, len(layers) + 1):
        pair = {variable_name(index, _THICKNESS), variable_name(index, LINKED_MASS_FIELD)}
        if pair <= set(chosen):
            raise ValueError(f"{sorted(pair)} 不能同時連續調：板厚動時板重跟著走，兩格一起開其中一格的導數會錯")
    names = "、".join(chosen)
    if not isinstance(material, MountedOnWall | Assembly):
        raise ValueError(f"{names} 不能調：固定阻抗與實測表是固定材料，只能整塊換")
    if isinstance(material, Assembly) and material.backing != "rigid":
        raise ValueError(f"{names} 不能連續調：多層構造只有剛背的驗過導數")
    for key, (layer_index, name) in chosen.items():
        if not 1 <= layer_index <= len(layers) or name not in type(layers[layer_index - 1]).model_fields:
            raise ValueError(f"{key} 不能調：材料沒有這一格（共 {len(layers)} 層，層號從房間側的 1 起）")
    if any(isinstance(layer, PorousLayer) and layer.bonded() for layer in layers):
        raise ValueError(f"{names} 不能連續調：黏合薄板與背襯的成品只能整塊換")
    if kind != "volume" and any(isinstance(layer, FabricLayer | BoardLayer) for layer in layers):
        raise ValueError(f"{names} 不能連續調：面層裡有薄板或布的構造沒有驗過導數，只能整塊換")
    for key, (layer_index, name) in chosen.items():
        layer = layers[layer_index - 1]
        if name not in CONTINUOUS_FIELDS[type(layer)]:
            raise ValueError(f"{key} 不在連續白名單：這種層只能連續調 {list(CONTINUOUS_FIELDS[type(layer)])}")
        if getattr(layer, name) is None:
            raise ValueError(f"{key} 不能調：材料沒有填這一格")
        if isinstance(layer, PorousLayer) and layer.model not in _SLOPED_MODELS:
            raise ValueError(f"{key} 不能連續調：多孔模型 {layer.model} 沒有驗過導數，只能用 {list(_SLOPED_MODELS)}")
        if isinstance(layer, FabricLayer) and _behind(layers, layer_index) <= EDGE_TOL_M:
            raise ValueError(f"{key} 不能連續調：這片布直接貼在原牆上，併進原牆阻抗")
    for index, layer in enumerate(layers, start=1):
        moving = [key for key, (layer_index, name) in chosen.items() if layer_index > index and name == _THICKNESS]
        if kind == "volume" and isinstance(layer, FabricLayer) and moving:
            raise ValueError(f"{'、'.join(moving)} 不能連續調：它會讓第 {index} 層的布離開切面，布只能待在切面上")


def frozen_variables(material: SurfaceMaterial, variables: Sequence[str]) -> dict[str, str]:
    """這一塊材料裡不能連續調的變數 → 為什麼；沒列到的都能一起連續調。

    找法把這幾格的梯度當零（只能靠換規格、換材料種類改），不是停下來。材料根本沒有的那一格不是「不能連續調」，照樣拒收。"""
    kind, chosen, found = slab_kind(material), _chosen(variables), dict[str, str]()
    layers = _layers(material)
    for name, (layer_index, item) in chosen.items():
        if not 1 <= layer_index <= len(layers) or item not in type(layers[layer_index - 1]).model_fields:
            raise ValueError(f"{name} 不能調：材料沒有這一格（共 {len(layers)} 層，層號從房間側的 1 起）")
        try:
            _refuse_design(SlabDesign(material, name, (name,)), kind, {name: (layer_index, item)})
        except ValueError as exc:
            found[name] = str(exc)
    for name, (layer_index, item) in chosen.items():
        thickness = variable_name(layer_index, _THICKNESS)
        if item == LINKED_MASS_FIELD and name not in found and thickness in chosen and thickness not in found:
            found[name] = "板厚動時板重跟著走，兩格一起開其中一格的導數會錯"
    return found


def _behind(layers: Sequence[Layer], layer_index: int) -> float:
    """第 ``layer_index`` 層（從房間側的一起算）背後到牆有多深。"""
    return math.fsum(layer_depth_m(layer) for layer in layers[layer_index:])


def _chosen(variables: Sequence[str]) -> dict[str, tuple[int, str]]:
    """變數名拆成層號與欄位；寫法不對的層號記 0，由 :func:`_refuse_design` 說沒有這一格。"""
    if len(set(variables)) != len(variables):
        raise ValueError(f"變數重複：{list(variables)}")
    found = {}
    for name in variables:
        head, _, rest = name.partition(".")
        number = _count(head.removeprefix("layer")) if head.startswith("layer") else None
        found[name] = (number or 0, rest)
    return found


def _zone(zone: str, design: SlabDesign, cuts: tuple[float, ...], first_column: int, frequencies: jax.Array,
          air: PhysicsConstants, ranges: PorousModelRanges) -> _Zone:
    kind, layers = slab_kind(design.material), _layers(design.material)
    chosen = _chosen(design.variables)
    if chosen:
        _refuse_design(design, kind, chosen)
    variables = []
    for column, (name, (layer_index, item)) in enumerate(chosen.items(), start=first_column):
        layer = layers[layer_index - 1]
        mass = getattr(layer, LINKED_MASS_FIELD, None) if item == _THICKNESS else None
        value = float(getattr(layer, item))
        variables.append(_Variable(column, layer_index, item, name, value, None if mass is None else mass_per_thickness(mass, value)))
    slopes = None
    if variables and kind != "volume":
        template = build_template(design.material, frequencies, air=air, ranges=ranges, variables=design.variables, linked_mass=True)
        slopes = _impedance_slopes(on_axis(template, frequencies), frequencies, air)
    return _Zone(zone, design, kind, (0.0, *cuts), tuple(variables), slopes)


def _impedance_slopes(template: ConstructionTemplate, frequencies: jax.Array, air: PhysicsConstants) -> Callable[[FloatArray], ComplexArray]:
    """目標表面阻抗對這一區每個參數的導數 [頻率, 參數]：實參數進、複數出，沒有共軛可以取錯。"""
    def impedance(values: jax.Array) -> jax.Array:
        parameters = {name: values[index] for index, name in enumerate(template.names)}
        return surface_impedance_from_parameters(template, parameters, frequencies, air=air)

    jacobian = jax.jit(jax.jacfwd(impedance))
    return lambda values: np.asarray(jacobian(jnp.asarray(values)), dtype=np.complex128)


# ---- 一區在目前參數下的材料數值 ----

@dataclass(frozen=True, eq=False)
class _Medium:
    """體積型由牆往房間的一層介質：厚度與三個係數；``row_slopes`` 是 [(參數欄, ∂(a, b, m) [3, 頻率])]。"""

    thickness_m: float
    row: ComplexArray  # [3, 頻率]：法向、切向、質量
    air: bool
    row_slopes: tuple[tuple[int, ComplexArray], ...]
    thickness_column: int | None


@dataclass(frozen=True, eq=False)
class _Sheet:
    """體積型裡的一片布：離牆多深（公尺）、跳躍阻抗、對自己面密度的導數。"""

    depth_m: float
    impedance: ComplexArray
    slope: tuple[int, ComplexArray] | None


@dataclass(frozen=True, eq=False)
class _State:
    """一區在目前參數下的全部材料數值；``depth_m`` 是活塞型的總深，其餘是 0。"""

    wall: ComplexArray  # 牆面那一格的導納 1/Z′
    wall_slopes: tuple[tuple[int, ComplexArray], ...]
    wall_depth_slope: ComplexArray | None  # ∂(1/Z′)/∂d，只有活塞型
    bare: ComplexArray  # 這一區貼上去之前的導納（別塊貼材蓋住它時用）
    bare_slopes: tuple[tuple[int, ComplexArray], ...]
    depth_m: float
    media: tuple[_Medium, ...]
    sheets: tuple[_Sheet, ...]


def _admittance(impedance: ComplexArray, frequencies: FloatArray, what: str) -> ComplexArray:
    """``1/Z``；非有限、實部小於零、零或倒數溢位（共振奇異點）都停下並點名頻率，不裁值。"""
    with np.errstate(all="ignore"):
        inverse = 1.0 / impedance
    for bad, reason in ((~np.isfinite(impedance), "不是有限數"), (impedance.real < 0.0, "實部小於零，材料會憑空生出能量"),
                        (~np.isfinite(inverse), "剛好在共振奇異點上，倒數不是有限數")):
        if np.any(bad):
            at = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{what}在 {frequencies[at]:g} Hz 是 {complex(impedance[at])} Pa·s/m：{reason}，共 {int(np.sum(bad))} 個頻點")
    return inverse


def _finite_slope(values: ComplexArray, frequencies: FloatArray, what: str) -> ComplexArray:
    """導納的導數有 1/Z²：Z 太小會溢位，那就是貼著共振奇異點，停下並點名頻率。"""
    bad = ~np.isfinite(values)
    if np.any(bad):
        at = int(np.flatnonzero(bad)[0])
        raise ValueError(f"{what}的導數在 {frequencies[at]:g} Hz 不是有限數：太靠近共振奇異點，共 {int(np.sum(bad))} 個頻點")
    return values


def _checked_value(variable: _Variable, layer: Layer, value: float) -> float:
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not isinstance(layer, AirLayer)):
        raise ValueError(f"參數 {variable.name}＝{value} 不合法：要是有限的正數（只有空腔可以剛好是 0）")
    return value


def _vanished(layer: Layer) -> bool:
    """收到 0 的空腔：那一層不存在。驗證器只收正厚度，交給正式入口之前要先拿掉。"""
    return isinstance(layer, AirLayer) and layer.thickness_m == 0.0


def _layers_at(zone: _Zone, values: Sequence[float]) -> tuple[Layer, ...]:
    """把這一區的參數換進去、每一層重新驗證；空腔剛好是 0 的那一層照留（:func:`_vanished`）。"""
    layers = list(_layers(zone.design.material))
    for variable, value in zip(zone.variables, values, strict=True):
        layer = layers[variable.layer_index - 1]
        updates = {variable.field: _checked_value(variable, layer, value)}
        if variable.mass_ratio is not None:
            updates[LINKED_MASS_FIELD] = linked_mass(value, variable.mass_ratio)
        layers[variable.layer_index - 1] = (
            layer.model_copy(update=updates) if value == 0.0 else type(layer).model_validate({**layer.model_dump(), **updates}))
    return tuple(layers)


class SlabCoefficients:
    """固定版面上每一區的材料；:meth:`evaluate` 給一組參數，回整份係數（要的話連導數）。

    參數軸 ``parameter_keys`` 是 ``<區>.<變數名>``，照 ``designs`` 與每一區 ``variables`` 的次序。沒有參數的區只算一次。"""

    def __init__(self, layout: SlabLayout, designs: Mapping[str, SlabDesign], frequencies_hz: Sequence[float], *,
                 air: PhysicsConstants, ranges: PorousModelRanges) -> None:
        if set(designs) != set(layout.cuts_m):
            raise ValueError(f"每一區要剛好一個材料：版面有區 {sorted(layout.cuts_m)}，收到 {sorted(designs)}")
        self.layout = layout
        self.frequencies_hz = tuple(float(value) for value in frequencies_hz)
        if not self.frequencies_hz or not all(math.isfinite(value) and value > 0.0 for value in self.frequencies_hz):
            raise ValueError("頻率要是非空、有限的正數")
        if jnp.asarray(0.0).dtype != jnp.float64:
            raise ValueError("薄層係數要用雙精度算；請由執行環境層在載入算數函式庫前開啟雙精度")
        self._air, self._ranges = air, ranges
        self._axis = np.asarray(self.frequencies_hz, dtype=np.float64)
        self._air_inertance = 1j * 2.0 * math.pi * self._axis * air.air_density_kg_m3  # jωρ
        self._zones: dict[str, _Zone] = {}
        count = 0
        for zone, design in designs.items():
            try:
                self._zones[zone] = _zone(zone, design, layout.cuts_m[zone], count, jnp.asarray(self._axis), air, ranges)
            except ValueError as exc:
                raise ValueError(f"區 {zone}（材料 {design.name}）：{exc}") from exc
            count += len(design.variables)
        self._fixed: dict[str, _State] = {}
        self.parameter_keys = tuple(f"{zone}.{item.name}" for zone, own in self._zones.items() for item in own.variables)
        self.baseline = tuple(item.baseline for own in self._zones.values() for item in own.variables)

    # ---- 材料 ----

    def _state(self, zone: _Zone, theta: Sequence[float], derivative: bool) -> _State:
        """一區的材料數值；沒有參數的區只算一次、不算導數。出錯時訊息前面加區與材料。"""
        if zone.zone in self._fixed:
            return self._fixed[zone.zone]
        try:
            state = self._computed(zone, [theta[item.column] for item in zone.variables], derivative and bool(zone.variables))
        except ValueError as exc:
            raise ValueError(f"{zone.label}：{exc}") from exc
        if not zone.variables:
            self._fixed[zone.zone] = state
        return state

    def _impedance(self, material: SurfaceMaterial) -> ComplexArray:
        """跟 04 同一個正式入口；模型範圍、非有限、負實部的檢查都在裡面。"""
        return np.asarray(surface_impedance(material, jnp.asarray(self._axis), air=self._air, ranges=self._ranges)[0], dtype=np.complex128)

    def _computed(self, zone: _Zone, values: Sequence[float], derivative: bool) -> _State:
        material, layers = zone.design.material, _layers_at(zone, values)
        kept = tuple(layer for layer in layers if not _vanished(layer))
        solid: SurfaceMaterial = material
        if isinstance(material, MountedOnWall):
            solid = MountedOnWall(layers=kept, wall=material.wall) if kept else material.wall
        elif isinstance(material, Assembly):
            solid = Assembly(layers=kept, backing=material.backing)
        if isinstance(material, MountedOnWall) and zone.kind == "volume":
            return self._volume_state(zone, material, layers, solid, derivative)
        target = self._impedance(solid)
        depth = math.fsum(layer_depth_m(layer) for layer in layers) if zone.kind == "piston" else 0.0
        wall = _admittance(target - self._air_inertance * depth, self._axis, "扣掉空氣質量之後的牆面阻抗" if depth else "牆面阻抗")
        slopes: tuple[tuple[int, ComplexArray], ...] = ()
        by_depth = None
        if derivative:
            with np.errstate(all="ignore"):
                if zone.slopes is not None:
                    rows = -zone.slopes(np.asarray(values, dtype=np.float64)) * (wall * wall)[:, None]
                    slopes = tuple((item.column, _finite_slope(rows[:, at], self._axis, f"牆面導納對 {item.name} "))
                                   for at, item in enumerate(zone.variables))
                if zone.kind == "piston":
                    by_depth = _finite_slope(self._air_inertance * wall * wall, self._axis, "牆面導納對總深")
        if zone.kind == "piston" and isinstance(material, MountedOnWall):
            return _State(wall, slopes, by_depth, _admittance(self._impedance(material.wall), self._axis, "原牆阻抗"), (), depth, (), ())
        return _State(wall, slopes, None, wall, slopes, 0.0, (), ())

    def _volume_state(self, zone: _Zone, material: MountedOnWall, layers: tuple[Layer, ...], solid: SurfaceMaterial,
                      derivative: bool) -> _State:
        """體積型：由牆往房間排好的介質、待在切面上的布，與原牆（加直接貼著牆的布）的導納。"""
        rows = None if not isinstance(solid, MountedOnWall) else lining_volume_coefficients(
            solid, jnp.asarray(self._axis), air=self._air, ranges=self._ranges)
        waiting = iter(rows or ())
        by_layer = {(item.layer_index, item.field): item.column for item in zone.variables}
        found = [(index, layer, air_coefficients(jnp.asarray(self._axis)) if _vanished(layer) else next(waiting))
                 for index, layer in enumerate(layers, start=1)]
        media: list[_Medium] = []
        sheets: list[_Sheet] = []
        for index, layer, row in reversed(found):
            depth = math.fsum(item.thickness_m for item in media)
            if isinstance(row, SheetImpedance):
                column = by_layer.get((index, LINKED_MASS_FIELD))
                sheets.append(_Sheet(depth, np.asarray(row.impedance, dtype=np.complex128),
                                     (column, self._sheet_slope(layer)) if derivative and column is not None else None))
                continue
            column = by_layer.get((index, _SIGMA))
            slopes = ((column, self._fluid_slope(layer)),) if derivative and column is not None and isinstance(layer, PorousLayer) else ()
            media.append(_Medium(layer_depth_m(layer), np.stack([np.asarray(part, dtype=np.complex128) for part in row]),
                                 isinstance(layer, AirLayer), slopes, by_layer.get((index, _THICKNESS))))
        bare = self._impedance(material.wall)
        behind = sum((sheet.impedance for sheet in sheets if sheet.depth_m <= EDGE_TOL_M), np.zeros_like(bare))
        return _State(_admittance(bare + behind, self._axis, "原牆阻抗"), (), None, _admittance(bare, self._axis, "原牆阻抗"), (), 0.0,
                      tuple(media), tuple(sheet for sheet in sheets if sheet.depth_m > EDGE_TOL_M))

    def _fluid_slope(self, layer: PorousLayer) -> ComplexArray:
        """棉的三個係數對流阻的導數 [3, 頻率]；等效流體與換算都是既有那一支。"""
        frequencies = jnp.asarray(self._axis)

        def rows(sigma: jax.Array) -> jax.Array:
            kc, zc = tmm.equivalent_fluid_model(frequencies, sigma, air=self._air, model=layer.model, **_porous_parameters(layer))
            return jnp.stack(fluid_coefficients(kc, zc, frequencies, air=self._air))

        return np.asarray(jax.jacfwd(rows)(jnp.asarray(layer.flow_resistivity_pa_s_m2)), dtype=np.complex128)

    def _sheet_slope(self, layer: Layer) -> ComplexArray:
        """布的跳躍阻抗對自己面密度的導數；阻抗是它那一層傳遞矩陣右上角那一格，同 ``lining_volume_coefficients``。"""
        frequencies = jnp.asarray(self._axis)

        def impedance(mass: jax.Array) -> jax.Array:
            return _layer_matrix(layer.model_copy(update={LINKED_MASS_FIELD: mass}), frequencies, self._air, None)[..., 0, 1]

        return np.asarray(jax.jacfwd(impedance)(jnp.asarray(getattr(layer, LINKED_MASS_FIELD))), dtype=np.complex128)

    # ---- 求值 ----

    def _freeze(self, array: ComplexArray, columns: Sequence[int], what: str) -> None:
        """交出去之前最後一道：非有限值點名係數、材料、頻率（逐參數的再點名參數），合格的鎖成不可寫。"""
        bad = np.argwhere(~np.isfinite(array))
        if len(bad):
            row, column, *rest = (int(value) for value in bad[0])
            place = columns[column]
            zone = self._zones[self.layout.parsed[place].zone]
            against = f"對 {self.parameter_keys[rest[0]]} " if rest else ""
            raise ValueError(f"{zone.label}：係數 {self.layout.coefficient_keys[place]} {against}{what}在 {self._axis[row]:g} Hz "
                             f"不是有限數，共 {len(bad)} 格")
        array.setflags(write=False)

    def _checked_theta(self, theta: Sequence[float]) -> tuple[float, ...]:
        values = tuple(float(value) for value in theta)
        if len(values) != len(self.parameter_keys):
            raise ValueError(f"參數要剛好 {len(self.parameter_keys)} 個（{list(self.parameter_keys)}），收到 {len(values)} 個")
        return values

    def check_endpoints(self, low: Sequence[float], high: Sequence[float]) -> None:
        """開跑前把範圍的兩端都算過一次：全低、全高、每一格各自在兩端（其餘在基準值）。只核材料與 Z′，不核總深放不放得下
        （總深上限是另一條限制，盒子的角落本來就可能放不下）。任何一處不合法就停。"""
        bottom, top = self._checked_theta(low), self._checked_theta(high)
        for key, first, last in zip(self.parameter_keys, bottom, top, strict=True):
            if first > last:
                raise ValueError(f"參數 {key} 的下限 {first} 大於上限 {last}")
        for zone in self._zones.values():
            alone = [(*self.baseline[:item.column], value, *self.baseline[item.column + 1:])
                     for item in zone.variables for value in (bottom[item.column], top[item.column])]
            for theta in (bottom, top, *alone) if zone.variables else ():
                self._state(zone, theta, True)

    def evaluate(self, theta: Sequence[float], *, side: EvaluationSide = "value", derivative: bool = True) -> SweepCoefficients:
        """一組參數的整份係數。``side＝"value"`` 是正式規則（板材剛好在切面上＝那一片佔滿、側邊斷開）；``"left"`` 是從薄的
        那一側逼近的極限，只差那一片的側邊照舊接著。"""
        values = self._checked_theta(theta)
        states = {name: self._state(zone, values, derivative) for name, zone in self._zones.items()}
        table = _Table(len(self._axis), self.layout, len(values) if derivative else 0)
        windows: list[DepthWindow] = []
        interfaces: list[InterfaceDerivative] = []
        held: set[int] = set()
        for name, zone in self._zones.items():
            try:
                _fill_zone(table, zone, states[name], side)
            except ValueError as exc:
                raise ValueError(f"{zone.label}：{exc}") from exc
            if (window := _depth_window(zone, states[name], values)) is not None:
                windows.append(window)
                held |= {item.column for item in zone.variables if item.field == _THICKNESS and window.status == "step"}
        _fill_shared(table, self._zones, states, side)
        if derivative:
            for name, zone in self._zones.items():
                if zone.kind == "volume":
                    interfaces += _volume_interfaces(table, zone, states[name], values)
                elif zone.kind == "piston" and not held & {item.column for item in zone.variables}:
                    interfaces += _piston_interface(table, zone, states, values)
            table.direct[:, :, sorted(held)] = 0.0
        self._freeze(table.values, range(len(table.keys)), "")
        self._freeze(table.direct, range(len(table.keys)), "的導數")
        for item in interfaces:
            for part in item.segments:
                self._freeze(part.values, part.columns, f"對材料面 {item.name} 的導數")
        return SweepCoefficients(
            frequencies_hz=self.frequencies_hz, coefficient_keys=self.layout.coefficient_keys,
            coefficient_kinds=self.layout.coefficient_kinds, coefficients=table.values, side=side, parameter_keys=self.parameter_keys,
            theta=values, direct_derivatives=table.direct if derivative else None, interfaces=tuple(interfaces),
            depth_windows=tuple(windows), held_parameters=tuple(self.parameter_keys[index] for index in sorted(held)))


# ---- 把材料數值放進係數表 ----

class _Table:
    """[頻率, 係數] 的值與 [頻率, 係數, 參數] 的直接導數；欄位用拆開的鍵找。"""

    def __init__(self, frequencies: int, layout: SlabLayout, parameters: int) -> None:
        self.keys = layout.parsed
        self.column = {key: index for index, key in enumerate(layout.parsed)}
        self.values = np.ones((frequencies, len(self.keys)), dtype=np.complex128)
        self.direct = np.zeros((frequencies, len(self.keys), parameters), dtype=np.complex128)

    def slab(self, zone: str, index: int) -> list[int]:
        return [self.column[_Key("slab", zone, index, part)] for part in _PARTS]


def _open_share(zone: _Zone, depth: float, index: int) -> float:
    """第 ``index`` 片前面還剩多少是空氣（活塞型）；離切面 :data:`EDGE_TOL_M` 以內算剛好在切面上。"""
    low, high = zone.edges[index], zone.edges[index + 1]
    if depth >= high - EDGE_TOL_M:
        return 0.0
    return 1.0 if depth <= low + EDGE_TOL_M else (high - depth) / (high - low)


def _linked(zone: _Zone, state: _State, index: int, side: EvaluationSide) -> bool:
    """這一片的側邊接不接旁邊：只有板材佔滿的片斷開。左極限時剛好佔滿的那一片還接著。"""
    if zone.kind != "piston":
        return True
    cut = zone.edges[index + 1]
    return state.depth_m < cut - EDGE_TOL_M if side == "value" else state.depth_m <= cut + EDGE_TOL_M


def _lining_depth(state: _State) -> float:
    return state.depth_m + math.fsum(item.thickness_m for item in state.media)


def _fill_zone(table: _Table, zone: _Zone, state: _State, side: EvaluationSide) -> None:
    """一區自己的係數：牆面、每一片、側邊、切面上的布，與它們的直接導數。"""
    depth, last, wall = _lining_depth(state), zone.edges[-1], table.column[_Key("wall", zone.zone)]
    if depth > EDGE_TOL_M and len(zone.edges) == 1:
        raise ValueError(f"貼材厚 {depth:g} m，但這一區沒有薄層可以放")
    if depth > last + EDGE_TOL_M:
        raise ValueError(f"貼材厚 {depth:g} m，超過這一區的最後一刀 {last:g} m")
    table.values[:, wall] = state.wall
    if table.direct.shape[2]:
        for column, slope in state.wall_slopes:
            table.direct[:, wall, column] = slope
    for index in range(len(zone.edges) - 1):
        _fill_slab(table, zone, state, index)
        for key, connected in ((_Key("side", zone.zone, index), _linked(zone, state, index, side)), (_Key("cut", zone.zone, index), True)):
            if key in table.column:
                zs = LINK_ZS if key.family == "side" else NO_CLOTH_ZS
                table.values[:, table.column[key]] = 1.0 / zs if connected else 0.0
    placed: dict[int, list[_Sheet]] = {}
    for sheet in state.sheets:
        at = next((index for index, cut in enumerate(zone.edges[1:]) if abs(cut - sheet.depth_m) <= EDGE_TOL_M), None)
        if at is None:
            raise ValueError(f"布離牆 {sheet.depth_m:g} m，不在任何切面上（{list(zone.edges[1:])} m）；布只能待在切面上，不移位也不略過")
        if _Key("cut", zone.zone, at) not in table.column:
            raise ValueError(f"布在第 {at} 個切面上，但網格沒有預留那個切面的跳躍（缺係數鍵 cut:{zone.zone}:{at}）")
        placed.setdefault(at, []).append(sheet)
    for at, sheets in placed.items():
        column = table.column[_Key("cut", zone.zone, at)]
        admittance = 1.0 / np.sum([sheet.impedance for sheet in sheets], axis=0)
        table.values[:, column] = admittance
        for sheet in sheets:
            if sheet.slope is not None:
                table.direct[:, column, sheet.slope[0]] = -sheet.slope[1] * admittance * admittance


def _lengths(media: Sequence[_Medium], low: float, high: float) -> list[float]:
    """由牆往房間每一層介質落在這一片裡的長度。"""
    ends = [math.fsum(item.thickness_m for item in media[:count]) for count in range(len(media) + 1)]
    return [max(min(stop, high) - max(start, low), 0.0) for start, stop in itertools.pairwise(ends)]


def _fill_slab(table: _Table, zone: _Zone, state: _State, index: int) -> None:
    """一片薄層的三個係數；寫成「離 1 差多少」，純空氣逐位是 1。"""
    columns = table.slab(zone.zone, index)
    if zone.kind != "volume":
        share = _open_share(zone, state.depth_m, index)
        table.values[:, columns] = (1.0, share, share)
        return
    low, high = zone.edges[index], zone.edges[index + 1]
    whole = high - low
    media = [(item, length) for item, length in zip(state.media, _lengths(state.media, low, high), strict=True) if length > 0.0 and not item.air]
    ones = np.ones(len(table.values), dtype=np.complex128)
    normal = whole / (whole + sum((length * (1.0 / item.row[0] - 1.0) for item, length in media), 0.0 * ones))
    tangent, mass = (1.0 + sum((length * (item.row[part] - 1.0) for item, length in media), 0.0 * ones) / whole for part in (1, 2))
    table.values[:, columns] = np.stack([normal, tangent, mass], axis=1)
    for item, length in media:
        for column, slope in item.row_slopes:
            share = length / whole
            table.direct[:, columns, column] = np.stack(
                [normal * normal * share * slope[0] / (item.row[0] * item.row[0]), share * slope[1], share * slope[2]], axis=1)


def _fill_shared(table: _Table, zones: Mapping[str, _Zone], states: Mapping[str, _State], side: EvaluationSide) -> None:
    """跟兩區有關的係數：兩塊貼材相接的面（緊鄰或牆角，任一邊佔滿就斷開）與蓋住的牆面條（板材照佔比關掉）。"""
    for column, key in enumerate(table.keys):
        if key.other_slice >= 0:
            connected = all(_linked(zones[name], states[name], index, side) for name, index in key.slabs())
            table.values[:, column] = 1.0 / LINK_ZS if connected else 0.0
        elif key.family == "cover":
            zone, covered = zones[key.zone], states[key.other]
            share = _open_share(zone, states[key.zone].depth_m, key.slice) if zone.kind == "piston" else 1.0
            table.values[:, column] = share * covered.bare
            if table.direct.shape[2]:
                for index, slope in covered.bare_slopes:
                    table.direct[:, column, index] = share * slope


# ---- 材料面的位置：分段導數與連續區間 ----

def _placed(parts: Sequence[tuple[float, int | None]], values: Sequence[float]) -> tuple[tuple[tuple[int, float], ...], float, float]:
    """幾層厚度加起來的位置：（參數格號與係數、不動的那一份、現在在哪裡）。"""
    mapping = tuple((column, 1.0) for column in sorted(column for _, column in parts if column is not None))
    offset = math.fsum(thickness for thickness, column in parts if column is None)
    return mapping, offset, math.fsum([offset, *(values[column] for column, _ in mapping)])


def _depth_parts(zone: _Zone, state: _State) -> list[tuple[float, int | None]]:
    """這塊貼材每一層的厚度與它的參數格號（由牆往房間）。"""
    if zone.kind == "volume":
        return [(item.thickness_m, item.thickness_column) for item in state.media]
    columns = {item.layer_index: item.column for item in zone.variables if item.field == _THICKNESS}
    return [(layer_depth_m(layer), columns.get(index)) for index, layer in reversed(list(enumerate(_layers(zone.design.material), start=1)))]


def _depth_window(zone: _Zone, state: _State, values: Sequence[float]) -> DepthWindow | None:
    """總深能連續走到哪裡；沒有會改總深的參數、或不佔深度的材料就沒有這一格。"""
    moving = [item for item in zone.variables if item.field == _THICKNESS]
    if zone.kind == "surface" or not moving:
        return None
    depth, (low, high) = _lining_depth(state), VERIFIED_DEPTH_M
    high = min(high, zone.edges[-1])
    status: WindowStatus = "continuous"
    if zone.kind == "piston":
        own = next(pair for pair in itertools.pairwise(zone.edges) if depth <= pair[1] + EDGE_TOL_M)
        low, high = max(low, own[0]) + CUT_CLEARANCE_M, min(high, own[1]) - CUT_CLEARANCE_M
        if min(abs(depth - cut) for cut in zone.edges[1:]) < CUT_CLEARANCE_M - EDGE_TOL_M:
            status = "step"
    if status == "continuous" and not low - EDGE_TOL_M <= depth <= high + EDGE_TOL_M:
        status = "outside"
    if status != "continuous":
        low = high = depth
    return DepthWindow(zone.zone, zone.kind, status, depth, low, high, tuple(
        ParameterLimit(f"{zone.zone}.{item.name}", max(values[item.column] + (low - depth), 0.0), values[item.column] + (high - depth))
        for item in moving))


def _volume_interfaces(table: _Table, zone: _Zone, state: _State, values: Sequence[float]) -> list[InterfaceDerivative]:
    """體積型每一個會動的介質面：落在第 k 片時，那一片裡靠牆那種介質變長、靠房間那種變短。每一片都用自己目前的係數算。"""
    parts, media, found = _depth_parts(zone, state), state.media, []
    air = np.ones((3, len(table.values)), dtype=np.complex128)
    for index, inner in enumerate(media):
        mapping, offset, position = _placed(parts[:index + 1], values)
        outer = media[index + 1] if index + 1 < len(media) else None
        if not mapping or (inner.air and (outer is None or outer.air)):
            continue
        near, far = inner.row, air if outer is None else outer.row
        segments = []
        for k, (low, high) in enumerate(itertools.pairwise(zone.edges)):
            columns = table.slab(zone.zone, k)
            normal = table.values[:, columns[0]]
            rows: list[ComplexArray] = [-normal * normal * (1.0 / near[0] - 1.0 / far[0]), near[1] - far[1], near[2] - far[2]]
            segments.append(InterfaceSegment(tuple(columns), np.stack([row / (high - low) for row in rows], axis=1)))
        found.append(InterfaceDerivative(f"{zone.zone}:face{index + 1}", mapping, zone.edges[1:-1], tuple(segments), offset, position))
    return found


def _piston_interface(table: _Table, zone: _Zone, states: Mapping[str, _State], values: Sequence[float]) -> list[InterfaceDerivative]:
    """活塞型只有前表面一個面，而且只有目前那一片一段：過切面是跳階，不能接到下一段。總深不動時沒有。"""
    state = states[zone.zone]
    mapping, offset, position = _placed(_depth_parts(zone, state), values)
    if state.wall_depth_slope is None or not mapping:
        return []
    k = next(index for index, cut in enumerate(zone.edges[1:]) if state.depth_m < cut)
    whole, count = zone.edges[k + 1] - zone.edges[k], len(table.values)
    rows: dict[int, ComplexArray] = {table.column[_Key("wall", zone.zone)]: state.wall_depth_slope}
    rows |= {column: np.full(count, -1.0 / whole, dtype=np.complex128) for column in table.slab(zone.zone, k)[1:]}
    rows |= {column: -states[key.other].bare / whole for column, key in enumerate(table.keys)
             if key.family == "cover" and key.zone == zone.zone and key.slice == k}
    return [InterfaceDerivative(f"{zone.zone}:depth", mapping, (), (InterfaceSegment(tuple(rows), np.stack(list(rows.values()), axis=1)),),
                                offset, position)]
