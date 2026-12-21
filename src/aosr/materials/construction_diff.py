"""可微構造入口（#561）：第三階段要梯度，另開一條路，既有三個入口一個位元都不變。

既有入口（construction.surface_impedance 等）擋自動微分：凍結格式用嚴格浮點欄位、
取樣軸拒收追蹤值、最後用 numpy（陣列函式庫）檢查並硬要雙精度。這裡分兩段：

1. 樣板（ConstructionTemplate）用具體值建：照原樣跑一次 surface_impedance，
   取得註記並讓既有的合法性檢查把關；同時列出這個構造有哪些連續欄位可當變數。
2. surface_impedance_from_parameters 拿一組參數（JAX 的 pytree，字典裝零維陣列）
   換掉樣板裡對應欄位，走同一支 construction._layer_matrix（層轉矩陣函式）與
   transfer_matrix.compute（傳遞矩陣連乘），可被 jax.jit、jax.grad、jax.vmap 包住。

求值不再做具體值檢查（範圍、非有限、負實部都不擋），合法範圍由呼叫端（第三階段的
搜尋）守；樣板上的註記只描述基準值。結果的精度跟著輸入走：雙精度輸入給 complex128，
單精度（float32）的參數、頻率與角度給 complex64；本模組不轉型、不讀寫 JAX 全域設定。
只收多層構造（Assembly）與貼在原牆上的構造（MountedOnWall，#990）：固定阻抗與實測阻抗表沒有可微的層參數，建樣板時拒收。
貼在原牆上的構造：原牆不是變數，它的阻抗是新增層的有限負載，一律在求值當下用當下的空氣與頻率（與角度）現算，
垂直與各角度走同一條路，樣板不存任何原牆值，所以具體值與 jax.jit 追蹤下、換不換頻率軸都是同一個答案：
固定阻抗是常數；多層構造原牆走它自己沒有變數的樣板；實測表的表內值照 construction._table_impedance 的規則用 JAX 現算
（對數頻率上實部、虛部各自線性內插，命中表列照表值），表外判定照 construction._outside_table（嚴格在端點外），
底構造在整條軸上都算、再依「是否表外」用 jnp.where 挑。表內內插跟 numpy 那一份的差在最後幾位（比例的寫法與對數函式
的實作不同），不是逐位；考卷照阻抗尺比。單精度下很近的表列與重合的表列見 _table_impedance 的每段常數（#1000）。
樣板建立要走既有入口，所以要在雙精度已開的行程裡建；單精度是「同一個行程裡交單精度陣列」。
單精度求值時，實測表原牆的表內外不能照捨入後的頻率重判（端點會被捨入到表外，Astra 補審第十批 #1121 r1-1）：
呼叫端用 :func:`on_axis` 把雙精度原始軸的表外遮罩綁在樣板上，求值照那一份挑（跟頂層實測表的 ``outside`` 同一條規則）。
命中哪一列也一樣：單精度存不下的表列頻率，捨入後判不出命中（#1468 第二步 2-19），所以呼叫端用 :func:`table_hits`
在雙精度原始軸上先判好、跟表外遮罩一起交（頂層實測表的 ``hits``；貼牆原牆由 :func:`on_axis` 綁上）。
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import cast
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction import _layer_matrix, _open_area, surface_impedance
from aosr.materials.construction import _outside_table as _outside_table_double
from aosr.materials.construction_models import AirLayer, Assembly, BoardLayer, ConstantImpedance, ConstructionNote, FabricLayer, Layer, MeasuredImpedance, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer, SlottedLayer, SurfaceMaterial
from aosr.materials.variable_names import LINKED_MASS_FIELD, mass_per_thickness
from aosr.materials.variable_names import variable_name as variable_name


# 每種層會被 _layer_matrix 讀進計算的連續欄位；欄位值是空的（沒填）就不當變數。
# 背面貼布的面密度只記錄、不進計算，所以不列；孔排法、多孔模型這類是離散選項，也不列。
_PANEL_FIELDS = ("thickness_m", "open_area", "surface_mass_kg_m2")
_CONTINUOUS_FIELDS: dict[type, tuple[str, ...]] = {
    PorousLayer: ("thickness_m", "flow_resistivity_pa_s_m2", "porosity", "tortuosity", "frame_compression_modulus_pa", "frame_loss_factor"),
    AirLayer: ("thickness_m",),
    BoardLayer: ("surface_mass_kg_m2", "resistance_pa_s_m"),
    FabricLayer: ("surface_mass_kg_m2", "flow_resistance_pa_s_m"),
    MicroPerforatedLayer: (*_PANEL_FIELDS, "hole_diameter_m", "hole_spacing_m", "hole_spacing_2_m"),
    PerforatedLayer: (*_PANEL_FIELDS, "hole_diameter_m", "hole_spacing_m", "hole_spacing_2_m",
                      "backing_fabric_flow_resistance_pa_s_m"),
    SlottedLayer: (*_PANEL_FIELDS, "slot_width_m", "slot_spacing_m", "backing_fabric_flow_resistance_pa_s_m"),
}
_BACKING_FIELD = "backing_fabric_flow_resistance_pa_s_m"


_THICKNESS = "thickness_m"


@dataclass(frozen=True)
class TemplateVariable:
    """一個變數：參數字典的鍵、它換掉第幾層（從房間側的一起算）的哪一格、基準值。

    ``ties`` 是跟著它走的格子（#1564）：(欄位, 比例)，求值時那一格換成「變數值 × 比例」；現在只有板厚帶著板重
    （:func:`~aosr.materials.variable_names.linked_mass`）。空的就只換自己那一格。"""

    name: str
    layer_index: int
    field: str
    baseline: float
    ties: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class ConstructionTemplate:
    """凍結構造加上「哪些連續欄位是變數」；基準值已用既有入口驗過、註記已取得。

    貼在原牆上的構造：原牆是多層構造時帶它沒有變數的樣板（``wall_template``），是實測表時帶底構造沒有變數的樣板；
    固定阻抗原牆與多層構造這一格是空的。原牆的值一律不存，求值時現算。
    ``wall_outside`` 是 :func:`on_axis` 綁上的實測表原牆表外遮罩（照雙精度原始軸判）；沒綁就照求值頻率判。
    ``wall_hits`` 是同時綁上的命中列（:func:`table_hits`）；沒綁就照求值頻率判。
    """

    material: Assembly | MountedOnWall
    variables: tuple[TemplateVariable, ...]
    notes: tuple[ConstructionNote, ...]
    wall_template: ConstructionTemplate | None = None
    wall_outside: tuple[bool, ...] | None = None
    wall_hits: tuple[int, ...] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(variable.name for variable in self.variables)

    def baseline_parameters(self) -> dict[str, jax.Array]:
        """基準值參數字典；陣列精度照 JAX 當下預設（雙精度行程給 float64）。"""
        return {variable.name: jnp.asarray(variable.baseline) for variable in self.variables}


def _plate_ties(layer: Layer, field: str) -> tuple[tuple[str, float], ...]:
    """板厚帶板重（#1564）：板厚那一格、而且這一層兩格都寫了，板重就跟著板厚等比例走。"""
    mass = getattr(layer, LINKED_MASS_FIELD, None)
    thickness = getattr(layer, _THICKNESS, None)
    if field != _THICKNESS or mass is None or thickness is None:
        return ()
    return ((LINKED_MASS_FIELD, mass_per_thickness(float(mass), float(thickness))),)


def available_variables(material: Assembly | MountedOnWall, *, linked_mass: bool = False) -> tuple[TemplateVariable, ...]:
    """列出構造裡每一個有值、會進計算的連續欄位。

    ``linked_mass``（#1564，搜尋用）：板厚當變數時板重跟著走——寫了板厚的薄板多一格板厚（薄板自己的板厚不進聲學，
    靠板重進）；開縫、圓孔、微孔板寫了面密度的，板厚那一格帶著面密度。不給就跟加這一格之前逐項相同。"""
    variables = []
    for index, layer in enumerate(material.layers, start=1):
        fields = _CONTINUOUS_FIELDS[type(layer)]
        if linked_mass and isinstance(layer, BoardLayer):
            fields = (*fields, _THICKNESS)
        for field in fields:
            value = getattr(layer, field)
            if value is not None:
                ties = _plate_ties(layer, field) if linked_mass else ()
                variables.append(TemplateVariable(variable_name(index, field), index, field, float(value), ties))
    return tuple(variables)


def build_template(material: SurfaceMaterial, frequencies_hz: jax.Array, *, air: PhysicsConstants,
                   ranges: PorousModelRanges, variables: tuple[str, ...] | None = None,
                   linked_mass: bool = False) -> ConstructionTemplate:
    """用具體值跑一次 surface_impedance 把關並取註記；variables 不給就是全部可用變數。

    variables 給了就只放那幾個，其他欄位固定在基準值；名字不在可用清單裡就拒收。
    ``linked_mass`` 見 :func:`available_variables`（第三階段搜尋開著）。
    貼在原牆上的構造：原牆不是變數；多層構造原牆與實測表的底構造另建沒有變數的樣板。
    """
    if not isinstance(material, Assembly | MountedOnWall):
        raise ValueError(f"可微入口只收多層構造（assembly）或貼在原牆上的構造（mounted_on_wall），收到 {material.kind}；"
                         "固定阻抗與實測阻抗表沒有可微的層參數")
    _, notes = surface_impedance(material, frequencies_hz, air=air, ranges=ranges)
    available = available_variables(material, linked_mass=linked_mass)
    if variables is None:
        chosen = available
    else:
        known = {variable.name: variable for variable in available}
        unknown = [name for name in variables if name not in known]
        if unknown or len(set(variables)) != len(variables):
            raise ValueError(f"變數名不認識或重複：{unknown or list(variables)}；可用的是 {list(known)}")
        chosen = tuple(known[name] for name in variables)
    if isinstance(material, Assembly):
        return ConstructionTemplate(material, chosen, notes)
    wall = material.wall
    if isinstance(wall, ConstantImpedance):
        return ConstructionTemplate(material, chosen, notes)
    if isinstance(wall, Assembly):
        return ConstructionTemplate(material, chosen, notes,
                                    wall_template=build_template(wall, frequencies_hz, air=air, ranges=ranges, variables=()))
    # 底構造的合法性已在上面 surface_impedance 那一次把關（表外頻點走既有入口）；這裡只當沒有變數的樣板用，不另算註記。
    return ConstructionTemplate(material, chosen, notes, wall_template=ConstructionTemplate(wall.base_assembly, (), ()))


def _layer_with(layer: Layer, updates: dict[str, jax.Array]) -> Layer:
    """複製一層並換掉欄位，不重新驗證：追蹤中的陣列過不了嚴格浮點欄位，檢查已在樣板做過。"""
    return layer.model_copy(update=updates) if updates else layer


def _matrix(layer: Layer, frequencies: jax.Array, air: PhysicsConstants, angles: jax.Array | None) -> jax.Array:
    """走 _layer_matrix；只有背面貼布那一片自己乘，因為原式把它的精度寫死成雙精度複數。"""
    if not isinstance(layer, PerforatedLayer | SlottedLayer) or layer.backing_fabric_flow_resistance_pa_s_m is None:
        return _layer_matrix(layer, frequencies, air, angles)
    panel = _layer_matrix(layer.model_copy(update={_BACKING_FIELD: None}), frequencies, air, angles)
    # 同 construction._backed_sheet：板後串聯布面流阻除板開孔率；零加上去不改任何位元。
    impedance = jnp.zeros_like(frequencies) + 0j + jnp.asarray(layer.backing_fabric_flow_resistance_pa_s_m) / _open_area(layer)
    return jnp.matmul(panel, tmm._sheet_layer(tmm._broadcast_angles(impedance, angles)), precision=jax.lax.Precision.HIGHEST)


def _prepare_angles(
    incidence_angles_deg: jax.Array | None, *, angles_prevalidated: bool
) -> tuple[jax.Array | None, bool]:
    """具體角度在轉成 JAX Tracer 前先於主機端同步驗證；未預驗的動態 Tracer 維持原狀。"""
    if incidence_angles_deg is None:
        return None, False
    if not isinstance(incidence_angles_deg, jax.core.Tracer):
        tmm.validate_angles_deg(incidence_angles_deg)
        return jnp.atleast_1d(jnp.asarray(incidence_angles_deg)), True
    if angles_prevalidated:
        return jnp.atleast_1d(jnp.asarray(incidence_angles_deg)), True
    return jnp.asarray(incidence_angles_deg), False


def surface_impedance_from_parameters(template: ConstructionTemplate, parameters: Mapping[str, jax.Array],
                                      frequencies_hz: jax.Array, *, air: PhysicsConstants,
                                      incidence_angles_deg: jax.Array | None = None,
                                      angles_prevalidated: bool = False) -> jax.Array:
    """參數換進樣板後的表面阻抗 [Pa·s/m]：垂直入射 (F,)，給角度 [度] 是 (F,Nθ)。

    parameters 的鍵要剛好等於 template.names，每個值是零維陣列（批次請用 jax.vmap）。
    angles_prevalidated 僅供已在主機端完成嚴格範圍檢查的內部呼叫鏈使用，預設 False 維持動態拒收。
    """
    if set(parameters) != set(template.names):
        raise ValueError(f"參數鍵要剛好是 {list(template.names)}，收到 {sorted(parameters)}")
    for name, value in parameters.items():
        if jnp.ndim(value) != 0:
            raise ValueError(f"參數 {name} 要是零維陣列，收到形狀 {jnp.shape(value)}；批次請用 jax.vmap 包")
    frequencies = jnp.asarray(frequencies_hz)
    angles, validated = _prepare_angles(incidence_angles_deg, angles_prevalidated=angles_prevalidated)
    updates: dict[int, dict[str, jax.Array]] = {}
    for variable in template.variables:
        value = parameters[variable.name]
        layer_updates = updates.setdefault(variable.layer_index, {})
        layer_updates[variable.field] = value
        for field, ratio in variable.ties:
            layer_updates[field] = value * jnp.asarray(ratio, dtype=jnp.result_type(value))
    scope = tmm.prevalidated_angles(angles) if validated and angles is not None else nullcontext()
    with scope:
        matrices = [_matrix(_layer_with(layer, updates.get(index, {})), frequencies, air, angles)
                    for index, layer in enumerate(template.material.layers, start=1)]
        if isinstance(template.material, MountedOnWall):
            load = _wall_load(template, frequencies, angles, air)
            return tmm.compute(matrices, air=air, load_impedance_pa_s_m=load, incidence_angles_deg=angles)[0]
        return tmm.compute(matrices, air=air, backing=template.material.backing, incidence_angles_deg=angles)[0]


def on_axis(template: ConstructionTemplate, frequencies_hz: NDArray[np.float64] | jax.Array) -> ConstructionTemplate:
    """把樣板綁在一條雙精度頻率軸上：原牆是實測表時，表內外照這條軸的原始雙精度值判一次（產品入口 construction._outside_table）、
    存在樣板上，之後在這條軸（可以是轉成單精度的同一條）上求值都照它挑，不讓單精度捨入把表內端點判成表外
    （Astra 補審第十批 #1121 r1-1：上端點捨入到表外，原牆阻抗從表值 940 變成底構造 412）。其他樣板原樣交回。
    命中哪一列也照這條軸的雙精度值判一次綁上（:func:`table_hits`，#1468 第二步 2-19）。綁了之後只能在等長的軸上求值，換軸要重綁。"""
    material = template.material
    if not isinstance(material, MountedOnWall) or not isinstance(material.wall, MeasuredImpedance):
        return template
    side = _outside_table_double(material.wall, cast(jax.Array, np.asarray(frequencies_hz, dtype=np.float64)))
    return replace(template, wall_outside=tuple(bool(value) for value in side),
                   wall_hits=tuple(int(value) for value in table_hits(material.wall, frequencies_hz)))


def table_hits(material: MeasuredImpedance, frequencies_hz: NDArray[np.float64] | jax.Array) -> NDArray[np.intp]:
    """每個頻點命中實測表的第幾列（-1 是沒命中），照雙精度原始軸判（跟產品入口 construction._table_impedance 的命中同一條）。
    單精度求值時交給 :func:`measured_table_impedance` 的 ``hits``：存不下的表列頻率捨入後判不出命中，命中列的表值會被內插換掉
    （#1468 第二步 2-19：987.0149… Hz 正好是第一列，單精度回 1845、雙精度回表值 1000）。"""
    axis = np.asarray(frequencies_hz, dtype=np.float64)
    rows = np.full(axis.shape, -1, dtype=np.intp)
    for index, point in enumerate(material.points):
        rows[axis == point.frequency_hz] = index
    return rows


def _wall_load(template: ConstructionTemplate, frequencies: jax.Array, angles: jax.Array | None,
               air: PhysicsConstants) -> jax.Array:
    """原牆負載（求值的複數精度）：三種原牆都用當下的空氣、頻率與角度現算，追蹤值的軸也一樣（見模組說明）。"""
    assert isinstance(template.material, MountedOnWall)
    wall = template.material.wall
    dtype = jnp.result_type(frequencies.dtype, jnp.complex64)
    if isinstance(wall, ConstantImpedance):
        return tmm.constant_z(frequencies, jnp.asarray(wall.impedance_pa_s_m, dtype=dtype), incidence_angles_deg=angles)
    if isinstance(wall, Assembly):
        assert template.wall_template is not None
        return surface_impedance_from_parameters(template.wall_template, {}, frequencies, air=air, incidence_angles_deg=angles)
    assert template.wall_template is not None
    outside = None if template.wall_outside is None else np.asarray(template.wall_outside, dtype=bool)
    if outside is not None and outside.shape != frequencies.shape:
        raise ValueError(f"樣板綁的表外遮罩有 {outside.size} 點，求值軸 {frequencies.shape}：換軸要用 on_axis 重綁")
    hits = None if template.wall_hits is None else np.asarray(template.wall_hits, dtype=np.intp)
    return measured_table_impedance(wall, template.wall_template, frequencies, air=air, incidence_angles_deg=angles,
                                    outside=outside, hits=hits)


def measured_table_template(material: MeasuredImpedance, frequencies_hz: jax.Array, *, air: PhysicsConstants,
                            ranges: PorousModelRanges) -> ConstructionTemplate:
    """實測表的底構造樣板（沒有變數）：先用產品入口 ``surface_impedance(實測表)`` 在這條軸上把關（表外頻點才求底構造，
    跟 numpy 那套同一條），再直接包成樣板；不對底構造跑整條軸的 build_template，免得拒收 numpy 那套照收的表。"""
    surface_impedance(material, frequencies_hz, air=air, ranges=ranges)
    return ConstructionTemplate(material.base_assembly, (), ())


def measured_table_impedance(material: MeasuredImpedance, base: ConstructionTemplate, frequencies_hz: jax.Array, *,
                             air: PhysicsConstants, incidence_angles_deg: jax.Array | None = None,
                             outside: NDArray[np.bool_] | None = None, hits: NDArray[np.intp] | None = None,
                             angles_prevalidated: bool = False) -> jax.Array:
    """實測表的表面阻抗（JAX、追蹤得過、精度跟頻率走）：表內照局部反應攤開，表外同既有入口走底構造（用當下的空氣）；
    底構造整條軸都算，再依表外遮罩挑。``base`` 是底構造沒有變數的樣板。貼牆背後是實測表（原牆負載）與
    第三階段六類搜尋的實測固定材料（#1082 段 2-3d）共用這一支，不另抄一份。
    ``outside`` 給了就用它當表外遮罩（呼叫端用產品入口 construction._outside_table 在雙精度原始頻率軸上判一次）：
    六類搜尋的晚期吸音遮罩也由同一支判，單精度下端點頻率捨入到表外時，阻抗與吸音才不會一邊算表內、一邊算表外（審查 #1102）。
    ``hits`` 給了就照它認命中列（:func:`table_hits` 在雙精度原始軸上判的），不照求值頻率重判（#1468 第二步 2-19）。
    ``angles_prevalidated`` 僅供已在主機端完成嚴格範圍檢查的內部呼叫鏈使用，預設 False 維持動態拒收。"""
    frequencies = jnp.asarray(frequencies_hz)
    angles, validated = _prepare_angles(incidence_angles_deg, angles_prevalidated=angles_prevalidated)
    dtype = jnp.result_type(frequencies.dtype, jnp.complex64)
    scope = tmm.prevalidated_angles(angles) if validated and angles is not None else nullcontext()
    with scope:
        load = tmm._broadcast_angles(_table_impedance(material, frequencies, hits).astype(dtype), angles)
        values = surface_impedance_from_parameters(
            base, {}, frequencies, air=air, incidence_angles_deg=angles, angles_prevalidated=validated
        )
    side = _outside_table(material, frequencies) if outside is None else jnp.asarray(outside)
    return jnp.where(side if angles is None else side[:, None], values.astype(dtype), load)


def _table_impedance(material: MeasuredImpedance, frequencies: jax.Array, hits: NDArray[np.intp] | None = None) -> jax.Array:
    """construction._table_impedance 的 JAX 版（追蹤得過）：對數頻率上實部、虛部各自線性內插；命中表列照表值，包含端點。

    內插比例寫成 t = log1p((f−f左)/f左) ÷ log1p((f右−f左)/f左)，數學上就是 (log f − log f左)/(log f右 − log f左)，
    但不先各自取對數再相減：單精度下很近的兩列取對數後會相等（審查：1000 與 1000.0001220703125 Hz 都變 3），相減成零就除以零出 NaN。
    表列頻率是具體值，每段的常數在建陣列前用雙精度先算好（#1000），只有求值頻率是追蹤值：段長的比 (f右−f左)/f左 用雙精度算再轉成
    求值精度（是正的小數，單精度也存得下，不會是零，所以沒有安全分母，也沒有固定取一半）；f左 拆成 hi（轉成求值精度的值）與
    lo（雙精度的 f左−hi 再轉成求值精度），f−f左 寫成 (f−hi)−lo，f 跟 hi 很近時 f−hi 是精確的。這樣兩列在單精度下捨入成同一個值
    也照真值內插（審查：999.999995 與 1000.00002 Hz 求 1000 Hz 是 1200，不是一半的 1500）。雙精度下 lo 是零、段長的比跟原寫法同一個值，
    逐位不變。log1p 在選段之後才取，jit 跟直接執行走同一支核心。
    落在哪一段照頻率的真值找（_ceiling），不照捨入後的表列找，重合的表列才不會挑錯段。頻率先夾進表的範圍再算：表外的值本來就會被底構造換掉，
    夾住讓零、負頻率或表外很遠的頻點也不會在這一支出非有限值（兩端夾住時 t 可能略出 [0, 1]，有限）。表至少兩列、頻率嚴格遞增且為正（格式驗證守）。
    表外判定見 _outside_table。命中表列：給了 ``hits``（:func:`table_hits` 在雙精度原始軸上判的）就照它；沒給只認求值精度
    存得下的表列頻率。
    """
    dtype = frequencies.dtype
    exact = np.asarray([point.frequency_hz for point in material.points], dtype=np.float64)
    hi = exact.astype(dtype)
    knots = jnp.asarray(hi)
    lows = jnp.asarray((exact - hi.astype(np.float64)).astype(dtype))
    ratios = jnp.asarray(((exact[1:] - exact[:-1]) / exact[:-1]).astype(dtype))
    x = jnp.clip(frequencies, knots[0], knots[-1])
    # 落在哪一段照真值找：表列 ≤ f 等於「不小於表列的最小可表示值」≤ f（雙精度下就是表列本身）。
    ceilings = jnp.asarray([_ceiling(point.frequency_hz, dtype) for point in material.points])
    left = jnp.clip(jnp.searchsorted(ceilings, x, side="right") - 1, 0, knots.size - 2)
    low = knots[left]
    fraction = jnp.log1p(((x - low) - lows[left]) / low) / jnp.log1p(ratios[left])

    def interpolate(values: list[float]) -> jax.Array:
        table = jnp.asarray(values, dtype=dtype)
        return (table[left + 1] - table[left]) * fraction + table[left]

    impedance = (interpolate([point.real_pa_s_m for point in material.points])
                 + 1j * interpolate([point.imag_pa_s_m for point in material.points]))
    if hits is not None and np.shape(hits) != frequencies.shape:
        raise ValueError(f"命中列有 {np.size(hits)} 點，求值軸 {frequencies.shape}：換軸要重判")
    for index, point in enumerate(material.points):
        if hits is not None:
            impedance = jnp.where(jnp.asarray(hits) == index, complex(point.real_pa_s_m, point.imag_pa_s_m), impedance)
        # 沒給命中列：只有求值精度剛好存得下的表列頻率才可能被命中；存不下的（單精度下捨入成鄰近值）不覆寫，免得誤中別列。
        elif float(np.asarray(point.frequency_hz, dtype=dtype)) == point.frequency_hz:
            impedance = jnp.where(frequencies == point.frequency_hz, complex(point.real_pa_s_m, point.imag_pa_s_m), impedance)
    return impedance


def _outside_table(material: MeasuredImpedance, frequencies: jax.Array) -> jax.Array:
    """construction._outside_table 的 JAX 版：嚴格在端點外。比的是頻率的真值：端點存不進求值精度時
    （單精度），f < 下端 等於 f < 「不小於下端的最小可表示值」，f > 上端 等於 f > 「不大於上端的最大可表示值」。"""
    low = jnp.asarray(_ceiling(material.points[0].frequency_hz, frequencies.dtype))
    high = jnp.asarray(_floor(material.points[-1].frequency_hz, frequencies.dtype))
    return (frequencies < low) | (frequencies > high)


def _ceiling(value: float, dtype: np.dtype | type) -> np.ndarray:
    """不小於 value 的最小可表示值（求值精度）；value 存得下就是它自己。"""
    nearest = np.asarray(value, dtype=dtype)
    return nearest if float(nearest) >= value else np.nextafter(nearest, np.asarray(np.inf, dtype=dtype))


def _floor(value: float, dtype: np.dtype | type) -> np.ndarray:
    """不大於 value 的最大可表示值（求值精度）；value 存得下就是它自己。"""
    nearest = np.asarray(value, dtype=dtype)
    return nearest if float(nearest) <= value else np.nextafter(nearest, np.asarray(-np.inf, dtype=dtype))
