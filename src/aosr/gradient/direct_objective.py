"""外部求解的複數聲壓 → 六類分項、總分與 θ 梯度：求解結果進評分的唯一轉接點（3.1）。

**收什麼**　求解那一側交「頻率、聲源、座位」``[F,S,R]`` 的聲壓與選用的 ``dp/dc [F,S,R,K]``，每個軸都帶有序的鍵；材料那一側交
四路阻抗、散射、實測遮罩。求解結果只看欄位（:class:`PressureSweep`），不匯入求解器；外部稀疏求解留在 JAX 編譯之外。

**換軸只有一個地方**　:func:`to_scoring_axes` 把 ``[F,S,R]`` 換成評分要的 ``[S,R,F]``，導數走同一支、保留最後的 K。
鍵不同、同長錯序、重鍵、漏頻、軸長或型別不符、非有限值一律 :class:`DirectInputError`，不猜、不重排。唯一會重組的是分塊：
分塊照頻率鍵放回完整頻軸，湊齊了才算六類，分塊的分數從不存在。

**梯度**　偏導一律 ``dJ = Re(Σ g·dz)``、不取共軛（同 ``jax.grad`` 對複數輸入）。總梯度是兩項相加：四路阻抗直接進幾何、
反射與晚期那幾類的**直達阻抗項**，以及係數改聲壓、聲壓改分數的**聲壓連鎖項**。有限元素那一路阻抗在評分裡只作資格檢查、
偏導恆零，它對聲壓的影響要由求解那一側的係數帶。折點左右兩側只換 :class:`ParameterMap` 再縮約一次，不重新評分。

**沒算的係數不是零**　求解可以只算會隨參數動的那幾個係數，那時 ``dp_dc`` 空著，導數與鍵一起放在另一格（:class:`PartialSlopes`），這裡
照名字拿。沒算的在這裡記成非數字；材料導數要接上來時先過 :meth:`ScorePartials.for_slopes`，會動卻沒算的一律拒收，不默默當成零。

**精度與編譯**　材料阻抗可以是單精度，評分前升 ``complex128``；聲壓與導數一定要交 ``complex128``，不收降過精度的。
阻抗、聲壓、散射、遮罩與評分陣列都是動態入參，換材料家族、軸形狀沒變就不重編。
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from aosr.gradient.six_category_gpu import ScoreArrays, SixCategoryChainAux, double_precision_score_arrays, score_array_names
from aosr.scoring.six_category_jax import SixCategoryConstants, six_category_costs


# 認得的求解結果版本；3.1 不准匯入求解器，所以這裡自己寫一份，對不上就拒收。
SWEEP_VERSION: Final = "SweepResult.v1"


class DirectInputError(ValueError):
    """交進來的聲壓、材料或參數映射跟契約不符；訊息點名是哪一格。"""


class PartialSlopes(Protocol):
    """只算了一部分係數的導數，名字照求解那一側的 ``ActiveDerivatives``；欄一律照名字拿，沒算過的由它自己報錯。"""

    @property
    def coefficient_keys(self) -> tuple[str, ...]: ...
    @property
    def mask(self) -> NDArray[np.bool_]: ...
    def columns(self, keys: Sequence[str]) -> NDArray[np.complex128]: ...


class PressureSweep(Protocol):
    """求解結果要有的欄位（一段頻率），名字照求解那一側的 ``SweepResult``；多帶的殘差、步數與軸摘要這裡不看。

    只算一部分係數的那一種另外帶 ``active_derivatives``（:class:`PartialSlopes`）；沒有這一格的就是整排都算。"""

    @property
    def version(self) -> str: ...
    @property
    def model_id(self) -> str: ...
    @property
    def model_digest(self) -> str: ...
    @property
    def frequencies_hz(self) -> tuple[float, ...]: ...
    @property
    def sources(self) -> tuple[str, ...]: ...
    @property
    def receivers(self) -> tuple[str, ...]: ...
    @property
    def coefficient_keys(self) -> tuple[str, ...]: ...
    @property
    def pressure(self) -> NDArray[np.complex128]: ...
    @property
    def dp_dc(self) -> NDArray[np.complex128] | None: ...


class FourRoutes(NamedTuple):
    """四路阻抗（或它們的偏導）：有限元素 ``(N,F_fem)``、正入射 ``(N,F_report)``、逐角早反射 ``(F_report,ΣA)``、
    Paris ``(N,F_union,A_paris)``；面片照 ``patch_ids``。"""

    fem: ArrayLike
    normal: ArrayLike
    early: ArrayLike
    paris: ArrayLike


_ROUTE_WORDS = FourRoutes("有限元素", "正入射", "逐角早反射", "無規入射")


@dataclass(frozen=True)
class MaterialState:
    """一組材料交給評分的東西。散射與遮罩沒有預設：漏交就拒收，不沿用常數裡的舊值。

    ``scattering`` 每片一個數或「片 × 報表頻率」，片序是 ``patch_ids`` 接固定斜牆；``constant_material`` 是走固定阻抗換算的旗標，
    每片一個或「片 × 聯集頻率」（實測表逐頻分流，:func:`~aosr.scoring.six_category_jax.constant_absorption_mask`）。"""

    patch_ids: tuple[str, ...]
    routes: FourRoutes
    scattering: NDArray[np.float64] | None
    constant_material: NDArray[np.bool_] | NDArray[np.float64] | None


type RoutePullback = Callable[[FourRoutes], NDArray[np.float64]]


@dataclass(frozen=True)
class ParameterMap:
    """θ 怎麼進到係數與四路阻抗：``dc_dtheta [F,K,P]`` 與「四路偏導 → θ 偏導」的反傳。

    反傳可以是 :func:`dense_pullback`，或材料那一支編譯好的反傳（:func:`~aosr.gradient.impedance_angles.route_evaluator`）。"""

    frequencies_hz: tuple[float, ...]
    coefficient_keys: tuple[str, ...]
    names: tuple[str, ...]
    dc_dtheta: NDArray[np.complex128]
    impedance_pullback: RoutePullback


class ThetaGradient(NamedTuple):
    """總梯度與它的兩項；三個都照 ``names`` 排、雙精度。"""

    names: tuple[str, ...]
    total: NDArray[np.float64]
    direct_impedance: NDArray[np.float64]
    pressure_chain: NDArray[np.float64]


@dataclass(frozen=True)
class ScorePartials:
    """一次評分的偏導：對係數 ``[F,K]``（已把聲壓那一段縮約掉）與對四路阻抗。

    ``computed [F,K]`` 是哪幾格真的算過；沒算的那幾格在 ``d_coefficient`` 裡是非數字，直接拿去乘就會露餡。"""

    frequencies_hz: tuple[float, ...]
    coefficient_keys: tuple[str, ...]
    d_coefficient: NDArray[np.complex128]
    computed: NDArray[np.bool_]
    d_routes: FourRoutes

    def for_slopes(self, moving: NDArray[np.bool_]) -> NDArray[np.complex128]:
        """交給材料導數去乘的 ``d_coefficient``。``moving`` 標出材料導數不是零的格（``[F,K]``，或整條頻軸共用的 ``[K]``）：有一格會動
        卻沒算就拒收。剩下沒算的格乘的是恰好零的材料導數，貢獻恰好是零，這時才換成 0。"""
        if moving.dtype != np.bool_ or moving.shape not in (self.computed.shape, self.computed.shape[1:]):
            raise DirectInputError(f"會動的係數要是 {self.computed.shape} 或 {self.computed.shape[1:]} 的布林，收到 {moving.dtype} {moving.shape}")
        if missing := np.flatnonzero(np.any(moving & ~self.computed, axis=0)).tolist():
            raise DirectInputError(f"有 {len(missing)} 個係數會隨參數動、求解結果卻沒算它們的聲壓導數，不當成零："
                                   f"{[self.coefficient_keys[index] for index in missing[:8]]}")
        return np.where(self.computed, self.d_coefficient, 0.0)

    def gradient(self, mapping: ParameterMap) -> ThetaGradient:
        """接上參數映射，回直達阻抗項、聲壓連鎖項與合計。"""
        _same_keys("參數映射的頻率", _frequencies(mapping.frequencies_hz), self.frequencies_hz)
        _same_keys("參數映射的係數鍵", tuple(mapping.coefficient_keys), self.coefficient_keys)
        _unique("參數名", mapping.names)
        slope = _complex_double("∂c/∂θ", mapping.dc_dtheta, (*self.d_coefficient.shape, len(mapping.names)))
        weights = self.for_slopes(np.any(slope != 0, axis=2))
        chain = np.sum((weights[..., None]*slope).reshape(weights.size, len(mapping.names)), axis=0).real
        direct = np.asarray(mapping.impedance_pullback(self.d_routes), dtype=np.float64)
        if direct.shape != chain.shape:
            raise DirectInputError(f"四路阻抗的反傳要回 {chain.shape} 的 θ 偏導，收到 {direct.shape}")
        _finite("四路阻抗的 θ 偏導", direct)
        return ThetaGradient(mapping.names, direct+chain, direct, chain)


@dataclass(frozen=True)
class DirectScore:
    """六類分項與旗標、兩個總分、能不能估，與偏導。只求值或不可估時沒有偏導：不可估不給假方向。"""

    aux: SixCategoryChainAux
    objective_total: float
    product_total: float
    estimable: bool
    partials: ScorePartials | None


def dense_pullback(jacobian: FourRoutes) -> RoutePullback:
    """四路阻抗對 θ 的整份導數（各路形狀後面接 P）→ 反傳。"""
    slopes = tuple(np.asarray(slope, dtype=np.complex128) for slope in jacobian)

    def pullback(partials: FourRoutes) -> NDArray[np.float64]:
        total = np.zeros(slopes[0].shape[-1], dtype=np.float64)
        for words, g, slope in zip(_ROUTE_WORDS, partials, slopes, strict=True):
            weight = np.asarray(g)
            if slope.shape != (*weight.shape, total.size):
                raise DirectInputError(f"{words}阻抗的 θ 導數形狀要是 {(*weight.shape, total.size)}，收到 {slope.shape}")
            total += np.tensordot(weight, slope, axes=weight.ndim).real
        return total

    return pullback


def to_scoring_axes(values: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """唯一的換軸點：``[F,S,R] → [S,R,F]``，導數 ``[F,S,R,K] → [S,R,F,K]``。"""
    return np.moveaxis(values, 0, 2)


# ---- 檢核 ----

def _unique(what: str, keys: Sequence[Hashable]) -> None:
    repeated = [key for key, count in Counter(keys).items() if count > 1]
    if repeated:
        raise DirectInputError(f"{what}重複：{repeated}")


def _same_keys(what: str, given: Sequence[Hashable], wanted: Sequence[Hashable]) -> None:
    _unique(what, given)
    if tuple(given) != tuple(wanted):
        kind = "順序不同" if set(given) == set(wanted) else "內容不同"
        raise DirectInputError(f"{what}{kind}：收到 {list(given)[:8]}，要的是 {list(wanted)[:8]}")


def _frequencies(values: Sequence[float] | NDArray[np.float64]) -> tuple[float, ...]:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1:
        raise DirectInputError(f"頻率鍵要是一維，收到形狀 {axis.shape}")
    _finite("頻率鍵", axis)
    return tuple(axis.tolist())


def _finite(what: str, values: np.ndarray) -> None:
    if not np.all(np.isfinite(values)):
        raise DirectInputError(f"{what}有非有限值，第一個在 {tuple(int(i) for i in np.argwhere(~np.isfinite(values))[0])}")


def _complex_double(what: str, values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.complex128]:
    array = np.asarray(values)
    if array.dtype != np.complex128:
        raise DirectInputError(f"{what}要是 complex128，收到 {array.dtype}；評分前不准降精度")
    if array.shape != shape:
        raise DirectInputError(f"{what}形狀要是 {shape}，收到 {array.shape}")
    _finite(what, array)
    return array


class _Chunk(NamedTuple):
    """一段頻率在完整頻軸上的位置、它的導數（已換軸；只在同一次評分裡用，不留到結果）與哪幾個係數算過 ``[K]``。"""

    rows: tuple[int, ...]
    slope: NDArray[np.complex128]
    computed: NDArray[np.bool_]


class _Assembled(NamedTuple):
    pressure: NDArray[np.complex128]
    coefficient_keys: tuple[str, ...]
    chunks: tuple[_Chunk, ...]


class DirectObjective:
    """一間房（一份六類常數）的評分入口；所有候選與材料家族共用同一份編譯。

    常數沒有座位名，所以座位的有序鍵由呼叫端在這裡交一次；頻率與聲源照常數。要在雙精度已開的行程裡用。"""

    def __init__(self, constants: SixCategoryConstants, *, receivers: Sequence[str]) -> None:
        self._constants = constants
        self._frequencies = _frequencies(constants.fem_frequencies_hz)
        self._sources = tuple(str(x) for x in constants.source_ids)
        self._receivers = tuple(receivers)
        self._patch_ids = tuple(str(x) for x in constants.patch_ids)
        for what, keys in (("常數的頻率", self._frequencies), ("常數的聲源", self._sources), ("座位", self._receivers), ("常數的面片", self._patch_ids)):
            _unique(what, keys)
        if constants.direct_distances_m.shape != (len(self._sources), len(self._receivers)):
            raise DirectInputError(f"座位有 {len(self._receivers)} 個、聲源 {len(self._sources)} 支，"
                                   f"六類常數是 {constants.direct_distances_m.shape}")
        self._names = score_array_names(constants)
        self._arrays = double_precision_score_arrays(constants)
        if any(x.dtype not in (jnp.float64, jnp.complex128) for x in self._arrays):
            raise DirectInputError("評分要在雙精度已開的行程裡跑：評分常數放上裝置後不是 float64／complex128")
        self._traces = {"value": 0, "gradient": 0}
        self._value = jax.jit(self._traced("value"))
        self._gradient = jax.jit(jax.value_and_grad(self._traced("gradient"), has_aux=True))

    @property
    def trace_counts(self) -> dict[str, int]:
        """只求值與求梯度各追蹤（編譯）過幾次；同形狀換材料不會增加。"""
        return dict(self._traces)

    def _traced(self, kind: str) -> Callable[..., tuple[jax.Array, SixCategoryChainAux]]:
        bind = cast(Callable[..., SixCategoryConstants], self._constants._replace)

        def score(numeric: tuple[jax.Array, ...], mask: jax.Array, arrays: ScoreArrays) -> tuple[jax.Array, SixCategoryChainAux]:
            self._traces[kind] += 1  # 只在追蹤時執行
            fem, normal, early, paris, pressure = numeric
            found = six_category_costs(bind(**dict(zip(self._names, arrays, strict=True))), fem, normal, early, paris, pressure, mask)
            return found.objective_total, SixCategoryChainAux(found, found.objective_total, found.product_total)

        return score

    def evaluate(self, sweeps: PressureSweep | Sequence[PressureSweep], material: MaterialState, *,
                 need_derivative: bool) -> DirectScore:
        """一組材料的六類與總分；``sweeps`` 是整條頻軸或任意順序的幾段。``need_derivative=False`` 不讀導數、不編反傳。

        分數一律出自只求值的那一份程式：兩份各自編譯，同一點的末位會不同，搜尋先只算分數、再回來要斜率時帳本就對不上。"""
        parts = cast("tuple[PressureSweep, ...]", tuple(sweeps) if isinstance(sweeps, Sequence) and not hasattr(sweeps, "pressure") else (sweeps,))
        assembled = self._assemble(parts, need_derivative=need_derivative)
        routes, mask, arrays = self._material(material)
        numeric = tuple(jnp.asarray(x) for x in (*routes, assembled.pressure))
        _, aux = self._value(numeric, mask, arrays)
        if not need_derivative or not _estimable(aux):
            return self._score(aux, None)
        _, partials = self._gradient(numeric, mask, arrays)
        *d_routes, d_pressure = (np.asarray(x) for x in partials)
        return self._score(aux, ScorePartials(self._frequencies, assembled.coefficient_keys, *_contract(d_pressure, assembled), FourRoutes(*d_routes)))

    def _score(self, aux: SixCategoryChainAux, partials: ScorePartials | None) -> DirectScore:
        return DirectScore(aux, float(aux.objective_total), float(aux.product_total), _estimable(aux), partials)

    def _assemble(self, parts: Sequence[PressureSweep], *, need_derivative: bool) -> _Assembled:
        """逐段核鍵、軸長、型別與有限，照頻率鍵放回完整頻軸；少一頻、重一頻都不算。"""
        if not parts:
            raise DirectInputError("沒有任何求解結果")
        position = {f: i for i, f in enumerate(self._frequencies)}
        coefficient_keys = tuple(parts[0].coefficient_keys)
        _unique("係數鍵", coefficient_keys)
        seats = (len(self._sources), len(self._receivers))
        pressure = np.empty((*seats, len(self._frequencies)), dtype=np.complex128)
        chunks: list[_Chunk] = []
        seen: list[float] = []
        for part in parts:
            if part.version != SWEEP_VERSION:
                raise DirectInputError(f"求解結果的版本不合：收到 {part.version!r}，這裡只認 {SWEEP_VERSION}")
            if (part.model_id, part.model_digest) != (parts[0].model_id, parts[0].model_digest):
                raise DirectInputError(f"各段不是同一個固定模型：{parts[0].model_id!r} 與 {part.model_id!r}")
            _same_keys("聲源鍵", tuple(part.sources), self._sources)
            _same_keys("座位鍵", tuple(part.receivers), self._receivers)
            _same_keys("各段的係數鍵", tuple(part.coefficient_keys), coefficient_keys)
            keys = _frequencies(part.frequencies_hz)
            if unknown := [f for f in keys if f not in position]:
                raise DirectInputError(f"頻率不在評分的有限元素頻軸上：{unknown[:8]}")
            rows = tuple(position[f] for f in keys)
            seen.extend(keys)
            _unique("頻率鍵", seen)
            if list(rows) != sorted(rows):
                raise DirectInputError("頻率鍵的順序跟評分頻軸不同；一段裡要由低到高")
            pressure[:, :, rows] = to_scoring_axes(_complex_double("聲壓", part.pressure, (len(rows), *seats)))
            if need_derivative:
                slope, computed = _slopes(part, coefficient_keys)
                checked = _complex_double("聲壓導數", slope, (len(rows), *seats, int(np.sum(computed))))
                chunks.append(_Chunk(rows, to_scoring_axes(checked), computed))
        if missing := [f for f in self._frequencies if f not in set(seen)]:
            raise DirectInputError(f"漏了 {len(missing)} 個頻率：{missing[:8]}")
        return _Assembled(pressure, coefficient_keys, tuple(chunks))

    def _material(self, material: MaterialState) -> tuple[tuple[NDArray[np.complex128], ...], jax.Array, ScoreArrays]:
        """四路阻抗升雙精度、遮罩與散射攤成逐頻（同一個形狀才不會因為換家族重編），散射換進評分陣列。"""
        c = self._constants
        _same_keys("面片", material.patch_ids, self._patch_ids)
        patches, report, union = len(self._patch_ids), len(c.frequencies_hz), len(c.union_frequencies_hz)
        shapes = ((patches, len(self._frequencies)), (patches, report), (report, len(c.angles_deg)), (patches, union, len(c.paris_angles_deg)))
        routes = []
        for words, values, shape in zip(_ROUTE_WORDS, material.routes, shapes, strict=True):
            z = np.asarray(values)
            if z.shape != shape:
                raise DirectInputError(f"{words}阻抗形狀要是 {shape}，收到 {z.shape}")
            if not np.issubdtype(z.dtype, np.complexfloating):
                raise DirectInputError(f"{words}阻抗要是複數，收到 {z.dtype}")
            _finite(f"{words}阻抗", z)
            routes.append(z.astype(np.complex128))
        mask = _by_frequency("實測遮罩", material.constant_material, patches, union)
        if mask.dtype != np.bool_:
            raise DirectInputError(f"實測遮罩要是布林，收到 {mask.dtype}")
        scattering = _by_frequency("散射", material.scattering, patches+len(c.fixed_patch_ids), report).astype(np.float64)
        if not np.all((scattering >= 0.) & (scattering <= 1.)):
            raise DirectInputError("散射要是 0 到 1 的有限數")
        row = jnp.asarray(scattering)
        arrays = tuple(row if name == "scattering_by_patch" else x for name, x in zip(self._names, self._arrays, strict=True))
        return tuple(routes), jnp.asarray(mask), arrays


def _by_frequency(what: str, values: np.ndarray | None, patches: int, frequencies: int) -> np.ndarray:
    """每片一個數攤成「片 × 頻率」；已經逐頻的原樣。漏交、片數或頻率數不對就拒收。"""
    if values is None:
        raise DirectInputError(f"漏了{what}：要明確交，不沿用六類常數裡的舊值")
    array = np.asarray(values)
    if array.shape == (patches,):
        return np.repeat(array[:, None], frequencies, axis=1)
    if array.shape != (patches, frequencies):
        raise DirectInputError(f"{what}形狀要是 {(patches,)} 或 {(patches, frequencies)}，收到 {array.shape}")
    return array


def _slopes(part: PressureSweep, coefficient_keys: tuple[str, ...]) -> tuple[NDArray[np.complex128], NDArray[np.bool_]]:
    """這一段的導數與哪幾個係數算過 ``[K]``：整排的原樣；只算一部分的先核鍵與遮罩，再照名字拿欄。"""
    whole, active = part.dp_dc, cast("PartialSlopes | None", getattr(part, "active_derivatives", None))
    if active is None:
        if whole is None:
            raise DirectInputError("要梯度，但求解結果沒有導數（dp_dc 是 None）")
        return whole, np.ones(len(coefficient_keys), dtype=np.bool_)
    if whole is not None:
        raise DirectInputError("整排的導數與只算一部分的導數不能一起帶，不知道聽哪一個")
    _same_keys("只算一部分的導數，係數鍵", tuple(active.coefficient_keys), coefficient_keys)
    mask = np.asarray(active.mask)
    if mask.dtype != np.bool_ or mask.shape != (len(coefficient_keys),):
        raise DirectInputError(f"算了哪幾個係數要是 {(len(coefficient_keys),)} 的布林，收到 {mask.dtype} {mask.shape}")
    return active.columns(tuple(key for key, computed in zip(coefficient_keys, mask.tolist(), strict=True) if computed)), mask


def _estimable(aux: SixCategoryChainAux) -> bool:
    return bool(jnp.isfinite(aux.objective_total)) and all(bool(x) for x in aux.categories[6:12])


def _contract(d_pressure: NDArray[np.complex128], assembled: _Assembled) -> tuple[NDArray[np.complex128], NDArray[np.bool_]]:
    """``Σ_{S,R} g·∂p/∂c`` → ``[F,K]`` 與哪幾格算過；沒算的是非數字。係數只管自己那一頻，所以逐頻縮約，分幾段、怎麼切都逐位相同；
    沒算的先擺成非數字、照整排係數的形狀加，numpy 走的加總次序就跟全部都算時同一種，算過的那幾格也逐位相同。"""
    shape = d_pressure.shape[2], len(assembled.coefficient_keys)
    result, computed = np.empty(shape, dtype=np.complex128), np.zeros(shape, dtype=np.bool_)
    for rows, slope, own in assembled.chunks:
        for local, row in enumerate(rows):
            weights = d_pressure[:, :, row].reshape(-1, 1)
            every = np.full((weights.size, shape[1]), np.nan, dtype=np.complex128)
            every[:, own] = slope[:, :, local, :].reshape(weights.size, slope.shape[3])
            result[row] = np.sum(weights*every, axis=0)
            computed[row] = own
    return result, computed
