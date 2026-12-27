"""六類單精度包裝：材料與求解單精度，評分雙精度；大常數作動態入參。

求解常數是呼叫端自己的一包陣列（舊鏈交替身的裝置常數），這裡只負責轉單精度、放上裝置、原樣交回給 kernel；沒有就交空的 ``()``。
直解的外部聲壓不經這個包裝（:mod:`~aosr.gradient.direct_objective`），只共用評分陣列與分項的型別。"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Generic, Literal, NamedTuple, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np

from aosr.materials import transfer_matrix as tmm
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants


class SixCategoryChainAux(NamedTuple):
    """六類代價與旗標（低頻三軸在裡面）與總分；兩個總分名字同一個值（#2142 起搜尋目標就是正式那把尺）。"""

    categories: SixCategoryArrays
    objective_total: jax.Array
    product_total: jax.Array


# 求解那一側的常數：任何一包陣列（具名組也是，空的也是），包裝不看裡面是什麼。
type SolverConstants = tuple[object, ...]


class NamedSolverConstants(tuple[object, ...]):
    """只給型別用：包裝保管的那一包，欄名由呼叫端定，讀出來都是裝置陣列。執行時就是呼叫端原本那個物件。"""

    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> jax.Array: ...


type ScoreArrays = tuple[jax.Array, ...]
type Kernel = Callable[..., tuple[jax.Array, SixCategoryChainAux]]  # (θ, 求解常數, 六類常數)；求解常數的型別由呼叫端定
type Evaluation = tuple[tuple[jax.Array, SixCategoryChainAux], jax.Array]
_ResultT = TypeVar("_ResultT")
type CompiledFn[T] = Callable[[jax.Array, SolverConstants, ScoreArrays], T]


def score_array_names(constants: SixCategoryConstants) -> tuple[str, ...]:
    """所有非純量浮點／複數欄走動態入參；索引、偏移、字串、bool 與純量留 CPU 閉包。

    不設大小門檻，連小向量也採同一規則，避免房間變大後悄悄嵌入編譯圖。
    結構欄供 Python 切片、長度、索引迴圈與 float／bool 轉換；數值陣列始終雙精度。
    """
    return tuple(name for name, value in zip(constants._fields, constants, strict=True)
                 if value.ndim > 0 and value.dtype.kind in 'fc')


class _TrustedScoreAngles(NamedTuple):
    angles_id: int
    paris_id: int


_TRUSTED_SCORE_ANGLES: ContextVar[tuple[_TrustedScoreAngles, ...]] = ContextVar(
    "_TRUSTED_SCORE_ANGLES", default=()
)


def _is_trusted_score_angle(array: object, *, kind: Literal["angles", "paris"]) -> bool:
    """僅當該陣列物件就是產品包裝在當前追蹤中登記的確切角度 Tracer 時才回傳 True。"""
    trusted = _TRUSTED_SCORE_ANGLES.get()
    if not trusted:
        return False
    target = id(array)
    return any((item.angles_id if kind == "angles" else item.paris_id) == target for item in trusted)


@contextmanager
def _trusted_score_angles(angles: object, paris: object) -> Iterator[None]:
    """於當前追蹤區塊只登記確切的 scoring.angles_deg 與 scoring.paris_angles_deg 兩個物件身分。"""
    entry = _TrustedScoreAngles(id(angles), id(paris))
    token = _TRUSTED_SCORE_ANGLES.set((*_TRUSTED_SCORE_ANGLES.get(), entry))
    try:
        yield
    finally:
        _TRUSTED_SCORE_ANGLES.reset(token)


def validate_score_angles(constants: SixCategoryConstants) -> None:
    """在主機端以實際 JAX 型別嚴格檢查六類常數的 angles_deg 與 paris_angles_deg。"""
    tmm._validate_angles_deg(constants.angles_deg, allow_empty=True)
    tmm._validate_integration_angles_deg(constants.paris_angles_deg)


def _validate_concrete_angle_pair(angles: jax.Array, paris: jax.Array) -> None:
    tmm._validate_angles_deg(angles, allow_empty=True)
    tmm._validate_integration_angles_deg(paris)


def _device_score_arrays(constants: SixCategoryConstants, names: tuple[str, ...]) -> ScoreArrays:
    return tuple(cast(jax.Array, jax.device_put(getattr(constants, name))) for name in names)


def double_precision_score_arrays(constants: SixCategoryConstants) -> ScoreArrays:
    """只搬裝置，不降精度；一份供起點與所有候選共用。"""
    validate_score_angles(constants)
    return _device_score_arrays(constants, score_array_names(constants))


def _angle_field_index(names: tuple[str, ...], field: str) -> int | None:
    return names.index(field) if field in names else None


class _GuardedCompiledExecutable(Generic[_ResultT]):
    """包裝 fast Lowered.compile() 產物：每次呼叫重做 O(1) 角度身分檢查，防堵換入未驗陣列。"""

    def __init__(self, compiled: CompiledFn[_ResultT], *, owner: _AngleGuardedCompiled[_ResultT]) -> None:
        self._compiled = compiled
        self._owner = owner

    def __call__(self, theta: jax.Array, reduced: SolverConstants, arrays: ScoreArrays) -> _ResultT:
        if self._owner._select(arrays) is self._owner._fast:
            return self._compiled(theta, reduced, arrays)
        return self._owner._get_checked()(theta, reduced, arrays)

    def __getattr__(self, name: str) -> object:
        return getattr(self._compiled, name)


class _GuardedLowered(Generic[_ResultT]):
    """包裝 fast .lower() 產物：保留 .as_text() 等屬性，.compile() 回傳受角度身分守衛的可執行物件。"""

    def __init__(self, lowered: jax.stages.Lowered, *, owner: _AngleGuardedCompiled[_ResultT]) -> None:
        self._lowered = lowered
        self._owner = owner

    def as_text(self, dialect: str | None = None, *, debug_info: bool = False) -> str:
        return self._lowered.as_text(dialect, debug_info=debug_info)

    def compile(
        self,
        compiler_options: dict[str, str | bool] | None = None,
        *,
        device_assignment: tuple[jax.Device, ...] | None = None,
    ) -> _GuardedCompiledExecutable[_ResultT]:
        compiled = cast(
            "CompiledFn[_ResultT]",
            self._lowered.compile(compiler_options, device_assignment=device_assignment),
        )
        return _GuardedCompiledExecutable(compiled, owner=self._owner)

    def __getattr__(self, name: str) -> object:
        return getattr(self._lowered, name)


class _AngleGuardedCompiled(Generic[_ResultT]):
    """以 O(1) 物件身分比對保護已預驗角度欄位的 JIT 包裝（零常態主機同步、支援 .lower() 與弱參考回收）。"""

    def __init__(
        self,
        *,
        fast: CompiledFn[_ResultT] | None,
        checked_factory: Callable[[], CompiledFn[_ResultT]],
        angles_index: int | None,
        paris_index: int | None,
        expected_angles: jax.Array | None,
        expected_paris: jax.Array | None,
    ) -> None:
        self._fast = fast
        self._checked_factory = checked_factory
        self._checked: CompiledFn[_ResultT] | None = None if fast is not None else checked_factory()
        self._angles_index = angles_index
        self._paris_index = paris_index
        self._expected_angles = expected_angles
        self._expected_paris = expected_paris

    def _get_checked(self) -> CompiledFn[_ResultT]:
        if self._checked is None:
            self._checked = self._checked_factory()
        return self._checked

    def _select(self, arrays: ScoreArrays) -> CompiledFn[_ResultT]:
        if self._fast is None:
            return self._get_checked()
        if (
            self._angles_index is not None
            and self._paris_index is not None
            and self._expected_angles is not None
            and self._expected_paris is not None
        ):
            angles = arrays[self._angles_index]
            paris = arrays[self._paris_index]
            if angles is self._expected_angles and paris is self._expected_paris:
                return self._fast
            if tmm._has_tracer(angles) or tmm._has_tracer(paris):
                return self._get_checked()
            _validate_concrete_angle_pair(angles, paris)
            return self._fast
        return self._get_checked()

    def __call__(self, theta: jax.Array, reduced: SolverConstants, arrays: ScoreArrays) -> _ResultT:
        return self._select(arrays)(theta, reduced, arrays)

    def lower(
        self, theta: jax.Array, reduced: SolverConstants, arrays: ScoreArrays
    ) -> jax.stages.Lowered | _GuardedLowered[_ResultT]:
        chosen = self._select(arrays)
        lower_fn = cast(
            Callable[[jax.Array, SolverConstants, ScoreArrays], jax.stages.Lowered],
            getattr(chosen, "lower"),
        )
        lowered = lower_fn(theta, reduced, arrays)
        if chosen is self._fast:
            return _GuardedLowered(lowered, owner=self)
        return lowered


def double_precision_leaf(value: jax.Array) -> jax.Array:
    """只升浮點／複數葉子；旗標與計數保持原型別。"""
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        return value.astype(jnp.complex128)
    if jnp.issubdtype(value.dtype, jnp.floating):
        return value.astype(jnp.float64)
    return value


def single_precision_tree(constants: SolverConstants) -> SolverConstants:
    """一包陣列轉單精度並放上裝置；布林保持布林，空的照樣是空的。"""
    def put(value: np.ndarray | jax.Array) -> jax.Array:
        dtype = jnp.complex64 if np.issubdtype(value.dtype, np.complexfloating) else (
            jnp.bool_ if np.issubdtype(value.dtype, np.bool_) else jnp.float32)
        return cast(jax.Array, jax.device_put(jnp.asarray(value, dtype=dtype)))
    return cast(SolverConstants, jax.tree.map(put, constants))


def _make_single_kernel(
    kernel: Kernel,
    score_constants: SixCategoryConstants,
    dynamic_names: tuple[str, ...],
    *,
    trusted: bool,
) -> Callable[[jax.Array, SolverConstants, ScoreArrays], tuple[jax.Array, SixCategoryChainAux]]:
    def single(theta: jax.Array, reduced: SolverConstants, arrays: ScoreArrays) -> tuple[jax.Array, SixCategoryChainAux]:
        # NamedTuple 的建構型別是 numpy；同形狀的 JAX 追蹤陣列在既有核心直接由 jnp.asarray 消費。
        bind = cast(Callable[..., SixCategoryConstants], score_constants._replace)
        scoring = bind(**dict(zip(dynamic_names, arrays, strict=True)))
        scope = _trusted_score_angles(scoring.angles_deg, scoring.paris_angles_deg) if trusted else nullcontext()
        with jax.default_matmul_precision('highest'), scope:
            value, aux = kernel(theta.astype(jnp.float32), reduced, scoring)
            return value.astype(jnp.float64), jax.tree.map(double_precision_leaf, aux)

    return single


class SixCategorySinglePrecisionObjective:
    """θ 先轉 float32；kernel（數值鏈）負責在評分前把五個數值輸入升 complex128。

    第二個動態入參是單精度的求解常數（可以是空的）；第三個是雙精度六類陣列。結構欄保留在 constants 的閉包副本。
    aosr_compiled_evaluator 供既有搜尋編譯快取直接取用，避免外層 jit 又把裝置常數關回閉包。
    """

    aosr_holds_device = True

    def __init__(self, kernel: Kernel, constants: SolverConstants, score_constants: SixCategoryConstants, *,
                 device_constants: SolverConstants | None = None, score_arrays: ScoreArrays | None = None,
                 _trusted_angle_fields: bool = False) -> None:
        self.constants = cast(NamedSolverConstants, single_precision_tree(constants) if device_constants is None else device_constants)
        self.dynamic_names = score_array_names(score_constants)
        angles_index = _angle_field_index(self.dynamic_names, "angles_deg")
        paris_index = _angle_field_index(self.dynamic_names, "paris_angles_deg")
        expected_angles: jax.Array | None = None
        expected_paris: jax.Array | None = None
        can_use_fast = False
        if _trusted_angle_fields:
            validate_score_angles(score_constants)
            self.score_arrays = (
                _device_score_arrays(score_constants, self.dynamic_names)
                if score_arrays is None
                else score_arrays
            )
            if angles_index is not None and paris_index is not None:
                angles = self.score_arrays[angles_index]
                paris = self.score_arrays[paris_index]
                if (
                    isinstance(angles, jax.Array)
                    and isinstance(paris, jax.Array)
                    and not (tmm._has_tracer(angles) or tmm._has_tracer(paris))
                ):
                    _validate_concrete_angle_pair(angles, paris)
                    expected_angles = angles
                    expected_paris = paris
                    can_use_fast = True
        else:
            self.score_arrays = (
                _device_score_arrays(score_constants, self.dynamic_names)
                if score_arrays is None
                else score_arrays
            )

        fast_single = (
            _make_single_kernel(kernel, score_constants, self.dynamic_names, trusted=True)
            if can_use_fast
            else None
        )
        checked_single = _make_single_kernel(kernel, score_constants, self.dynamic_names, trusted=False)
        self.forward: _AngleGuardedCompiled[tuple[jax.Array, SixCategoryChainAux]] = _AngleGuardedCompiled(
            fast=None if fast_single is None else cast("CompiledFn[tuple[jax.Array, SixCategoryChainAux]]", jax.jit(fast_single)),
            checked_factory=lambda: cast("CompiledFn[tuple[jax.Array, SixCategoryChainAux]]", jax.jit(checked_single)),
            angles_index=angles_index,
            paris_index=paris_index,
            expected_angles=expected_angles,
            expected_paris=expected_paris,
        )
        self.compiled: _AngleGuardedCompiled[Evaluation] = _AngleGuardedCompiled(
            fast=None if fast_single is None else cast("CompiledFn[Evaluation]", jax.jit(jax.value_and_grad(fast_single, has_aux=True))),
            checked_factory=lambda: cast("CompiledFn[Evaluation]", jax.jit(jax.value_and_grad(checked_single, has_aux=True))),
            angles_index=angles_index,
            paris_index=paris_index,
            expected_angles=expected_angles,
            expected_paris=expected_paris,
        )
        self.aosr_compiled_evaluator = self.evaluate

    def __call__(self, theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        return self.forward(theta, self.constants, self.score_arrays)

    def evaluate(self, theta: jax.Array) -> Evaluation:
        """搜尋共用的值／aux／梯度入口；外部 θ 與梯度維持雙精度。"""
        return self.compiled(theta, self.constants, self.score_arrays)
