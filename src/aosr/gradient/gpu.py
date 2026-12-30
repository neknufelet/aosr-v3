"""搜尋單精度的登記簿精度閘門。

三把閘門的尺都只從登記簿讀，沒登記就拒跑：六類搜尋目標（顯卡單精度對處理器雙精度）、直解的聲壓、直解對能調尺寸的伴隨梯度
（後兩把 #2208 B1，:func:`direct_sweep_comparison`、:func:`require_direct_rulers`）。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from aosr.config.precision_contracts import default_precision_contracts_path, load_precision_contracts

Device = Literal["cpu", "gpu"]
SIX_CATEGORY_CONTRACT: Final = "six_category_search_gpu_single_vs_cpu_double"
DIRECT_PRESSURE_CONTRACT: Final = "stage_three_direct_gpu_pressure_vs_cpu"
DIRECT_GRADIENT_CONTRACT: Final = "stage_three_direct_gpu_gradient_vs_cpu"


type SixCosts = tuple[float, float, float, float, float, float]


class PrecisionReading(BaseModel):
    """同次求值的三組原值；供獨立 CPU 參考行程交換。"""

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
    objective_total: float
    product_total: float
    categories: SixCosts


class PrecisionComparison(BaseModel):
    """六類同 θ 的無因次比較；只有 objective_total（搜尋 J）決定閘門。"""

    model_config = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
    contract: Literal['six_category_search_gpu_single_vs_cpu_double'] = SIX_CATEGORY_CONTRACT
    cpu_double: float
    gpu_single: float
    absolute_difference: float
    theta_hex: tuple[str, ...]
    cpu_product: float
    gpu_product: float
    product_absolute_difference: float
    cpu_categories: SixCosts
    gpu_categories: SixCosts
    category_absolute_differences: SixCosts


def six_category_precision_comparison(*, cpu_double: float, gpu_single: float, theta: Sequence[float],
                                     cpu_product: float, gpu_product: float,
                                     cpu_categories: Sequence[float], gpu_categories: Sequence[float]) -> PrecisionComparison:
    """同次求值的 J、產品總分與六類原值及差；不替診斷量新訂門檻。"""
    return PrecisionComparison.model_validate(dict(cpu_double=cpu_double, gpu_single=gpu_single,
        absolute_difference=abs(gpu_single-cpu_double), theta_hex=tuple(float(x).hex() for x in theta),
        cpu_product=cpu_product, gpu_product=gpu_product, product_absolute_difference=abs(gpu_product-cpu_product),
        cpu_categories=tuple(cpu_categories), gpu_categories=tuple(gpu_categories),
        category_absolute_differences=tuple(abs(a-b) for a,b in zip(cpu_categories,gpu_categories,strict=True))))


def require_precision(comparison: PrecisionComparison) -> None:
    """唯一的尺從登記簿讀取，超過就拒跑；逐欄核記錄沒被改寫，再只以 J 比尺。"""
    limit = load_precision_contracts(default_precision_contracts_path())[SIX_CATEGORY_CONTRACT].value
    difference = abs(comparison.gpu_single-comparison.cpu_double)
    categories = tuple(abs(a-b) for a,b in zip(comparison.cpu_categories,comparison.gpu_categories,strict=True))
    if (difference != comparison.absolute_difference or difference > limit
            or abs(comparison.gpu_product-comparison.cpu_product) != comparison.product_absolute_difference
            or categories != comparison.category_absolute_differences):
        raise ValueError(f'顯卡單精度 objective_total 絕對差 {difference!r}（absolute，無因次）超過或不符登記尺 {limit!r}；'
                         f'CPU 雙精度={comparison.cpu_double!r}，GPU 單精度={comparison.gpu_single!r}；拒絕搜尋')


# ---- 直解的兩把尺：同模型、同軸、同係數，兩種裝置各自真解 ----

# 梯度比的是哪一種：每個能連續調的尺寸（往大、往小各一），或起點沒有這種尺寸時退回的每個係數。
GradientOf = Literal["sizes", "coefficients"]
SIZE_WAYS: Final = ("往大調", "往小調")


def size_key(name: str, way: str) -> str:
    """一個尺寸往一邊調的那一格在讀數裡的名字；材料係數的鍵沒有這種尾巴。"""
    return f"{name}（{way}）"


def _key_fits(key: str, gradient_of: GradientOf) -> bool:
    """名字跟比的那一種是不是同一類：尺寸的一定寫往哪邊調，材料係數的鍵沒有那個尾巴；空白的兩種都不算。"""
    tail = next((end for end in (size_key("", way) for way in SIZE_WAYS) if key.endswith(end)), "")
    return bool(key.removesuffix(tail).strip()) and bool(tail) == (gradient_of == "sizes")


class DirectSweepComparison(BaseModel):
    """直解顯卡對處理器的逐頻讀數（量法住求解那一側的 ``compare_sweeps``、``compare_along_sizes``）。

    梯度逐頻只留最差的那一格與它的名字；比的是哪一種一定要寫明，沒寫的舊讀數不收。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    frequencies_hz: tuple[float, ...]
    pressure: tuple[float, ...]
    gradient: tuple[float, ...]
    gradient_keys: tuple[str, ...]
    gradient_of: GradientOf

    @field_validator("frequencies_hz", "pressure", "gradient", mode="before")
    @classmethod
    def _only_numbers(cls, row: object) -> object:
        """寬鬆轉型會把 ``false`` 與文字 ``"0"`` 當成零差，轉型前先拒收；整數 ``0`` 照收。"""
        if isinstance(row, list | tuple) and any(isinstance(value, bool | str) for value in row):
            raise ValueError("直解兩把尺的讀數要是數字，不能是「是」、「否」或文字")
        return row

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        if not self.frequencies_hz or len({len(row) for row in (self.frequencies_hz, self.pressure, self.gradient, self.gradient_keys)}) != 1:
            raise ValueError("直解兩把尺的讀數要逐頻各一格，而且不能是空的")
        if min(*self.pressure, *self.gradient) < 0.0:
            raise ValueError("直解兩把尺的相對差不能是負的")
        if not all(_key_fits(key, self.gradient_of) for key in self.gradient_keys):
            raise ValueError("直解梯度讀數的名字空白，或跟寫明的那一種對不上：尺寸要寫往大調還是往小調，材料係數沒有這種寫法")
        return self


def _gradient_place(key: str, gradient_of: GradientOf) -> str:
    """梯度那一格給人看的說法；係數只有鍵、沒有白話名字，鍵留在證據裡。"""
    return key if gradient_of == "sizes" else "起點沒有能連續調的尺寸、改逐個材料係數比，其中一個"


def direct_sweep_comparison(*, frequencies_hz: Sequence[float], gradient_keys: Sequence[str], pressure: NDArray[np.float64],
                            gradient: NDArray[np.float64] | None, gradient_of: GradientOf) -> DirectSweepComparison:
    """``pressure`` 是 [頻]、``gradient`` 是 [頻, 尺寸或係數] 的相對差；沒有梯度或有一格非有限就停，不當作零。"""
    if gradient is None or gradient.shape != (len(frequencies_hz), len(gradient_keys)) or not gradient_keys:
        raise ValueError("直解的兩把尺都要量：少了伴隨梯度，或形狀對不上")
    if any(raw.dtype.kind != "f" or np.any(raw < 0.0) for raw in (pressure, gradient)):  # 取最大值之後就看不到了
        raise ValueError("直解兩把尺的相對差要是不為負的數字；拒絕搜尋")
    for index, frequency in enumerate(frequencies_hz):
        if not np.isfinite(pressure[index]):
            raise ValueError(f"直解顯卡對處理器的差在 {frequency:g} Hz 不是有限數；拒絕搜尋")
        if len(bad := np.flatnonzero(~np.isfinite(gradient[index]))):
            raise ValueError(f"直解伴隨梯度：{_gradient_place(gradient_keys[int(bad[0])], gradient_of)}在 {frequency:g} Hz，"
                             "處理器算出來剛好是零、顯卡卻不是；拒絕搜尋")
    worst = np.argmax(gradient, axis=1)
    return DirectSweepComparison(
        frequencies_hz=tuple(frequencies_hz), pressure=tuple(pressure.tolist()),
        gradient=tuple(float(row[at]) for row, at in zip(gradient, worst, strict=True)),
        gradient_keys=tuple(gradient_keys[int(at)] for at in worst), gradient_of=gradient_of)


class RawCoefficients(BaseModel):
    """一群係數自己的顯卡對處理器相對差，只列出來供檢視、不判：幾格（係數×頻點）、超過梯度那把尺的幾格、最差的那一格在哪裡。

    ``zero_reference`` 是處理器剛好是零、顯卡不是的格數，那種沒有相對差可列；它也算在 ``over_limit`` 裡。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    cells: int
    over_limit: int | None
    zero_reference: int
    largest: float | None
    key: str | None
    frequency_hz: float | None


def raw_coefficients(*, frequencies_hz: Sequence[float], coefficient_keys: Sequence[str], gradient: NDArray[np.float64],
                     chosen: NDArray[np.bool_]) -> RawCoefficients:
    """``gradient`` 是 [頻, 係數] 的相對差，``chosen`` 挑出要列的那幾個係數。登記簿沒有那把尺就數不出超過幾格，留 None。"""
    contract = load_precision_contracts(default_precision_contracts_path()).get(DIRECT_GRADIENT_CONTRACT)
    keys, own = [key for key, wanted in zip(coefficient_keys, chosen.tolist(), strict=True) if wanted], gradient[:, chosen]
    real = np.isfinite(own)
    row, column = np.unravel_index(int(np.argmax(np.where(real, own, -1.0))), own.shape) if real.any() else (0, 0)
    return RawCoefficients(
        cells=own.size, over_limit=None if contract is None else int(np.sum(~(own <= contract.value))), zero_reference=int(np.sum(~real)),
        largest=float(own[row, column]) if real.any() else None, key=keys[int(column)] if real.any() else None,
        frequency_hz=float(frequencies_hz[int(row)]) if real.any() else None)


def require_direct_rulers(comparison: DirectSweepComparison) -> None:
    """兩把都過才放行；超界就拒跑並點名頻率（梯度另點名哪一個尺寸、往大還是往小），不改用別的裝置。"""
    contracts = load_precision_contracts(default_precision_contracts_path())
    for name, words, values in ((DIRECT_PRESSURE_CONTRACT, "聲壓", comparison.pressure), (DIRECT_GRADIENT_CONTRACT, "伴隨梯度", comparison.gradient)):
        if name not in contracts:
            raise ValueError(f"登記簿沒有 {name} 這把尺，量了也判不了；拒絕搜尋")
        limit, worst = contracts[name].value, int(np.argmax(values))
        if not values[worst] <= limit:
            frequency = f"{comparison.frequencies_hz[worst]:g} Hz"
            if name == DIRECT_GRADIENT_CONTRACT:
                raise ValueError(f"直解伴隨梯度：{_gradient_place(comparison.gradient_keys[worst], comparison.gradient_of)}在 {frequency}，"
                                 f"顯卡跟處理器的相對差是 {values[worst]!r}，超過上限 {limit!r}；拒絕搜尋")
            raise ValueError(f"直解{words}顯卡對處理器的相對差 {values[worst]!r} 超過登記尺 {name}＝{limit!r}：{frequency}；拒絕搜尋")
