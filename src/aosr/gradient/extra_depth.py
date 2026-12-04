"""棉厚、空腔以外的可調參數（#1564：板厚、縫寬、縫距、孔徑、孔距）在第三階段搜尋裡的幾何小工具。

一面的 θ 是「棉厚、空腔（有的話）、其他參數」；板厚算進總深度，上限管「厚度＋空腔＋板厚」，加法照
「厚度＋空腔」先加、再依序加板厚（同 ``material_gradient.limit_total``），上限先扣掉不調的層（``fixed_depth_m``）。
這裡只放有其他參數的面才走的那幾支；舊家族（只有棉厚與空腔）一支都不走，判法逐位照舊。純函式，在 θ 的精度下算。
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from aosr.config.material_gradient import MaterialGradientSettings, exceeds_depth_cap, is_fixed_target, room_under_fixed, stack_total
from aosr.gradient.surface_design import SurfaceDesign

FloatVector = NDArray[np.floating]


def layered(design: SurfaceDesign) -> bool:
    """這一面有棉與空腔以外的東西要算（其他可調參數或不調的層佔深度）；沒有就走舊判法、逐位照舊。"""
    return bool(design.extras or design.fixed_depth_m)


def design_top(design: SurfaceDesign, dtype: type[np.floating]) -> np.floating:
    """一面「厚度＋空腔＋板厚」的上限（θ 的精度）：總深度上限扣掉不調的層（同 ``depth_limits``）。
    只拿來產生數值（切空腔、投影），照嚴格比；收不收用 :func:`stack_exceeds_cap` 對原上限判（#1468 審查 M1）。"""
    assert design.max_total_depth_m is not None
    return dtype(room_under_fixed(design.max_total_depth_m, design.fixed_depth_m))


def extra_start(design: SurfaceDesign, offset: int) -> int:
    """這一面其他參數在 θ 裡從第幾格起（``offset`` 是這一面第一格）。"""
    return offset + len(design.variables) - len(design.extras)


def depth_extras(values: FloatVector, design: SurfaceDesign, offset: int) -> list[np.floating]:
    """這一面算進總深度的其他參數（板厚）的值，照 ``depth_limits`` 的順序。"""
    first = extra_start(design, offset)
    return [values[first + index] for index, extra in enumerate(design.extras) if extra.depth]


def extras_total(thickness: np.floating, cavity: np.floating, extras: Sequence[np.floating]) -> np.floating:
    """「厚度＋空腔」先加、再依序加板厚（同 ``limit_total`` 的加法順序）。"""
    total = thickness + cavity
    for value in extras:
        total = total + value
    return total


def stack_exceeds_cap(total: np.floating, fixed: float, cap: float) -> bool:
    """收不收（#1468 審查 M1）：「厚度＋空腔＋板厚」（θ 的精度、照 ``limit_total`` 的加法已加好）最後加上不調的層
    （:func:`~aosr.config.material_gradient.stack_total` 的加法順序），交
    :func:`~aosr.config.material_gradient.exceeds_depth_cap` 對原上限 ``cap`` 比。不拿扣掉不調的層的頂比：
    頂只產生數值、照嚴格算，拿它判收不收會跟材料庫、家族設定差幾格浮點。沒有不調的層就是拿總和直接對 ``cap`` 比。"""
    return exceeds_depth_cap(stack_total(float(total), 0.0, (), fixed), cap)


def fits_with_extras(top: np.floating, thickness: np.floating, cavity_low: np.floating, extras: Sequence[np.floating],
                     fixed: float = 0.0, cap: float | None = None) -> bool:
    """「厚度＋空腔下界＋板厚」放得進：照 :func:`stack_exceeds_cap` 判（加上不調的層 ``fixed`` 對原上限 ``cap`` 照共用比法比，
    剛好等於上限多出的那一格浮點尾數照收，#1468）。沒有不調的層時 ``cap`` 可以不給，就是 ``top``；有不調的層一定要給
    （``top`` 已扣掉不調的層，只產生數值）。"""
    if fixed and cap is None:
        raise ValueError("有不調的層時要給原上限：扣掉不調的層的頂只產生數值，不拿來判收不收")
    return not stack_exceeds_cap(extras_total(thickness, cavity_low, extras), fixed, float(top) if cap is None else cap)


def reachable_thickness(top: np.floating, low: float, high: float, cavity_low: np.floating, extras: Sequence[np.floating],
                        legal: Sequence[float], fixed: float = 0.0, cap: float | None = None) -> float:
    """棉厚在 ``[low, high]`` 裡搜尋求得到值的最厚那一點（雙精度；逐塊審主線第三步高 3b-01）：連續下降的投影照嚴格比
    （「厚度＋空腔下界＋板厚」≤ ``top``，同 ``project_to_limits``）走到的最厚，與取規格落得到的最厚合法厚度
    （:func:`fits_with_extras`，共用比法），取大。替身的訓練盒界與涵蓋說明共用這一把，替身才涵蓋搜尋求值的每一點；
    只取合法厚度時，上限落在兩格之間（5／7.5／10 cm、上限 8 cm），搜尋走到 8 cm、替身只訓練到 7.5 cm。
    最薄也放不下就是 ``low``（搜尋把它留在下界）。"""
    def within(value: np.floating) -> bool:
        return bool(extras_total(value, cavity_low, extras) <= top)

    good, bad = np.float64(low), np.float64(high)
    if within(bad):
        good = bad
    elif within(good):
        while good < (middle := good + (bad - good) / 2) < bad:
            if within(middle):
                good = middle
            else:
                bad = middle
    snapped = [value for value in legal if low <= value <= high
               and fits_with_extras(top, np.float64(value), cavity_low, extras, fixed, cap)]
    return float(max([float(good), *snapped]))


def cavity_with_extras(top: np.floating, thickness: np.floating, cavity: np.floating, cavity_low: np.floating,
                       extras: Sequence[np.floating]) -> np.floating:
    """空腔切到「上限減厚度減板厚」（同 ``_depth_room`` 只往下修、不往上補），不低於下界
    （呼叫端已用 :func:`fits_with_extras` 判過下界放得下）。相減的值照 ``limit_total`` 的加法放不下時，在「下界～它」之間
    二分到相鄰的兩個浮點數、取放得下的那個：
    塞滿上限時相減只剩捨入殘渣，一個捨入一個捨入往下退要走天文數字那麼多步。
    這裡是切出數值（同 ``fitted_cavity`` 的 ``_depth_room``）：切法照舊嚴格比，切出來的一定也被共用比法收；
    下界本身只多一格尾數（呼叫端照共用比法判過放得下）時就放在下界（#1468）。"""
    room = top - thickness
    for value in extras:
        room = room - value
    chosen = min(cavity, max(room, cavity_low))
    if chosen <= cavity_low or extras_total(thickness, chosen, extras) <= top:
        return chosen
    fits, over = cavity_low, chosen
    while fits < (middle := fits + (over - fits) / 2) < over:
        if extras_total(thickness, middle, extras) <= top:
            fits = middle
        else:
            over = middle
    return fits


def split_extras(names: Sequence[str], theta: Sequence[float], surface_id: str, settings: MaterialGradientSettings | None,
                 preset_id: str | None) -> tuple[list[float], dict[str, float] | None]:
    """結果檔一面（``<面代號>.<樣板變數名>`` 那幾格）切成棉厚、空腔那幾個值與其他參數（樣板變數名 → 公尺；沒有是 None）。
    其他參數接在最後，幾格照 ``settings`` 裡那個家族列的；沒給 ``settings``、不貼或整塊換成固定材料的面當沒有。"""
    pairs = [(name.split(".", 1)[1], value) for name, value in zip(names, theta, strict=True) if name.split(".", 1)[0] == surface_id]
    family = None if settings is None or preset_id is None or is_fixed_target(preset_id) else settings.family_of(preset_id)
    count = 0 if family is None else len(family.extra)
    cut = len(pairs) - count
    return [value for _, value in pairs[:cut]], (dict(pairs[cut:]) if count else None)


def nearest_choice(value: np.floating, choices: Sequence[float], dtype: type[np.floating]) -> np.floating:
    """最近的規格（一樣近取較小）。"""
    legal = [dtype(item) for item in choices]
    return legal[min(range(len(legal)), key=lambda index: (abs(legal[index] - value), index))]


def floor_choice(value: np.floating, choices: Sequence[float], dtype: type[np.floating]) -> np.floating:
    """不大於 ``value`` 的最大規格（沒有就最小那個）。"""
    legal = [dtype(item) for item in choices]
    below = [item for item in legal if item <= value]
    return below[-1] if below else legal[0]


def project_sum(values: FloatVector, low: FloatVector, high: FloatVector, indices: Sequence[int], top: np.floating,
                total: Callable[[FloatVector], np.floating], start: FloatVector,
                exceeds: Callable[[np.floating], bool]) -> FloatVector:
    """盒界 ∩「``indices`` 那幾格加起來（``total``）≤ ``top``」的精確最近點；``start`` 是已夾進盒界、超過上限的點。

    最近點是 x(λ) ＝ clip(y − λ, 下界, 上界)（每一格同一個 λ ≥ 0，KKT 條件），加總隨 λ 單調不增：二分 λ 到浮點不能再分
    （兩輪，見下），取可行那一側，最後在 θ 的精度下再核一次加法，捨入多出來的那一格從最大的那一格往下退。最淺排法（每格都在下界）
    都超過上限就拒收（「超過」由呼叫端的 ``exceeds`` 判：把不調的層加回去對原上限照共用比法比，#1468 審查 M1）；最淺排法照
    ``top`` 嚴格比超過、照 ``exceeds`` 收時它就是可行域裡唯一的點，回它（同 ``project_to_limits`` 舊家族那一支）。
    回一份新的向量（只改 ``indices`` 那幾格）。"""
    dtype = values.dtype.type
    floor = start.copy()
    floor[list(indices)] = low[list(indices)]
    if exceeds(total(floor)):
        raise ValueError(f"總深度上限 {top} 跟第 {list(indices)} 格的盒界沒有交集")
    if total(floor) > top:
        return floor
    target = np.asarray(values[list(indices)], dtype=np.float64)
    bottom, ceiling = np.asarray(low[list(indices)], dtype=np.float64), np.asarray(high[list(indices)], dtype=np.float64)

    def at(step: float) -> FloatVector:
        point = start.copy()
        point[list(indices)] = np.clip(target - step, bottom, ceiling).astype(values.dtype)
        return point

    small, large = 0.0, float(np.max(target - bottom))
    for _ in range(2):  # 第二輪把目標先減掉第一輪的 λ 下界，λ 剩一點點、二分得到更細（點推得很遠時第一輪只準到 λ 的捨入）
        while small < (middle := (small + large) / 2.0) < large:
            if total(at(middle)) <= top:
                large = middle
            else:
                small = middle
        target, small, large = target - small, 0.0, large - small
    best = at(large)
    while total(best) > top:
        movable = [index for index in indices if best[index] > low[index]]
        index = max(movable, key=lambda item: best[item])
        best[index] = max(np.nextafter(best[index], dtype(-np.inf)), low[index])
    return best


def cone_projection_any(direction: NDArray[np.float64], normals: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """把方向投到「每條作用中限制的法向 · 方向 ≤ 0」的錐上，任意維（有板厚的面不只兩格）：試每一組作用中的法向
    （含空的），投到它們的零空間，取可行而且最近的那一個。法向最多幾條（每格上下界加斜邊），組數有限。"""
    if all(float(normal @ direction) <= 0.0 for normal in normals):
        return direction
    best, best_distance = np.zeros_like(direction), float(direction @ direction)
    for size in range(1, len(normals) + 1):
        for chosen in itertools.combinations(range(len(normals)), size):
            stack = np.asarray([normals[index] for index in chosen])
            point = direction - stack.T @ (np.linalg.pinv(stack @ stack.T) @ (stack @ direction))
            distance = float((direction - point) @ (direction - point))
            if distance < best_distance and all(float(normal @ point) <= 1e-12 * max(1.0, float(np.linalg.norm(direction)))
                                                for normal in normals):
                best, best_distance = point, distance
    return best
