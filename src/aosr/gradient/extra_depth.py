"""棉厚、空腔以外的可調參數（#1564：板厚、縫寬、縫距、孔徑、孔距）在第三階段搜尋裡的幾何小工具。

一面的 θ 是「棉厚、空腔（有的話）、其他參數」；板厚算進總深度，上限管「厚度＋空腔＋板厚」，加法照
「厚度＋空腔」先加、再依序加板厚（同 ``material_gradient.limit_total``），上限先扣掉不調的層（``fixed_depth_m``）。
這裡只放有其他參數的面才走的那幾支；舊家族（只有棉厚與空腔）一支都不走，判法逐位照舊。純函式，在 θ 的精度下算。

檔尾另放直解的折點選邊（#2208 C1，:func:`kink_step`）：同樣是「一面有好幾個深度變數時怎麼走」的純幾何，只有直解的下降會叫。
"""
from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Final, Literal, NamedTuple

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


def start_is_moved(design: SurfaceDesign, own: Sequence[float], ranged: bool) -> bool:
    """起跑樣板（``own`` 照 ``design.variables`` 的格序）要不要投影進可行域：先核它每一格都在這一族原本的盒界裡
    （收窄之前的，``SurfaceDesign.original_box``），再看是這一區有可調範圍（``ranged``，#1199）、還是棉厚被深度切到盒外（#2162）。
    樣板本來就超出這一族時不管上限、範圍怎麼寫都回 False，由盒界檢查拒收，不悄悄投影成合法的。"""
    low, high = design.original_box()
    return (all(first <= value <= last for value, first, last in zip(own, low, high, strict=True))
            and (ranged or own[0] > design.upper[0]))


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


# ---- 直解的折點：左右斜率照界面的淨位移選邊（#2208 C1） ----
#
# 直解的固定薄層網格裡，材料的面剛好落在切面上時，往外移與往內移的斜率不同，而規格品的厚度全在切面上。左右要看**這個界面**
# 實際往哪邊動，不看單一變數：厚度加 h、空腔減 h 時「厚度＋空腔」那個面沒動，幾何貢獻是 0；照變數各拆一邊會多算成 2h。
# 這一段只收數值（位置映射、各段斜率、直接偏導）：不建立顯卡物件、不讀帳本、不知道求解器是哪一支。

CUT_EDGE_ULPS: Final = 4  # 位置離切面幾個浮點間距以內算剛好在切面上（只收捨入，同 ``material_gradient.DEPTH_EDGE_ULPS``）
Side = Literal["left", "right", "still"]


class InterfaceSlopes(NamedTuple):
    """一個材料界面：位置 d(θ) ＝ ``offset_m`` ＋ Σ 係數 × θ[格號]（``mapping``），與目標對 d 的分段斜率。

    ``cuts_m`` 是這個界面會遇到的切面（由小到大），``slopes`` 比它多一格：第 k 格是第 k−1 刀與第 k 刀之間那一段的斜率，
    在目前的 θ 一次求值算出來（靈敏度跟往哪邊動無關）。位置剛好在一刀上時，左右斜率就是那一刀兩側的兩格。
    布這種過切面會跳的東西不是斜率，不放進來。"""

    name: str
    mapping: tuple[tuple[int, float], ...]
    cuts_m: tuple[float, ...]
    slopes: tuple[float, ...]
    offset_m: float = 0.0

    def position(self, theta: FloatVector) -> float:
        total = self.offset_m
        for index, scale in self.mapping:
            total += scale * float(theta[index])
        return total

    def change(self, old: FloatVector, new: FloatVector) -> float:
        """這個界面從 ``old`` 走到 ``new`` 的一階貢獻：照淨位移 Δd ＝ d(new) − d(old) 選邊，跨過幾刀就照實際走過的每一段各乘各的斜率。
        Δd 是 0 就是 0（只剩直接參數項）。"""
        start, stop = self.position(old), self.position(new)
        low, high = min(start, stop), max(start, stop)
        edges = (low, *(cut for cut in self.cuts_m if low < cut < high), high)
        total = sum(self.slopes[bisect.bisect_right(self.cuts_m, first)] * (last - first)
                    for first, last in itertools.pairwise(edges))
        return total if stop >= start else -total

    def touching(self, theta: FloatVector) -> int | None:
        """位置剛好在第幾刀上（浮點捨入的量級內）；不在任何一刀上是 None。"""
        here = self.position(theta)
        return next((index for index, cut in enumerate(self.cuts_m)
                     if abs(here - cut) <= CUT_EDGE_ULPS * np.spacing(max(abs(here), abs(cut)))), None)

    def sides(self, theta: FloatVector) -> tuple[float, float]:
        """目前位置的（左斜率, 右斜率）；不在切面上時兩個相同。"""
        cut = self.touching(theta)
        if cut is not None:
            return self.slopes[cut], self.slopes[cut + 1]
        slope = self.slopes[bisect.bisect_right(self.cuts_m, self.position(theta))]
        return slope, slope

    def landings(self, theta: FloatVector, shift: float) -> tuple[float, ...]:
        """可以停下來的折（左右斜率不同的刀）離目前多遠（帶正負號）：已在折上就有 0，再加往 ``shift`` 那邊走會跨過的第一個。"""
        cut, here = self.touching(theta), self.position(theta)
        bends = [index for index in range(len(self.cuts_m)) if self.slopes[index] != self.slopes[index + 1]]
        ahead = [self.cuts_m[index] - here for index in bends
                 if index != cut and 0.0 < (self.cuts_m[index] - here) * shift < shift * shift]
        return (*((0.0,) if cut in bends else ()), *((min(ahead, key=abs),) if ahead else ()))


def two_sided(name: str, mapping: tuple[tuple[int, float], ...], theta: FloatVector, left: float, right: float) -> InterfaceSlopes:
    """只有左右兩個單邊斜率、折就在目前位置的界面。"""
    placed = InterfaceSlopes(name, mapping, (), (0.0,))
    return placed._replace(cuts_m=(placed.position(theta),), slopes=(left, right))


class DepthSpan(NamedTuple):
    """一塊貼材的總深（``offset_m`` ＋ Σ θ[``cells``]）從目前這一點能連續走到哪裡：合計要留在 ``low_m``～``high_m``。

    這一段是求值那一刻的材料與切面決定的，出了這一段斜率就不算數（板材跨刀是跳階，太深的沒驗過）。上下限相同是整塊不准連續動總深；
    要換到別段只能整個換掉、拿真分數比。管的是合計，不是逐格：棉加厚、空腔減一樣多照走。"""

    name: str
    cells: tuple[int, ...]
    offset_m: float
    low_m: float
    high_m: float


class KinkedGradient(NamedTuple):
    """一次求值的偏導：``direct`` 是不經界面位置的直接參數項（逐格），``interfaces`` 是每個界面的左右斜率與位置映射。
    這條斜率管到哪裡也一起交：``spans`` 是每塊貼材的總深走得到的範圍，``pinned`` 是現在不准連續動的格；下降的每一次試走都要守
    （:func:`depth_ranges`）。"""

    direct: FloatVector
    interfaces: tuple[InterfaceSlopes, ...] = ()
    spans: tuple[DepthSpan, ...] = ()
    pinned: tuple[int, ...] = ()

    def finite(self) -> bool:
        return bool(np.all(np.isfinite(self.direct))) and all(
            math.isfinite(slope) for item in self.interfaces for slope in item.slopes)

    def predicted(self, old: FloatVector, new: FloatVector) -> float:
        """從 ``old`` 真的走到 ``new`` 的預測變化：直接參數項乘位移，加每個界面照淨位移選邊的貢獻。規格跳點也用這一支。"""
        return float(self.direct @ (new - old)) + sum(item.change(old, new) for item in self.interfaces)


def checked_kinks(gradient: KinkedGradient, size: int) -> KinkedGradient:
    """形狀核對：直接偏導一格一個、界面不重名、格號（含釘住的那幾格）在 θ 內不重複、切面由小到大、斜率比切面多一格。
    非有限的斜率不在這裡拒收（算不可估）。"""
    if np.shape(gradient.direct) != (size,):
        raise ValueError(f"直接偏導要是一維、長度 {size}，收到形狀 {np.shape(gradient.direct)}")
    if len(set(gradient.pinned)) != len(gradient.pinned) or any(not 0 <= index < size for index in gradient.pinned):
        raise ValueError(f"不准連續動的格要不重複、在 θ 長度 {size} 內：{gradient.pinned}")
    names = [item.name for item in gradient.interfaces]
    if len(set(names)) != len(names):
        raise ValueError(f"界面重名：{names}")
    for item in gradient.interfaces:
        indices = [index for index, _ in item.mapping]
        if len(set(indices)) != len(indices) or any(not 0 <= index < size for index in indices):
            raise ValueError(f"界面 {item.name} 的格號要不重複、在 θ 長度 {size} 內：{indices}")
        if not all(math.isfinite(value) for value in (item.offset_m, *item.cuts_m, *(scale for _, scale in item.mapping))):
            raise ValueError(f"界面 {item.name} 的位置映射與切面要有限")
        if any(first >= last for first, last in itertools.pairwise(item.cuts_m)) or len(item.slopes) != len(item.cuts_m) + 1:
            raise ValueError(f"界面 {item.name} 的切面要由小到大、斜率要比切面多一格：{len(item.cuts_m)} 刀、{len(item.slopes)} 格")
    for span in gradient.spans:
        if not span.cells or len(set(span.cells)) != len(span.cells) or any(not 0 <= index < size for index in span.cells):
            raise ValueError(f"{span.name} 的總深範圍要指到 θ 長度 {size} 內、不重複的格：{span.cells}")
        if not all(math.isfinite(value) for value in (span.offset_m, span.low_m, span.high_m)) or span.low_m > span.high_m:
            raise ValueError(f"{span.name} 的總深範圍要是有限數、由小到大：{span.low_m}～{span.high_m}")
    return gradient


# ---- 總深走得到的範圍 ----

_FAR_M: Final = 1e3  # 試走的落點離盒子這麼遠就當成這麼遠：再遠都投到同一個角附近，只避免溢位


def depth_ranges(gradient: KinkedGradient, theta: FloatVector, tied: Sequence[tuple[int, int]]) -> tuple[NDArray[np.bool_], tuple[DepthSpan, ...]]:
    """從 ``theta`` 試走之前：（哪幾格這一次不准動, 哪幾組的合計 Σ θ 只准在哪裡）。綁定的兩片一起走：一格不准動另一格也不准，
    範圍取兩片都收得下的那一段。目前這一點一定收得下（切面上的浮點尾數不算出界）。"""
    held = np.zeros(theta.size, dtype=bool)
    held[[*gradient.pinned, *(index for span in gradient.spans if span.low_m == span.high_m for index in span.cells)]] = True
    partner = {first: second for pair in tied for first, second in (pair, pair[::-1])}
    for first, second in partner.items():
        held[second] |= held[first]
    ranges: dict[tuple[int, ...], tuple[float, float]] = {}
    for span in gradient.spans:
        here = math.fsum(float(theta[index]) for index in span.cells)
        low, high = min(span.low_m - span.offset_m, here), max(span.high_m - span.offset_m, here)
        for cells in dict.fromkeys((span.cells, tuple(partner.get(index, index) for index in span.cells))):
            least, most = ranges.get(cells, (-math.inf, math.inf))
            ranges[cells] = max(least, low), min(most, high)
    return held, tuple(DepthSpan(str(cells), cells, 0.0, low, high) for cells, (low, high) in ranges.items() if not held[list(cells)].all())


def within_span(moved: FloatVector, point: FloatVector, lower: FloatVector, upper: FloatVector, span: DepthSpan) -> FloatVector:
    """``point`` 是 ``moved`` 投回盒界與總深上限之後的點；它的合計出了 ``span`` 就換成盒界內、合計剛好在那一端、離 ``moved``
    最近的點。最近點是每一格減同一個位移再收進盒界，合計隨位移只減不增、是折線，照折點內插就是答案。"""
    cells = list(span.cells)
    total = span.offset_m + float(np.sum(point[cells]))
    if span.low_m <= total <= span.high_m:
        return point
    target = (span.high_m if total > span.high_m else span.low_m) - span.offset_m
    low, high = lower[cells], upper[cells]
    values = np.clip(np.nan_to_num(moved[cells]), low - _FAR_M, high + _FAR_M)
    bends = np.sort(np.concatenate((values - low, values - high)))
    totals = np.asarray([float(np.sum(np.clip(values - bend, low, high))) for bend in bends])
    result = point.copy()
    result[cells] = np.clip(values - np.interp(target, totals[::-1], bends[::-1]), low, high)
    return result


class InterfaceMove(NamedTuple):
    """一個界面在一次試探裡的淨位移（公尺）、取哪一邊、貢獻多少。"""

    name: str
    shift_m: float
    side: Side
    change: float


class KinkStep(NamedTuple):
    """一次試探：投影、綁定之後的 θ、預測變化、每個界面實際怎麼動、沒有會變好的方向而凍住的格。"""

    theta: FloatVector
    predicted: float
    moves: tuple[InterfaceMove, ...]
    frozen: tuple[int, ...]


def kink_step(theta: FloatVector, gradient: KinkedGradient, trial: float, project: Callable[[FloatVector], FloatVector], *,
              free: NDArray[np.bool_], links: Sequence[Sequence[int]] = (), tied: Sequence[tuple[int, int]] = ()) -> KinkStep:
    """一個步長 ``trial`` 的試探點。每次縮步都重叫這一支，所以投影、綁定與選邊每次都重來。

    不共用界面、總深度限制（``links``）與綁定（``tied``）的格彼此獨立，一組一組選：這一組每個可行方向（:func:`_directions`）先試走、
    投影、綁定，再用投影後的實際位移算預測變化（:meth:`KinkedGradient.predicted`），取降得最多的那一個（一樣多取排在前面的，左在右前）；
    沒有一個會降，這一組就凍在原地。``free`` 是上下界不相等的格，``project`` 是投回可行域的那一支。"""
    moved = theta.copy()
    direct = _tied_mean(np.asarray(gradient.direct, dtype=np.float64), tied)
    for block in _blocks(theta.size, [*links, *([index for index, _ in item.mapping] for item in gradient.interfaces), *tied]):
        inside = set(block)
        own = KinkedGradient(gradient.direct, tuple(item for item in gradient.interfaces if inside & {index for index, _ in item.mapping}))
        only = np.zeros(theta.size, dtype=bool)
        only[block] = True
        local = own._replace(direct=np.where(only, gradient.direct, 0.0))
        best = 0.0
        for shift in _directions(theta, own, np.where(only & free, direct, 0.0), trial, free, tied):
            point = theta + shift
            for first, second in tied:
                point[second] = point[first]
            candidate = np.where(only, project(point), theta)
            predicted = local.predicted(theta, candidate)
            if predicted < best:
                best = predicted
                moved[block] = candidate[block]
    moves = []
    for item in gradient.interfaces:
        shift_m = item.position(moved) - item.position(theta)
        side: Side = "right" if shift_m > 0.0 else "left" if shift_m < 0.0 else "still"
        moves.append(InterfaceMove(item.name, shift_m, side, item.change(theta, moved)))
    frozen = tuple(int(index) for index in np.flatnonzero(free & (moved == theta)))
    return KinkStep(moved, gradient.predicted(theta, moved), tuple(moves), frozen)


def _directions(theta: FloatVector, own: KinkedGradient, direct: NDArray[np.float64], trial: float, free: NDArray[np.bool_],
                tied: Sequence[tuple[int, int]]) -> Iterator[NDArray[np.float64]]:
    """這一組可以試的位移（還沒投影）：每個界面取左或取右的負梯度，以及讓碰得到折的界面剛好停在折上、其餘照走的那幾個。

    停在折上是必要的：折兩側都變差（谷底）時，左右兩個方向都不會降，但沿著折走（厚度加多少、空腔就減多少）還可能會降。
    同一種映射的界面（綁定的兩片）一定同方向動，合成一組選邊。"""
    groups: dict[tuple[float, ...], list[InterfaceSlopes]] = {}
    for item in own.interfaces:
        row = np.zeros(theta.size)
        for index, scale in item.mapping:
            row[index] = scale
        row = np.where(free, _tied_mean(row, tied), 0.0)
        if row.any():
            groups.setdefault(tuple(row.tolist()), []).append(item)
    rows = [np.asarray(key) for key in groups]
    options = []
    for members in groups.values():
        left, right = (sum(item.sides(theta)[side] for item in members) for side in (0, 1))
        options.append((left,) if left == right else (left, right))
    for slopes in itertools.product(*options):
        shift = -trial * (direct + sum((slope * row for slope, row in zip(slopes, rows, strict=True)), np.zeros(theta.size)))
        yield shift
        stops = [(None, *sorted({gap for item in members for gap in item.landings(theta, float(row @ shift))}))
                 for row, members in zip(rows, groups.values(), strict=True)]
        for chosen in itertools.product(*stops):
            held = [(row, gap) for row, gap in zip(rows, chosen, strict=True) if gap is not None]
            if held:
                stack, gaps = np.asarray([row for row, _ in held]), np.asarray([gap for _, gap in held])
                yield shift - stack.T @ (np.linalg.pinv(stack @ stack.T) @ (stack @ shift - gaps))


def _tied_mean(values: NDArray[np.float64], tied: Sequence[tuple[int, int]]) -> NDArray[np.float64]:
    """成對兩格換成兩格的平均（同 ``material_gradient.tied_evaluator``：投到「兩格相等」的子空間，不是相加）。"""
    result = values.copy()
    for first, second in tied:
        result[first] = result[second] = values[first] / 2.0 + values[second] / 2.0
    return result


def _blocks(size: int, links: Sequence[Sequence[int]]) -> list[list[int]]:
    """把互相牽連的格併成一組；沒有牽連的一格自己一組。照最小格號排。"""
    label = list(range(size))
    for link in links:
        found = {label[index] for index in link}
        label = [min(found) if item in found else item for item in label]
    return [[index for index in range(size) if label[index] == name] for name in sorted(set(label))]
