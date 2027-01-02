"""鞋盒反射評估的時間窗補算，僅供診斷，絕不回填主報表總量。

停止依據是鞋盒的幾何性質：每一軸最近鏡像距離隨該軸撞牆次數不減；任一軸少撞
一次會得到更低階且不更遠的鏡像。因此第 K′+1 階最早路徑已在窗外，所有更高階
也在窗外。非長方形房（票 #465、#1403）用另一條對任何凸房間殼都成立的性質：路徑總長
不小於接收點到它每一個中間鏡像源的距離；切角、斜牆之間真的光線走不出來的序列另用光束窗剪掉（#2020）（兩條的證明都寫在 :func:`~aosr.physics.shell_paths.shell_window_paths`）。

「相對直達」一律是 ``path.delay_s - direct.delay_s``，兩者都取自同一次
``room_paths.image_source_paths`` 的結果；直達是 ``order == 0`` 的那一條。

補到支援上限（``SUPPORTED_MAX_ORDER``）時第 K′+1 階算不了；同一條性質說更高階不會比第 K′ 階
更早到，所以拿第 K′ 階最早那一條當「沒算的路徑最早可能多早到」的下界：它已在窗外就照樣證明完整
（主報表一開始就是上限那一階時會碰到），不在窗外才是證明不了。

有家具時，牆面證明只看鏡像幾何；補算列把家具擋的逐頻減弱（不刪）、不收家具列。
牆面有窗外證明才標家具近似；家具參與的混合反射尚未納入。

數值驗證範圍分組合（票 #1468，見 :func:`numerically_guarded_order`）：全向聲源、沒有家具的長方體，
牆面是整面固定阻抗、分區、構造牆的任意組合，補算列到第 ``SHOEBOX_WINDOW_GUARDED_ORDER_K`` 階都有考卷逐位守
（``tests/engine/test_reflection_window_high_order.py``、``test_reflection_window_surfaces.py``）；
解析指向性、有家具、非長方形房間沒有逐條考卷，照舊只到 ``room_paths.NUMERICALLY_GUARDED_ORDER_K``（第 3 階）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.furniture_paths import direct_path_blockers
from aosr.physics.furniture_scene import furniture_lane_inputs
from aosr.physics.report_io import PathRow, ReportInput, scene_fingerprint, solver_inputs
from aosr.physics.report_path_table import build_path_table
from aosr.physics.room_paths import (
    NUMERICALLY_GUARDED_ORDER_K,
    SUPPORTED_MAX_ORDER,
    SUPPORTED_MIN_ORDER,
    image_source_paths,
)
from aosr.geometry.report_source import SourceModelKind

if TYPE_CHECKING:
    from aosr.physics.plan_report_paths import PlanImpedance

# 長方體補算列的數值驗證範圍（#1468）：第 4～8 階逐條對獨立重算逐位相同，考卷見模組說明；
# 守到支援上限。只給守到的組合用（numerically_guarded_order）；主報表 K 不用這一格。
SHOEBOX_WINDOW_GUARDED_ORDER_K: Final[int] = 8


def numerically_guarded_order(*, plan_room: bool, source_model_kind: SourceModelKind, furnished: bool) -> int:
    """補算列守到第幾階：全向、沒有家具的長方體守到 SHOEBOX_WINDOW_GUARDED_ORDER_K，其他組合照舊第 3 階。

    牆面材料不分：整面固定阻抗、分區、構造牆的路徑組裝都有考卷（構造的隨角阻抗本身另由 TMM 凍結答案守）。
    解析指向性與家具遮擋第 4 階以上沒有逐條考卷（#1468 留待）。執行時才讀模組常數，診斷副本可換回主線範圍。
    """
    if plan_room or furnished or source_model_kind is not SourceModelKind.OMNIDIRECTIONAL:
        return NUMERICALLY_GUARDED_ORDER_K
    return SHOEBOX_WINDOW_GUARDED_ORDER_K


class ReflectionWindow(BaseModel):
    """與報表場景綁定的額外反射路徑及其覆蓋、數值驗證狀態。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    scene_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_model_kind: SourceModelKind
    source_m: Point
    receiver_m: Point
    report_order_k: int = Field(ge=SUPPORTED_MIN_ORDER, le=SUPPORTED_MAX_ORDER)
    window_s: float = Field(gt=0.0)
    direct_delay_s: float = Field(ge=0.0)
    computed_order_k: int = Field(ge=SUPPORTED_MIN_ORDER, le=SUPPORTED_MAX_ORDER)
    coverage: Literal["complete", "approximate", "not_provable"]
    furniture_ids: tuple[str, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    validation: Literal["validated", "unvalidated"]
    # 非長方形房間（平面描出的房間殼）建的窗記 True，模型才查得出守數範圍；長方體不輸出這一格，原文照舊（#1468）。
    plan_room: bool = Field(default=False, exclude_if=lambda value: not value)
    # 沒算的路徑最早可能多早到（相對直達）：一般是第 computed+1 階最早那一條；補到上限時是
    # 第 computed 階最早那一條當下界（只有主報表一開始就在上限才會有值，見模組說明）。
    next_uncomputed_earliest_relative_s: float | None = Field(ge=0.0)
    frequencies_hz: tuple[float, ...] = Field(min_length=1)
    scattering_coefficient: tuple[float, ...]
    rows: tuple[PathRow, ...]

    @field_validator("source_m", "receiver_m")
    @classmethod
    def _point_is_finite(cls, value: Point) -> Point:
        """直接傳進來的 ``Point`` 物件 pydantic 不會再逐格檢查（只有從字典建才會），所以這裡自己擋非有限座標。"""
        if not all(math.isfinite(coordinate) for coordinate in value.as_tuple()):
            raise ValueError("座標必須是有限數")
        return value

    @model_validator(mode="after")
    def _furniture_matches_coverage(self) -> Self:
        """近似必須有家具，完整必須沒家具；牆面無法證明時兩者都可。"""
        ids = self.furniture_ids
        if ids is not None and (not ids or tuple(sorted(set(ids))) != ids or any(not value.strip() for value in ids)):
            raise ValueError("家具代號清單必須非空、唯一且按代號排序")
        if self.coverage == "approximate" and self.furniture_ids is None:
            raise ValueError("近似窗必須帶家具代號")
        if self.coverage == "complete" and self.furniture_ids is not None:
            raise ValueError("完整窗不准帶家具代號")
        return self

    @model_validator(mode="after")
    def _consistent_window(self) -> Self:
        """狀態、階數、截窗列與逐頻軸須互相一致。"""
        if self.computed_order_k < self.report_order_k:
            raise ValueError("computed_order_k 不可小於 report_order_k")
        next_delay = self.next_uncomputed_earliest_relative_s
        if next_delay is None and self.computed_order_k != SUPPORTED_MAX_ORDER:
            raise ValueError("next_uncomputed_earliest_relative_s 只有補到支援上限才可以沒有")
        if (
            next_delay is not None
            and self.computed_order_k == SUPPORTED_MAX_ORDER
            and self.report_order_k != SUPPORTED_MAX_ORDER
        ):
            # 從較低的 K 一路補到上限，表示上限那一階最早那一條已在窗內，下界不可能在窗外
            raise ValueError("補到支援上限的下界只給主報表一開始就在上限的情況")
        complete = next_delay is not None and next_delay > self.window_s
        if (self.coverage in ("complete", "approximate")) != complete:
            raise ValueError("coverage 與未算路徑的窗外證明不符")
        if self.coverage == "not_provable" and (
            self.computed_order_k != SUPPORTED_MAX_ORDER or next_delay is not None
        ):
            raise ValueError("not_provable 必須補到支援上限、而且沒有下一階的證明")
        # 第 3 階以內一定已驗證；標已驗證時，必須在這個組合（房型、聲源模型、有沒有家具）的守數範圍內（#1468）。
        if self.computed_order_k <= NUMERICALLY_GUARDED_ORDER_K and self.validation != "validated":
            raise ValueError("validation 與補算階數的數值驗證範圍不符")
        guarded = numerically_guarded_order(plan_room=self.plan_room, source_model_kind=self.source_model_kind,
                                            furnished=self.furniture_ids is not None)
        if self.validation == "validated" and self.computed_order_k > guarded:
            raise ValueError("validation 與補算階數的數值驗證範圍不符：這個組合只守到第 "
                             f"{guarded} 階，補到第 {self.computed_order_k} 階不能標已驗證")
        if self.frequencies_hz[0] <= 0.0 or any(
            left >= right
            for left, right in zip(self.frequencies_hz, self.frequencies_hz[1:])
        ):
            raise ValueError("frequencies_hz 必須是遞增正頻率")
        if len(self.scattering_coefficient) != len(self.frequencies_hz) or any(
            not 0.0 <= value <= 1.0 for value in self.scattering_coefficient
        ):
            raise ValueError("scattering_coefficient 與頻率軸或合法範圍不符")
        for row in self.rows:
            if row.wall_sequence == ("furniture",) or row.furniture_id is not None:
                raise ValueError("時間窗補算 rows 只收牆面列")
            if (row.departure_off_axis_deg is None) != (
                self.source_model_kind == SourceModelKind.OMNIDIRECTIONAL
            ):
                raise ValueError("rows 的 departure_off_axis_deg 與 source_model_kind 不符")
            if not self.report_order_k < row.order <= self.computed_order_k:
                raise ValueError("rows 的階數不在補算範圍")
            if row.delay_s - self.direct_delay_s > self.window_s:
                raise ValueError("rows 有路徑超過時間窗")
            if len(row.relative_direct_energy) != len(self.frequencies_hz):
                raise ValueError("rows 的逐頻長度與 frequencies_hz 不同")
        return self


def _coverage_from_geometry(
    inputs: ReportInput, window_s: float,
) -> tuple[int, float, float | None]:
    """逐階檢查牆面鏡像全集，不傳家具（家具只減弱、不改到達時間）。

    單調性只對沒過濾的全集成立：倖存高階路徑的低階同伴可能被家具擋住，
    因此不能用過濾後的最早到達作窗外證明。
    """
    computed = inputs.reflection_order_k
    while True:
        next_order = computed + 1
        paths = image_source_paths(
            inputs.room_m, inputs.source_m, inputs.receiver_m,
            inputs.sound_speed_m_s,
            max_order=min(next_order, SUPPORTED_MAX_ORDER), materials=None,
        )
        direct_delay = next(path.delay_s for path in paths if path.order == 0)
        if next_order > SUPPORTED_MAX_ORDER:
            # 第 K′+1 階算不了：拿第 K′ 階最早那一條當下界（見模組說明）
            bound = min(path.delay_s for path in paths if path.order == computed) - direct_delay
            return computed, direct_delay, bound if bound > window_s else None
        first = min(path.delay_s for path in paths if path.order == next_order)
        relative = first - direct_delay
        if relative > window_s:
            return computed, direct_delay, relative
        computed = next_order


def build_reflection_window(
    inputs: ReportInput, *, frequencies_hz: tuple[float, ...],
    scattering_coefficient: tuple[float, ...], window_s: float, contact_rel: float | None = None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial], plan_impedance: PlanImpedance | None = None,
) -> ReflectionWindow:
    """補算至未算路徑全在窗外；逐頻能量直接沿用路徑表同一支程式。
    ``plan_impedance`` 是非長方形房間已經算好的阻抗表（同一份方案的每一對共用），沒給就在這裡算。"""
    solved = solver_inputs(inputs)
    if inputs.plan is not None:
        return _plan_window(inputs, frequencies_hz=frequencies_hz, scattering_coefficient=scattering_coefficient,
                            window_s=window_s, materials_by_wall=materials_by_wall, contact_rel=contact_rel,
                            plan_impedance=plan_impedance)
    furniture = furniture_lane_inputs(inputs.furniture,
        (solved.room.Lx, solved.room.Ly, solved.room.Lz), frequencies_hz,
        solved.density_kg_m3 * solved.sound_speed_m_s, contact_rel=contact_rel)
    furniture_ids = None if inputs.furniture is None else tuple(item.furniture_id for item in inputs.furniture)
    computed, direct_delay, next_delay = _coverage_from_geometry(inputs, window_s)
    rows: tuple[PathRow, ...] = ()
    if computed > inputs.reflection_order_k:
        table = build_path_table(
            room=solved.room, source=solved.source, receiver=solved.receiver,
            sound_speed_m_s=solved.sound_speed_m_s,
            rho_c_pa_s_per_m=solved.density_kg_m3 * solved.sound_speed_m_s,
            density_kg_m3=solved.density_kg_m3,
            materials_by_wall=materials_by_wall if solved.surface_zones_by_wall is None else {},
            surface_zones_by_wall=solved.surface_zones_by_wall,
            frequencies_hz=frequencies_hz,
            scattering_coefficient=scattering_coefficient,
            reflection_order_k=computed,
            source_model=solved.source_model,
            furniture=furniture, furniture_rows=False,
        )
        rows = tuple(
            PathRow.model_validate(asdict(row)) for row in table.rows
            if inputs.reflection_order_k < row.order <= computed
            and row.delay_s - direct_delay <= window_s
        )
    elif furniture is not None:
        blockers = direct_path_blockers(
            {"source": solved.source.as_tuple()}, {"receiver": solved.receiver.as_tuple()},
            furniture.furniture, margin_m=furniture.margin_m)[("source", "receiver")]
        if blockers:
            raise ValueError(f"直達路徑被家具 {'、'.join(blockers)} 擋住，不符合擺位要求")
    return ReflectionWindow(
        scene_fingerprint=scene_fingerprint(inputs),
        source_model_kind=solved.source_model.kind,
        source_m=inputs.source_m, receiver_m=inputs.receiver_m,
        report_order_k=inputs.reflection_order_k, window_s=window_s,
        direct_delay_s=direct_delay, computed_order_k=computed,
        coverage=("not_provable" if next_delay is None else "approximate" if furniture is not None else "complete"),
        furniture_ids=furniture_ids,
        validation=("validated" if computed <= numerically_guarded_order(
            plan_room=False, source_model_kind=solved.source_model.kind, furnished=furniture_ids is not None,
        ) else "unvalidated"),
        next_uncomputed_earliest_relative_s=next_delay,
        frequencies_hz=frequencies_hz,
        scattering_coefficient=scattering_coefficient, rows=rows,
    )


def _plan_window(inputs: ReportInput, *, frequencies_hz: tuple[float, ...], scattering_coefficient: tuple[float, ...],
                 window_s: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                 contact_rel: float | None, plan_impedance: PlanImpedance | None) -> ReflectionWindow:
    """非長方形房間（#1403）：窗外證明改用凸房間殼的鏡像距離下界加光束窗（:func:`~aosr.physics.shell_paths.shell_window_paths`），
    補算列與能量照房間殼的路徑表；有家具時跟長方體那一路一樣只減弱牆面列、coverage 寫 approximate。"""
    from aosr.physics.plan_report_paths import plan_window_rows

    assert inputs.plan is not None
    solved = solver_inputs(inputs)
    furniture = furniture_lane_inputs(inputs.furniture,
        (solved.room.Lx, solved.room.Ly, solved.room.Lz), frequencies_hz,
        solved.density_kg_m3 * solved.sound_speed_m_s, contact_rel=contact_rel)
    rows, computed, direct_delay, next_delay = plan_window_rows(
        plan=inputs.plan, room_m=solved.room, source=solved.source, receiver=solved.receiver,
        sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
        materials_by_wall=materials_by_wall, frequencies_hz=frequencies_hz,
        scattering_coefficient=scattering_coefficient, reflection_order_k=inputs.reflection_order_k,
        source_model=solved.source_model, window_s=window_s, furniture=furniture,
        surface_zones_by_wall=inputs.surface_zones_by_wall, impedance=plan_impedance)
    return ReflectionWindow(
        scene_fingerprint=scene_fingerprint(inputs), source_model_kind=solved.source_model.kind,
        source_m=inputs.source_m, receiver_m=inputs.receiver_m, report_order_k=inputs.reflection_order_k,
        window_s=window_s, direct_delay_s=direct_delay, computed_order_k=computed,
        coverage="not_provable" if next_delay is None else "approximate" if furniture is not None else "complete",
        furniture_ids=None if inputs.furniture is None else tuple(item.furniture_id for item in inputs.furniture),
        validation="validated" if computed <= numerically_guarded_order(
            plan_room=True, source_model_kind=solved.source_model.kind, furnished=inputs.furniture is not None,
        ) else "unvalidated", plan_room=True,
        next_uncomputed_earliest_relative_s=next_delay, frequencies_hz=frequencies_hz,
        scattering_coefficient=scattering_coefficient,
        rows=tuple(PathRow.model_validate(asdict(row)) for row in rows),
    )
