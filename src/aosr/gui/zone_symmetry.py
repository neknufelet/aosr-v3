"""左右對稱的配對（#1206 第 2 支）：最佳化材料的區，哪兩區對著對稱軸互為鏡像。純函式：不開行程、不寫檔。

只有這一份算法：分區頁從伺服器拿它的結果（``/api/zone-limits`` 順便回），開跑計畫（``gradient_plan.plan_search``）
用它填綁定表。規則（老闆 11-17 選「左右對稱，預設打開」、11-18 對稱軸選「喇叭中點到主位」）：

- **開關**住在設計設定 ``left_right_symmetry``：只存「關」（``off``），缺這一格就是開（:func:`symmetry_on`）。
- **只管最佳化材料的區**；指定材料、初始材質的區不配、不列。
- **對稱軸**＝兩支喇叭的水平中點到主位的連線（``reporting.scheme`` 的 ``project_facing``／``project_midpoint``）。
  定不出前牆、或主位橫向離兩支喇叭中點超過容差：整張不配，照實寫原因。
- **鏡像**每一邊都在容差內才算：前後牆、地板、天花在同一面裡對著軸鏡像；左右兩面牆同位置對同位置，
  而且只有軸在房間正中（差在容差內）時才互為鏡像。自己跨在軸上、左右置中的區不用配。
- **設定也要一樣**：位置對上或只差一點的兩區交給呼叫端給的檢查（開跑計畫給的是引擎的開跑前檢查
  ``aosr.gradient.ties.check_ties_against_start``）。位置對上的要過檢查才能配成一對，位置只差一點的要過檢查才會列切法。
  檢查分得出兩種沒過：這一對兩區設定不一樣（回一句原因），與整份設定現在開不了搜尋、核不了（回 :class:`Unchecked`，
  那一列不叫人把兩區「設成一樣」——兩區本來可能就一樣）。
- **沒配成**：最佳化材料的區，沒進一對、也不是自己置中的，都算沒配成、都列原因。兩區的：位置對上但設定不同、
  鏡像位置疊到但差超過容差（這一種把兩種切法寫出來，數字是離哪面牆幾公尺）、軸不在正中的左右牆同位置兩區。
  只有一區的（半對）：鏡像位置那一區不是最佳化材料（指定材料或初始材質，``other`` 記是哪一區，它自己不掛記號）、
  鏡像位置沒有一樣大小的區、鏡像位置超出牆面、跨在軸上但沒有置中、軸不在正中的左右牆上落單的區。
  每一筆帶一句 ``summary``（「左右對稱」那一塊直接寫出來，老闆 11-18 點頭的樣稿那一列就寫原因）；差幾公分、
  兩種切法在配對細節。切法只列「照做之後兩區真的配成一對」的（:func:`_cut_blocked`）：照「房間方案輸入」真的會做的那樣
  算一遍——只把要搬的那一區換到鏡像位置（照句子印的數字、過網頁的吸邊）、交給切牆工具 ``zone_edit.cut_wall`` 切、切完兩塊都還在原位、設定跟著走。
  兩種都切不出來時那一列寫「只搬其中一區切不出鏡像的位置」，細節兩個方向各寫一句為什麼。

一對裡在前的是面序在前的那一片（命令列面片的順序），跟綁定表那一層的代表片一致；沒有主次，兩片共用同一組數字。
給人看的句子裡用 ``{first}``／``{second}`` 代表那兩區，畫面換成它自己的號碼。
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from aosr.gradient.boundary import is_corner_surface, scheme_patch_keys, surface_ids
from aosr.gui.wall_words import LEFT_OF, OPPOSITE, wall_words
from aosr.gui.zone_areas import Triangle, ZoneAreas, ZoneKey, zone_areas
from aosr.geometry.room_shell import Vec3
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, corner_zone_cells, effective_modes
from aosr.gui.zone_edit import CUT_ID_MAX_CHARS, MIN_SIDE_M, CutBox, WallName, ZoneCutError, cut_wall, snap_changed_edges
from aosr.physics.report_plan import ordered_corner_zones
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.geometry.zone_fill import is_fill_id
from aosr.reporting.scheme import Scheme, project_facing, project_midpoint

# 配對規則本身（#1206 規格定的「差在 1 公分內才算一對」），不是計算之間的精度契約；同 zone_edit 的 MIN_SIDE_M 那一類。
PAIR_WITHIN_M: Final = 0.01
SWITCHED_OFF: Final = "off"
NOT_BETWEEN: Final = "主位不在兩支喇叭中間，定不出對稱軸"
NO_FRONT: Final = "從兩支喇叭的中點和主位看不出哪一面是前牆，定不出對稱軸"
SIDES_NOT_MIRRORED: Final = "對稱軸不在房間正中，左右兩面牆不互為鏡像"
_ID_TOO_LONG: Final = (f"這一面有區的代號超過 {CUT_ID_MAX_CHARS} 字，切牆工具收不了；"
                       "回「房間方案輸入」把代號改短")


class Unchecked(NamedTuple):
    """設定檢查做不成（不是這一對兩區設定不一樣，是整份設定現在開不了搜尋或開跑前檢查沒過）：``reason`` 一句、
    ``because`` 是細節那一句「…位置對上了，但」後面接的話。"""

    reason: str
    because: str


# （面序在前的片, 在後的片）→ 可以配回 None；這一對兩區設定不一樣回一句白話原因；整份設定核不了回 :class:`Unchecked`。
SettingsCheck = Callable[[str, str], "str | Unchecked | None"]
_PRINTED: Final = 2  # 句子裡的公尺印到小數幾位（``Frame._from`` 的 ``.2f``）
_UNCHECKED_SUMMARY: Final = "位置對上了；這份設定現在開不了搜尋，等開得了再看兩區的設定一不一樣"
Span = tuple[float, float]
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_FLAT: Final = ("floor", "ceiling")
_SLACK: Final = 1e-9  # 浮點尾數：2c − u 這種算出來的邊不會剛好是整數公分


class Axis(BaseModel):
    """對稱軸：沿哪一個座標（``along``）、橫向落在幾公尺（``across_m``）、在不在房間正中；前牆與左牆是哪一面；
    前後牆的代號（軸在這兩面上是一條直線）與地板圖上那一條線的兩端（房間座標 x、y）。"""

    model_config = _FROZEN
    along: Literal["x", "y"]
    across_m: float
    centred: bool
    front: str
    left: str
    end_walls: tuple[str, str]
    line_m: tuple[tuple[float, float], tuple[float, float]]
    words: str  # 給人看的一句：對稱軸跟著什麼走、現在離左牆幾公尺、在不在房間正中


class Pair(BaseModel):
    model_config = _FROZEN
    first: str
    second: str


class Figure(BaseModel):
    """配對細節那張小圖：``wall`` 這一面上 ``second`` 那一區的框，與 ``first`` 對過來的框（都是這一面的 u、v 公尺）。"""

    model_config = _FROZEN
    wall: str
    second_u_m: Span
    second_v_m: Span
    mirrored_u_m: Span
    mirrored_v_m: Span


class Missed(BaseModel):
    """沒配成一對的區（``second`` 是 None 時只有 ``first`` 一區）：``position`` 兩區位置差超過容差（有兩種切法與小圖）、
    ``settings`` 兩區位置對上但設定檢查拒收、``side_walls`` 軸不在正中的左右牆（同位置兩區，或落單一區）、
    ``not_search`` 鏡像位置那一區（``other``）不是最佳化材料、``no_zone`` 鏡像位置沒有一樣大小的區、
    ``outside`` 鏡像位置超出牆面、``straddle`` 跨在軸上但沒有置中（鏡像位置跟它自己疊在一起）。
    ``summary`` 是「左右對稱」那一塊直接寫出來的一句（為什麼沒配成、要怎麼辦），``reason``／``detail``／``cuts`` 在配對細節。
    ``cuts`` 只列照做之後兩區真的配成一對的切法（:func:`_cut_blocked` 照切牆工具算過一遍；一種都沒有就是空的，
    這時 ``detail`` 兩個方向各寫一句為什麼切不出來）。"""

    model_config = _FROZEN
    first: str
    second: str | None = None
    other: str | None = None
    kind: Literal["position", "settings", "side_walls", "not_search", "no_zone", "outside", "straddle"]
    summary: str
    reason: str
    detail: str
    cuts: tuple[str, ...] = ()
    figure: Figure | None = None


class Symmetry(BaseModel):
    """配對結果。``searched``：最佳化材料的片（面序）；``centred``：自己跨在軸上的片；``alone``：各自調的區數
    （沒進任何一對的，含置中的）；``reason``：整張不配的原因（定不出軸）。關掉時 ``enabled`` 是 False、其餘照空的。"""

    model_config = _FROZEN
    enabled: bool
    reason: str | None = None
    axis: Axis | None = None
    searched: tuple[str, ...] = ()
    pairs: tuple[Pair, ...] = ()
    missed: tuple[Missed, ...] = ()
    centred: tuple[str, ...] = ()
    alone: int = 0


@dataclass(frozen=True)
class ZoneFrame:
    surface: str
    wall: str
    u: Span
    v: Span


def symmetry_on(design: DesignSettings | None) -> bool:
    """左右對稱開著嗎：設計設定只存「關」，缺這一格（舊檔、沒有設計設定）一律是開。"""
    return design is None or design.left_right_symmetry != SWITCHED_OFF


def _near(left: float, right: float) -> bool:
    return abs(left - right) <= PAIR_WITHIN_M + _SLACK


def _same(left: Span, right: Span) -> bool:
    return _near(left[0], right[0]) and _near(left[1], right[1])


def symmetry_axis(scheme: Scheme) -> Axis | str:
    try:
        facing, middle = project_facing(scheme), project_midpoint(scheme)
    except ValueError:
        return NO_FRONT
    along = 0 if facing[0] else 1
    name: Literal["x", "y"] = "x" if along == 0 else "y"
    across = middle[1 - along]
    if not _near(scheme.receiver_set.primary.position_m[1 - along], across):
        return NOT_BETWEEN
    room = scheme.scene.room_m
    lengths = (room.Lx, room.Ly)
    front = ("xL" if facing[0] > 0 else "x0") if along == 0 else ("yL" if facing[1] > 0 else "y0")
    ends = ((0.0, across), (lengths[0], across)) if along == 0 else ((across, 0.0), (across, lengths[1]))
    left, centred = LEFT_OF[front], _near(across, lengths[1 - along] / 2)
    from_left = across if left.endswith("0") else lengths[1 - along] - across
    words = (f"對稱軸跟著兩支喇叭的中點和主位走，現在離{wall_words(scheme)[left]} {from_left:.2f} 公尺、"
             f"{'在' if centred else '不在'}房間正中；主位不在兩支喇叭中間時，就不配對。")
    return Axis(along=name, across_m=across, centred=centred, front=front, left=left,
                end_walls=("x0", "xL") if along == 0 else ("y0", "yL"), line_m=ends, words=words)


def _size(scheme: Scheme, wall: str) -> tuple[float, float]:
    room = scheme.scene.room_m
    return (room.Lx, room.Ly) if wall in _FLAT else (room.Ly if wall[0] == "x" else room.Lx, room.Lz)


def _zones(scheme: Scheme, design: DesignSettings | None) -> tuple[list[ZoneFrame], list[ZoneFrame]]:
    """（最佳化材料的區, 其餘的區），各照命令列面片的順序；整面一區的牆照整面的範圍。"""
    modes = effective_modes(design, scheme)
    zones_by_wall = scheme.scene.surface_zones_by_wall or {}
    searched: list[ZoneFrame] = []
    others: list[ZoneFrame] = []
    for surface in surface_ids(scheme_patch_keys(scheme)):
        if is_corner_surface(surface):  # 斜牆分區另外收（``_corner_frames``）
            continue
        wall, separator, key = surface.partition("@")
        width, height = _size(scheme, wall)
        u, v = (0.0, width), (0.0, height)
        for zone in zones_by_wall.get(wall, ()):
            if separator and isinstance(zone, RectangleZone) and zone.id == key:
                u, v = zone.u_m, zone.v_m
        # 缺的那一面（舊格式方案少寫的牆）整面不列進 searched 也不列進 others：正常路徑由 pair_zones 先擋下。
        wall_modes = modes.get(wall, {})
        if not wall_modes:
            continue
        (searched if wall_modes[key if separator else WHOLE_WALL_KEY] == "search" else others).append(ZoneFrame(surface, wall, u, v))
    return searched, others


def _corner_frames(scheme: Scheme, design: DesignSettings | None) -> tuple[list[ZoneFrame], list[ZoneFrame]]:
    """斜牆分區（#2026 第三棒）的（最佳化材料的區, 其餘的區），照命令列面片的順序；框是斜牆自己的座標
    （u 沿斜牆寬、從前牆或後牆那一端量起，v 是房高）。"""
    modes = effective_modes(design, scheme)
    plan = scheme.scene.plan
    searched: list[ZoneFrame] = []
    others: list[ZoneFrame] = []
    for corner, cells in ordered_corner_zones(plan.corner_zones if plan is not None else None):
        for cell in cells:
            mode = modes.get(corner, {}).get(cell.id)
            (searched if mode == "search" else others).append(ZoneFrame(f"{corner}@{cell.id}", corner, cell.u_m, cell.v_m))
    return searched, others


class Frame:
    """一份方案的鏡像與說法：哪幾面是左右牆、每一面的 u／v 哪一個是橫向，以及「離哪面牆幾公尺」怎麼寫。"""

    def __init__(self, scheme: Scheme, axis: Axis) -> None:
        self.axis = axis
        self.names = wall_words(scheme)
        room = scheme.scene.room_m
        self.across_length, self.along_length = (room.Ly, room.Lx) if axis.along == "x" else (room.Lx, room.Ly)
        self.sizes = {wall: _size(scheme, wall) for wall in (*_FLAT, "x0", "xL", "y0", "yL")}
        self._scheme = scheme
        self._document: dict[str, object] | None = None

    def document(self) -> dict[str, object]:
        """方案寫成切牆工具吃的那種字典（要試切法時才轉，一份方案只轉一次）。"""
        if self._document is None:
            self._document = self._scheme.model_dump(mode="json")
        return self._document

    def side(self, wall: str) -> bool:
        return wall not in _FLAT and wall not in self.axis.end_walls

    def _across_is_u(self, wall: str) -> bool:
        return wall in self.axis.end_walls or (wall in _FLAT and self.axis.along == "y")

    def _flipped(self, span: Span) -> Span:
        return 2 * self.axis.across_m - span[1], 2 * self.axis.across_m - span[0]

    def projection(self, wall: str) -> tuple[str, Literal["u", "v"] | None]:
        """鏡像落在哪一面、翻哪一軸；網頁預覽與正式切法使用同一份投影。"""
        if self.side(wall):
            return OPPOSITE[wall], None
        return wall, "u" if self._across_is_u(wall) else "v"

    def mirrored(self, zone: ZoneFrame) -> tuple[str, Span, Span]:
        wall, flip = self.projection(zone.wall)
        return wall, self._flipped(zone.u) if flip == "u" else zone.u, self._flipped(zone.v) if flip == "v" else zone.v

    def _from(self, wall: str, span: Span, length: float) -> str:
        low, high = span if wall.endswith("0") else (length - span[1], length - span[0])
        return f"離{self.names[wall]} {low:.2f}～{high:.2f} 公尺"

    def _across(self, span: Span) -> str:
        return self._from(self.axis.left, span, self.across_length)

    def _along(self, span: Span) -> str:
        return self._from(self.axis.front, span, self.along_length)

    def words(self, wall: str, u: Span, v: Span, which: tuple[bool, bool]) -> str:
        """一個框寫成「離左牆 a～b 公尺、離地 c～d 公尺」；``which`` 挑要寫 u、v 哪幾邊。"""
        if wall in _FLAT:
            both = (self._across(u), self._along(v)) if self._across_is_u(wall) else (self._along(u), self._across(v))
        else:
            both = (self._along(u) if self.side(wall) else self._across(u), f"離地 {v[0]:.2f}～{v[1]:.2f} 公尺")
        return "、".join(text for text, wanted in zip(both, which, strict=True) if wanted)


    def inside(self, wall: str, u: Span, v: Span) -> bool:
        """這個框整個在這一面牆裡（放過浮點尾數）。"""
        width, height = self.sizes[wall]
        return u[0] >= -_SLACK and u[1] <= width + _SLACK and v[0] >= -_SLACK and v[1] <= height + _SLACK

    def _across_walls(self) -> tuple[str, str]:
        left, right = self.axis.left, OPPOSITE[self.axis.left]
        return (self.names[left], self.names[right]) if left.endswith("0") else (self.names[right], self.names[left])

    def _edge_names(self, wall: str, across: bool, upright: bool, span: Span) -> tuple[str, str]:
        """一段範圍的兩個邊叫什麼（先小的那一邊）：橫向的講靠中間還是靠哪面牆、縱深的講靠前牆還是後牆、高度講下緣上緣。"""
        if upright:
            return "下緣", "上緣"
        if not across:
            front, back = f"靠{self.names[self.axis.front]}那一邊", f"靠{self.names[OPPOSITE[self.axis.front]]}那一邊"
            return (front, back) if self.axis.front.endswith("0") else (back, front)
        low_wall, high_wall = self._across_walls()
        low, high = f"靠{low_wall}那一邊", f"靠{high_wall}那一邊"
        if span[1] <= self.axis.across_m + PAIR_WITHIN_M:
            return low, "靠中間那一邊"
        if span[0] >= self.axis.across_m - PAIR_WITHIN_M:
            return "靠中間那一邊", high
        return low, high

    def mirror_refusal(self, shape: ZoneFrame) -> tuple[str, str] | None:
        """鏡像本身放不下的類別、原因與修法。選取提示、拖曳預覽、放開切牆共用。"""
        wall, u, v = self.mirrored(shape)
        if same_frame(wall, u, v, shape):
            return None
        across_u = self._across_is_u(wall)
        if wall == shape.wall and overlap_area(u, v, shape):
            return "跨軸", "跨在對稱軸上但沒有置中"
        if self.inside(wall, u, v):
            return None
        for span, length, across, upright in (
            (u, self.sizes[wall][0], across_u, False),
            (v, self.sizes[wall][1], wall in _FLAT and not across_u, wall not in _FLAT),
        ):
            names = self._across_walls() if across else self._edge_names(wall, False, upright, (0, length))
            for edge, extra in zip(names, (-span[0], span[1] - length), strict=True):
                if extra > _SLACK:
                    side = edge.removeprefix("靠").removesuffix("那一邊")
                    # 修正量進到足夠的整公分；避免照著四捨五入後的數字挪仍超界。
                    correction = math.ceil((extra - _SLACK) * 100) / 100
                    move_text = f"{correction:.2f}"
                    distance = move_text if abs(extra - correction) <= _SLACK else f"不到 {move_text}"
                    return "超出牆面", f"照鏡子翻過去會超出牆面，{side}那一側多出 {distance} 公尺"
        return None

    def repair_candidates(self, shape: ZoneFrame, kind: str) -> list[tuple[str, CutBox]]:
        """用實際牆邊與軸座標產生候選；是否容得下交給切牆工具。"""
        _, flip = self.projection(shape.wall)
        if not flip:
            return []
        lo, hi = shape.u if flip == "u" else shape.v
        axis = self.axis.across_m
        key = shape.surface.partition("@")[2]

        def candidate(words: str, span: Span) -> tuple[str, CutBox]:
            return words, CutBox(id=key, u_m=span if flip == "u" else shape.u, v_m=span if flip == "v" else shape.v)

        def metres(distance: float) -> str:
            # 修法若只印到公分，人照打會在遠端牆邊多留一條縫；保留到切牆的浮點容差內。
            whole, decimals = f"{abs(distance):.9f}".split(".")
            return whole + "." + decimals.rstrip("0").ljust(2, "0")

        if kind == "跨軸":
            shift = axis - (lo + hi) / 2
            centred = (lo + 2 * shift, hi) if shift > 0 else (lo, hi + 2 * shift)
            return [candidate(f"整塊挪 {metres(shift)} 公尺到置中", (lo + shift, hi + shift)),
                    candidate(f"收一緣 {metres(2 * shift)} 公尺到置中", centred)]
        low, high = self._flipped((lo, hi))
        if low >= -_SLACK and high <= self.across_length + _SLACK:
            return []
        shift = low if low < 0 else high - self.across_length
        amount = abs(shift)
        side = self._across_walls()[int(shift < 0)]
        shrink = (lo, hi + shift) if shift < 0 else (lo + shift, hi)
        choices = [candidate(f"整塊往對稱軸挪 {metres(amount)} 公尺", (lo + shift, hi + shift)),
                   candidate(f"把框靠{side}那一邊往內收 {metres(amount)} 公尺", shrink)]
        if amount < MIN_SIDE_M + _SLACK:
            # 只差不到一個最小邊：照差多少挪或收，手畫那一面靠牆會剩一條窄條；多挪（收）一個最小邊，兩面牆邊都留得下一格。
            wide = shift - MIN_SIDE_M if shift < 0 else shift + MIN_SIDE_M
            choices += [candidate(f"整塊往對稱軸挪 {metres(abs(wide))} 公尺", (lo + wide, hi + wide)),
                        candidate(f"把框靠{side}那一邊往內收 {metres(abs(wide))} 公尺",
                                  (lo, hi + wide) if shift < 0 else (lo + wide, hi))]
        # 靠牆的一邊收回後，若兩框間距太窄，另一緣也收一些，恰好留一個最小邊。
        gap = 2 * (lo - axis if shift < 0 else axis - hi)
        if 0 < gap < MIN_SIDE_M:
            extra = (MIN_SIDE_M - gap) / 2
            span = (lo + extra, shrink[1]) if shift < 0 else (shrink[0], hi - extra)
            choices.append(candidate(f"靠牆一緣收 {metres(amount)} 公尺、靠軸一緣收 {metres(extra)} 公尺", span))
            if amount < MIN_SIDE_M + _SLACK:
                # 牆邊與兩框之間同時太窄：靠牆一緣多收一個最小邊、靠軸一緣也收（Astra 補審 #1275 第 3 條：修前兩種分開試、漏了合起來）。
                wide = shift - MIN_SIDE_M if shift < 0 else shift + MIN_SIDE_M
                both = (lo + extra, hi + wide) if shift < 0 else (lo + wide, hi - extra)
                choices.append(candidate(f"靠牆一緣收 {metres(abs(wide))} 公尺、靠軸一緣收 {metres(extra)} 公尺", both))
        return choices

    def gaps(self, wall: str, u: Span, v: Span, zone: ZoneFrame) -> str:
        """框（u, v）跟 ``zone`` 疊著比，哪幾個邊差多少：「靠中間那一邊差 20 公分、靠右牆那一邊差 5 公分」。"""
        flat, u_across = wall in _FLAT, self._across_is_u(wall)
        found = []
        for mine, theirs, across, upright in ((u, zone.u, u_across, False), (v, zone.v, flat and not u_across, not flat)):
            for name, here, there in zip(self._edge_names(wall, across, upright, theirs), mine, theirs, strict=True):
                if not _near(here, there):
                    found.append(f"{name}差 {_centimetres(abs(here - there))} 公分")
        return "、".join(found)


def same_frame(wall: str, u: Span, v: Span, zone: ZoneFrame) -> bool:
    return wall == zone.wall and _same(u, zone.u) and _same(v, zone.v)


def drawn_frames(scheme: Scheme) -> list[ZoneFrame]:
    return [ZoneFrame(f"{wall}@{zone.id}", wall, zone.u_m, zone.v_m)
            for wall, entries in (scheme.scene.surface_zones_by_wall or {}).items()
            for zone in entries if isinstance(zone, RectangleZone) and not is_fill_id(zone.id)]


def drawn_partners(scheme: Scheme, frame: Frame, added: ZoneFrame | None = None) -> dict[str, str]:
    """不看做法，只收畫的矩形。鍵和值都是「牆@代號」，每一對雙向登記。"""
    drawn = drawn_frames(scheme)
    if added is not None:
        drawn.append(added)  # 新畫時先照同一把尺找既有夥伴；找到了就不用補切。
    partners: dict[str, str] = {}
    for zone in drawn:
        if zone.surface in partners or (frame.side(zone.wall) and not frame.axis.centred):
            continue
        wall, u, v = frame.mirrored(zone)
        if same_frame(wall, u, v, zone):
            continue
        other = next((item for item in drawn if item.surface not in partners and same_frame(wall, u, v, item)), None)
        if other:
            partners[zone.surface] = other.surface
            partners[other.surface] = zone.surface
    # 斜牆分區（#2026 第三棒）：切法左右對稱的兩面斜牆，同一代號的兩區互為鏡像；軸不在正中時跟側牆一樣不配。
    if frame.axis.centred:
        from aosr.gui.zone_symmetry_corners import corner_partners, corner_zone_surfaces
        partners.update(corner_partners(scheme, corner_zone_surfaces(scheme)))
    return partners


def _centimetres(metres: float) -> str:
    return f"{metres * 100:.1f}".rstrip("0").rstrip(".")


def overlap_area(u: Span, v: Span, zone: ZoneFrame) -> float:
    wide = min(u[1], zone.u[1]) - max(u[0], zone.u[0])
    tall = min(v[1], zone.v[1]) - max(v[0], zone.v[0])
    return wide * tall if wide > _SLACK and tall > _SLACK else 0.0


_GO_CUT: Final = "要配對，回「房間方案輸入」切到左右對稱的位置"
_SNAP_AWAY: Final = "照打數字，框邊會被吸到牆邊或旁邊那一區的邊上，切不到這個位置"


def _send_and_cut(frame: Frame, key: str, to: tuple[str, Span, Span], others: list[CutBox],
                  which: tuple[bool, bool], current: CutBox | None = None) -> "tuple[CutBox, dict[str, object]] | str":
    """照人打的數字建框，經網頁吸邊後交給 ``zone_edit.cut_wall`` 切牆。

    ``which`` 指定印出的軸，取到 ``_PRINTED`` 指定的小數位數。沒印的軸沿用原值。``current`` 是這一面上要改的那個框原來
    在哪：有的話只吸改到的邊（網頁打數字改框那一步，``zone_edit.snap_changed_edges``），沒有（畫新框）四邊都吸。
    切成功回 (切的那塊框, 切完的結果)，失敗回一句白話原因。"""
    wall, u, v = to
    typed_u = (round(u[0], _PRINTED), round(u[1], _PRINTED)) if which[0] else u
    typed_v = (round(v[0], _PRINTED), round(v[1], _PRINTED)) if which[1] else v
    try:
        typed = CutBox(id=key, u_m=typed_u, v_m=typed_v)
    except ValidationError:
        return _ID_TOO_LONG
    sent = snap_changed_edges(typed, current, others, *frame.sizes[wall])
    if not (_same(sent.u_m, u) and _same(sent.v_m, v)):
        return _SNAP_AWAY
    try:
        cut = cut_wall(frame.document(), cast(WallName, wall), [*others, sent])
    except ZoneCutError:
        if any(overlap_area(sent.u_m, sent.v_m, ZoneFrame(other.id, wall, other.u_m, other.v_m)) > 0.0 for other in others):
            return "會疊在這一面別的區上"
        return "切牆工具不收這個框"
    return sent, cut


def _cut_blocked(frame: Frame, moved: ZoneFrame, to: tuple[str, Span, Span], stays: ZoneFrame, stays_word: str,
                 which: tuple[bool, bool]) -> str | None:
    """「把 ``moved`` 切到 ``to``、``stays`` 留著不動」照做之後兩區會不會真的配成一對：會回 None，不會回一句為什麼。

    照「房間方案輸入」真的會做的那樣算：網頁送給切牆工具的是這一面畫的框（矩形區扣掉自動補滿的，``elevation.js`` 的
    ``drawnBoxes``），只把要搬的那一區換到鏡像位置——換成人照句子打的數字、再過網頁那一步吸邊，吸完離鏡像位置
    超過容差就切不到；切交給 ``zone_edit.cut_wall`` 判（最小邊、不重疊都是它的規則，
    這裡不另寫）；切完照位置找回兩塊（自動補的代號每切一次就重編，不照代號找），而且每一塊沿用的設定
    （``inherited``，``zone_modes.js`` 的 ``remapZoneDesign`` 照它搬）要是原來那一區的。``stays_word`` 是句子裡怎麼叫留著的那一區。"""
    wall, u, v = to
    if not frame.inside(wall, u, v):
        return "會超出牆面"
    if wall == stays.wall and overlap_area(u, v, stays) > 0.0:
        return f"會疊在 {stays_word} 上"
    # 整面一區的那一面還沒有框：照做就是在鏡像位置畫第一個框（代號網頁會另取，這裡隨便給一個），設定沿用整面那一區的。
    key = moved.surface.partition("@")[2] or WHOLE_WALL_KEY
    if is_fill_id(key):
        return "它是自動補滿的那一塊，要先在立面圖畫一個框，才搬得動"
    scene = cast(dict[str, object], frame.document()["scene"])
    entries = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])[wall]
    drawn = [entry for entry in entries if entry["area"] == "rectangle" and not is_fill_id(cast(str, entry["id"]))]
    try:
        others = [CutBox(id=cast(str, entry["id"]), u_m=cast(Span, tuple(cast(list[float], entry["u_m"]))),
                         v_m=cast(Span, tuple(cast(list[float], entry["v_m"])))) for entry in drawn if entry["id"] != key]
        # 人打的是句子印出來的數字（公分），網頁送出之前還會吸改到的邊（``zone_edit.snap_changed_edges``）：照那樣算出真的會送的框。
        current = CutBox(id=key, u_m=moved.u, v_m=moved.v) if moved.wall == wall and key != WHOLE_WALL_KEY else None
    except ValidationError:
        return _ID_TOO_LONG
    outcome = _send_and_cut(frame, key, to, others, which, current)
    if isinstance(outcome, str):
        return outcome
    sent, cut = outcome
    inherited = cast(dict[str, str], cut["inherited"])

    def kept(at_u: Span, at_v: Span, source: str) -> bool:
        return any(_same(at_u, cast(Span, tuple(cast(list[float], zone["u_m"])))) and _same(at_v, cast(Span, tuple(cast(list[float], zone["v_m"]))))
                   and inherited[cast(str, zone["id"])] == source for zone in cast(list[dict[str, object]], cut["zones"]))

    if not kept(u, v, key) or (stays.wall == wall and not kept(stays.u, stays.v, stays.surface.partition("@")[2])):
        return f"補滿之後 {stays_word} 那一塊的形狀會跟著變"
    return None


def _position_miss(frame: Frame, first: ZoneFrame, second: ZoneFrame, scheme: Scheme,
                   design: DesignSettings | None, check: SettingsCheck) -> Missed:
    wall, u, v = frame.mirrored(first)
    back_wall, back_u, back_v = frame.mirrored(second)
    which = (not _same(u, second.u), not _same(v, second.v))
    limit = f"{PAIR_WITHIN_M * 100:g} 公分"
    detail = (f"{{first}} 對到對稱軸另一邊是{frame.words(wall, u, v, which)}；{{second}} 是"
              f"{frame.words(wall, second.u, second.v, which)}。把 {{first}} 翻過去跟 {{second}} 疊著比："
              f"{frame.gaps(wall, u, v, second)}。每一邊都要在 {limit}以內才算一對。")
    # 兩區位置差一點時先核設定（含背後換的材料），設定檢查通過才試切。
    refused = _backing_differs(scheme, design, first, second) or check(first.surface, second.surface)
    if refused is not None:
        if isinstance(refused, Unchecked):
            summary = f"位置差一點；{refused.reason}，等開得了再看兩區的設定一不一樣"
            detail += f"位置差一點，但{refused.because.rstrip('。')}。切到同一個位置能不能配成一對，要等搜尋開得了再確認。"
            reason = refused.reason
        else:
            summary = f"位置差一點，而且兩區設定不同（{refused}），切到同一個位置也配不成一對；先把兩區設成一樣"
            detail += f"位置差一點，而且兩區設定不同（{refused}）：切到同一個位置也配不成一對，先把兩區設成一樣。"
            reason = refused
        return Missed(first=first.surface, second=second.surface, kind="position", summary=summary,
                      reason=reason, detail=detail, cuts=(),
                      figure=Figure(wall=wall, second_u_m=second.u, second_v_m=second.v, mirrored_u_m=u, mirrored_v_m=v))
    # 切法只搬「句子印出來的那些座標」：翻過去之後，沒印的那一軸照搬那一區原本的值，不是照鏡像值（鏡像整框翻過去，
    # 人照句子改會把沒印的座標留成原值）。兩個方向各試一次，照做之後真的配成一對的才列。
    second_to = (wall, u if which[0] else second.u, v if which[1] else second.v)
    first_to = (back_wall, back_u if which[0] else first.u, back_v if which[1] else first.v)
    tried = ((f"把 {{second}} 切到{frame.words(wall, u, v, which)}", "{first}",
              _cut_blocked(frame, second, second_to, first, "{first}", which)),
             (f"把 {{first}} 切到{frame.words(back_wall, back_u, back_v, which)}", "{second}",
              _cut_blocked(frame, first, first_to, second, "{second}", which)))
    cuts = tuple(f"{move}，就和 {partner} 配成一對" for move, partner, blocked in tried if blocked is None)
    if cuts:
        sized = all(_near(mine[1] - mine[0], theirs[1] - theirs[0]) for mine, theirs in ((u, second.u), (v, second.v)))
        summary = f"{'位置沒對齊' if sized else '大小不同'}，各自調；{_GO_CUT}"
    else:
        summary = "只搬其中一區切不出鏡像的位置，各自調"
        detail += "只搬其中一區切不出鏡像的位置：" + "；".join(f"{move}，{blocked}" for move, _, blocked in tried) + "。"
    return Missed(first=first.surface, second=second.surface, kind="position", summary=summary,
                  reason="兩區大小或位置不一樣，對不成鏡像", detail=detail, cuts=cuts,
                  figure=Figure(wall=wall, second_u_m=second.u, second_v_m=second.v, mirrored_u_m=u, mirrored_v_m=v))


def _lone_miss(frame: Frame, zone: ZoneFrame, others: list[ZoneFrame]) -> Missed:
    """半對：這一區最佳化材料，鏡像位置沒有最佳化材料的對象。"""
    if frame.side(zone.wall) and not frame.axis.centred:
        return Missed(first=zone.surface, kind="side_walls", summary=_SIDES_SUMMARY, reason=SIDES_NOT_MIRRORED,
                      detail=f"{{first}} 在左右牆上，但{SIDES_NOT_MIRRORED}，所以沒有對象可以配。")
    wall, u, v = frame.mirrored(zone)
    other = next((item for item in others if item.wall == wall and _same(u, item.u) and _same(v, item.v)), None)
    if other is not None:
        return Missed(first=zone.surface, other=other.surface, kind="not_search",
                      summary="對稱軸另一邊那一區不是最佳化材料，各自調；兩區都改成最佳化材料才配對",
                      reason="鏡像位置那一區不是最佳化材料",
                      detail="{first} 對到對稱軸另一邊是 {other}，但 {other} 是指定材料或初始材質，不是最佳化材料。"
                             "把 {other} 也改成最佳化材料，兩區就配成一對。")
    if not frame.inside(wall, u, v):
        return Missed(first=zone.surface, kind="outside", summary="鏡像過去會超出牆面，沒辦法配成一對，各自調",
                      reason="鏡像過去會超出牆面",
                      detail="{first} 對到對稱軸另一邊會超出牆面，這一區沒辦法配成一對。")
    if wall == zone.wall and overlap_area(u, v, zone) > 0.0:
        return Missed(first=zone.surface, kind="straddle", summary="跨在對稱軸上但左右沒有置中，各自調",
                      reason="跨在對稱軸上，但左右沒有置中",
                      detail="{first} 跨在對稱軸上，但左右沒有置中；鏡像位置跟它自己疊在一起，所以沒有對象可以配。")
    where = frame.words(wall, u, v, (True, True))
    # 給「在那裡切出一區」之前先照切牆工具試一遍：照打的數字建框、吸邊、切牆，切完那一塊還在原位（``_cut_blocked`` 同一套）；
    # 試不過（被吸到牆邊、太窄被拒收……）就照實講做不到，不空口叫人去切。
    scene = cast(dict[str, object], frame.document()["scene"])
    entries = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"]).get(wall, [])
    used = {entry.get("id") for entry in entries}
    key = base = "mirror_try"
    suffix = 0
    while key in used:
        suffix += 1
        key = f"{base}{suffix}"
    drawn = [entry for entry in entries if entry["area"] == "rectangle" and not is_fill_id(cast(str, entry["id"]))]
    try:
        boxes = [CutBox(id=cast(str, entry["id"]), u_m=cast(Span, tuple(cast(list[float], entry["u_m"]))),
                        v_m=cast(Span, tuple(cast(list[float], entry["v_m"])))) for entry in drawn]
        blocked = _send_and_cut(frame, key, (wall, u, v), boxes, (True, True))
    except ValidationError:
        blocked = _ID_TOO_LONG
    if not isinstance(blocked, str) and not any(
            _same(u, cast(Span, tuple(cast(list[float], cut["u_m"])))) and _same(v, cast(Span, tuple(cast(list[float], cut["v_m"]))))
            for cut in cast(list[dict[str, object]], blocked[1]["zones"])):
        blocked = "補滿之後那一塊的形狀會跟著變"
    if isinstance(blocked, str):
        return Missed(first=zone.surface, kind="no_zone",
                      summary="鏡像位置畫不出一樣大的區，各自調",
                      reason="鏡像位置沒有一樣大小的區",
                      detail=f"{{first}} 對到對稱軸另一邊是{_other_wall(frame, wall, zone)}{where}，那裡沒有剛好這樣大小的一區；"
                             f"照{where}切出一區時{blocked}，畫不出一樣大的區。")
    return Missed(first=zone.surface, kind="no_zone",
                  summary="對稱軸另一邊沒有一樣大小的區，各自調；要配對，回「房間方案輸入」在對稱的位置切出一區",
                  reason="鏡像位置沒有一樣大小的區",
                  detail=f"{{first}} 對到對稱軸另一邊是{_other_wall(frame, wall, zone)}{where}，那裡沒有剛好這樣大小的一區。"
                         "在那裡切出一區、也改成最佳化材料，兩區就配成一對。")


_SIDES_SUMMARY: Final = "對稱軸不在房間正中，左右牆不配對，各自調"


def _other_wall(frame: Frame, wall: str, zone: ZoneFrame) -> str:
    """鏡像落在另一面牆時先講是哪一面（左右牆互為鏡像）。"""
    return "" if wall == zone.wall else f"{frame.names[wall]}的"


def _backing_differs(scheme: Scheme, design: DesignSettings | None, first: ZoneFrame, second: ZoneFrame) -> str | None:
    """兩區背後換的不一樣（#1330：一區換成材料庫那一筆、另一區照原牆，或換的不是同一筆）就不綁：
    引擎綁的是前面那幾層，背後不同時兩區聽起來本來就不一樣。"""
    # 切了分區的斜牆不在六面那一份裡，另外接上（同 ``gradient_plan._zone_materials``，#2260）。
    placed: dict[str, tuple[SurfaceZone, ...]] = {**(scheme.scene.surface_zones_by_wall or {}), **dict(corner_zone_cells(scheme))}

    def backing(zone: ZoneFrame) -> tuple[str, object] | None:
        _, separator, key = zone.surface.partition("@")
        key = key if separator else WHOLE_WALL_KEY
        item = design.zones.get(zone.wall, {}).get(key) if design is not None else None
        if item is None or item.backing_entry is None:
            return None
        found = next((part.material for part in placed.get(zone.wall, ())
                      if (part.id if isinstance(part, RectangleZone) else WHOLE_WALL_KEY) == key), None)
        return item.backing_entry, found  # 同一個代號、方案裡存的那一份也要一樣（材料庫那一筆存檔後改過就不一樣）
    return "兩區背後不一樣" if backing(first) != backing(second) else None


def _surface_key(zone: ZoneFrame) -> ZoneKey:
    wall, separator, key = zone.surface.partition("@")
    return wall, key if separator else WHOLE_WALL_KEY


def _triangle_distance(point: Vec3, triangle: Triangle) -> float:
    """點到實際殼三角形的距離；比較表面，不依賴兩邊的三角形怎麼切。"""
    a, b, c = np.asarray(triangle)
    offset, ab, ac = np.asarray(point) - a, b - a, c - a
    aa, cc, bc = float(ab @ ab), float(ac @ ac), float(ab @ ac)
    denominator = aa * cc - bc * bc
    v = (cc * float(offset @ ab) - bc * float(offset @ ac)) / denominator
    w = (aa * float(offset @ ac) - bc * float(offset @ ab)) / denominator
    if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
        normal = np.cross(ab, ac)
        return abs(float(offset @ normal)) / float(np.linalg.norm(normal))
    distances = []
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        position = max(0.0, min(1.0, float((np.asarray(point) - start) @ edge) / float(edge @ edge)))
        distances.append(float(np.linalg.norm(np.asarray(point) - start - position * edge)))
    return min(distances)


def _shapes_differ(areas: ZoneAreas, first: ZoneFrame, second: ZoneFrame, frame: Frame) -> bool:
    """鏡像後兩份凸面彼此覆蓋；頂點到對面表面的距離用既有配對容差。"""
    across = 1 if frame.axis.along == "x" else 0
    # 左右牆在軸落於正中容差內時照房間中線互配；同一面上的區仍跟著喇叭中點的軸翻。
    centre = frame.across_length / 2 if first.wall != second.wall else frame.axis.across_m

    def mirrored(point: Vec3) -> Vec3:
        values = list(point)
        values[across] = 2 * centre - values[across]
        return values[0], values[1], values[2]

    left = tuple(cast(Triangle, tuple(mirrored(point) for point in triangle))
                 for triangle in areas.shapes.get(_surface_key(first), ()))
    right = areas.shapes.get(_surface_key(second), ())
    if not left or not right:
        return True
    return any(not _near(min(_triangle_distance(point, triangle) for triangle in target), 0.0)
               for source, target in ((left, right), (right, left)) for cell in source for point in cell)


def _shell_differs(areas: ZoneAreas | None, first: ZoneFrame, second: ZoneFrame, frame: Frame) -> str | None:
    """兩區的框位置對上了，推牆或切角裁過之後真的在房間殼上的那一塊卻不一樣大（或有一區整塊被裁掉）：不准綁成一樣
    （逐塊審主線第五步 Astra 5-04：修前照框配對，被裁掉、面積 0 的那一區也綁上去）。``areas`` 是 None＝沒有平面（長方形房），
    框就是真面。容差同位置容差：每條邊差 :data:`PAIR_WITHIN_M` 以內換成面積。"""
    if areas is None:
        return None
    if not areas.known:
        return "面積算不出來，無法確認裁過後的兩區是否對稱"
    sizes = []
    for zone in (first, second):
        sizes.append(areas.get(_surface_key(zone), 0.0))
    if min(sizes) <= 0.0:
        return "其中一區被推牆或切角整塊裁掉了"
    slack = PAIR_WITHIN_M * (first.u[1] - first.u[0] + first.v[1] - first.v[0] + second.u[1] - second.u[0] + second.v[1] - second.v[0])
    if abs(sizes[0] - sizes[1]) > slack:
        return f"推牆或切角裁過之後兩區真的面積不一樣（{sizes[0]:.2f} 對 {sizes[1]:.2f} 平方公尺）"
    if _shapes_differ(areas, first, second, frame):
        return "推牆或切角裁過之後兩區的形狀不對稱"
    return None


def _missing_walls(scheme: Scheme) -> tuple[str, ...]:
    """命令列面片列得到、設計設定卻沒有的牆（舊格式方案少寫一面）：照 ``surface_ids`` 的面序回代號清單。"""
    modes = effective_modes(None, scheme)
    # 同一面多區只列一次；斜牆分區（#2026 第三棒）不是六面的一面，不在這裡核。
    walls = dict.fromkeys(surface.partition("@")[0] for surface in surface_ids(scheme_patch_keys(scheme))
                          if not is_corner_surface(surface))
    return tuple(wall for wall in walls if wall not in modes)


def pair_zones(scheme: Scheme, design: DesignSettings | None, check: SettingsCheck) -> Symmetry:
    """配對。``check`` 只在兩區都最佳化材料、位置對上或只差一點的那幾對上叫：差一點的先問，設定不同就不給切法；關掉、定不出軸、沒有這種對象時一次都不叫。"""
    missing = _missing_walls(scheme)
    if missing:
        listed = "、".join(wall_words(scheme)[wall] for wall in missing)
        reason = f"方案還沒填{listed}的材料，先填齊六面才能配對"
        return Symmetry(enabled=symmetry_on(design), reason=reason)
    # 斜牆分區另外收、另外配（``_corner_pairs``）：鏡像落在對面那一角，不照六面的翻法。
    (zones, others), corners = _zones(scheme, design), _corner_frames(scheme, design)
    searched = tuple(zone.surface for zone in (*zones, *corners[0]))
    if not symmetry_on(design):
        return Symmetry(enabled=False, searched=searched, alone=len(searched))
    axis = symmetry_axis(scheme)
    if isinstance(axis, str):
        return Symmetry(enabled=True, reason=axis, searched=searched, alone=len(searched))
    frame = Frame(scheme, axis)
    areas = zone_areas(scheme) if scheme.scene.plan is not None else None
    pairs: list[Pair] = []
    missed: list[Missed] = []
    centred: list[str] = []
    used: set[str] = set()
    for zone in zones:
        if zone.surface in used:
            continue
        wall, u, v = frame.mirrored(zone)
        if same_frame(wall, u, v, zone):
            centred.append(zone.surface)
            used.add(zone.surface)
            continue
        other = next((item for item in zones if item.surface not in used and item is not zone and same_frame(wall, u, v, item)), None)
        if other is None:
            continue
        used.update((zone.surface, other.surface))
        if frame.side(zone.wall) and not axis.centred:
            missed.append(Missed(first=zone.surface, second=other.surface, kind="side_walls", summary=_SIDES_SUMMARY,
                                 reason=SIDES_NOT_MIRRORED,
                                 detail=f"{{first}} 和 {{second}} 在兩面牆的同一個位置，但{SIDES_NOT_MIRRORED}，所以不配成一對。"))
            continue
        shell = _shell_differs(areas, zone, other, frame)
        if shell is not None:
            missed.append(Missed(first=zone.surface, second=other.surface, kind="no_zone", summary=f"{shell}，各自調", reason=shell,
                                 detail=f"{{first}} 和 {{second}} 的框位置對上了，但{shell}，所以不配成一對。"))
            continue
        refused = _backing_differs(scheme, design, zone, other) or check(zone.surface, other.surface)
        if refused is None:
            pairs.append(Pair(first=zone.surface, second=other.surface))
        elif isinstance(refused, Unchecked):
            missed.append(Missed(first=zone.surface, second=other.surface, kind="settings", summary=_UNCHECKED_SUMMARY,
                                 reason=refused.reason, detail=f"{{first}} 和 {{second}} 的位置對上了，但{refused.because}"))
        else:
            missed.append(Missed(first=zone.surface, second=other.surface, kind="settings",
                                 summary=f"{refused}，各自調；兩區設成一樣就配成一對", reason=refused,
                                 detail=f"{{first}} 和 {{second}} 的位置對上了，但{refused}。兩區設成一樣就會配成一對。"))
    for zone in zones:
        if zone.surface in used or (frame.side(zone.wall) and not axis.centred):
            continue
        wall, u, v = frame.mirrored(zone)
        near = [(area, item) for item in zones if item.surface not in used and item is not zone and item.wall == wall
                and (area := overlap_area(u, v, item)) > 0.0]
        if near:
            other = max(near, key=lambda found: found[0])[1]
            used.update((zone.surface, other.surface))
            missed.append(_position_miss(frame, zone, other, scheme, design, check))
    missed.extend(_lone_miss(frame, zone, others) for zone in zones if zone.surface not in used)
    return _with_corners(Symmetry(enabled=True, axis=axis, searched=searched, pairs=tuple(pairs), missed=tuple(missed),
                                  centred=tuple(centred)), _corner_pairs(scheme, design, axis, *corners, check))


def _with_corners(found: Symmetry, corners: tuple[list[Pair], list[Missed]]) -> Symmetry:
    """六面的配對結果接上斜牆分區的（成對的、沒配成的排在後面），各自調的區數照全部最佳化材料的區重算。"""
    pairs = (*found.pairs, *corners[0])
    return found.model_copy(update={"pairs": pairs, "missed": (*found.missed, *corners[1]),
                                    "alone": len(found.searched) - 2 * len(pairs)})


def _corner_pairs(scheme: Scheme, design: DesignSettings | None, axis: Axis, searched: list[ZoneFrame],
                  others: list[ZoneFrame], check: SettingsCheck) -> tuple[list[Pair], list[Missed]]:
    """斜牆分區的配對（#2026 第三棒）：兩面斜牆切法左右對稱（引擎開跑前那一套斜牆檢查過得了）時，同一代號的兩區
    都最佳化材料、設定也一樣才成一對；軸不在房間正中時跟左右側牆一樣不配。"""
    from aosr.gui.zone_symmetry_corners import corner_miss_words, symmetric_corner_pairs, twin_surface
    from aosr.reporting.stage_three_plan import CORNER_PAIRS

    mine = searched
    if not mine:
        return [], []
    symmetric = symmetric_corner_pairs(scheme)
    by_surface = {zone.surface: zone for zone in mine}
    rest = {zone.surface for zone in others}
    pairs: list[Pair] = []
    missed: list[Missed] = []
    used: set[str] = set()
    for zone in mine:
        if zone.surface in used:
            continue
        used.add(zone.surface)
        twin = twin_surface(zone.surface)
        pair = next(item for item in CORNER_PAIRS if zone.wall in item)
        if not axis.centred:
            missed.append(Missed(first=zone.surface, kind="side_walls", summary=_SIDES_SUMMARY, reason=SIDES_NOT_MIRRORED,
                                 detail=f"{{first}} 在斜牆上，但{SIDES_NOT_MIRRORED}，所以沒有對象可以配。"))
        elif not symmetric.get(pair, False):
            summary, reason, detail = corner_miss_words(scheme, zone.surface)
            missed.append(Missed(first=zone.surface, kind="no_zone", summary=summary, reason=reason, detail=detail))
        elif twin in by_surface:
            used.add(twin)
            other = by_surface[twin]
            refused = _backing_differs(scheme, design, zone, other) or check(zone.surface, other.surface)
            if refused is None:
                pairs.append(Pair(first=zone.surface, second=other.surface))
            elif isinstance(refused, Unchecked):
                missed.append(Missed(first=zone.surface, second=other.surface, kind="settings", summary=_UNCHECKED_SUMMARY,
                                     reason=refused.reason, detail=f"{{first}} 和 {{second}} 的位置對上了，但{refused.because}"))
            else:
                missed.append(Missed(first=zone.surface, second=other.surface, kind="settings",
                                     summary=f"{refused}，各自調；兩區設成一樣就配成一對", reason=refused,
                                     detail=f"{{first}} 和 {{second}} 的位置對上了，但{refused}。兩區設成一樣就會配成一對。"))
        elif twin in rest:
            missed.append(Missed(first=zone.surface, other=twin, kind="not_search",
                                 summary="對稱軸另一邊那一區不是最佳化材料，各自調；兩區都改成最佳化材料才配對",
                                 reason="鏡像位置那一區不是最佳化材料",
                                 detail="{first} 對到對稱軸另一邊是 {other}，但 {other} 是指定材料或初始材質，不是最佳化材料。"
                                        "把 {other} 也改成最佳化材料，兩區就配成一對。"))
        else:
            summary, reason, detail = corner_miss_words(scheme, zone.surface)
            missed.append(Missed(first=zone.surface, kind="no_zone", summary=summary, reason=reason, detail=detail))
    return pairs, missed
