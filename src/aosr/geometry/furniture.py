"""家具的純幾何：正放盒子（天雲可前後傾斜）、有限矩形鏡射與線段遮擋。

座標單位為公尺；桌子只代表桌板，不填實板下空間。這支不讀檔、不載入物理、
方案或搜尋。呼叫端從精度契約登記簿讀 furniture_geometry_contact，經
contact_margin_m 換成絕對界線；所有接觸判斷必給 margin_m，沒有備份容差。

點的深內部是每軸離兩面皆超過界線（斜盒子在 margin=0 時面邊界另吸收幾個 ulp
的浮點捨入，其餘情況與正放盒子逐位不加寬）；線段穿過這個開區間才遮擋。端點在
深內部一律是輸入錯（零長度也一樣）；其餘零長度線段不擋。面上端點只免除
接觸本身，朝外離開不擋、穿過實體仍擋。重疊看各軸共同區間的深度是否超過
一份界線；不是把兩顆盒子各縮一份而容許兩倍穿入。

遮擋一次只看一顆盒子：兩顆平貼的盒子之間，沿共用面走的線段兩顆都判不擋，
會從接縫漏過去。所以方案驗證用 boxes_too_close 不准兩件家具貼在一起。

斜天雲（#695、#838）：只有天雲准 tilt_deg（前後傾角）非零，繞盒子本地寬度軸、以底面中心為支點轉；
正號讓本地 +深度那一端抬高。傾角為零時每一支都走原本的房間軸算式，結果逐位不變；非零時
面帶自己的法向與兩條邊（``FurnitureFace.frame``），鏡射、反射點、遮擋與點在內部都在盒子
本地座標裡算。minimum_m／maximum_m 對斜盒子是包住八個角的軸對齊外框：出房檢查照樣精確，
盒子之間的間隙與重疊（:func:`boxes_too_close`、:func:`boxes_overlap`）在牽涉側板、且任一顆是轉過的盒子時走分離軸（SAT）
真實盒對盒判定（#2013）；其餘（含兩顆斜天雲與正放家具之間）照原本的三軸外框算式、逐位不變，斜天雲仍偏保守。

固定側反射板（#2013，``FurnitureKind.SIDE_PANEL``）：唯一准任意水平偏角的種類，也准前後傾角（繞本地寬度軸，正號讓
本地 +深度那一端抬高＝正面朝上仰）。本地 +深度那一面是朝房內的正面。只要偏角不是直角或傾角非零（``rotated``），
點在內部、遮擋與外框都在盒子本地座標算；面名用板子自己的本地面（:class:`PanelFace`），不套房間軸。
"""
from __future__ import annotations

import math
from dataclasses import InitVar, dataclass
from enum import StrEnum
from numbers import Real
from typing import Protocol, TypeAlias

# 家具種類住小模組（#2000）：輸入關與方案只要種類名，不必把這一支的鏡射與遮擋拉進有限元素身分。
from aosr.geometry.furniture_kinds import FurnitureKind as FurnitureKind


Vec3: TypeAlias = tuple[float, float, float]


class FaceDirection(StrEnum):
    """房間座標方向；旋轉後仍按房間軸命名，不按家具本地軸。"""

    TOP = "top"
    BOTTOM = "bottom"
    X_PLUS = "+x"
    X_MINUS = "-x"
    Y_PLUS = "+y"
    Y_MINUS = "-y"

    @property
    def axis(self) -> int:
        """法向軸：x、y、z 分別為 0、1、2。"""
        return {self.TOP: 2, self.BOTTOM: 2, self.X_PLUS: 0,
                self.X_MINUS: 0, self.Y_PLUS: 1, self.Y_MINUS: 1}[self]

    @property
    def sign(self) -> float:
        """朝外方向的正負號。"""
        return 1.0 if self in (self.TOP, self.X_PLUS, self.Y_PLUS) else -1.0

    @property
    def edge_axes(self) -> tuple[int, int]:
        """兩條邊按房間軸序排列；全長與此順序一致。"""
        return {0: (1, 2), 1: (0, 2), 2: (0, 1)}[self.axis]


class PanelFace(StrEnum):
    """側板的本地面名（#2013）：正面＝本地 +深度、朝房內；寬度兩端照本地寬度軸正負命名。"""

    FRONT = "front"
    BACK = "back"
    TOP_EDGE = "top_edge"
    BOTTOM_EDGE = "bottom_edge"
    WIDTH_PLUS_EDGE = "width_plus_edge"
    WIDTH_MINUS_EDGE = "width_minus_edge"

    @property
    def local_boundary(self) -> tuple[int, bool]:
        """本地座標的軸（寬 0、深 1、高 2）與上下界（True 是上界）。"""
        return {self.FRONT: (1, True), self.BACK: (1, False), self.TOP_EDGE: (2, True),
                self.BOTTOM_EDGE: (2, False), self.WIDTH_PLUS_EDGE: (0, True), self.WIDTH_MINUS_EDGE: (0, False)}[self]


def face_name(value: str) -> FaceDirection | PanelFace:
    """面名文字換回列舉：房間軸六面或側板本地六面。"""
    try:
        return FaceDirection(value)
    except ValueError:
        return PanelFace(value)


def _number(value: float, label: str) -> float:
    """拒收文字、布林與非有限實數，不把布林洗成角度或尺寸。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label}必須是有限實數")
    return float(value)


def _point(value: Vec3, label: str) -> Vec3:
    """三軸座標正規化成不可變的有限浮點三元組。"""
    if len(value) != 3:
        raise ValueError(f"{label}必須有三個座標")
    return (_number(value[0], label), _number(value[1], label), _number(value[2], label))


def _positive(value: float, label: str) -> float:
    value = _number(value, label)
    if value <= 0.0:
        raise ValueError(f"{label}必須是有限正數")
    return value


def _margin(value: float) -> float:
    value = _number(value, "接觸界線")
    if value < 0.0:
        raise ValueError("接觸界線必須是有限非負數")
    return value


def _room_lengths(room_size_m: Vec3) -> Vec3:
    lengths = _point(room_size_m, "房間邊長")
    return (_positive(lengths[0], "房間邊長"), _positive(lengths[1], "房間邊長"),
            _positive(lengths[2], "房間邊長"))


def _unit(axis: int, sign: float = 1.0) -> Vec3:
    return (sign if axis == 0 else 0.0, sign if axis == 1 else 0.0, sign if axis == 2 else 0.0)


def _dot(first: Vec3, second: Vec3) -> float:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


@dataclass(frozen=True)
class FurnitureFace:
    """有限矩形面；全長不含接觸界線。

    frame 是 None 時法向與兩條單位邊由房間方向推得（正放盒子）；斜天雲與側板的面給
    (朝外法向, 第一條邊, 第二條邊) 三個單位向量，direction 只剩名字（斜天雲照沒傾斜時那一面叫，側板用本地面名）。
    """

    direction: FaceDirection | PanelFace
    center_m: Vec3
    edge_lengths_m: tuple[float, float]
    frame: tuple[Vec3, Vec3, Vec3] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", face_name(self.direction))
        if isinstance(self.direction, PanelFace) and self.frame is None:
            raise ValueError("側板的面必須帶自己的框架")
        object.__setattr__(self, "center_m", _point(self.center_m, "面中心"))
        if len(self.edge_lengths_m) != 2:
            raise ValueError("矩形面須有兩條邊全長")
        object.__setattr__(self, "edge_lengths_m", (
            _positive(self.edge_lengths_m[0], "面邊長"), _positive(self.edge_lengths_m[1], "面邊長")))
        if self.frame is not None:
            if len(self.frame) != 3:
                raise ValueError("斜面的框架須有法向與兩條邊")
            object.__setattr__(self, "frame", tuple(_point(vector, "面框架") for vector in self.frame))

    @property
    def upright_direction(self) -> FaceDirection:
        """沒有框架的正放面的房間方向；側板的面一律帶框架（建構時驗過），走不到這裡。"""
        direction = self.direction
        if not isinstance(direction, FaceDirection):
            raise ValueError("側板的面必須帶自己的框架")
        return direction

    @property
    def normal(self) -> Vec3:
        """朝外法向（房間座標的單位向量）。"""
        if self.frame is not None:
            return self.frame[0]
        return _unit(self.upright_direction.axis, self.upright_direction.sign)

    @property
    def edge_units(self) -> tuple[Vec3, Vec3]:
        """兩條邊的單位向量；正放的面按房間軸序取正向，不宣稱為有向表面框架。"""
        if self.frame is not None:
            return self.frame[1], self.frame[2]
        first, second = self.upright_direction.edge_axes
        return _unit(first), _unit(second)

    def edge_offsets(self, point: Vec3) -> tuple[float, float]:
        """點相對面中心、沿兩條邊的位移；給反射點在不在面內與離邊多遠用。"""
        if self.frame is None:
            first, second = self.upright_direction.edge_axes
            return point[first] - self.center_m[first], point[second] - self.center_m[second]
        delta = (point[0] - self.center_m[0], point[1] - self.center_m[1], point[2] - self.center_m[2])
        return _dot(self.frame[1], delta), _dot(self.frame[2], delta)


_CARDINAL: dict[float, tuple[float, float]] = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}


@dataclass(frozen=True, kw_only=True)
class FurnitureBox:
    """底面中心＋本地寬深高的不可變盒子；margin_m 只用於建構時驗底面。

    tilt_deg 只准天雲與側板非零（前後傾角，度，絕對值小於 90）：繞本地寬度軸、以底面中心為支點，
    正號讓本地 +深度那一端抬高。0 度寬沿房間 x、深沿房間 y；yaw 逆時針轉。yaw 只有側板准任意有限角度。
    """

    kind: FurnitureKind | str
    width_m: float
    depth_m: float
    height_m: float
    bottom_center_m: Vec3
    margin_m: InitVar[float]
    yaw_deg: float = 0.0
    tilt_deg: float = 0.0

    def __post_init__(self, margin_m: float) -> None:
        margin = _margin(margin_m)
        try:
            kind = FurnitureKind(self.kind)
        except ValueError as exc:
            raise ValueError(f"未知家具種類：{self.kind!r}") from exc
        message = "第一版只收正放的盒子：繞垂直軸角度必須是數字 0／90／180／270 度"
        yaw = _number(self.yaw_deg, message)
        if yaw not in _CARDINAL and kind != FurnitureKind.SIDE_PANEL:
            raise ValueError(message)
        tilt = _number(self.tilt_deg, "家具傾角")
        if tilt != 0.0 and kind not in (FurnitureKind.CEILING_CLOUD, FurnitureKind.SIDE_PANEL):
            raise ValueError("只有天雲可以前後傾斜；其他家具只收正放")
        if not -90.0 < tilt < 90.0:
            raise ValueError("天雲傾角的絕對值必須小於 90 度" if kind == FurnitureKind.CEILING_CLOUD
                             else "側板傾角的絕對值必須小於 90 度")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "yaw_deg", yaw)
        object.__setattr__(self, "tilt_deg", tilt)
        for name in ("width_m", "depth_m", "height_m"):
            object.__setattr__(self, name, _positive(getattr(self, name), "家具尺寸"))
        bottom = _point(self.bottom_center_m, "底面中心")
        object.__setattr__(self, "bottom_center_m", bottom)
        if kind.grounded and abs(bottom[2]) > margin:
            raise ValueError("貼地家具的底面必須在地板接觸界線內")
        if not kind.grounded and self.minimum_m[2] <= margin:
            raise ValueError("懸空家具的底面必須高於地板並超過接觸界線")
        for low, high in zip(self.minimum_m, self.maximum_m, strict=True):
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError("家具尺寸在此座標無法表示有限的非退化盒子")

    @property
    def tilted(self) -> bool:
        """傾角非零。"""
        return self.tilt_deg != 0.0

    @property
    def rotated(self) -> bool:
        """傾角非零或偏角不是直角（只有側板會）才走本地座標；正放一律走房間軸算式。"""
        return self.tilt_deg != 0.0 or self.yaw_deg not in _CARDINAL

    @property
    def center_m(self) -> Vec3:
        """盒子體心的房間座標。"""
        return self._room_point(0.0, 0.0, self.height_m / 2.0)

    @property
    def axes(self) -> tuple[Vec3, Vec3, Vec3]:
        """本地寬、深、高三軸在房間座標的單位向量；直角查表，側板的任意偏角才用三角函數。"""
        cosine, sine = _yaw_cosine_sine(self.yaw_deg)
        tilt = math.radians(self.tilt_deg)
        ct, st = math.cos(tilt), math.sin(tilt)
        if not self.tilted:
            ct, st = 1.0, 0.0
        return ((cosine, sine, 0.0), (-sine * ct, cosine * ct, st), (sine * st, -cosine * st, ct))

    def local_coordinates(self, point: Vec3) -> Vec3:
        """點相對底面中心、沿本地寬深高三軸的座標。"""
        delta = (point[0] - self.bottom_center_m[0], point[1] - self.bottom_center_m[1],
                 point[2] - self.bottom_center_m[2])
        width, depth, height = self.axes
        return _dot(width, delta), _dot(depth, delta), _dot(height, delta)

    @property
    def local_bounds(self) -> tuple[Vec3, Vec3]:
        """本地座標的最小角與最大角。"""
        return ((-self.width_m / 2.0, -self.depth_m / 2.0, 0.0), (self.width_m / 2.0, self.depth_m / 2.0, self.height_m))

    def _room_point(self, along_width: float, along_depth: float, along_height: float) -> Vec3:
        width, depth, height = self.axes
        x, y, z = (origin + along_width * w + along_depth * d + along_height * h for origin, w, d, h in
                   zip(self.bottom_center_m, width, depth, height, strict=True))
        return x, y, z

    @property
    def corners_m(self) -> tuple[Vec3, ...]:
        """八個角的房間座標。"""
        return tuple(self._room_point(a * self.width_m / 2.0, b * self.depth_m / 2.0, c * self.height_m)
                     for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (0.0, 1.0))

    @property
    def extents_m(self) -> Vec3:
        """沿房間 x、y、z 的全長（不是房間尺寸）；直角轉向只交換寬深，轉過的盒子是外框。"""
        if self.rotated:
            low, high = self.minimum_m, self.maximum_m
            return high[0] - low[0], high[1] - low[1], high[2] - low[2]
        if self.yaw_deg in (90.0, 270.0):
            return self.depth_m, self.width_m, self.height_m
        return self.width_m, self.depth_m, self.height_m

    @property
    def minimum_m(self) -> Vec3:
        """房間座標最小角；桌板下方不算盒內。轉過的盒子是八個角的外框。"""
        if self.rotated:
            corners = self.corners_m
            return (min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners))
        x, y, z = self.bottom_center_m
        width, depth, _ = self.extents_m
        return x - width / 2.0, y - depth / 2.0, z

    @property
    def maximum_m(self) -> Vec3:
        """房間座標最大角；桌板下方不算盒內。轉過的盒子是八個角的外框。"""
        if self.rotated:
            corners = self.corners_m
            return (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners))
        x, y, z = self.bottom_center_m
        width, depth, height = self.extents_m
        return x + width / 2.0, y + depth / 2.0, z + height

    @property
    def faces(self) -> tuple[FurnitureFace, ...]:
        """六面按上、下、+x、−x、+y、−y 的固定順序回傳（斜盒子照沒傾斜時那一面命名）。

        側板改按 :class:`PanelFace` 的順序（正面、背面、上緣、下緣、寬度兩端），一律帶本地框架。"""
        if self.kind == FurnitureKind.SIDE_PANEL:
            return tuple(self._panel_face(name) for name in PanelFace)
        return tuple(self._face(direction) for direction in FaceDirection)

    def _panel_face(self, name: PanelFace) -> FurnitureFace:
        axes = self.axes
        sizes = (self.width_m, self.depth_m, self.height_m)
        axis, high = name.local_boundary
        offsets = [0.0, 0.0, self.height_m / 2.0]
        offsets[axis] = (sizes[axis] / 2.0 if axis < 2 else self.height_m) if high else (
            -sizes[axis] / 2.0 if axis < 2 else 0.0)
        first, second = (other for other in range(3) if other != axis)
        normal = axes[axis] if high else _scaled(axes[axis], -1.0)
        return FurnitureFace(name, self._room_point(offsets[0], offsets[1], offsets[2]),
                             (sizes[first], sizes[second]), (normal, axes[first], axes[second]))

    def _face(self, direction: FaceDirection) -> FurnitureFace:
        if self.tilted:
            return self._tilted_face(direction)
        low, high = self.minimum_m, self.maximum_m
        center = [low[axis] + (high[axis] - low[axis]) / 2.0 for axis in range(3)]
        center[direction.axis] = high[direction.axis] if direction.sign > 0.0 else low[direction.axis]
        first, second = direction.edge_axes
        lengths = self.extents_m
        return FurnitureFace(direction, (center[0], center[1], center[2]), (lengths[first], lengths[second]))

    def _tilted_face(self, direction: FaceDirection) -> FurnitureFace:
        width, depth, height = self.axes
        half = (self.width_m / 2.0, self.depth_m / 2.0, self.height_m / 2.0)
        if direction in (FaceDirection.TOP, FaceDirection.BOTTOM):
            top = direction == FaceDirection.TOP
            normal = height if top else _scaled(height, -1.0)
            center = self._room_point(0.0, 0.0, self.height_m if top else 0.0)
            return FurnitureFace(direction, center, (self.width_m, self.depth_m), (normal, width, depth))
        # 側面：本地寬度軸是房間的哪一軸、朝哪邊，照 yaw 推（寬度軸始終水平）。
        local = 0 if abs(_dot(width, _unit(direction.axis))) == 1.0 else 1
        axis_vector = (width, depth)[local]
        sign = direction.sign * _dot(_hint(local, self.yaw_deg), _unit(direction.axis))
        normal = _scaled(axis_vector, sign)
        offsets = [0.0, 0.0, half[2]]
        offsets[local] = sign * half[local]
        center = self._room_point(offsets[0], offsets[1], offsets[2])
        if local == 0:
            return FurnitureFace(direction, center, (self.depth_m, self.height_m), (normal, depth, height))
        return FurnitureFace(direction, center, (self.width_m, self.height_m), (normal, width, height))

    @property
    def exposed_faces(self) -> tuple[FurnitureFace, ...]:
        """貼地種類不露底面；懸空種類六面全部外露（決策紙第 16 條）。"""
        grounded = FurnitureKind(self.kind).grounded
        return tuple(face for face in self.faces if not grounded or face.direction != FaceDirection.BOTTOM)


def _scaled(vector: Vec3, factor: float) -> Vec3:
    return vector[0] * factor, vector[1] * factor, vector[2] * factor


def _yaw_cosine_sine(yaw: float) -> tuple[float, float]:
    """直角查表（逐位照舊）；其他角度（只有側板）用 cos、sin。"""
    if yaw in _CARDINAL:
        return _CARDINAL[yaw]
    radians = math.radians(yaw)
    return math.cos(radians), math.sin(radians)


def _hint(local: int, yaw: float) -> Vec3:
    """沒傾斜時本地寬（local=0）或深（local=1）軸的水平方向；側面命名與法向正負照它定。"""
    cosine, sine = _CARDINAL[yaw]
    return (cosine, sine, 0.0) if local == 0 else (-sine, cosine, 0.0)


def contact_margin_m(room_size_m: Vec3, *, contact_rel: float) -> float:
    """呼叫端讀登記簿的相對值，乘房間最長邊換成公尺；不讀檔、不內建尺。"""
    return _margin(max(_room_lengths(room_size_m)) * _margin(contact_rel))


def mirror_point(point: Vec3, face: FurnitureFace, *, margin_m: float) -> Vec3:
    """對面的無限平面精確鏡射；不夾在有限面內，不因接觸帶改點的位置。"""
    _margin(margin_m)
    xyz = list(_point(point, "鏡射點"))
    if face.frame is not None:
        normal = face.normal
        distance = _dot(normal, (xyz[0] - face.center_m[0], xyz[1] - face.center_m[1], xyz[2] - face.center_m[2]))
        return (_number(xyz[0] - 2.0 * distance * normal[0], "鏡像座標"),
                _number(xyz[1] - 2.0 * distance * normal[1], "鏡像座標"),
                _number(xyz[2] - 2.0 * distance * normal[2], "鏡像座標"))
    axis = face.upright_direction.axis
    xyz[axis] = _number(2.0 * face.center_m[axis] - xyz[axis], "鏡像座標")
    return xyz[0], xyz[1], xyz[2]


def _signed_distance(point: Vec3, face: FurnitureFace) -> float:
    """點在面朝外那一側的距離；正放的面照原本的單軸相減。"""
    if face.frame is None:
        direction = face.upright_direction
        axis = direction.axis
        return direction.sign * (point[axis] - face.center_m[axis])
    center = face.center_m
    return _dot(face.normal, (point[0] - center[0], point[1] - center[1], point[2] - center[2]))


def single_bounce_point(source: Vec3, receiver: Vec3, face: FurnitureFace, *, margin_m: float) -> Vec3 | None:
    """只找落在有限面內的一跳反射點；兩點都須深在外側，有限面含邊及邊外一份接觸帶。

    回 None 代表幾何鏡面點不在面上。有效交點保留真實位置，不把邊外接觸帶的點夾回面內。聲學路徑（票 #702 起）
    用 :func:`plane_bounce_point`：鏡面點滑出板邊時反射漸弱，不是整條不見。
    """
    hit = plane_bounce_point(source, receiver, face, margin_m=margin_m)
    if hit is None or any(abs(offset) > length / 2.0 + margin_m
                          for offset, length in zip(face.edge_offsets(hit), face.edge_lengths_m, strict=True)):
        return None
    return hit


def plane_bounce_point(source: Vec3, receiver: Vec3, face: FurnitureFace, *, margin_m: float) -> Vec3 | None:
    """面所在的無限平面上的鏡面反射點，可以落在有限面外；兩點都須深在外側，否則回 None。"""
    margin = _margin(margin_m)
    source, receiver = _point(source, "聲源"), _point(receiver, "接收點")
    if _signed_distance(source, face) <= margin or _signed_distance(receiver, face) <= margin:
        return None
    image = mirror_point(source, face, margin_m=margin)
    if face.frame is not None:
        return _tilted_bounce_point(image, receiver, face)
    axis = face.upright_direction.axis
    plane = face.center_m[axis]
    denominator = _number(receiver[axis] - image[axis], "反射線段方向")
    if denominator == 0.0:
        return None
    fraction = (plane - image[axis]) / denominator
    if not 0.0 < fraction < 1.0:
        return None
    hit = [(1.0 - fraction) * image[i] + fraction * receiver[i] for i in range(3)]
    hit[axis] = plane
    return _point((hit[0], hit[1], hit[2]), "反射點")


def _tilted_bounce_point(image: Vec3, receiver: Vec3, face: FurnitureFace) -> Vec3 | None:
    """斜面：鏡像到接收點的線段與平面的交點。"""
    image_side, receiver_side = _signed_distance(image, face), _signed_distance(receiver, face)
    denominator = _number(receiver_side - image_side, "反射線段方向")
    if denominator == 0.0:
        return None
    fraction = -image_side / denominator
    if not 0.0 < fraction < 1.0:
        return None
    hit = ((1.0 - fraction) * image[0] + fraction * receiver[0], (1.0 - fraction) * image[1] + fraction * receiver[1],
           (1.0 - fraction) * image[2] + fraction * receiver[2])
    return _point(hit, "反射點")


def _boundary_slack(point: Vec3) -> float:
    """斜面 margin=0 時面邊界回算的幾個 ulp 位差；只吸收浮點捨入，不放寬正式界線。"""
    return 4.0 * math.ulp(max(1.0, abs(point[0]), abs(point[1]), abs(point[2])))


def _deep_inside_exact(point: Vec3, box: FurnitureBox, margin: float) -> bool:
    if box.rotated:
        low, high = box.local_bounds
        return all(low + margin < coordinate < high - margin
                   for coordinate, low, high in zip(box.local_coordinates(point), low, high, strict=True))
    return all(low + margin < coordinate < high - margin
               for coordinate, low, high in zip(point, box.minimum_m, box.maximum_m, strict=True))


def _deep_inside(point: Vec3, box: FurnitureBox, margin: float) -> bool:
    if box.rotated:
        slack = _boundary_slack(point) if margin == 0.0 else 0.0
        low, high = box.local_bounds
        return all(lo + margin + slack < coordinate < hi - margin - slack
                   for coordinate, lo, hi in zip(box.local_coordinates(point), low, high, strict=True))
    return all(low + margin < coordinate < high - margin
               for coordinate, low, high in zip(point, box.minimum_m, box.maximum_m, strict=True))


def point_inside_box(point: Vec3, box: FurnitureBox, *, margin_m: float) -> bool:
    """每軸離兩面均嚴格超過界線才在內部；面、邊、角與接觸帶不算內部（斜盒子照本地軸）。"""
    return _deep_inside(_point(point, "待查點"), box, _margin(margin_m))


def _slab_interval(first_point: Vec3, last_point: Vec3, lows: Vec3, highs: Vec3,
                   shrink_m: float) -> tuple[float, float] | None:
    entering, leaving = 0.0, 1.0
    for first, last, low, high in zip(first_point, last_point, lows, highs, strict=True):
        low, high = low + shrink_m, high - shrink_m
        if low >= high:
            return None
        delta = _number(last - first, "線段方向")
        if delta == 0.0:
            if first <= low or first >= high:
                return None
            continue
        first_t, last_t = sorted(((low - first) / delta, (high - first) / delta))
        entering, leaving = max(entering, first_t), min(leaving, last_t)
        if entering >= leaving:
            return None
    return entering, leaving


def _tilted_face_boundary(box: FurnitureBox, direction: FaceDirection | PanelFace) -> tuple[int, bool]:
    """斜盒子某一面在本地座標對應的軸與上下界（True 代表上界）。"""
    if isinstance(direction, PanelFace):
        return direction.local_boundary
    if direction == FaceDirection.TOP:
        return 2, True
    if direction == FaceDirection.BOTTOM:
        return 2, False
    width, _depth, _height = box.axes
    local = 0 if abs(_dot(width, _unit(direction.axis))) == 1.0 else 1
    sign = direction.sign * _dot(_hint(local, box.yaw_deg), _unit(direction.axis))
    return local, sign > 0.0


def _snap_tilted_face_coordinate(coordinates: Vec3, lows: Vec3, highs: Vec3, slack: float,
                                 axis: int, is_high: bool) -> Vec3:
    """只把落在指定反射斜面內側幾個 ulp 的端點貼回該面那一側，不動其餘兩軸。"""
    if not all(lo - slack <= coordinate <= hi + slack
               for index, (coordinate, lo, hi) in enumerate(zip(coordinates, lows, highs, strict=True))
               if index != axis):
        return coordinates
    value = coordinates[axis]
    if is_high and highs[axis] - slack <= value < highs[axis]:
        snapped = highs[axis]
    elif not is_high and lows[axis] < value <= lows[axis] + slack:
        snapped = lows[axis]
    else:
        return coordinates
    out = list(coordinates)
    out[axis] = snapped
    return out[0], out[1], out[2]


def segment_interval(start: Vec3, end: Vec3, box: FurnitureBox, *, shrink_m: float) -> tuple[float, float] | None:
    """線段參數 t∈[0,1] 穿過盒子（每面往內縮 shrink_m）的開區間；不穿過回 None。

    逐軸夾 slab（平板）區間：正放盒子在房間座標，轉過的盒子在本地座標。平行軸在面上或面外、
    單點相交、零長度都回 None。
    """
    if start == end:
        return None
    if box.rotated:
        first_point, last_point = box.local_coordinates(start), box.local_coordinates(end)
        lows, highs = box.local_bounds
    else:
        first_point, last_point, lows, highs = start, end, box.minimum_m, box.maximum_m
    return _slab_interval(first_point, last_point, lows, highs, shrink_m)


def segment_blocked_by_box_direct(start: Vec3, end: Vec3, box: FurnitureBox, *, margin_m: float) -> bool:
    """一般線段遮擋檢查：不做零接觸帶斜面貼面與位差寬限，與主線嚴格開區間判定一致。"""
    margin = _margin(margin_m)
    start, end = _point(start, "線段端點"), _point(end, "線段端點")
    if _deep_inside_exact(start, box, margin) or _deep_inside_exact(end, box, margin):
        raise ValueError("線段端點在家具盒子內部超過接觸界線")
    return segment_interval(start, end, box, shrink_m=margin) is not None


def _reflection_endpoint_deep_inside(point: Vec3, box: FurnitureBox, margin: float,
                                     axis: int, is_high: bool) -> bool:
    if not (box.rotated and margin == 0.0):
        return _deep_inside_exact(point, box, margin)
    low, high = box.local_bounds
    slack = _boundary_slack(point)
    for index, (coordinate, lo, hi) in enumerate(zip(box.local_coordinates(point), low, high, strict=True)):
        lo_bound = lo + slack if (index == axis and not is_high) else lo
        hi_bound = hi - slack if (index == axis and is_high) else hi
        if not lo_bound < coordinate < hi_bound:
            return False
    return True


def segment_blocked_by_reflection(start: Vec3, end: Vec3, box: FurnitureBox, *, margin_m: float,
                                  reflection_point: Vec3, reflection_face: FurnitureFace) -> bool:
    """反射線段對該反射家具的遮擋檢查：僅允許正在查的反射點貼回它所在的反射面。"""
    margin = _margin(margin_m)
    start, end = _point(start, "線段端點"), _point(end, "線段端點")
    point = _point(reflection_point, "反射點")
    if reflection_face not in box.faces:
        raise ValueError("反射面不屬於該家具盒子")
    axis, is_high = _tilted_face_boundary(box, reflection_face.direction) if box.rotated else (0, False)
    start_inside = (_reflection_endpoint_deep_inside(start, box, margin, axis, is_high)
                    if start == point else _deep_inside_exact(start, box, margin))
    end_inside = (_reflection_endpoint_deep_inside(end, box, margin, axis, is_high)
                  if end == point else _deep_inside_exact(end, box, margin))
    if start_inside or end_inside:
        raise ValueError("線段端點在家具盒子內部超過接觸界線")
    if box.rotated and margin == 0.0:
        if start == end:
            return False
        lows, highs = box.local_bounds
        first_point = box.local_coordinates(start)
        last_point = box.local_coordinates(end)
        if start == point:
            first_point = _snap_tilted_face_coordinate(first_point, lows, highs, _boundary_slack(start), axis, is_high)
        if end == point:
            last_point = _snap_tilted_face_coordinate(last_point, lows, highs, _boundary_slack(end), axis, is_high)
        return _slab_interval(first_point, last_point, lows, highs, shrink_m=0.0) is not None
    return segment_interval(start, end, box, shrink_m=margin) is not None


def segment_blocked_by_box(start: Vec3, end: Vec3, box: FurnitureBox, *, margin_m: float) -> bool:
    """分軸夾開區間；擦面、單點相交、零長度不擋，深內部端點先拒收。

    一般線段不做零接觸帶斜面貼面與位差寬限；面上端點不造成遮擋，整段有任何非空區間
    穿過深內部仍擋，不跳過整顆反射家具。
    """
    margin = _margin(margin_m)
    start, end = _point(start, "線段端點"), _point(end, "線段端點")
    if _deep_inside_exact(start, box, margin) or _deep_inside_exact(end, box, margin):
        raise ValueError("線段端點在家具盒子內部超過接觸界線")
    return segment_interval(start, end, box, shrink_m=margin) is not None


def box_within_room(box: FurnitureBox, room_size_m: Vec3, *, margin_m: float) -> bool:
    """盒子各軸不得超出房間，牆外一份界線僅吸收浮點尾差。"""
    margin, lengths = _margin(margin_m), _room_lengths(room_size_m)
    return all(low >= -margin and high <= length + margin
               for low, high, length in zip(box.minimum_m, box.maximum_m, lengths, strict=True))


def boxes_too_close(first: FurnitureBox, second: FurnitureBox, *, margin_m: float) -> bool:
    """任一軸的間隙都不超過一份界線就算太近：貼面、貼邊、貼角與重疊都算，免得接縫漏線。

    牽涉側板、且任一顆是轉過的盒子時，「軸」是分離軸定理的 15 條（兩顆各三條本地軸加兩兩外積），見 :func:`box_gap_m`；
    其餘照原本的三軸外框算式（斜天雲的外框偏保守，既有方案的判定逐位不變）。"""
    margin = _margin(margin_m)
    if uses_true_box_gap(first, second):
        return box_gap_m(first, second) <= margin
    return all(max(low_a, low_b) - min(high_a, high_b) <= margin for low_a, high_a, low_b, high_b
               in zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))


def boxes_overlap(first: FurnitureBox, second: FurnitureBox, *, margin_m: float) -> bool:
    """三軸交集深度都超過一份界線才重疊；共面、共邊、共角不算。轉過的側板照分離軸（同 :func:`boxes_too_close`）。"""
    margin = _margin(margin_m)
    if uses_true_box_gap(first, second):
        return box_gap_m(first, second) < -margin
    return all(min(high_a, high_b) - max(low_a, low_b) > margin for low_a, high_a, low_b, high_b
               in zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))


def uses_true_box_gap(first: FurnitureBox, second: FurnitureBox) -> bool:
    """這一對要不要走真實盒對盒：至少一顆是側板，而且至少一顆轉過（非直角偏角或傾角）。"""
    panel = FurnitureKind.SIDE_PANEL in (first.kind, second.kind)
    return panel and (first.rotated or second.rotated)


# 兩條邊平行時外積是零向量，不當分離軸（那個方向已由兩顆的面法向涵蓋）；只是判退化，不是接觸容差。
_PARALLEL_CROSS = 1e-12


def _cross(first: Vec3, second: Vec3) -> Vec3:
    return (first[1] * second[2] - first[2] * second[1], first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


class OrientedSolid(Protocol):
    """分離軸只要體心、本地寬深高三條單位軸與三邊長；家具盒與 :class:`SolidBox` 都合用。"""

    @property
    def center_m(self) -> Vec3: ...

    @property
    def axes(self) -> tuple[Vec3, Vec3, Vec3]: ...

    @property
    def width_m(self) -> float: ...

    @property
    def depth_m(self) -> float: ...

    @property
    def height_m(self) -> float: ...


@dataclass(frozen=True)
class SolidBox:
    """不是家具的實心盒（喇叭箱體、腳架下方的空間，#2013）：體心、本地寬深高三軸（單位向量）與三邊長。

    只給 :func:`box_gap_m` 跟側板做真實盒對盒；不驗底面、不參與反射與遮擋。
    """

    center_m: Vec3
    axes: tuple[Vec3, Vec3, Vec3]
    width_m: float
    depth_m: float
    height_m: float

    @property
    def corners_m(self) -> tuple[Vec3, ...]:
        """八個角的房間座標。"""
        (wx, wy, wz), (dx, dy, dz), (hx, hy, hz) = self.axes
        cx, cy, cz = self.center_m
        corners = []
        for u, v, t in ((a * self.width_m / 2.0, b * self.depth_m / 2.0, c * self.height_m / 2.0)
                        for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)):
            corners.append((cx + u * wx + v * dx + t * hx, cy + u * wy + v * dy + t * hy, cz + u * wz + v * dz + t * hz))
        return tuple(corners)


def _projected_interval(box: OrientedSolid, axis: Vec3) -> tuple[float, float]:
    center = _dot(box.center_m, axis)
    radius = sum(abs(_dot(local, axis)) * size / 2.0
                 for local, size in zip(box.axes, (box.width_m, box.depth_m, box.height_m), strict=True))
    return center - radius, center + radius


def box_gap_m(first: OrientedSolid, second: OrientedSolid) -> float:
    """真實盒對盒的分離軸間隙（公尺）：15 條分離軸上「較大下緣減較小上緣」的最大值。

    正值代表沿那條軸分得開（真實距離至少這麼多）；負值代表每條軸都重疊，絕對值是最淺那一條的重疊深度。
    跟正放盒子的三軸外框算式同一個定義，只是軸換成兩顆盒子自己的本地軸與兩兩外積，旋轉的盒子不會因外框膨脹而誤判。
    兩邊都可以是 :class:`SolidBox`（喇叭箱體、腳架下方的空間跟側板比，#2013 第 1 輪審查 F1、F2），算式一樣。
    """
    candidates: list[Vec3] = [*first.axes, *second.axes]
    for edge_first in first.axes:
        for edge_second in second.axes:
            cross = _cross(edge_first, edge_second)
            length = math.sqrt(_dot(cross, cross))
            if length > _PARALLEL_CROSS:
                candidates.append(_scaled(cross, 1.0 / length))
    gap = -math.inf
    for axis in candidates:
        low_a, high_a = _projected_interval(first, axis)
        low_b, high_b = _projected_interval(second, axis)
        gap = max(gap, max(low_a, low_b) - min(high_a, high_b))
    return gap
