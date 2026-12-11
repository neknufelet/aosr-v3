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
盒子之間太近的判斷則偏保守（外框貼到就算太近）。
"""
from __future__ import annotations

import math
from dataclasses import InitVar, dataclass
from enum import StrEnum
from numbers import Real
from typing import TypeAlias


Vec3: TypeAlias = tuple[float, float, float]


class FurnitureKind(StrEnum):
    """家具種類；沙發／座椅貼地，其餘只表示懸空的板。"""

    SOFA = "sofa"
    CHAIR = "chair"
    COFFEE_TABLE = "coffee_table"
    DESK = "desk"
    CEILING_CLOUD = "ceiling_cloud"

    @property
    def grounded(self) -> bool:
        """底面是否須在地板接觸帶內。"""
        return self in (FurnitureKind.SOFA, FurnitureKind.CHAIR)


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

    frame 是 None 時法向與兩條單位邊由房間方向推得（正放盒子）；斜天雲的面給
    (朝外法向, 第一條邊, 第二條邊) 三個單位向量，direction 只剩名字（照沒傾斜時那一面叫）。
    """

    direction: FaceDirection
    center_m: Vec3
    edge_lengths_m: tuple[float, float]
    frame: tuple[Vec3, Vec3, Vec3] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", FaceDirection(self.direction))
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
    def normal(self) -> Vec3:
        """朝外法向（房間座標的單位向量）。"""
        if self.frame is not None:
            return self.frame[0]
        return _unit(self.direction.axis, self.direction.sign)

    @property
    def edge_units(self) -> tuple[Vec3, Vec3]:
        """兩條邊的單位向量；正放的面按房間軸序取正向，不宣稱為有向表面框架。"""
        if self.frame is not None:
            return self.frame[1], self.frame[2]
        first, second = self.direction.edge_axes
        return _unit(first), _unit(second)

    def edge_offsets(self, point: Vec3) -> tuple[float, float]:
        """點相對面中心、沿兩條邊的位移；給反射點在不在面內與離邊多遠用。"""
        if self.frame is None:
            first, second = self.direction.edge_axes
            return point[first] - self.center_m[first], point[second] - self.center_m[second]
        delta = (point[0] - self.center_m[0], point[1] - self.center_m[1], point[2] - self.center_m[2])
        return _dot(self.frame[1], delta), _dot(self.frame[2], delta)


_CARDINAL: dict[float, tuple[float, float]] = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}


@dataclass(frozen=True, kw_only=True)
class FurnitureBox:
    """底面中心＋本地寬深高的不可變盒子；margin_m 只用於建構時驗底面。

    tilt_deg 只准天雲非零（前後傾角，度，絕對值小於 90）：繞本地寬度軸、以底面中心為支點，
    正號讓本地 +深度那一端抬高。0 度寬沿房間 x、深沿房間 y；yaw 逆時針轉。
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
        if yaw not in (0.0, 90.0, 180.0, 270.0):
            raise ValueError(message)
        tilt = _number(self.tilt_deg, "家具傾角")
        if tilt != 0.0 and kind != FurnitureKind.CEILING_CLOUD:
            raise ValueError("只有天雲可以前後傾斜；其他家具只收正放")
        if not -90.0 < tilt < 90.0:
            raise ValueError("天雲傾角的絕對值必須小於 90 度")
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
        """傾角非零才走本地座標；零度一律走房間軸算式。"""
        return self.tilt_deg != 0.0

    @property
    def axes(self) -> tuple[Vec3, Vec3, Vec3]:
        """本地寬、深、高三軸在房間座標的單位向量。"""
        cosine, sine = _CARDINAL[self.yaw_deg]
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
        """沿房間 x、y、z 的全長（不是房間尺寸）；直角轉向只交換寬深，斜盒子是外框。"""
        if self.tilted:
            low, high = self.minimum_m, self.maximum_m
            return high[0] - low[0], high[1] - low[1], high[2] - low[2]
        if self.yaw_deg in (90.0, 270.0):
            return self.depth_m, self.width_m, self.height_m
        return self.width_m, self.depth_m, self.height_m

    @property
    def minimum_m(self) -> Vec3:
        """房間座標最小角；桌板下方不算盒內。斜盒子是八個角的外框。"""
        if self.tilted:
            corners = self.corners_m
            return (min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners))
        x, y, z = self.bottom_center_m
        width, depth, _ = self.extents_m
        return x - width / 2.0, y - depth / 2.0, z

    @property
    def maximum_m(self) -> Vec3:
        """房間座標最大角；桌板下方不算盒內。斜盒子是八個角的外框。"""
        if self.tilted:
            corners = self.corners_m
            return (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners))
        x, y, z = self.bottom_center_m
        width, depth, height = self.extents_m
        return x + width / 2.0, y + depth / 2.0, z + height

    @property
    def faces(self) -> tuple[FurnitureFace, ...]:
        """六面按上、下、+x、−x、+y、−y 的固定順序回傳（斜盒子照沒傾斜時那一面命名）。"""
        return tuple(self._face(direction) for direction in FaceDirection)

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
    axis = face.direction.axis
    xyz[axis] = _number(2.0 * face.center_m[axis] - xyz[axis], "鏡像座標")
    return xyz[0], xyz[1], xyz[2]


def _signed_distance(point: Vec3, face: FurnitureFace) -> float:
    """點在面朝外那一側的距離；正放的面照原本的單軸相減。"""
    if face.frame is None:
        axis = face.direction.axis
        return face.direction.sign * (point[axis] - face.center_m[axis])
    center = face.center_m
    return _dot(face.normal, (point[0] - center[0], point[1] - center[1], point[2] - center[2]))


def single_bounce_point(source: Vec3, receiver: Vec3, face: FurnitureFace, *, margin_m: float) -> Vec3 | None:
    """只找一跳反射點；兩點都須深在外側，有限面含邊及邊外一份接觸帶。

    回 None 代表没有該反射。有效交點保留真實位置，不把邊外接觸帶的點夾回面內；
    沒有在這裡檢查其他家具遮擋，後續呼叫端須對實際折線每一段呼叫遮擋零件。
    """
    margin = _margin(margin_m)
    source, receiver = _point(source, "聲源"), _point(receiver, "接收點")
    if _signed_distance(source, face) <= margin or _signed_distance(receiver, face) <= margin:
        return None
    image = mirror_point(source, face, margin_m=margin)
    if face.frame is not None:
        return _tilted_bounce_point(image, receiver, face, margin)
    axis = face.direction.axis
    plane = face.center_m[axis]
    denominator = _number(receiver[axis] - image[axis], "反射線段方向")
    if denominator == 0.0:
        return None
    fraction = (plane - image[axis]) / denominator
    if not 0.0 < fraction < 1.0:
        return None
    hit = [(1.0 - fraction) * image[i] + fraction * receiver[i] for i in range(3)]
    hit[axis] = plane
    for edge_axis, length in zip(face.direction.edge_axes, face.edge_lengths_m, strict=True):
        if abs(hit[edge_axis] - face.center_m[edge_axis]) > length / 2.0 + margin:
            return None
    return _point((hit[0], hit[1], hit[2]), "反射點")


def _tilted_bounce_point(image: Vec3, receiver: Vec3, face: FurnitureFace, margin: float) -> Vec3 | None:
    """斜面：鏡像到接收點的線段與平面的交點，再看落不落在有限面（含一份接觸帶）內。"""
    image_side, receiver_side = _signed_distance(image, face), _signed_distance(receiver, face)
    denominator = _number(receiver_side - image_side, "反射線段方向")
    if denominator == 0.0:
        return None
    fraction = -image_side / denominator
    if not 0.0 < fraction < 1.0:
        return None
    hit = ((1.0 - fraction) * image[0] + fraction * receiver[0], (1.0 - fraction) * image[1] + fraction * receiver[1],
           (1.0 - fraction) * image[2] + fraction * receiver[2])
    for offset, length in zip(face.edge_offsets(hit), face.edge_lengths_m, strict=True):
        if abs(offset) > length / 2.0 + margin:
            return None
    return _point(hit, "反射點")


def _boundary_slack(point: Vec3) -> float:
    """斜面 margin=0 時面邊界回算的幾個 ulp 位差；只吸收浮點捨入，不放寬正式界線。"""
    return 4.0 * math.ulp(max(1.0, abs(point[0]), abs(point[1]), abs(point[2])))


def _deep_inside_exact(point: Vec3, box: FurnitureBox, margin: float) -> bool:
    if box.tilted:
        low, high = box.local_bounds
        return all(low + margin < coordinate < high - margin
                   for coordinate, low, high in zip(box.local_coordinates(point), low, high, strict=True))
    return all(low + margin < coordinate < high - margin
               for coordinate, low, high in zip(point, box.minimum_m, box.maximum_m, strict=True))


def _deep_inside(point: Vec3, box: FurnitureBox, margin: float) -> bool:
    if box.tilted:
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


def _tilted_face_boundary(box: FurnitureBox, direction: FaceDirection) -> tuple[int, bool]:
    """斜盒子某一面在本地座標對應的軸與上下界（True 代表上界）。"""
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


def _snap_tilted_single_face_interior(coordinates: Vec3, lows: Vec3, highs: Vec3, slack: float) -> Vec3:
    """未指定反射面時的保守貼面：端點須在盒內且只靠近單一斜面，不貼盒外或跨邊端點。"""
    if not all(lo <= coordinate <= hi for coordinate, lo, hi in zip(coordinates, lows, highs, strict=True)):
        return coordinates
    near = [index for index, (coordinate, lo, hi) in enumerate(zip(coordinates, lows, highs, strict=True))
            if lo < coordinate <= lo + slack or hi - slack <= coordinate < hi]
    if len(near) != 1:
        return coordinates
    axis = near[0]
    if coordinates[axis] <= lows[axis] + slack:
        return _snap_tilted_face_coordinate(coordinates, lows, highs, slack, axis, is_high=False)
    return _snap_tilted_face_coordinate(coordinates, lows, highs, slack, axis, is_high=True)


def segment_interval(start: Vec3, end: Vec3, box: FurnitureBox, *, shrink_m: float) -> tuple[float, float] | None:
    """線段參數 t∈[0,1] 穿過盒子（每面往內縮 shrink_m）的開區間；不穿過回 None。

    逐軸夾 slab（平板）區間：正放盒子在房間座標，斜盒子在本地座標。平行軸在面上或面外、
    單點相交、零長度都回 None。
    """
    if start == end:
        return None
    if box.tilted:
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
    if not (box.tilted and margin == 0.0):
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
    axis, is_high = _tilted_face_boundary(box, reflection_face.direction) if box.tilted else (0, False)
    start_inside = (_reflection_endpoint_deep_inside(start, box, margin, axis, is_high)
                    if start == point else _deep_inside_exact(start, box, margin))
    end_inside = (_reflection_endpoint_deep_inside(end, box, margin, axis, is_high)
                  if end == point else _deep_inside_exact(end, box, margin))
    if start_inside or end_inside:
        raise ValueError("線段端點在家具盒子內部超過接觸界線")
    if box.tilted and margin == 0.0:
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

    面上端點不造成遮擋；整段有任何非空區間穿過深內部仍擋，不跳過整顆反射家具。
    """
    margin = _margin(margin_m)
    start, end = _point(start, "線段端點"), _point(end, "線段端點")
    if _deep_inside(start, box, margin) or _deep_inside(end, box, margin):
        raise ValueError("線段端點在家具盒子內部超過接觸界線")
    if box.tilted and margin == 0.0:
        if start == end:
            return False
        lows, highs = box.local_bounds
        first_point = _snap_tilted_single_face_interior(box.local_coordinates(start), lows, highs,
                                                         _boundary_slack(start))
        last_point = _snap_tilted_single_face_interior(box.local_coordinates(end), lows, highs,
                                                        _boundary_slack(end))
        return _slab_interval(first_point, last_point, lows, highs, shrink_m=0.0) is not None
    return segment_interval(start, end, box, shrink_m=margin) is not None


def box_within_room(box: FurnitureBox, room_size_m: Vec3, *, margin_m: float) -> bool:
    """盒子各軸不得超出房間，牆外一份界線僅吸收浮點尾差。"""
    margin, lengths = _margin(margin_m), _room_lengths(room_size_m)
    return all(low >= -margin and high <= length + margin
               for low, high, length in zip(box.minimum_m, box.maximum_m, lengths, strict=True))


def boxes_too_close(first: FurnitureBox, second: FurnitureBox, *, margin_m: float) -> bool:
    """任一軸的間隙都不超過一份界線就算太近：貼面、貼邊、貼角與重疊都算，免得接縫漏線。"""
    margin = _margin(margin_m)
    return all(max(low_a, low_b) - min(high_a, high_b) <= margin for low_a, high_a, low_b, high_b
               in zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))


def boxes_overlap(first: FurnitureBox, second: FurnitureBox, *, margin_m: float) -> bool:
    """三軸交集深度都超過一份界線才重疊；共面、共邊、共角不算。"""
    margin = _margin(margin_m)
    return all(min(high_a, high_b) - max(low_a, low_b) > margin for low_a, high_a, low_b, high_b
               in zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))
