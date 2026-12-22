"""小俯視圖考卷用的合成面清單（#2099）：幾邊形的房間都有，數字是考卷自己編的，不是任何真實房間。

一面是 ``{key, letter, name, edge}``，跟頁面 ``zoneFaces()`` 給的同一種：牆照順時針排、A 是前牆，地板、天花排最後、沒有邊。
產品的房間最多 8 面直牆；更多面的只在這裡給，考的是「排得開、點得到」，不是房間存不存得了。"""
from __future__ import annotations

import math

Face = dict[str, object]
Point = tuple[float, float]
WIDTH, DEPTH = 5.6, 4.4
CORNER_NAMES = ("右前斜牆", "右後斜牆", "左後斜牆", "左前斜牆")
SIDE_NAMES = ("前牆", "右牆", "後牆", "左牆")


def _ring(cuts: tuple[float, float, float, float], steps: int) -> tuple[list[Point], list[str]]:
    """從前牆左端起、順時針一圈的點與每一段的名字；``cuts`` 是右前、右後、左後、左前各切多少，一個角切成 ``steps`` 段斜牆。"""
    corners = ((WIDTH, 0.0), (WIDTH, DEPTH), (0.0, DEPTH), (0.0, 0.0))
    along = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    points: list[Point] = []
    names: list[str] = []
    for index, ((x, y), cut) in enumerate(zip(corners, cuts, strict=True)):
        (ax, ay), (bx, by) = along[index], along[(index + 1) % 4]
        names.append(SIDE_NAMES[index])
        if not cut:
            points.append((x, y))
            continue
        centre = (x - ax * cut + bx * cut, y - ay * cut + by * cut)
        for step in range(steps + 1):
            turn = math.pi / 2 * step / steps
            points.append((centre[0] - bx * cut * math.cos(turn) + ax * cut * math.sin(turn),
                           centre[1] - by * cut * math.cos(turn) + ay * cut * math.sin(turn)))
        names += [CORNER_NAMES[index]] * steps
    return [points[-1], *points[:-1]], names


def faces(cuts: tuple[float, float, float, float] = (0, 0, 0, 0), *, steps: int = 1, turns: int = 0, against: bool = False) -> list[Face]:
    """``turns``：整間在方案座標裡轉幾個直角（前牆在 x0、yL、xL、y0 哪一面）。方案座標 y 往上，所以先翻過來再轉。
    ``against``：每一段的兩個端點倒過來給（產品就是這樣給的）；面的順序不變。"""
    points, names = _ring(cuts, steps)

    def placed(point: Point) -> list[float]:
        x, y = point[0], -point[1]
        for _ in range(turns):
            x, y = -y, x
        return [round(x, 6), round(y, 6)]

    ends = [[placed(points[index]), placed(points[(index + 1) % len(points)])] for index in range(len(names))]
    walls: list[Face] = [{"key": f"wall-{index}", "name": name, "edge": ends[index][::-1] if against else ends[index]} for index, name in enumerate(names)]
    flat: list[Face] = [{"key": "floor", "name": "地板", "edge": None}, {"key": "ceiling", "name": "天花", "edge": None}]
    return [{**face, "letter": chr(ord("A") + index)} for index, face in enumerate([*walls, *flat])]
