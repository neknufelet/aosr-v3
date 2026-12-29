"""切牆時用來比對新舊分界的矩形幾何。"""
from aosr.geometry.zone_fill import Box


def join_marks(marks: list[tuple[Box, str, str]], box: Box, old: str, new: str) -> None:
    """同一對來源的相鄰矩形併成一條標記；不跨過沒變的區或畫框。"""
    for index, (previous, before, after) in enumerate(marks):
        if (old, new) != (before, after) or box.id != previous.id:
            continue
        if box.u_m == previous.u_m and (box.v_m[0] == previous.v_m[1] or box.v_m[1] == previous.v_m[0]):
            joined = Box(id=box.id, u_m=box.u_m, v_m=(min(box.v_m[0], previous.v_m[0]), max(box.v_m[1], previous.v_m[1])))
        elif box.v_m == previous.v_m and (box.u_m[0] == previous.u_m[1] or box.u_m[1] == previous.u_m[0]):
            joined = Box(id=box.id, v_m=box.v_m, u_m=(min(box.u_m[0], previous.u_m[0]), max(box.u_m[1], previous.u_m[1])))
        else:
            continue
        marks.pop(index)
        join_marks(marks, joined, old, new)
        return
    marks.append((box, old, new))


def across_seam(first: tuple[float, float], second: tuple[float, float], seam: float, tol: float) -> bool:
    """兩區在同一軸上分居 ``seam`` 兩側且都貼著這條線（容差內）。"""
    return ((abs(first[0] - seam) <= tol and abs(second[1] - seam) <= tol)
            or (abs(first[1] - seam) <= tol and abs(second[0] - seam) <= tol))


def door_head_strip(strip: Box, old: Box, new: Box, before: Box, after: Box,
                    min_side: float, tol: float) -> bool:
    """水平平移落地門時，辨認門楣高度接出的窄條。"""
    if not sliding_floor_door(before, after, tol):
        return False
    head = before.v_m[1]
    if head not in (*old.v_m, *new.v_m) or max(old.v_m[1], new.v_m[1]) <= head:
        return False
    return strip.u_m[1] - strip.u_m[0] < min_side - tol


def sliding_floor_door(before: Box, after: Box, tol: float) -> bool:
    """落地框只沿水平方向平移，框的寬高維持原值。"""
    return not (before.v_m != after.v_m or before.u_m == after.u_m or before.v_m[0] != 0.0
            or abs((before.u_m[1] - before.u_m[0]) - (after.u_m[1] - after.u_m[0])) > tol)


def head_seam_meets_frame(strip: Box, old: Box, new: Box, before: Box, after: Box, tol: float) -> bool:
    """門楣上的相鄰區，舊界必須在同一條框邊平移的路上，窄條的另一端就是新框邊。"""
    if abs(strip.v_m[0] - before.v_m[1]) > tol:
        return False
    for old_edge, new_edge in zip(before.u_m, after.u_m):
        for seam, end in (strip.u_m, strip.u_m[::-1]):
            low, high = sorted((old_edge, new_edge))
            if (abs(new_edge - end) <= tol and low - tol <= seam <= high + tol
                    and across_seam(old.u_m, new.u_m, seam, tol)):
                return True
    return False


def side_seam_meets_frame(strip: Box, old: Box, new: Box, after: Box, min_side: float, tol: float) -> bool:
    """窗的延長線可把門側窄條切成幾段，各段仍以同一側框邊判定。"""
    if strip.u_m[1] - strip.u_m[0] >= min_side - tol:
        return False
    return any(abs(end - edge) <= tol and across_seam(old.u_m, new.u_m, seam, tol)
               for seam, end in (strip.u_m, strip.u_m[::-1]) for edge in after.u_m)


def door_covers_part_of_fill(door: Box, fill: Box, tol: float) -> bool:
    """門往原區內移，兩軸都須有實際重疊，擦到邊不算擠窄原區。"""
    return all(min(frame[1], zone[1]) - max(frame[0], zone[0]) > tol
               for frame, zone in zip((door.u_m, door.v_m), (fill.u_m, fill.v_m)))


def frame_splits_head_fill(strip: Box, fill: Box, door: Box, tol: float) -> bool:
    """新門側線延伸到門楣，從中間切開正貼著門頂的原區。"""
    head = door.v_m[1]
    if any(abs(bottom - head) > tol for bottom in (strip.v_m[0], fill.v_m[0])):
        return False
    return any(fill.u_m[0] + tol < edge < fill.u_m[1] - tol
               and any(abs(end - edge) <= tol for end in strip.u_m)
               for edge in door.u_m)


def window_seam_meets_frame(strip: Box, old: Box, new: Box, before: Box, after: Box,
                            min_side: float, tol: float) -> bool:
    """平移離地框時，窄條的一端是新框延長線，另一端是兩個舊補滿區共用的分界。"""
    axes = tuple(zip((strip.u_m, strip.v_m), (old.u_m, old.v_m), (new.u_m, new.v_m),
                     (before.u_m, before.v_m), (after.u_m, after.v_m), strict=True))
    if before.v_m[0] <= tol or any(abs((target[1] - origin[1]) - (target[0] - origin[0])) > tol
                                   for _, _, _, origin, target in axes):
        return False
    return any(
        span[1] - span[0] < min_side - tol and abs(target[0] - origin[0]) > tol
        and any(abs(end - edge) <= tol and across_seam(first, second, seam, tol)
                for seam, end in (span, span[::-1]) for edge in target)
        for span, first, second, origin, target in axes
    )
