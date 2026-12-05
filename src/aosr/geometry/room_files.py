"""上傳的房間模型檔照副檔名讀：Rhino 標準檔（.3dm）或 SketchUp 匯出的 COLLADA（.dae，老闆 12-05）。"""
from __future__ import annotations

from pathlib import Path

from aosr.geometry.dae_room import read_dae_room
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.room_shell import RoomShell

DAE_SUFFIX = ".dae"


def looks_like_dae(content: bytes) -> bool:
    """上傳的內容是不是 COLLADA：XML 開頭、前面幾 KB 裡有 COLLADA 根節點（Rhino 檔是二進位，不會這樣開頭）。"""
    head = content[:4096].lstrip(b"\xef\xbb\xbf \t\r\n")
    return head.startswith(b"<") and b"<COLLADA" in head


def read_room_file(path: Path, max_file_bytes: int, coplanar_angle_deg: float, weld_m: float) -> RoomShell:
    """照副檔名讀一份房間模型檔；兩種讀出來的房間殼一樣，之後的匯入檢查與計算不分。"""
    if path.suffix.lower() == DAE_SUFFIX:
        return read_dae_room(path, max_file_bytes, weld_m)
    return read_rhino_room(path, max_file_bytes, coplanar_angle_deg, weld_m)
