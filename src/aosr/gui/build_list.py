"""結果頁第一層的施工清單（#1342 04 結果）：改過的區照「做法＋總厚度」併成一行，寫貼哪裡與面積。

只讀原牆基準推出來的逐區（:class:`~aosr.gui.zone_result.Baseline`），跟逐區表同一份；設計跟原牆一樣的區不列。切角房改過的斜牆
也列（4a-01），貼哪裡寫角名、3D 照斜牆兩端塗。
名字照逐區表的叫法（材料庫對得到就用材料庫的名字，對不到就照層的參數組）。厚度只加有厚度的層（棉、空腔、孔板、填了板厚的薄板），
沒填板厚的薄板、布、固定阻抗、實測表沒有厚度，那一格空著。數字只是給人看的收位，不進任何計算。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from aosr.gui.material_names import material_name, scattered_material_name, scattering_numbers
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_result import Baseline
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, Layer, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer, SlottedLayer,
    SurfaceMaterial, layer_depth_m)
from aosr.materials.library import LibraryEntry
from aosr.materials.scattering import MaterialScattering
from aosr.reporting.scheme import Scheme

# 牆的順序：照人在房間裡看的順序排「貼哪裡」那一格；切角房的斜牆排在六面後面。
_WALL_ORDER = ("x0", "xL", "y0", "yL", "ceiling", "floor", *CORNER_WORDS)


class BuildPatch(BaseModel):
    """一塊要貼的地方（方案座標：牆名、u、v 兩段，公尺）：結果頁的小 3D 照它塗實心。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    wall: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    # 切角房的斜牆（``wall`` 是角名）：地板上兩端的房間座標，u 沿這一段量、v 是高度。六面牆沒有，不寫出來。
    ends_m: tuple[tuple[float, float], tuple[float, float]] | None = Field(default=None, exclude_if=lambda value: value is None)


class BuildRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    depth_text: str
    method_text: str
    where_text: str
    area_text: str
    patches: tuple[BuildPatch, ...]


class BuildList(BaseModel):
    """``lead_text`` 是結論那一句的開頭（「貼 37.5 m² 以後」）；沒有改過的區時整份不給。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    lead_text: str
    rows: tuple[BuildRow, ...]


def _layers(material: SurfaceMaterial) -> tuple[Layer, ...]:
    return tuple(material.layers) if isinstance(material, MountedOnWall | Assembly) else ()


def depth_m(material: SurfaceMaterial) -> float | None:
    """從牆面算出來多厚：有厚度的層加起來（薄板填了板厚也算）；一層都沒有厚度（固定阻抗、實測表、沒填板厚的薄板）回 None。"""
    thick = tuple(layer_depth_m(layer) for layer in _layers(material)
                  if isinstance(layer, PorousLayer | AirLayer | MicroPerforatedLayer | PerforatedLayer | SlottedLayer)
                  or (isinstance(layer, BoardLayer) and layer.thickness_m is not None))
    return sum(thick) if thick else None


@dataclass(frozen=True)
class _Piece:
    """施工清單的一塊：一區或一面斜牆（面積是真的在房間殼上的那一份）。"""

    wall: str
    design: SurfaceMaterial
    area_m2: float
    patch: BuildPatch
    # 區與斜牆都帶設計散射：散射不同不併成一行，名字照材料與散射都相同的那一筆（第 3 組 2-16）。
    scattering: MaterialScattering | None = None
    scattering_known: bool = False
    area_known: bool = True


def _name(piece: _Piece, library: Sequence[LibraryEntry]) -> str:
    if piece.scattering_known:
        return scattered_material_name(piece.design, piece.scattering, library).text
    return material_name(piece.design, library).text


def _pieces(baseline: Baseline) -> tuple[_Piece, ...]:
    """改過的區與改過的斜牆；整塊被平面裁掉的區不用施工，不進清單（#1140 r2-N1）。斜牆改了也要列（4a-01）。"""
    zones = tuple(_Piece(zone.wall, zone.design, zone.area_m2, BuildPatch(wall=zone.wall, u_m=zone.u_m, v_m=zone.v_m),
                         zone.design_scattering, scattering_known=True, area_known=zone.area_known)
                  for zone in baseline.zones if zone.design != zone.baseline and (not zone.area_known or zone.area_m2 > 0.0))
    corners = tuple(_Piece(corner.corner, corner.design, corner.area_m2, BuildPatch(
        wall=corner.corner, u_m=(0.0, corner.area_m2 / corner.height_m), v_m=(0.0, corner.height_m), ends_m=corner.ends_m),
        corner.design_scattering, scattering_known=True)
        for corner in baseline.corners if (corner.design != corner.baseline
            or scattering_numbers(corner.design_scattering) != scattering_numbers(corner.baseline_scattering)) and corner.area_m2 > 0.0)
    return zones + corners


def _where(pieces: Sequence[_Piece], names: dict[str, str]) -> str:
    counts: dict[str, int] = {}
    for piece in pieces:
        counts[piece.wall] = counts.get(piece.wall, 0) + 1
    ordered = sorted(counts, key=lambda wall: _WALL_ORDER.index(wall) if wall in _WALL_ORDER else len(_WALL_ORDER))
    return "、".join(names.get(wall, wall) + (f" {counts[wall]} 塊" if counts[wall] > 1 else "") for wall in ordered)


def _cm(value_m: float) -> str:
    return f"{float(f'{value_m * 100:.1f}'):g} cm"


def _method_key(material: SurfaceMaterial) -> str:
    """同一個做法的鍵：貼在原牆上的只看貼上去的那幾層（原牆不一樣、貼的一樣，照樣是同一行施工），其餘看整份材料。"""
    if isinstance(material, MountedOnWall):
        return json.dumps([layer.model_dump(mode="json") for layer in material.layers], sort_keys=True)
    return material.model_dump_json()


def build_list(baseline: Baseline, scheme: Scheme, library: Sequence[LibraryEntry]) -> BuildList | None:
    """改過的區（與切角房改過的斜牆）併成施工清單：同一個做法（名字一樣）一行，厚的排前面、沒有厚度的排最後。"""
    changed = _pieces(baseline)
    if not changed:
        return None
    # 名字一樣、做法不一樣（例如孔徑開孔率相同、厚度不同的圓孔板）不准併成一行：總深只照第一塊、面積全掛在它底下
    # （Astra 補審第十批 #1120 r2-N1）。一行＝同一個名字而且同一份做法。
    # 散射不同也不併：阻抗相同、散射不同的兩種材料是兩種東西，面積不准全算到第一種（Astra 審第二步第 3 組 2-16）。
    groups: dict[tuple[str, str, str], list[_Piece]] = {}
    for piece in changed:
        # 散射只比數字、不比出處文字（跟 03 換材料同一套判法，丙丁 Fable L1）：只差出處的兩區照樣併成一行。
        scattering = repr(scattering_numbers(piece.scattering))
        groups.setdefault((_name(piece, library), _method_key(piece.design), scattering), []).append(piece)
    names = wall_words(scheme) | CORNER_WORDS

    def order(item: tuple[tuple[str, str, str], list[_Piece]]) -> tuple[float, str, str, str]:
        depth = depth_m(item[1][0].design)
        return (-(depth if depth is not None else -1.0), *item[0])

    rows = tuple(BuildRow(
        depth_text="" if (depth := depth_m(pieces[0].design)) is None else _cm(depth),
        method_text=key[0], where_text=_where(pieces, names),
        area_text=f"{sum(piece.area_m2 for piece in pieces):.1f} m²" if all(piece.area_known for piece in pieces) else "面積算不出來",
        patches=tuple(piece.patch for piece in pieces))
        for key, pieces in sorted(groups.items(), key=order))
    total = sum(piece.area_m2 for piece in changed)
    lead = f"貼 {total:.1f} m² 以後" if all(piece.area_known for piece in changed) else "改過的區面積算不出來"
    return BuildList(lead_text=lead, rows=rows)
