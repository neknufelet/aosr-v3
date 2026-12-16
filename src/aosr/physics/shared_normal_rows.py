"""長方形房間細軸的垂直入射阻抗：同一個候選只求一次，逐對喇叭與座位共用（#1974）。

``WallReflectionSources`` 住在 ``wall_reflections``，那一支在有限元素分片身分（fem-v1）的閉包裡，改了低頻分片要重解，
所以在這裡包一層：阻抗沿用算好的那一份，構造註記照原本的時機併進每一對自己的註記，其餘求值全部照舊。
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote
from aosr.physics.wall_reflections import WallReflectionSources
from aosr.physics.wall_surfaces import merge_construction_notes

Notes = tuple[tuple[Wall, tuple[ConstructionNote, ...]], ...]
WholeRow = float | None | tuple[complex, ...]
ZoneRows = dict[str, float | tuple[complex, ...]]


@dataclass(frozen=True)
class SharedNormalRows:
    """一條頻率軸的垂直入射列與求值時產生的註記；整面與分區兩種讀法各存自己那一份。"""

    frequencies_hz: tuple[float, ...]
    whole: dict[str, tuple[complex, ...]] | None
    partition: tuple[dict[Wall, WholeRow], dict[Wall, ZoneRows]] | None
    notes: Notes

    @classmethod
    def of(cls, sources: WallReflectionSources) -> SharedNormalRows:
        """照反射來源自己的讀法求一次；註記收進乾淨的一份，不碰來源原本的註記。"""
        notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
        clean = replace(sources, notes_by_wall=notes)
        zoned = sources.has_rectangle_zones
        whole = None if zoned else clean.normal_rows()
        partition = clean.partition_normal_rows() if zoned else None
        return cls(sources.fixed_materials.frequencies_hz, whole, partition, tuple(notes.items()))


@dataclass(frozen=True)
class _SharingSources(WallReflectionSources):
    """垂直入射列改回傳共用的那一份；每次讀都把註記併進這一對，跟重新求值時一樣。"""

    shared: SharedNormalRows | None = None

    def _merge_shared_notes(self, shared: SharedNormalRows) -> None:
        for wall, items in shared.notes:
            merge_construction_notes(self.notes_by_wall, wall, items)

    def normal_rows(self) -> dict[str, tuple[complex, ...]]:
        if self.shared is None or self.shared.whole is None or self.has_rectangle_zones:
            return WallReflectionSources.normal_rows(self)
        self._merge_shared_notes(self.shared)
        return dict(self.shared.whole)

    def partition_normal_rows(self) -> tuple[dict[Wall, WholeRow], dict[Wall, ZoneRows]]:
        if self.shared is None or self.shared.partition is None:
            return WallReflectionSources.partition_normal_rows(self)
        self._merge_shared_notes(self.shared)
        whole, zones = self.shared.partition
        return dict(whole), {wall: dict(rows) for wall, rows in zones.items()}


def share_normal_rows(sources: WallReflectionSources, shared: SharedNormalRows | None) -> WallReflectionSources:
    """給了共用列就包一層；頻率軸不同是接線接錯，照實拒收。"""
    if shared is None:
        return sources
    if shared.frequencies_hz != sources.fixed_materials.frequencies_hz:
        raise ValueError("共用的垂直入射列跟反射來源的頻率軸不同")
    given = {field.name: getattr(sources, field.name) for field in fields(WallReflectionSources)}
    return _SharingSources(**given, shared=shared)
