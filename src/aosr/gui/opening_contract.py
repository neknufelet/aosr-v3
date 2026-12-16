"""門窗處置的資料格式（#1979 票面「背景與拍板來源」，Florian 2026-12-16：第二階段門窗三選一，第三階段預設鎖僅限可拆做法）。

只有格式，不組材料：認門窗與 Phase 3 的鎖在 ``opening_lock``，解析成材料在 ``opening_treatments``。材料只擋一種，內建材料庫
明明是牆面、地板、吸音構造的，不准記成「處置之前的門窗」；要看整份材料庫與原方案才知道的，由 ``opening_lock`` 核。
設計設定（``zone_design.ZoneDesign.opening``）存的是 :class:`OpeningZone`；沒給的區存檔時不寫這一格（舊設計設定逐位不變）。
"""
from __future__ import annotations

import re
from functools import cache
from typing import Annotated, Final, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.materials.scattering import MaterialScattering

LibraryId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
TreatmentKind: TypeAlias = Literal["original", "heavy_curtain", "sliding_panel"]
TREATMENT_WORDS: Final[dict[TreatmentKind, str]] = {
    "original": "原樣", "heavy_curtain": "厚吸音窗簾", "sliding_panel": "軌道活動吸音板"}


class OpeningTreatment(BaseModel):
    """一個門窗開口的處置：三選一。活動板要指定材料庫裡的哪一筆吸音構造，另外兩種不准帶。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: TreatmentKind
    panel_entry: LibraryId | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _panel_only_for_sliding(self) -> Self:
        if self.kind == "sliding_panel" and self.panel_entry is None:
            raise ValueError(f"{TREATMENT_WORDS[self.kind]}要指定材料庫裡的哪一筆吸音構造")
        if self.kind != "sliding_panel" and self.panel_entry is not None:
            raise ValueError(f"「{TREATMENT_WORDS[self.kind]}」不用指定吸音構造，只有{TREATMENT_WORDS['sliding_panel']}要")
        return self


ORIGINAL: Final = OpeningTreatment(kind="original")


@cache
def _builtin_walls() -> tuple[tuple[str, SurfaceMaterial], ...]:
    """內建材料裡不是門窗的每一筆（名字、整塊的表面）。內建的門窗照名字認，跟 ``plan_corners.opening_matcher`` 同一條；
    那一支引入設計設定、設計設定引入這裡，不能反過來引它，由考卷逐筆核兩邊一致。"""
    return tuple((entry.label, material) for entry in builtin_entries()
                 if (material := fixed_surface(entry)) is not None and re.search("[門窗]", entry.label) is None)


class OpeningZone(BaseModel):
    """一區是門窗開口的紀錄：有這一格就當門窗（材料換成窗簾、活動板之後也認得出來）。

    ``original``／``original_scattering`` 是處置之前那一片門窗的表面與它自己的散射，選「原樣」時放回它。
    ``panels`` 是使用者說好要做成軌道活動板的構造，Phase 3 的准用清單只准這幾筆。
    ``unlocked`` 預設 ``False``：只准可拆的做法；確需封窗才設 ``True``，貼死的固定構造才放行。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    treatment: OpeningTreatment = ORIGINAL
    original: SurfaceMaterial | None = Field(default=None, exclude_if=lambda value: value is None)
    original_scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)
    panels: tuple[LibraryId, ...] = Field(default=(), exclude_if=lambda value: not value)
    unlocked: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if isinstance(self.original, MountedOnWall):
            raise ValueError("處置之前的門窗不能是貼在牆上的構造")
        wall = next((label for label, material in _builtin_walls() if material == self.original), None)
        if wall is not None:
            raise ValueError(f"處置之前的門窗不能是「{wall}」：它不是門窗，請改記這個開口原本的門或窗")
        if self.original_scattering is not None and self.original is None:
            raise ValueError("處置之前的散射係數只跟著處置之前的門窗")
        if len(set(self.panels)) != len(self.panels):
            raise ValueError(f"活動板的構造有重複：{list(self.panels)}")
        return self

    def panel_entries(self) -> tuple[str, ...]:
        """這一區說好當活動板的構造：現在放的那一筆加准進候選的那幾筆，不重複。"""
        chosen = () if self.treatment.panel_entry is None else (self.treatment.panel_entry,)
        return tuple(dict.fromkeys((*chosen, *self.panels)))
