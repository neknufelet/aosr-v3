"""門窗處置的資料格式（#1979 票面「背景與拍板來源」，Florian 2026-12-16：第二階段門窗三選一，第三階段預設鎖僅限可拆做法）。
木門另有「門面貼吸音棉或聚酯纖維板」一種可拆做法，紀錄也記原本是門還是窗（#1985，Florian 2026-12-17 定案）。

只有格式，不組材料：認門窗與 Phase 3 的鎖在 ``opening_lock``，解析成材料在 ``opening_treatments``。材料只擋一種，內建材料庫
明明是牆面、地板、吸音構造的，不准記成「處置之前的門窗」；要看整份材料庫與原方案才知道的，由 ``opening_lock`` 核。
設計設定（``zone_design.ZoneDesign.opening``）存的是 :class:`OpeningZone`；沒給的區存檔時不寫這一格（舊設計設定逐位不變）。
"""
from __future__ import annotations

from functools import cache
from typing import Annotated, Final, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.gui.material_surfaces import OPENING_KIND_WORDS, OpeningKind, entry_opening_kind, is_opening_entry
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.materials.scattering import MaterialScattering

LibraryId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
TreatmentKind: TypeAlias = Literal["original", "heavy_curtain", "sliding_panel", "door_face_absorber"]
# 門窗都有的三選一；門面貼棉只給門，另外放（下面 ``DOOR_FACE``）。
TREATMENT_WORDS: Final[dict[TreatmentKind, str]] = {
    "original": "原樣", "heavy_curtain": "厚吸音窗簾", "sliding_panel": "軌道活動吸音板"}
DOOR_FACE: Final = "door_face_absorber"
DOOR_FACE_WORDS: Final = "門面貼吸音棉或聚酯纖維板"
# 要指定材料庫哪一筆的那兩種，各自叫什麼。
_NAMED_WORDS: Final[dict[TreatmentKind, str]] = {"sliding_panel": TREATMENT_WORDS["sliding_panel"], DOOR_FACE: DOOR_FACE_WORDS}


def removable_words(kind: OpeningKind | None) -> str:
    """這種開口有哪幾種可拆做法，給人看的：木門列門面貼棉；窗、看不出是哪一種的列活動板。門上已經說好的活動板照舊准。"""
    second = (DOOR_FACE_WORDS, TREATMENT_WORDS["heavy_curtain"]) if kind == "door" else (
        TREATMENT_WORDS["heavy_curtain"], TREATMENT_WORDS["sliding_panel"])
    return "、".join((TREATMENT_WORDS["original"], *second))


def door_only_words(kind: OpeningKind | None) -> str:
    """門面貼棉用在不是門的開口上那一句。"""
    if kind is None:
        return f"「{DOOR_FACE_WORDS}」只給門，這一區看不出原本是門還是窗；請先換回原本的那一片，或在門窗紀錄記下它是門"
    return f"「{DOOR_FACE_WORDS}」只給門，這一區原本是{OPENING_KIND_WORDS[kind]}；請改成{removable_words(kind)}"


def wrong_kind_words(recorded: OpeningKind, found: OpeningKind, name: str) -> str:
    """紀錄的種類跟看得到的那一片對不上那一句。"""
    return (f"門窗紀錄的種類對不上：寫的是{OPENING_KIND_WORDS[recorded]}，「{name}」卻是{OPENING_KIND_WORDS[found]}；"
            "請把種類改對，或重選一次門窗處置")


class OpeningTreatment(BaseModel):
    """一個門窗開口的處置。活動板、門面貼棉要指定材料庫裡的哪一筆吸音構造，另外兩種不准帶。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: TreatmentKind
    panel_entry: LibraryId | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _entry_only_for_named(self) -> Self:
        named = _NAMED_WORDS.get(self.kind)
        if named is not None and self.panel_entry is None:
            raise ValueError(f"{named}要指定材料庫裡的哪一筆吸音構造")
        if named is None and self.panel_entry is not None:
            raise ValueError(f"「{TREATMENT_WORDS[self.kind]}」不用指定吸音構造，只有{'、'.join(_NAMED_WORDS.values())}要")
        return self


ORIGINAL: Final = OpeningTreatment(kind="original")


@cache
def _builtin_surfaces() -> tuple[tuple[str, SurfaceMaterial, bool, OpeningKind | None], ...]:
    """內建材料每一筆（名字、整塊的表面、是不是門窗、是門還是窗）。"""
    return tuple((entry.label, material, opening, entry_opening_kind(entry) if opening else None) for entry in builtin_entries()
                 if (material := fixed_surface(entry)) is not None for opening in (is_opening_entry(entry, builtin=True),))


class OpeningZone(BaseModel):
    """一區是門窗開口的紀錄：有這一格就當門窗（材料換成窗簾、活動板之後也認得出來）。

    ``original``／``original_scattering`` 是處置之前那一片門窗的表面與它自己的散射，選「原樣」時放回它。
    ``kind`` 是原本那一片是門還是窗（#1985）：掛了窗簾、那一筆後來從材料庫刪了也認得出來。處置之前是內建門窗的沒寫也補得出來
    （舊存檔沒有這一格，照讀）；自己做的、認不出來的留空，不猜。
    ``panels`` 是使用者說好要做成軌道活動板的構造、``door_faces`` 是說好要貼在門面上的，Phase 3 的准用清單只准這幾筆。
    ``unlocked`` 預設 ``False``：只准可拆的做法；確需封窗才設 ``True``，貼死的固定構造才放行。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    treatment: OpeningTreatment = ORIGINAL
    kind: OpeningKind | None = Field(default=None, exclude_if=lambda value: value is None)
    original: SurfaceMaterial | None = Field(default=None, exclude_if=lambda value: value is None)
    original_scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)
    panels: tuple[LibraryId, ...] = Field(default=(), exclude_if=lambda value: not value)
    door_faces: tuple[LibraryId, ...] = Field(default=(), exclude_if=lambda value: not value)
    unlocked: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if isinstance(self.original, MountedOnWall):
            raise ValueError("處置之前的門窗不能是貼在牆上的構造")
        label, _, opening, found = next((row for row in _builtin_surfaces() if row[1] == self.original), ("", None, True, None))
        if not opening:
            raise ValueError(f"處置之前的門窗不能是「{label}」：它不是門窗，請改記這個開口原本的門或窗")
        if self.original_scattering is not None and self.original is None:
            raise ValueError("處置之前的散射係數只跟著處置之前的門窗")
        for listed, words in ((self.panels, "活動板"), (self.door_faces, "門面貼棉")):
            if len(set(listed)) != len(listed):
                raise ValueError(f"{words}的構造有重複：{list(listed)}")
        if self.kind is not None and found is not None and self.kind != found:
            raise ValueError(wrong_kind_words(self.kind, found, label))
        if self.kind is None and found is not None:
            object.__setattr__(self, "kind", found)  # 凍結的紀錄，只在這裡（建好之前）補上看得出來的種類
        if self.kind == "window" and self.door_face_entries():
            raise ValueError(door_only_words("window"))
        return self

    def panel_entries(self) -> tuple[str, ...]:
        """這一區說好當活動板的構造：現在放的那一筆加准進候選的那幾筆，不重複。"""
        return self._declared("sliding_panel", self.panels)

    def door_face_entries(self) -> tuple[str, ...]:
        """這一區說好貼在門面上的構造：現在貼的那一筆加准進候選的那幾筆，不重複。"""
        return self._declared(DOOR_FACE, self.door_faces)

    def _declared(self, kind: TreatmentKind, listed: tuple[str, ...]) -> tuple[str, ...]:
        chosen = self.treatment.panel_entry if self.treatment.kind == kind else None
        return tuple(dict.fromkeys((*(() if chosen is None else (chosen,)), *listed)))
