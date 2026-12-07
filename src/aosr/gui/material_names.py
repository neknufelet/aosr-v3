"""材料給人看的名字（#1119，#1082 段 1-8）：結果頁逐區表先寫名字、工程參數收進細節。

名字只從現有的登記來源取，不另抄一份：

- 材料庫的固定材料（內建構造預設＋使用者材料庫，``library.full_library``）逐位相等就用它的顯示名；
  貼在原牆上的構造比貼上去的那幾層（同立面圖 ``zone_modes.js`` 的 ``libraryLabel``）。
  收位後才像的不冠登記名：搜尋選出來的厚度常帶浮點尾數，冠了預設名就是說謊。
- 對不到的由層的參數組名，照實標「依參數組名」：多孔層的名字取材料庫可最佳化材料那一筆
  （流阻、模型、類別、出處都一樣、只差厚度），其他層用模型描述裡的種類中文；厚度一律收位成公釐。
- 固定阻抗寫成「固定阻抗 123,480 Pa·s/m」；「原牆」兩個字只由呼叫的人在真的知道是原牆的地方加。

這一支只排字，不建材料、不算物理、不改存檔（住在 gui 底下，不在計算指紋與物理身分範圍裡）。
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from aosr.gui.problem_text import kind_word, rounded_number
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, Layer, MeasuredImpedance, MountedOnWall, PorousLayer,
    SurfaceMaterial)
from aosr.materials.library import ConstructionEntry, LibraryEntry, OptimizableEntry, fixed_surface
from aosr.materials.scattering import MaterialScattering, ScatteringBand

COMPOSED_NOTE = "（依參數組名）"
MOUNTED_NOTE = "貼在原牆上"
# 內建家族（有換樣板構造的那幾筆）的顯示名尾巴是一段括號說明「（可調厚度與空腔）」，拿來當多孔層的名字時去掉；
# 使用者材料的括號可能正是分辨兩筆的字（廠牌、批號），照原名不動。
_TRAILING_NOTE = re.compile(r"\s*（[^（）]*）\Z")


def family_display_name(label: str) -> str:
    """去掉內建家族名末尾的說明，保留名稱中間的括號。"""
    return _TRAILING_NOTE.sub("", label) or label


@dataclass(frozen=True)
class MaterialName:
    """名字與它怎麼來：``composed`` 是真的表示對不到材料庫、依層的參數組的。"""

    text: str
    composed: bool = False

    def shown(self) -> str:
        return self.text + COMPOSED_NOTE if self.composed else self.text


def _mm(value_m: float) -> str:
    return f"{rounded_number(value_m * 1000)} mm"


def impedance_words(impedance_pa_s_m: float) -> str:
    """固定阻抗的一句（收位）：固定阻抗 123,480 Pa·s/m。"""
    return f"{kind_word('constant_impedance')} {rounded_number(impedance_pa_s_m)} Pa·s/m"


def _porous_name(layer: PorousLayer, library: Sequence[LibraryEntry]) -> str | None:
    """多孔層除了厚度、其餘參數跟材料庫哪一筆可最佳化材料一樣，就借那一筆的名字。"""
    for entry in library:
        if isinstance(entry, OptimizableEntry) and entry.porous.model_copy(
                update={"thickness_m": layer.thickness_m}) == layer:
            if entry.template_preset is None:
                return entry.label
            return family_display_name(entry.label)
    return None


def _layer_words(layer: Layer, library: Sequence[LibraryEntry]) -> str:
    if isinstance(layer, PorousLayer):
        name = _porous_name(layer, library)
        words = (f"{kind_word(layer.kind)} {_mm(layer.thickness_m)}"
                 f"（流阻 {rounded_number(layer.flow_resistivity_pa_s_m2)} Pa·s/m²）") if name is None else f"{name} {_mm(layer.thickness_m)}"
        if layer.frame_compression_modulus_pa is None:
            return words
        # #1171：黏住前面鋼板的背襯就是複合板共振器（VPR）的背襯，名字直接講出來與骨架壓縮模數。
        return f"{words}（VPR 複合板共振背襯：整面黏住前面的板，骨架壓縮模數 {rounded_number(layer.frame_compression_modulus_pa / 1e6)} MPa）"
    if isinstance(layer, AirLayer):
        return f"{_mm(layer.thickness_m)} 空腔"
    if isinstance(layer, BoardLayer):
        plate = kind_word(layer.kind) if layer.thickness_m is None else f"{kind_word(layer.kind)} {_mm(layer.thickness_m)}"
        return f"{plate}（{rounded_number(layer.surface_mass_kg_m2)} kg/m²）"
    return kind_word(layer.kind)


def registered_entry(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> LibraryEntry | None:
    """材料庫固定材料逐位相等的那一筆；貼在原牆上的比貼上去的那幾層。"""
    original_match = None
    for entry in library:
        if isinstance(material, MountedOnWall) and isinstance(entry, ConstructionEntry):
            if entry.backing == "zone_wall" and entry.layers == material.layers:
                return entry
            continue
        chosen = fixed_surface(entry)
        if isinstance(material, MountedOnWall):
            # 內建固定構造層一樣只當備用：後面使用者自建的「貼在原牆上」那一筆才是選上去的（agy 第二輪 N-05）。
            if isinstance(chosen, Assembly) and chosen.layers == material.layers:
                original_match = original_match or entry
        elif chosen == material:
            if isinstance(material, Assembly) and not isinstance(entry, ConstructionEntry):
                original_match = original_match or entry  # 舊固定構造指定時會貼在原牆上；整份相等也可用來認原牆的名字。
            else:
                return entry
    return original_match


def replaced_stale(material: SurfaceMaterial | float | None, recorded: str, library: Sequence[LibraryEntry]) -> bool:
    """設計設定記的 ``replaced_entry``（這一塊是材料庫哪一筆直接取代牆面的）是不是已經過期：這一區（或貼層背後那一塊）現在
    放的東西的代號不是它。照代號比、不看材料庫那一筆的內容（那一筆改過、刪掉都不影響判斷）；材料庫認不出代號時，只有看得出
    現在放的東西根本不是「直接取代牆面」那一種（固定阻抗、實測表）才算過期（Fable F-L4；認代號用 :func:`registered_entry`）。"""
    under = material.wall if isinstance(material, MountedOnWall) else material
    if isinstance(under, float):
        return False        # 六面折成數字那一面是固定阻抗值，無從否證它不是記的那一筆
    if not isinstance(under, (ConstantImpedance, MeasuredImpedance)):
        return True         # 裸構造或貼上去的層：不可能是「直接取代牆面」的那一筆
    entry = registered_entry(under, library)
    return entry is not None and entry.id != recorded


def _registered(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> str | None:
    """材料庫固定材料逐位相等的那一筆的顯示名。"""
    entry = registered_entry(material, library)
    return None if entry is None else entry.label


def layers_name(layers: Sequence[Layer], library: Sequence[LibraryEntry]) -> MaterialName:
    """一疊層的名字：從房間側到牆那一側，用「＋」接（同構造預設的寫法）。"""
    return MaterialName("＋".join(_layer_words(layer, library) for layer in layers), composed=True)


def material_name(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> MaterialName:
    """一份牆面材料的名字。貼在原牆上的只講貼上去的那幾層；原牆另外問 ``material.wall``。"""
    label = _registered(material, library)
    if label is not None:
        return MaterialName(label)
    if isinstance(material, ConstantImpedance):
        return MaterialName(impedance_words(material.impedance_pa_s_m))
    if isinstance(material, MeasuredImpedance):
        points = material.points
        return MaterialName(f"{kind_word(material.kind)}（{points[0].frequency_hz:g}–{points[-1].frequency_hz:g} Hz，"
                            f"{len(points)} 列）")
    return layers_name(material.layers, library)


def scattering_numbers(scattering: MaterialScattering | None) -> tuple[float | None, tuple[ScatteringBand, ...] | None] | None:
    """散射係數的數字（出處文字不算）：兩份算不算同一種散射都照這一份比——03 換材料（zone_modes 的 ``_same_scattering``）
    與結果頁施工清單分行（build_list）同一套判法，只差出處文字的兩份不分成兩行（丙丁 Fable L1）。"""
    return None if scattering is None else (scattering.value, scattering.bands)


def scattered_material_name(material: SurfaceMaterial, scattering: MaterialScattering | None,
                            library: Sequence[LibraryEntry]) -> MaterialName:
    """施工清單一行的名字：材料逐位相同、散射也相同的那一筆；對不到照 :func:`material_name`。
    只比材料時，阻抗相同、散射不同的兩種會取到同一個名字（Astra 審第二步第 3 組 2-16）。"""
    if not isinstance(material, MountedOnWall):
        # 逐區表認到的那一筆散射也對得上就照它（使用者構造優先於內建那一條規則不變），對不上才另找散射相同的那一筆。
        shown = registered_entry(material, library)
        if shown is None or shown.scattering != scattering:
            for entry in library:
                if entry.scattering == scattering and fixed_surface(entry) == material:
                    return MaterialName(entry.label)
    return material_name(material, library)


def zone_material_words(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> str:
    """逐區表一格的名字：貼在原牆上的寫「名字，貼在原牆上（原牆：…）」，其餘只寫名字。"""
    name = material_name(material, library).shown()
    if isinstance(material, MountedOnWall):
        return f"{name}，{MOUNTED_NOTE}（原牆：{material_name(material.wall, library).shown()}）"
    return name


def original_wall_words(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> str:
    """確定是原牆的地方（原牆基準欄、保留原牆的區）：原牆（固定阻抗 123,480 Pa·s/m）。"""
    return f"原牆（{zone_material_words(material, library)}）"


def _cm(value_m: float) -> str:
    """公分、最多一位小數（0.01999999999999999 公尺 → 2 公分）；只給人看。"""
    return f"{float(f'{value_m * 100:.1f}'):g} 公分"


def plain_words(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> str:
    """結果頁逐區表先看到的那一句（#1134）：貼在原牆上的一層吸音材（可再隔一層空氣）講成
    「48K 玻璃棉 10 公分厚，離牆 2 公分」或「…，直接貼牆」；其他排法回空字串，照原本的名字。
    對得到材料庫固定材料（例如地毯、使用者的廠牌材料）照它的名字；多孔層借不到材料庫名字的也照原名
    （原名帶流阻，兩種棉才分得出來）。"""
    if (not isinstance(material, MountedOnWall) or not 1 <= len(material.layers) <= 2
            or registered_entry(material, library) is not None):
        return ""
    porous, *rest = material.layers
    air = rest[0] if rest else None
    if not isinstance(porous, PorousLayer) or (air is not None and not isinstance(air, AirLayer)):
        return ""
    name = _porous_name(porous, library)
    if name is None:
        return ""
    gap = air.thickness_m if isinstance(air, AirLayer) else 0.0
    return f"{name} {_cm(porous.thickness_m)}厚，{f'離牆 {_cm(gap)}（中間是空氣）' if gap > 0 else '直接貼牆'}"
