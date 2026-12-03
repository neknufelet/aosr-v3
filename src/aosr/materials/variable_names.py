"""構造樣板變數的名字怎麼寫（只有這一份）。

單獨一檔、什麼都不載入：``construction_diff``（算樣板，載入 JAX）與 ``gradient.surface_design``（起跑配置的設計變數名，
網頁行程也用、不准載入 JAX，#1206 第 2 支）都從這裡拿。不放進 ``construction_models``：那一檔在物理身分的程式閉包裡，
動它等於宣告物理變了（``test_physics_identity_pinned``）。
"""
from __future__ import annotations


def variable_name(layer_index: int, field: str) -> str:
    """參數字典的鍵：layer<層號>.<欄位名>，層號從房間側的一起算，跟註記的層編號同一套。"""
    return f"layer{layer_index}.{field}"


# 板厚當變數時板重跟著走（#1564）：同一種板，面密度照板厚等比例——比例取樣板寫的「面密度 ÷ 板厚」，
# 新面密度＝新板厚 × 比例。可微樣板（construction_diff）與終點匯出材料（gradient.endpoint）都走這兩支，兩邊算出同一個數。
LINKED_MASS_FIELD = "surface_mass_kg_m2"


def mass_per_thickness(mass_kg_m2: float, thickness_m: float) -> float:
    """樣板那一片板的「面密度 ÷ 板厚」（kg/m³）。"""
    return mass_kg_m2 / thickness_m


def linked_mass(thickness_m: float, ratio_kg_m3: float) -> float:
    """新板厚對應的面密度（kg/m²）。"""
    return thickness_m * ratio_kg_m3
