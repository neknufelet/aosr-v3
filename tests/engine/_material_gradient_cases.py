"""牆面材料梯度考卷共用的常數、設定與起跑設計（不碰舊替身）。

本體原樣來自 ``test_material_gradient.py`` 與 ``test_material_gradient_templates.py``（#2216 B1）：那兩支跑在考卷專用的
舊程式樹、會跟舊替身一起退，現行考卷與探針改從這裡拿；它們自己照舊留著原來那一份，退役時一起走。
設計與盒界直接從正本 ``surface_design``、``descent`` 拿，不經過舊替身那條鏈。
要整份替身模型的（``_chain_model``、``_objective_constants``、``_numpy_score``）不在這裡。
"""
from __future__ import annotations

from functools import cache


from aosr.config.construction_presets import ConstructionPreset, load_construction_presets
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.scoring.receiver_set import ReceiverSet, primary_cross

PURPOSE = "dedicated_two_channel_listening_room"
# 中央差分的相對步長，沿用傳遞矩陣考卷的 1e-5；不是產品精度契約。棉板與空腔都是公分級，
# 不是替身考卷那片 0.8 mm 穿孔板。施工時量（two_rigid 地板棉板厚度那一格最差）：3e-5／1e-5／3e-6 的逐格相對差
# 2.1e-7／2.2e-8／1.6e-9，照 h² 縮、是差分本身的截斷誤差；1e-6 起捨入主導（約 1e-8）。1e-4 會超過梯度尺。
DIFFERENCE_STEP = 1e-5
# 兩組六面：兩面 48K 棉板＋空腔、一面 48K 貼牆、一面 24K、兩面剛性；與六面全貼（三面帶空腔）。
CASES: dict[str, tuple[str | None, ...]] = {
    "two_rigid": ("glass_wool_48k_50mm_gap50", None, "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm",
                  None, "glass_wool_24k_50mm"),
    "all_lined": ("glass_wool_48k_50mm_gap50", "glass_wool_96k_50mm", "glass_wool_48k_50mm_gap100",
                  "glass_wool_48k_50mm", "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm"),
}
# 換樣板那一段的起點：六面照 Wall.all()（floor、ceiling、x0、xL、y0、yL），地板不貼、其他五面 48K 棉板＋5 cm 空腔。
GAP50 = "glass_wool_48k_50mm_gap50"
START: list[list[str | None]] = [["floor", None], ["ceiling", GAP50], ["x0", GAP50], ["xL", GAP50], ["y0", GAP50],
                                 ["yL", GAP50]]
KEPT = [20000.0, 21000.0, 22000.0, 23000.0, 24000.0, 25000.0]
# 偏移表：x0 換 24K 一定好 1、天花板不貼一定好 0.6；其餘的換法只差二次式那幾項（遠小於門檻）。
OFFSETS = {"x0->glass_wool_24k": -1.0, "ceiling->none": -0.6}


@cache
def _settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


@cache
def _presets() -> tuple[ConstructionPreset, ...]:
    return load_construction_presets(config_path("construction_presets.toml"))


@cache
def _receivers() -> ReceiverSet:
    return primary_cross(primary_position_m=(1.2, 0.7, 0.6), offset_m=0.1)
