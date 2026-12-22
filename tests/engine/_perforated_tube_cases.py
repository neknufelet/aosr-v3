"""#2076／#853 一般圓孔板圓管黏性解考卷共用的構造與獨立公式；不 import 被測程式。

獨立公式（NumPy／SciPy 照一手文獻直寫，跟產品的連分式與傳遞矩陣是兩條路）：
- 管內：Crandall 1926 第 IV 章、Maa 1998 式 (2)，jωρt / [1 − 2J₁(s)/(s·J₀(s))]，s = r·√(−jωρ/μ)，r = d/2。
- 端部電阻：Maa 1998 式 (5) 前的兩端合計 √(2μρω)/2。
- 端部質量：Jaouen & Bécot 2011 p. 1401 式 (4)、Jaouen & Chevillotte arXiv 1804.09391 式 (14)–(15)，
  方格每端 ε = (8r/3π)(1 − 1.13ξ − 0.09ξ² + 0.27ξ³)，ξ = d/p，兩端合計 jωρ·2ε。
- 整體除以開孔率 φ = πr²/p²。

構造數字：12 mm 板、孔徑 3 mm、方格孔距 48 mm，後接 40 mm 美耐皿（Komatsu，σ＝8644 Pa·s/m²，
Sgard 等 2024 表 1）與 98 mm 空氣層，剛背；跟 2026-12-22 兩份獨立核對報告同一個構造（#2076 票文）。
8 mm／18 mm 那一片是 #853 票文手算的 8/18R 幾何，用來放大 ξ＝d/p 跟 √φ 的差。
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv

PANEL: dict[str, object] = {"kind": "perforated", "thickness_m": .012, "hole_diameter_m": .003,
                            "hole_spacing_m": .048, "hole_pattern": "square"}
MELAMINE_40: dict[str, object] = {"kind": "porous", "thickness_m": .040, "flow_resistivity_pa_s_m2": 8644.,
                                  "model": "komatsu", "material_class": "foam"}
CAVITY_98: dict[str, object] = {"kind": "air", "thickness_m": .098}
# 板＋空腔剛背：空腔有解析解，阻抗全部可由獨立公式寫出。
PANEL_CAVITY: dict[str, object] = {"kind": "assembly", "backing": "rigid", "layers": [PANEL, CAVITY_98]}
# 兩份核對報告的完整構造（剛背）。
PANEL_MELAMINE_CAVITY: dict[str, object] = {"kind": "assembly", "backing": "rigid",
                                            "layers": [PANEL, MELAMINE_40, CAVITY_98]}
# 大開孔方格：ξ＝d/p＝0.444、√φ＝0.394，孔口修正差約一成（#853）。
WIDE_SQUARE: dict[str, object] = {"kind": "perforated", "thickness_m": .0125, "hole_diameter_m": .008,
                                  "hole_spacing_m": .018, "hole_pattern": "square"}
# 交錯 60°：方格式沒有原文對應，程式用「同開孔率的等效方格」ξ＝2√(φ/π)（工程項，見決策紙 §五）。
WIDE_STAGGERED: dict[str, object] = {**WIDE_SQUARE, "hole_pattern": "staggered_60"}
WIDE_SHEETS: dict[str, dict[str, object]] = {
    "square": {"kind": "assembly", "backing": "air", "layers": [WIDE_SQUARE]},
    "staggered_60": {"kind": "assembly", "backing": "air", "layers": [WIDE_STAGGERED]},
}
# 批次對逐組逐位比的構造（#2082 審查第 1 輪重現的兩片方格板，加 #2076 完整構造）。
TRANSFORM_CASES: dict[str, dict[str, object]] = {
    "test_perforated_12_3_48": {"kind": "assembly", "backing": "air", "layers": [PANEL]},
    "test_perforated_12_6_12": {"kind": "assembly", "backing": "air",
                                "layers": [{**PANEL, "hole_diameter_m": .006, "hole_spacing_m": .012}]},
    "test_perforated_melamine": PANEL_MELAMINE_CAVITY,
}

FREQUENCIES = np.arange(20., 301.)  # 20–300 Hz 每 1 Hz，281 點，同兩份核對報告。
GRADIENT_FREQUENCIES = (100., 1000.)
# 梯度考的三個欄位：板厚、孔徑、孔距（構造第一層）。
GRADIENT_FIELDS = ("thickness_m", "hole_diameter_m", "hole_spacing_m")
# 兩份核對報告的獨立程式在 100 Hz 剛背的表面阻抗（Pa·s/m），抄自
# perforated_bessel_jb_comparison.csv 第 81 列 z_real_independent、z_imag_independent（%.17g）。
REPORT_100HZ_RIGID = 765.82420082640249 + 2565.6679470962199j


def tube_sheet_impedance(frequencies_hz: np.ndarray, thickness_m: float, diameter_m: float, open_area: float,
                         xi: float, *, density: float, viscosity: float) -> np.ndarray:
    """獨立薄片阻抗 [Pa·s/m]：Crandall 管內＋Maa 端部電阻＋Jaouen–Bécot 端部質量，除以開孔率。"""
    omega = 2 * np.pi * np.asarray(frequencies_hz, dtype=float)
    radius = diameter_m / 2
    s = radius * np.sqrt(-1j * omega * density / viscosity)
    ratio = jv(1, s) / (s * jv(0, s))
    tube = 1j * omega * density * thickness_m / (1 - 2 * ratio)
    end = (8 * radius / (3 * np.pi)) * (1 - 1.13 * xi - .09 * xi**2 + .27 * xi**3)
    edge = np.sqrt(2 * viscosity * density * omega) / 2 + 1j * omega * density * 2 * end
    # scipy 的 jv 型別宣告回 Any，整串跟著變 Any；這裡定成複數陣列交出去。
    return np.asarray((tube + edge) / open_area, dtype=np.complex128)


def square_sheet(frequencies_hz: np.ndarray, thickness_m: float, diameter_m: float, spacing_m: float, *,
                 density: float, viscosity: float) -> np.ndarray:
    """方格：φ＝π(d/2)²/p²，ξ＝d/p。"""
    phi = np.pi * (diameter_m / 2) ** 2 / spacing_m**2
    return tube_sheet_impedance(frequencies_hz, thickness_m, diameter_m, phi, diameter_m / spacing_m,
                                density=density, viscosity=viscosity)
