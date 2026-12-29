"""材料庫考卷共用的兩筆固定材料：實測阻抗的吸音板與自填固定阻抗的吸音板（不碰舊替身）。

本體原樣來自 ``test_material_gradient_allowed.py`` 與 ``test_material_gradient_library.py``（#2216 B1）：那兩支跑在考卷專用的
舊程式樹、會跟舊替身一起退，現行考卷改從這裡拿；它們自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

from typing import cast

from pydantic import TypeAdapter

from aosr.materials import library

MEASURED = "panel_measured"
FIXED = "panel_fixed"
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)


def _measured(*, imaginary: bool = True) -> library.FixedEntry:
    rows = [{"frequency_hz": frequency, "real_pa_s_m": 1200.0 + frequency,
             **({"imag_pa_s_m": -40000.0 / frequency} if imaginary else {})} for frequency in (50.0, 100.0, 200.0, 400.0)]
    return cast(library.FixedEntry, _ENTRY.validate_python({
        "kind": "fixed", "id": MEASURED, "label": "實測吸音板（自填）", "provenance": "measured", "source": "阻抗管實測",
        "material": {"kind": "measured_impedance", "points": rows, "source_and_conditions": "阻抗管，背 5 cm 空腔",
                     "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.05}],
                                       "backing": "rigid"}}}))


def _fixed() -> library.FixedEntry:
    return cast(library.FixedEntry, _ENTRY.validate_python({
        "kind": "fixed", "id": FIXED, "label": "固定吸音板（自填）", "provenance": "model", "source": "自填",
        "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}))
