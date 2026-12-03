"""逐塊審主線第二步「構造與實測輸入」高 2-01、2-03（Astra）：01 換「原本的牆」那一面的構造預設。

- 2-01：那一面已經貼了一層構造（03 貼上去的，貼在原牆上）時，換的是貼層背後的原牆；修前整筆取代，貼層與它的散射一起不見。
- 2-03：整面換掉時，上一種材料帶來的散射一起拿掉、回到這面牆的一般值；修前留著，計算照舊用上一種材料的散射。

房間是考卷自己編的（``preset_document``：參考房、地板放第一個預設）。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_construction_presets import preset_document
from tests.engine.test_gui_app import _app

Doc = dict[str, object]
COAT = [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.03, "flow_resistivity_pa_s_m2": 12000.0}]
SCATTERING = {"value": 0.42, "source": "考卷自填，不是真材料的數字"}


def _floor(document: Doc) -> Doc:
    return cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["floor"][0]


def _changed(tmp_path: Path, document: Doc, preset: int) -> tuple[Doc, Doc]:
    with _app(tmp_path) as client:
        presets = client.get("/api/input-defaults").json()["construction_presets"]
        response = client.post("/api/input-edit", json={"scheme": document, "action": "wall_preset",
                                                         "value": presets[preset]["id"], "wall": "floor"})
        assert response.status_code == 200, response.text
        changed = cast(Doc, response.json()["scheme"])
        assert not client.post("/api/validate", json=changed).json()["problems"]
    return _floor(changed), cast(Doc, presets[preset]["material"])


def test_changing_the_original_wall_under_a_coat_keeps_the_coat(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        first = client.get("/api/input-defaults").json()["construction_presets"][0]["material"]
    document = preset_document(first)
    zone = _floor(document)
    zone["material"] = {"kind": "mounted_on_wall", "layers": deepcopy(COAT), "wall": deepcopy(first)}
    zone["scattering"] = deepcopy(SCATTERING)
    floor, preset = _changed(tmp_path, document, 1)
    assert floor["material"] == {"kind": "mounted_on_wall", "layers": COAT, "wall": preset}
    assert floor["scattering"] == SCATTERING


def test_replacing_a_whole_wall_drops_the_old_material_scattering(tmp_path: Path) -> None:
    document = preset_document({"kind": "constant_impedance", "impedance_pa_s_m": 2100.0})
    _floor(document)["scattering"] = deepcopy(SCATTERING)
    floor, preset = _changed(tmp_path, document, 1)
    assert floor["material"] == preset
    assert "scattering" not in floor, floor
