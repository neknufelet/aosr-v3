"""可調 VPR 的材料格式（#1200 第 1 支）考卷：新的一種材料存得進、讀得回；舊的東西一個位元都不變。
接成搜尋家族（#1564 第 3 支）的考卷在 ``test_vpr_search_family``。

格式是通用的「可調多層構造」（``tunable_layers``：初值排法的層＋哪一層的哪一格可調），這一支只收、只考 ``structure = "vpr"``。

兩半：
- 逐位不變：內建材料、一份自編的使用者材料庫、家族快照（v1、v2）、接上材料庫的搜尋設定與指紋、舊材料的搜尋計畫、
  材料頁清單（``/api/materials``）、分區頁限制檢查（``/api/zone-limits``）——每一樣的 SHA-256 與長度釘在 ``PINNED``
  （在主線 aff9e22e 的產品程式上用同一支 :func:`artifacts` 存的；內建材料多了 12 筆文獻硬面之後，
  ``builtin.json`` 與 ``api_materials_rows.json`` 兩份清單照新的內建材料重存，其餘八份一個位元都沒動；#1326 分組之後材料頁每一列的 ``placement`` 多一格 ``family``（四組之一），整面類與舊門窗換了能用的面，
  ``api_materials_rows.json`` 再照分支重存一次，其餘九份照舊；Astra 補審 #1286 第 1 條之後材料頁每一列多一格 ``version``
  （內建 null、使用者材料是那一筆的雜湊，設計器存回時核對），拿掉那一格逐位等於前一個釘值 9cb065dd…（142217），
  ``api_materials_rows.json`` 照分支重存，其餘九份照舊；12-04 01 頁牆、天花、地板各一份清單之後，門窗、磚牆、石膏板牆的 ``placement``
  拿掉天花、石膏板吊頂只剩天花，其餘列逐位不變，``api_materials_rows.json`` 照分支重存 c9cd47ac…（143019）→ d017aba3…，其餘九份照舊）。材料庫裡多一筆可調 VPR 時，搜尋不碰的那幾樣也要等於釘的值
  （使用者材料庫與材料頁清單先拿掉那一筆再比）；搜尋那幾樣（#1564 第 3 支起收它）只准多它那一族。
- 新格式：每一條拒收理由一題。

數字全部自編（鋼板 1.5 mm、背襯 8 cm、流阻 9000），不是任何真房間或文獻的值。
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError
from starlette.testclient import TestClient

from aosr.config import material_gradient
from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials import library, search_library
from aosr.materials.construction_models import Assembly
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._opening_cases import CURTAIN
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _scheme
from tests.engine.test_gui_zone_limits import PRESET, _cut
from tests.engine.test_gui_zone_limits import _design as _limits_design

Doc = dict[str, object]
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
VPR = "steel_vpr"
WOOL = "user_wool_32k"
PANEL = "user_panel"
LATER_BUILTIN = (*FITTED_VPR_IDS, CURTAIN)
"""釘值之後才進內建材料的那幾筆（擬合 VPR；#1979 厚吸音窗簾）：兩份清單先拿掉它們再比，釘值不動。"""

# 主線 aff9e22e 的產品程式上 artifacts(…, with_vpr=False) 每一樣的（SHA-256, 位元組數）；樹外
# baseline/ 存的是同一批位元組。
#
# #2162：玻璃棉三族多 150 mm 這一格合法厚度，材料清單、材料頁、搜尋設定與指紋、計畫、限制檢查（另多回一格 thickest_m）跟著變，
# 這五份照分支重存；同一份程式拿掉 150 mm 與 thickest_m 重算，五份都逐位等於前一個釘值
# （builtin cbb101fb…、search_materials 180c9070…、plan 2f43f439…、api_materials_rows d017aba3…、api_zone_limits c481a05b…），
# 其餘五份一個位元都沒動。退修再讓限制檢查多 ``reach_m``、``own_reach_m`` 兩格（厚度尺畫的可達總深）：拿掉這兩格重算等於
# 98e21533…（3535），其餘九份一個位元都沒動。
PINNED: dict[str, tuple[str, int]] = {
    "builtin.json": ("8a6b6b918adac59da0d8317d35511902cc04084860736858aef9fbe8be9c67fa", 120533),
    "user_library.json": ("dfdbb6d69d52d79dd1a35fba1fe62c7644e5554c713c4ab27ed5f7f7cc99f9d5", 3181),
    "snapshot_v1.json": ("cbb87d20d9335d04fdb1ca08f78cc054b44109ad28faaa5210fcb955e8ed9477", 1014),
    "snapshot_v2.json": ("a8711bcf8dc5580f4eef70b9bcf86b776077d82d7a689bc8235359c6306595a2", 2461),
    # #1050：搜尋設定多 descent.warm_start 一格（產品檔開著），開著兩個指紋跟著變，這兩份照分支重存；
    # 改成關著、搜尋設定拿掉那一格重算等於 e779070c…（10428）與 6a743d09…，其餘八份一個位元都沒動
    # #2176：搜尋設定多 retune.improvement_stop 一格（單步改善早停），兩個指紋跟著變，這兩份照分支重存；拿掉那一格重算等於
    # a3b34827…（10502）與 0880d832…，其餘八份一個位元都沒動
    # #2208：templates.max_seconds 7200 改 18000（Florian 2026-12-27 核准），兩個指紋與那個數字跟著變；換回 7200 重算等於
    # 6021c9fd…（10535），其餘九份一個位元都沒動
    "search_materials.json": ("2bdebb883f3e21c3f54fda70b65c9d39aaacf0a03f8f71b8b83cc73738963fc2", 10536),
    "plan.json": ("ab1dbce6ad5749bee431cabfd37271599dca5d1a43d866efe3811bcd05a6a64b", 2442),
    "api_materials_rows.json": ("2d03cbf26903f5d14a4b6002f3fa325e38afdf592299f4692eba7db5bb32c448", 142897),
    "api_materials_old_kind_labels.json": ("3bcd2f32eaaaca4e02ca9633ab80d1fefabdabb428e044fb335d78b9c32bdf8c", 69),
    "api_materials_rest.json": ("f39da21a44d281354d0469e793177a77a8bbfab3f07550becfa307983d10391d", 14634),
    "api_zone_limits.json": ("146f075feda8274405c961ca613d4d062adc9e327a5f73e1e5911d23de284c31", 3699),
}


def _wool() -> Doc:
    return {"kind": "optimizable", "id": WOOL, "label": "32K 棉（自編）", "provenance": "model", "source": "考卷自編",
            "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 11000.0, "material_class": "fibrous"},
            "porous_thickness": {"adjustable": True, "range_m": [0.025, 0.1], "choices_m": [0.025, 0.05, 0.1], "initial_m": 0.05},
            "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.02},
            "max_total_depth_m": 0.2, "suggested_total_depth_m": 0.1}


def _panel() -> Doc:
    return {"kind": "fixed", "id": PANEL, "label": "薄吸音板（自編）", "provenance": "model", "source": "考卷自編",
            "material": {"kind": "assembly", "backing": "rigid", "layers": [
                {"kind": "porous", "thickness_m": 0.03, "flow_resistivity_pa_s_m2": 15000.0, "material_class": "fibrous"}]}}


def _table() -> Doc:
    rows = [{"frequency_hz": 100.0, "real_pa_s_m": 950.0}, {"frequency_hz": 400.0, "real_pa_s_m": 620.0}]
    return {"kind": "fixed", "id": "user_table", "label": "實測板（自編，只有實部）", "provenance": "measured", "source": "考卷自編",
            "material": {"kind": "measured_impedance", "points": rows, "source_and_conditions": "考卷自編",
                         "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [{"kind": "air", "thickness_m": 0.04}]}}}


def _fixed_vpr() -> Doc:
    """今天就存得進來的固定 VPR（薄板層＋填了骨架兩格的多孔層）：新的一種材料不准動到它。"""
    return {"kind": "fixed", "id": "user_fixed_vpr", "label": "固定 VPR（自編）", "provenance": "model", "source": "考卷自編",
            "material": {"kind": "assembly", "backing": "rigid", "layers": [
                {"kind": "board", "surface_mass_kg_m2": 11.775, "resistance_pa_s_m": 0.0}, _backing()]}}


def _backing(thickness_m: float = 0.08) -> Doc:
    return {"kind": "porous", "thickness_m": thickness_m, "flow_resistivity_pa_s_m2": 9000.0, "material_class": "foam",
            "frame_compression_modulus_pa": 60000.0, "frame_loss_factor": 0.1}


def _plate(mass_kg_m2: float = 11.775) -> Doc:
    return {"kind": "board", "surface_mass_kg_m2": mass_kg_m2, "resistance_pa_s_m": 0.0}


def _mass(**changes: object) -> Doc:
    """板重這一格：鋼板 1.5 mm（密度 7850 → 11.775 kg/m²），可調 1～3 mm 的板重、沒給規格（連續）。"""
    return {"layer": 0, "field": "surface_mass_kg_m2", "range": [7.85, 23.55], "initial": 11.775} | changes


def _thickness(**changes: object) -> Doc:
    """背襯厚度這一格：8 cm，可調 6／8／10 cm。"""
    return {"layer": 1, "field": "thickness_m", "range": [0.06, 0.1], "choices": [0.06, 0.08, 0.1], "initial": 0.08} | changes


def _vpr(**changes: object) -> Doc:
    """可調 VPR：鋼板＋黏住的背襯，兩格都能調；總深上限 12 cm。"""
    entry: Doc = {
        "kind": "tunable_layers", "id": VPR, "label": "鋼板 VPR（自編）", "provenance": "model", "source": "考卷自編",
        "structure": "vpr", "layers": [_plate(), _backing()], "variables": [_mass(), _thickness()],
        "plate_density_kg_m3": 7850.0, "max_total_depth_m": 0.12}
    entry.update(changes)
    return entry


def _old_user() -> list[Doc]:
    return [_wool(), _panel(), _table(), _fixed_vpr()]


def _canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_library(path: Path, with_vpr: bool) -> None:
    """直接寫檔（不走 ``dump_user_library``）：讀回、寫出才是被考的那一半。可調 VPR 夾在舊材料中間。"""
    old = _old_user()
    materials = [*old[:2], _vpr(), *old[2:]] if with_vpr else old
    path.write_text(json.dumps({"schema_version": library.SCHEMA_VERSION, "materials": materials}, ensure_ascii=False),
                    encoding="utf-8")


def _without_vpr(document: Doc) -> Doc:
    rows = cast(list[Doc], document["materials"])
    return document | {"materials": [row for row in rows if cast(Doc, row.get("entry", row)).get("kind") != "tunable_layers"]}


def _cut_vpr_block(text: str) -> str:
    """產品寫出的整份材料庫文字裡，把可調 VPR 那一筆（materials 陣列裡縮排四格的那一塊、連同它的換行）整塊拿掉，
    其餘位元組一個不動。VPR 夾在舊材料中間（``_write_library``），所以那一塊以「},」收尾、前一筆的逗號不用動。"""
    lines = text.split("\n")
    starts = [index for index, line in enumerate(lines) if line == "    {"]
    blocks = [(start, next(index for index in range(start, len(lines)) if lines[index] in ("    }", "    },")))
              for start in starts]
    vpr = [(start, end) for start, end in blocks if f'      "id": "{VPR}",' in lines[start:end]]
    assert len(vpr) == 1, vpr
    start, end = vpr[0]
    assert lines[end] == "    },", "可調 VPR 不在舊材料中間"
    return "\n".join(lines[:start] + lines[end + 1:])


def _plan_design() -> DesignSettings:
    """兩個搜尋區：一區准用清單點名內建家族、使用者可最佳化材料、使用者固定材料與不貼；另一區沒寫清單（全部家族）。"""
    return DesignSettings(scheme_id="zoned", zones={
        "x0": {"r0_c0": ZoneDesign(mode="search", allowed=("glass_wool_48k", WOOL, PANEL, "none")),
               "r1_c1": ZoneDesign(mode="search")},
        "ceiling": {"r0_c1": ZoneDesign(mode="keep_original")}})


def _jobs(data_dir: Path) -> GradientJobs:
    return GradientJobs(data_dir, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock())


def artifacts(data_dir: Path, *, with_vpr: bool) -> dict[str, bytes]:
    """要逐位守住的每一樣（名字 → 位元組）；``with_vpr`` 時材料庫多一筆可調 VPR，使用者材料庫與材料頁清單拿掉那一筆再比。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = user_library_path(data_dir)
    _write_library(path, with_vpr)
    found: dict[str, bytes] = {}
    # 內建材料：dump_user_library 不收內建（代號會撞自己），照它同一套 JSON 寫法直接寫。
    found["builtin.json"] = _canonical([entry.model_dump(mode="json") for entry in library.builtin_entries() if entry.id not in LATER_BUILTIN])
    entries = library.load_user_library(path)
    # #1202-3：比產品 dump_user_library 寫出的原始位元組，不先解析再自己排版（那樣產品少一個換行也照綠）；
    # 有可調 VPR 時連它一起寫出整份，再從文字裡拿掉 VPR 那一塊比（#1468 材料線審查 L4：修前先拿掉 VPR 再寫，
    # 「有 VPR 時寫出來會動到舊條目」照綠）。
    written = library.dump_user_library(entries)
    found["user_library.json"] = (_cut_vpr_block(written) if with_vpr else written).encode("utf-8")
    presets = load_construction_presets(config_path("construction_presets.toml"))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    materials = search_library.with_user_materials(settings, presets, entries)
    fixed = search_library.user_fixed_entries([PANEL, "user_table"], entries)
    found["snapshot_v1.json"] = search_library.snapshot_bytes(materials.entries)
    found["snapshot_v2.json"] = search_library.snapshot_bytes(materials.entries, fixed)
    found["search_materials.json"] = _canonical({
        "settings": materials.settings.model_dump(mode="json"), "fingerprint": materials.settings.fingerprint,
        "full_fingerprint": materials.settings.full_fingerprint,
        "presets": [{"id": preset.id, "material": preset.material} for preset in materials.presets if preset.id not in FITTED_VPR_IDS],
        "entries": [entry.id for entry in materials.entries]})
    plan, planned, _ = _jobs(data_dir).plan(_scheme(), _plan_design(), GradientRequest())
    found["plan.json"] = _canonical({"plan": plan.model_dump(mode="json"), "families": [f.id for f in planned.settings.family],
                                     "fingerprint": planned.settings.fingerprint})
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir)), base_url="http://127.0.0.1")
    listing = client.get("/api/materials")
    assert listing.status_code == 200, listing.text
    body = _without_vpr(cast(Doc, listing.json()))
    # #1208 起材料庫裡有「鋼板直接貼在棉上」的固定材料時這一支多回一格 reference_only（命中的代號與字，另有考卷）；
    # 這份材料庫那一筆固定 VPR 就是。拿掉那一格，剩下的要跟主線那一份逐位相同。
    assert cast(Doc, body.pop("reference_only"))["ids"] == [*FITTED_VPR_IDS, _fixed_vpr()["id"]]
    found["api_materials_rows.json"] = _canonical([row for row in cast(list[Doc], body.pop("materials"))
                                                  if cast(Doc, row["entry"])["id"] not in LATER_BUILTIN])
    labels = cast(dict[str, str], body.pop("entry_kind_labels"))
    found["api_materials_old_kind_labels.json"] = _canonical({kind: labels[kind] for kind in ("optimizable", "fixed")})
    # Astra 補審 #1174 r1-1 起薄板層多一格選填的板厚（thickness_m，只算總深），表單規格跟著多一格；拿掉那一格，剩下的要跟主線那一份逐位相同。
    board = cast(dict[str, Doc], body["material_form"])["board"]
    assert cast(Doc, board["fields"]).pop("thickness_m") == {"label": "板厚", "unit": "m", "options": {}, "default": None}
    # #2188 起多孔模型那一格多一個「選單不列」的標記（只有 Miki）；同樣先核內容再拿掉，選項與其餘照舊逐位比。
    porous = cast(dict[str, Doc], body["material_form"])["porous"]
    assert cast(Doc, cast(Doc, porous["fields"])["model"]).pop("unlisted") == ["miki"]
    found["api_materials_rest.json"] = _canonical(body)
    design = _limits_design(room_max_depth_m=0.2, zones={
        "x0": {"auto1": {"mode": "search", "max_depth_m": 0.06}, "auto2": {"mode": "search", "allowed": [WOOL, PANEL, "none"]}}})
    limits = client.post("/api/zone-limits", json={"scheme": _cut(PRESET), "design": design.model_dump(mode="json")})
    assert limits.status_code == 200, limits.text
    # #1206 第 2 支起這一支多回一格 symmetry（左右對稱的配對，另有考卷）；拿掉那一格，剩下的照伺服器同一種排法
    # （JSONResponse：不轉義、最緊的分隔）排回去，要跟主線那一份逐位相同。
    old_part = limits.json()
    assert "symmetry" in old_part
    del old_part["symmetry"]
    # 逐塊審主線第五步 H3 起多回一格 areas（每一區切掉平面裁角之後的面積，分區頁照它算面積，另有考卷）；同樣拿掉。
    assert "areas" in old_part
    del old_part["areas"]
    found["api_zone_limits.json"] = json.dumps(old_part, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return found


def _digests(found: dict[str, bytes]) -> dict[str, tuple[str, int]]:
    return {name: (hashlib.sha256(content).hexdigest(), len(content)) for name, content in found.items()}


# ---- 逐位不變 ----

def test_old_library_snapshot_plan_and_pages_are_byte_identical_to_main(tmp_path: Path) -> None:
    """沒有可調 VPR 的材料庫：每一樣都等於主線存的那一份。"""
    assert _digests(artifacts(tmp_path / "data", with_vpr=False)) == PINNED


_SEARCH_SIDE = ("snapshot_v1.json", "snapshot_v2.json", "search_materials.json", "plan.json", "api_zone_limits.json")


def test_adding_a_tunable_vpr_changes_no_old_byte(tmp_path: Path) -> None:
    """材料庫多一筆可調 VPR：舊材料的讀寫、材料頁的舊列等於主線那一份；搜尋那幾樣（#1564 第 3 支起接成家族）
    只准多它那一族：快照多它一筆、搜尋設定的舊家族原樣在前、計畫沒寫清單的區多它一族、分區頁沒寫清單的那一塊多它一行。"""
    found = artifacts(tmp_path / "new", with_vpr=True)
    old = artifacts(tmp_path / "old", with_vpr=False)
    digests = _digests(found)
    assert {name: value for name, value in digests.items() if name not in _SEARCH_SIDE} == {
        name: value for name, value in PINNED.items() if name not in _SEARCH_SIDE}
    for name in ("snapshot_v1.json", "snapshot_v2.json"):
        rows = json.loads(found[name])["materials"]
        assert [row["id"] for row in rows] == [WOOL, VPR] and json.loads(old[name])["materials"] == [rows[0]]
    settings, before = json.loads(found["search_materials.json"]), json.loads(old["search_materials.json"])
    assert settings["settings"]["family"][:-1] == before["settings"]["family"] and settings["settings"]["family"][-1]["id"] == VPR
    assert json.loads(found["plan.json"])["families"] == [*json.loads(old["plan.json"])["families"], VPR]
    limits, before = json.loads(found["api_zone_limits.json"]), json.loads(old["api_zone_limits.json"])
    targets = limits["caps"]["x0"]["auto1"]["targets"]
    assert targets[:-1] == before["caps"]["x0"]["auto1"]["targets"] and targets[-1]["target"] == VPR


# ---- 新格式：讀、寫、一筆長什麼樣 ----

def test_a_tunable_vpr_loads_dumps_and_reloads_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "materials.json"
    _write_library(path, with_vpr=True)
    entries = library.load_user_library(path)
    entry = next(item for item in entries if item.id == VPR)
    assert entry.kind == "tunable_layers" and entry.model_dump(mode="json") == _vpr() | {
        "links": [], "notes": [], "layers": [_plate(), _backing() | {"model": "komatsu"}],
        "variables": [_mass(choices=None), _thickness()]}
    text = library.dump_user_library(entries)
    path.write_text(text, encoding="utf-8")
    assert library.load_user_library(path) == entries and library.dump_user_library(library.load_user_library(path)) == text
    assert library.basis_label(entry) == "模擬，之後要拿實測對照"


_FRONT: list[Doc] = [{"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.004, "open_area": 0.2},
                     {"kind": "porous", "thickness_m": 0.01, "flow_resistivity_pa_s_m2": 8000.0, "material_class": "fibrous"}]


def _faced(**changes: object) -> Doc:
    """前面多兩層固定層（長縫板＋薄棉）：鋼板與背襯變成第 3、4 層，變數的層號跟著走。"""
    return _vpr(layers=[*_FRONT, _plate(), _backing()], variables=[_mass(layer=2), _thickness(layer=3)],
                max_total_depth_m=0.2) | changes


def test_depth_counts_plate_backing_and_fixed_front_layers() -> None:
    """總深＝固定前層＋板厚（板重除以鋼板密度）＋背襯；範圍照兩格各自的上下限。"""
    bare = cast("library.TunableLayersEntry", _ENTRY.validate_python(_vpr()))
    assert bare.depth_bounds() == pytest.approx((0.001 + 0.06, 0.003 + 0.1), rel=1e-12)
    assert bare.initial_depth_m() == pytest.approx(0.0015 + 0.08, rel=1e-12)
    faced = cast("library.TunableLayersEntry", _ENTRY.validate_python(_faced()))
    assert faced.depth_bounds() == pytest.approx((0.022 + 0.001 + 0.06, 0.022 + 0.003 + 0.1), rel=1e-12)
    assembly = library.initial_assembly(faced)
    assert isinstance(assembly, Assembly) and assembly.backing == "rigid" and assembly.layers == faced.layers
    assert [layer.kind for layer in assembly.layers] == ["slotted", "porous", "board", "porous"]


@pytest.mark.parametrize("at_minimum", (True, False), ids=("minimum", "initial"))
def test_vpr_cap_is_judged_like_the_search_family(at_minimum: bool) -> None:
    """#1564 第 3 支、#1468：可調 VPR 的鋼板佔 1.5 毫米、背襯佔 50 毫米。總深照搜尋的加法順序算（``stack_total``），
    上限等於那個和就收，材料庫收、接成搜尋家族也收；上限寫 51.5 毫米時，和多出一格浮點尾數（0.051500000000000004），
    #1468 起材料庫、搜尋家族（``FamilySettings``）與搜尋（``extra_depth.stack_exceeds_cap``：不調的層加回去對原上限比）一起照共用比法放過這一格，
    材料庫收、接成搜尋家族也收（#1564 時只有材料庫放寬會存得進、一開跑被拒，那時這一格是拒）；上限再少 0.1 毫米照擋。
    搜尋那一邊真的放得下、起點可行的考卷在 ``test_layered_family_depth_cap``。"""
    variables = ([_thickness(range=[0.05, 0.08], choices=[0.05, 0.08], initial=0.05)]
                 if at_minimum else [_mass()])
    document = _vpr(layers=[_plate(), _backing(0.05)], variables=variables)
    # 背襯厚度調、板重不調：鋼板是不調的層（最後加）；板重調：鋼板板厚是調的那一格（接在背襯後面加）。
    exact = material_gradient.stack_total(0.05, 0.0, [] if at_minimum else [0.0015], 0.0015 if at_minimum else 0.0)
    assert exact == 0.051500000000000004
    entry = _ENTRY.validate_python(document | {"max_total_depth_m": exact})
    assert isinstance(entry, library.TunableLayersEntry)
    family, _ = search_library.vpr_search_family(entry)
    assert family.max_total_depth_m == exact
    written = _ENTRY.validate_python(document | {"max_total_depth_m": 0.0515})
    assert isinstance(written, library.TunableLayersEntry)
    assert search_library.vpr_search_family(written)[0].max_total_depth_m == 0.0515
    with pytest.raises(ValidationError, match="最薄排法的總深" if at_minimum else "初值總深"):
        _ENTRY.validate_python(document | {"max_total_depth_m": 0.0514})


def test_1202_5_depth_overflow_is_a_material_error(tmp_path: Path) -> None:
    """#1202-5：鋼板前面放兩層各 1e308 公尺的空氣層（總深上限照預設 12 公分），每一格都是有限數、加起來卻溢位。
    存檔要白話拒收（400、檔一個位元組都不寫），檔裡已經有這一筆時材料頁照列內建材料、講出哪裡壞，不回 500。"""
    air = {"kind": "air", "thickness_m": 1e308}
    document = _vpr(layers=[air, air, _plate(), _backing()],
                    variables=[_mass(layer=2), _thickness(layer=3)])
    path = user_library_path(tmp_path)
    _write_library(path, with_vpr=False)
    previous = path.read_bytes()
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)),
                    base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        saved = client.put(f"/api/materials/{VPR}", json=document)
        assert saved.status_code == 400, saved.text
        assert "總深度" in saved.json()["error"]
        assert path.read_bytes() == previous

        stored = json.loads(previous)
        stored["materials"].append(document)
        path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        listing = client.get("/api/materials")
        assert listing.status_code == 200, listing.text
        body = listing.json()
        assert "總深度" in body["user_file_problem"]
        assert body["materials"] and all(row["builtin"] for row in body["materials"])


NO_CAP_OVERFLOWS: dict[str, Doc] = {
    "air_layers": {"layers": [{"kind": "air", "thickness_m": 1e308}] * 2 + [_plate(), _backing()],
                   "variables": [_mass(layer=2), _thickness(layer=3)]},
    "plate_mass_over_density": {"layers": [_plate(1e300), _backing()], "variables": [_thickness()], "plate_density_kg_m3": 1e-300},
    "plate_mass_range": {"variables": [_mass(range=[7.85, 1e300]), _thickness()], "plate_density_kg_m3": 1e-9},
    "plate_mass_underflow": {"layers": [_plate(1e-300), _backing()], "variables": [_mass(range=[1e-300, 1.0], initial=1e-300)],
                             "plate_density_kg_m3": 1e300},
    "plate_range_collapses": {"layers": [_plate(1e-300), _backing()],
                              "variables": [_mass(range=[1e-300, math.nextafter(1e-300, 1.0)], initial=1e-300)], "plate_density_kg_m3": 1e20},
}


@pytest.mark.parametrize("name", NO_CAP_OVERFLOWS)
def test_overflow_without_a_cap_is_refused_and_the_page_still_lists(tmp_path: Path, name: str) -> None:
    """審查（#1564 第 3 支併主線）：沒寫總深上限時，總深或板重 ÷ 密度溢位（或小到變成 0）的可調 VPR 也要存檔時白話拒收；
    檔裡已經有這一筆時材料頁照列、講出哪裡壞，不回 500（材料頁清單每一列都會接一次搜尋家族）。"""
    document = _vpr(**NO_CAP_OVERFLOWS[name]) | {"max_total_depth_m": None}
    path = user_library_path(tmp_path)
    _write_library(path, with_vpr=False)
    previous = path.read_bytes()
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)),
                    base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        saved = client.put(f"/api/materials/{VPR}", json=document)
        assert saved.status_code == 400, saved.text
        assert "總深度" in saved.json()["error"] or "板厚" in saved.json()["error"]
        stored = json.loads(previous)
        stored["materials"].append(document)
        path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        listing = client.get("/api/materials")
        assert listing.status_code == 200, listing.text
        assert listing.json()["user_file_problem"]


def test_only_the_listed_cells_move_and_one_is_enough() -> None:
    """沒列成變數的格子不調：只調板重、只調背襯、板重給規格三種都收；不調的那一格總深照初值算。"""
    stocked = _vpr(variables=[_mass(range=[7.85, 15.7], choices=[7.85, 11.775, 15.7]), _thickness()])
    for document in (_vpr(variables=[_mass()]), _vpr(variables=[_thickness()]), stocked):
        assert _ENTRY.validate_python(document).kind == "tunable_layers"
    plate_only = cast("library.TunableLayersEntry", _ENTRY.validate_python(_vpr(variables=[_mass()])))
    assert plate_only.depth_bounds() == pytest.approx((0.001 + 0.08, 0.003 + 0.08), rel=1e-12)


_PLAIN_BACKING = {key: value for key, value in _backing().items() if not key.startswith("frame_")}

REFUSALS: list[tuple[str, Doc, str]] = [
    ("range_not_positive", {"variables": [_mass(range=[0.0, 23.55]), _thickness()]}, "第 1 層的 surface_mass_kg_m2：可調範圍要 0 < 下限 < 上限"),
    ("range_reversed", {"variables": [_mass(range=[23.55, 7.85]), _thickness()]}, "第 1 層的 surface_mass_kg_m2：可調範圍要 0 < 下限 < 上限"),
    ("range_is_one_point", {"variables": [_mass(range=[11.775, 11.775]), _thickness()]}, "可調範圍要 0 < 下限 < 上限"),
    ("choices_unsorted", {"variables": [_mass(choices=[23.55, 7.85]), _thickness()]}, "產品規格要是正數、由小到大、不重複"),
    ("choices_off_range", {"variables": [_mass(choices=[7.85, 11.775, 15.7]), _thickness()]}, "有產品規格時，範圍就是最小到最大"),
    ("initial_off_range", {"layers": [_plate(31.4), _backing()], "variables": [_mass(initial=31.4), _thickness()]},
     "初值 31.4 不在範圍"),
    ("initial_off_choices", {"variables": [_mass(choices=[7.85, 15.7, 23.55]), _thickness()]}, "初值 11.775 不是產品規格"),
    ("no_variables", {"variables": []}, "tunable_layers.variables\n  Tuple should have at least 1 item"),
    ("variable_layer_missing", {"variables": [_mass(), _thickness(layer=2)]}, "變數指的第 3 層的 thickness_m不存在：這份構造只有 2 層"),
    ("variable_layer_negative", {"variables": [_mass(layer=-1), _thickness()]}, "變數指的第 0 層的 surface_mass_kg_m2不存在"),
    ("variable_listed_twice", {"variables": [_mass(), _thickness(), _thickness()]}, "第 2 層的 thickness_m列了兩次"),
    ("backing_not_bonded", {"layers": [_plate(), _PLAIN_BACKING]}, "可調 VPR 的最後一層（最靠牆）要是填了骨架壓縮模數與骨架損耗的多孔層"),
    ("cell_not_tunable_in_a_vpr", {"variables": [_mass(), {"layer": 1, "field": "flow_resistivity_pa_s_m2",
                                                           "range": [5000.0, 12000.0], "initial": 9000.0}]},
     "可調 VPR 能調的只有鋼板（倒數第二層）的板重"),
    ("plate_density_missing", {"plate_density_kg_m3": None}, "可調 VPR 要填鋼板密度 plate_density_kg_m3"),
    ("plate_density_not_positive", {"plate_density_kg_m3": 0.0}, "tunable_layers.plate_density_kg_m3\n  Input should be greater than 0"),
    ("backing_without_choices", {"variables": [_mass(), _thickness(choices=None)]}, "能調的背襯厚度要給產品規格"),
    ("layer_value_not_initial", {"layers": [_plate(15.7), _backing()]}, "第 1 層的 surface_mass_kg_m2寫的是 15.7，要等於這個變數的初值 11.775"),
    ("backing_value_not_initial", {"layers": [_plate(), _backing(0.1)]}, "第 2 層的 thickness_m寫的是 0.1，要等於這個變數的初值 0.08"),
    ("layer_before_backing_is_not_a_plate", {"layers": [_plate(), _FRONT[1], _backing()],
                                             "variables": [_thickness(layer=2)]}, "初值排法不是合法的多層構造"),
    ("plate_variable_on_a_layer_that_is_not_a_plate", {"layers": [_plate(), _FRONT[1], _backing()],
                                                       "variables": [_mass(layer=1), _thickness(layer=2)]},
     "初值排法不是合法的多層構造"),
    ("no_layers", {"layers": []}, "tunable_layers.layers\n  Tuple should have at least 1 item"),
    ("thinnest_over_cap", {"max_total_depth_m": 0.05}, "最薄排法的總深"),
    ("initial_over_cap", {"max_total_depth_m": 0.07}, "初值總深"),
    ("cap_not_positive", {"max_total_depth_m": 0.0}, "tunable_layers.max_total_depth_m\n  Input should be greater than 0"),
    ("structure_unknown", {"structure": "slotted_panel"}, "tunable_layers.structure\n  Input should be 'vpr'"),
]


@pytest.mark.parametrize(("changes", "message"), [pytest.param(changes, message, id=name) for name, changes, message in REFUSALS])
def test_every_refusal_of_the_tunable_vpr_format(changes: Doc, message: str) -> None:
    """每一條拒收理由一題：訊息要是那一條自己的（別條剛好也擋下不算）。"""
    with pytest.raises(ValidationError) as caught:
        _ENTRY.validate_python(_vpr(**changes))
    assert message in str(caught.value), str(caught.value)


def test_the_optimizable_kind_still_refuses_a_bonded_backing() -> None:
    """不放寬可最佳化材料：多孔層填了骨架兩格照舊拒收，句子一個字不變。"""
    with pytest.raises(ValidationError, match="可最佳化材料的多孔層不能填骨架壓縮模數與骨架損耗"):
        _ENTRY.validate_python(_wool() | {"porous": _backing(0.05)})


# ---- 交給第三階段：別的材料照常 ----

def _plan(tmp_path: Path, design: DesignSettings, request: GradientRequest) -> Callable[[], object]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_library(user_library_path(data_dir), with_vpr=True)
    return lambda: _jobs(data_dir).plan(_scheme(), design, request)


def test_plan_of_other_materials_goes_through_with_a_tunable_vpr_in_the_library(tmp_path: Path) -> None:
    plan, materials, entries = cast(tuple[object, search_library.SearchMaterials, tuple[library.LibraryEntry, ...]],
                                    _plan(tmp_path, _plan_design(), GradientRequest())())
    assert VPR in {entry.id for entry in entries} and VPR in {family.id for family in materials.settings.family}
    assert plan is not None


# ---- 網頁：材料頁列得出來（分區不能指定它的考卷在 test_vpr_search_family） ----

def test_material_page_lists_the_tunable_vpr_with_its_kind_label_and_curve_inputs(tmp_path: Path) -> None:
    _write_library(user_library_path(tmp_path), with_vpr=True)
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    listing = client.get("/api/materials").json()
    assert listing["user_file_problem"] is None and listing["entry_kind_labels"]["tunable_layers"] == "可調多層構造"
    row = next(row for row in listing["materials"] if row["entry"]["id"] == VPR)
    assert row["builtin"] is False and row["basis"] == "模擬，之後要拿實測對照" and row["placement"]["group"] == "wall"
