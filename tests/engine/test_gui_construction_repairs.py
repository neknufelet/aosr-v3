"""審查重現的壞容器、換預設與材料白話；使用正式驗證端點，不建材料物件。"""
import asyncio
import httpx
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.app import GuiSettings, create_app
from aosr.config.paths import config_path
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.gui.construction_input import material_field_values, material_input_problems, wall_materials, web_scheme_problems
from aosr.gui.input_setup import InputShapeError, check_input_shape
from aosr.gui.problem_text import material_form_spec, plain_problems
from aosr.reporting.validation import SchemeProblem, validate_scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES, reference_document
from tests.engine.test_construction_presets import preset_document
from tests.engine.test_gui_app import _app
from tests.engine.test_zone_result_corner_baseline import _constant, _corner, _planned
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo


@pytest.mark.parametrize("scene", (None, "x", []))
@pytest.mark.parametrize("route", ("validate", "save"))
def test_non_object_scene_returns_formal_problems(tmp_path: Path, scene: object, route: str) -> None:
    document = reference_document() | {"scene": scene}
    document["scheme_id"] = "broken"
    with _app(tmp_path) as client:
        response = (client.post("/api/validate", json=document) if route == "validate"
                    else client.put("/api/schemes/broken", json=document))
    assert response.status_code == (200 if route == "validate" else 422), response.text
    problems = response.json()["problems"]
    assert problems and any("房間與材料" in str(row["text"]) for row in problems)
    assert not (tmp_path / "schemes" / "broken.json").exists()


@pytest.mark.parametrize("container", ("zones", "wall", "entry", "material", "layers", "layer"))
@pytest.mark.parametrize("bad", (None, "x", [], 5))
def test_material_readers_check_every_container(container: str, bad: object) -> None:
    document = preset_document({"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 19100.}]})
    scene = cast(dict[str, object], document["scene"])
    zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
    material = cast(dict[str, object], zones["floor"][0]["material"])
    if container == "zones":
        scene["surface_zones_by_wall"] = bad
    elif container == "wall":
        cast(dict[str, object], zones)["floor"] = bad
    elif container == "entry":
        cast(list[object], zones["floor"])[0] = bad
    elif container == "material":
        zones["floor"][0]["material"] = bad
    elif container == "layers":
        material["layers"] = bad
    else:
        cast(list[object], material["layers"])[0] = bad
    assert not material_input_problems(document, ())
    fields = material_field_values(document)
    assert not any(name.startswith("layer-floor-") for name in fields)
    if container in ("zones", "wall", "entry", "material"):
        assert "floor" not in wall_materials(document)


def broken_floor(case: str) -> dict[str, object]:
    """地板那一格換成壞容器或壞種類代號；其餘照合法預設。"""
    document = preset_document({"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "thickness_m": .05, "flow_resistivity_pa_s_m2": 19100.}]})
    document["scheme_id"] = "broken"
    zones = cast(dict[str, object], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    entry = cast(list[dict[str, object]], zones["floor"])[0]
    material = cast(dict[str, object], entry["material"])
    if case == "wall":
        zones["floor"] = "x"
    elif case == "material":
        entry["material"] = []
    elif case == "layers":
        material["layers"] = {}
    elif case == "layer":
        cast(list[object], material["layers"])[0] = 5
    elif case == "kind-list":
        material["kind"] = []
    else:
        material["kind"] = {}
    return document


@pytest.mark.parametrize("case", ("wall", "material", "layers", "layer", "kind-list", "kind-dict"))
def test_broken_floor_is_refused_alike_on_every_route(tmp_path: Path, case: str) -> None:
    """壞容器與非字串種類：預覽白話 400、檢查列問題、存檔 422 問題清單不寫檔、換別面牆預設照樣點名地板，都不准崩。"""
    document = broken_floor(case)
    with _app(tmp_path) as client:
        preset = client.get("/api/input-defaults").json()["construction_presets"][1]
        preview = client.post("/api/input-preview", json=document)
        validate = client.post("/api/validate", json=document)
        save = client.put("/api/schemes/broken", json=document)
        edit = client.post("/api/input-edit", json={"scheme": document, "action": "wall_preset",
            "value": preset["id"], "wall": "ceiling"})
    assert preview.status_code == 400 and edit.status_code == 400, (preview.text, edit.text)
    assert validate.status_code == 200 and save.status_code == 422, (validate.text, save.text)
    texts = (preview.json()["error"], edit.json()["error"],
             *("；".join(row["text"] for row in response.json()["problems"]) for response in (validate, save)))
    assert all("地板材料構造" in text for text in texts), texts
    assert not (tmp_path / "schemes" / "broken.json").exists()


def test_formal_refusal_of_flow_resistivity_is_not_repeated_by_range_rule(tmp_path: Path) -> None:
    """流阻 0：正式驗證已經拒收（要大於 0），範圍那條不再補；補上的只回正式驗證之外的，不重回正式驗證那幾條。"""
    document = preset_document({"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "model": "komatsu", "thickness_m": .05, "flow_resistivity_pa_s_m2": 0.}]})
    document["scheme_id"] = "zero"
    problems = validate_scheme(document, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert problems
    assert material_input_problems(document, problems) == ()
    with _app(tmp_path) as client:
        validate = client.post("/api/validate", json=document)
        save = client.put("/api/schemes/zero", json=document)
    assert validate.status_code == 200 and save.status_code == 422, (validate.text, save.text)
    for response in (validate, save):
        text = "；".join(row["text"] for row in response.json()["problems"])
        assert "地板材料構造" in text and "流阻" in text
        assert "可用範圍" not in text


@pytest.mark.parametrize("layers", ("missing", [], None))
@pytest.mark.parametrize("route", ("preview", "validate"))
def test_missing_layer_list_is_plain_refusal(tmp_path: Path, layers: object, route: str) -> None:
    with _app(tmp_path) as client:
        preset = client.get("/api/input-defaults").json()["construction_presets"][0]
        material = deepcopy(preset["material"])
        if layers == "missing":
            material.pop("layers")
        else:
            material["layers"] = layers
        document = preset_document(material)
        response = client.post("/api/input-preview" if route == "preview" else "/api/validate", json=document)
    assert response.status_code == (400 if route == "preview" else 200), response.text
    body = response.json()
    text = body["error"] if route == "preview" else "；".join(row["text"] for row in body["problems"])
    assert "地板材料構造" in text and "至少一層" in text
    assert "第 1 層" not in text and "layers" not in text


def test_preview_layer_range_error_is_plain_400(tmp_path: Path) -> None:
    """流阻超出範圍時預覽回白話 400：點名牆、層與欄位中文名，不漏模型代號與英文欄名（#972 由
    test_gui_construction_input_browser 的 layer_error[range] 搬來；字由伺服器組，網頁只印這一行，
    網頁印字那一段仍由那支瀏覽器考卷的 [half] 守）。"""
    with _app(tmp_path) as client:
        material = deepcopy(client.get("/api/input-defaults").json()["construction_presets"][0]["material"])
        ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml")).komatsu
        material["layers"][0]["flow_resistivity_pa_s_m2"] = ranges.sample_flow_resistivity_max_pa_s_m2 * 2
        response = client.post("/api/input-preview", json=preset_document(material))
    assert response.status_code == 400, response.text
    text = response.json()["error"]
    assert "地板材料構造 › 第 1 層" in text and "流阻" in text
    assert "komatsu" not in text and "flow_resistivity_pa_s_m2" not in text


@pytest.mark.parametrize("case", ("half", "range"))
@pytest.mark.parametrize("other_wall", (False, True))
def test_preset_replaces_bad_target_but_keeps_other_wall_errors(tmp_path: Path, case: str, other_wall: bool) -> None:
    with _app(tmp_path) as client:
        presets = client.get("/api/input-defaults").json()["construction_presets"]
        material = deepcopy(presets[0]["material"])
        layer = material["layers"][0]
        ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml")).komatsu
        layer["thickness_m" if case == "half" else "flow_resistivity_pa_s_m2"] = (
            None if case == "half" else ranges.sample_flow_resistivity_max_pa_s_m2 * 2)
        document = preset_document(material)
        if other_wall:
            scene = cast(dict[str, object], document["scene"])
            zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
            zones["ceiling"][0]["material"] = deepcopy(material)
        original = deepcopy(document)
        response = client.post("/api/input-edit", json={"scheme": document, "action": "wall_preset",
            "value": presets[1]["id"], "wall": "floor"})
        assert response.status_code == (400 if other_wall else 200), response.text
        if other_wall:
            text = response.json()["error"]
            assert "天花材料構造" in text and "第 1 層" in text
            assert "地板材料構造" not in text
        else:
            changed = response.json()["scheme"]
            assert changed["scene"]["surface_zones_by_wall"]["floor"][0]["material"] == presets[1]["material"]
            expected = deepcopy(original)
            cast(dict[str, object], cast(dict[str, object], expected["scene"])["surface_zones_by_wall"])["floor"] = [
                {"area": "whole_wall", "material": presets[1]["material"]}]
            assert changed == expected
            assert not client.post("/api/validate", json=changed).json()["problems"]
    assert document == original


def test_preset_leaves_half_filled_room_to_formal_validation(tmp_path: Path) -> None:
    """牆以外的半填數字跟其他填值動作一樣不擋換預設，留給正式驗證列原因。"""
    with _app(tmp_path) as client:
        presets = client.get("/api/input-defaults").json()["construction_presets"]
        document = preset_document(presets[0]["material"])
        cast(dict[str, object], cast(dict[str, object], document["scene"])["room_m"])["Lx"] = None
        response = client.post("/api/input-edit", json={"scheme": document, "action": "wall_preset",
            "value": presets[1]["id"], "wall": "floor"})
        assert response.status_code == 200, response.text
        changed = response.json()["scheme"]
        assert changed["scene"]["surface_zones_by_wall"]["floor"][0]["material"] == presets[1]["material"]
        assert changed["scene"]["room_m"]["Lx"] is None
        assert client.post("/api/validate", json=changed).json()["problems"]


@pytest.mark.parametrize("field,value,label", (("kind", "slab", "種類"),
    ("model", "foo", "多孔模型"), ("material_class", "wood", "材料類別"), ("method", "bessel_ingard", "算法")))
@pytest.mark.parametrize("layer_kind", ("porous", "air", "fabric", "micro_perforated", "perforated", "slotted"))
def test_unknown_layer_codes_have_plain_chinese_display(
    tmp_path: Path, field: str, value: str, label: str, layer_kind: str,
) -> None:
    with _app(tmp_path) as client:
        material = client.get("/api/input-defaults").json()["construction_presets"][0]["material"]
        if layer_kind == "air":
            material["layers"] = [{"kind": "air", "thickness_m": .05}]
        if layer_kind not in ("porous", "air"):
            from tests.engine.test_construction_facings_models import FACING_CASES
            material["layers"] = [dict(FACING_CASES[layer_kind])]
        material["layers"][0][field] = value
        response = client.post("/api/validate", json=preset_document(material))
    assert response.status_code == 200, response.text
    rows = response.json()["problems"]
    assert rows
    text = "；".join(row["text"] for row in rows)
    assert "地板材料構造" in text and label in text
    for code in ("kind", "model", "material_class", "komatsu", "miki", "wilson_2015", "mechel_1976", "fibrous", "foam"):
        assert code not in text, text
    assert "代號 層種類代號" not in text


@pytest.mark.parametrize("container", ("scene", "zones", "wall", "entry"))
@pytest.mark.parametrize("bad", (None, "x", []))
def test_preset_checks_target_containers_before_replacing(tmp_path: Path, container: str, bad: object) -> None:
    with _app(tmp_path) as client:
        preset = client.get("/api/input-defaults").json()["construction_presets"][0]
        document = preset_document(preset["material"])
        scene = cast(dict[str, object], document["scene"])
        zones = cast(dict[str, object], scene["surface_zones_by_wall"])
        if container == "scene":
            document["scene"] = bad
        elif container == "zones":
            scene["surface_zones_by_wall"] = bad
        elif container == "wall":
            zones["floor"] = bad
        else:
            cast(list[object], zones["floor"])[0] = bad
        response = client.post("/api/input-edit", json={"scheme": document, "action": "wall_preset",
            "value": preset["id"], "wall": "floor"})
    assert response.status_code == 400, response.text
    assert response.json()["error"]


def test_material_message_keeps_codes_inside_alphanumeric_names() -> None:
    problem = SchemeProblem("scene.surface_zones_by_wall.floor.0.material", "floor1 1floor floor_a afloor；floor")
    text = str(plain_problems((problem,), {})[0]["text"])
    assert "floor1 1floor floor_a afloor" in text
    assert text.endswith("；地板")


async def _new_facing_api_roundtrip(tmp_path: Path, kind: str) -> None:
    from copy import deepcopy
    from aosr.gui.problem_text import material_summary
    from aosr.materials.construction_models import Assembly
    from tests.engine.test_construction_facings_models import FACING_CASES
    from tests.engine.test_construction_facings import BACKING
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        defaults = await client.get("/api/input-defaults")
        assert defaults.status_code == 200
        layer = (deepcopy(defaults.json()["construction_presets"][0]["material"]["layers"][0]) |
            {"flow_resistivity_source": "density_table", "flow_resistivity_pa_s_m2": 4000.}) if kind == "porous" else deepcopy(FACING_CASES[kind])
        if kind in ("perforated", "slotted"):
            layer.update(BACKING)
        material: dict[str, object] = {"kind": "assembly", "layers": [layer, {"kind": "air", "thickness_m": .05}], "backing": "rigid"}
        data = preset_document(material) | {"scheme_id": "facings"}
        preview = await client.post("/api/input-preview", json=data)
        assert preview.status_code == 200, preview.text
        saved = await client.put("/api/schemes/facings", json=data)
        assert saved.status_code == 200, saved.text
        loaded = await client.get("/api/schemes/facings")
        assert loaded.status_code == 200
        assert (await client.post("/api/input-preview", json=loaded.json()["scheme"])).status_code == 200
    shown = material_summary(Assembly.model_validate(material))
    for code in (*FACING_CASES, "density_table", "unspecified", "surface_mass_kg_m2"):
        assert code not in shown
    assert layer in loaded.json()["scheme"]["scene"]["surface_zones_by_wall"]["floor"][0]["material"]["layers"]


async def _new_facing_api_errors(tmp_path: Path, kind: str) -> None:
    from copy import deepcopy
    from tests.engine.test_construction_facings_models import FACING_CASES
    layer = deepcopy(FACING_CASES[kind])
    material: dict[str, object] = {"kind": "assembly", "layers": [layer], "backing": "rigid"}
    field = "flow_resistance_pa_s_m" if kind == "fabric" else "open_area"
    layer[field] = 0.
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        response = await client.post("/api/validate", json=preset_document(material))
    assert response.status_code == 200
    shown = "；".join(row["text"] for row in response.json()["problems"])
    assert "地板" in shown and "第 1 層" in shown
    for code in (*FACING_CASES, field, "Input", "greater"):
        assert code not in shown


@pytest.mark.parametrize("kind", ("fabric", "micro_perforated", "perforated", "slotted", "porous"))
def test_new_facing_api_save_reload_preview_and_defaults(tmp_path: Path, kind: str) -> None:
    """同事件迴圈走真 ASGI 路由，避開測試客戶端跨執行緒的環境限制。"""
    asyncio.run(_new_facing_api_roundtrip(tmp_path, kind))


@pytest.mark.parametrize("kind", ("fabric", "micro_perforated", "perforated", "slotted"))
def test_new_facing_api_errors_are_plain_chinese(tmp_path: Path, kind: str) -> None:
    asyncio.run(_new_facing_api_errors(tmp_path, kind))


HOLE_PATTERN_WORDS = {"square": "方格", "staggered_60": "交錯 60°", "staggered_45": "交錯 45°", "rectangular": "長方格"}
PATTERN_LAYERS: dict[str, dict[str, object]] = {
    "staggered-45-backed": {"kind": "perforated", "thickness_m": .0125, "hole_diameter_m": .008, "hole_spacing_m": .02,
        "hole_pattern": "staggered_45", "backing_fabric_surface_mass_kg_m2": .063, "backing_fabric_flow_resistance_pa_s_m": 236.},
    "micro-rectangular": {"kind": "micro_perforated", "thickness_m": .0005, "hole_diameter_m": .0005, "hole_spacing_m": .005,
        "hole_pattern": "rectangular", "hole_spacing_2_m": .006},
    "slot-spacing": {"kind": "slotted", "thickness_m": .0125, "slot_width_m": .006, "slot_spacing_m": .03},
}


async def _pattern_api_roundtrip(tmp_path: Path, name: str) -> None:
    layer = deepcopy(PATTERN_LAYERS[name])
    data = preset_document({"kind": "assembly", "layers": [layer, {"kind": "air", "thickness_m": .05}], "backing": "rigid"}) | {"scheme_id": name}
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        defaults = await client.get("/api/input-defaults")
        assert defaults.status_code == 200
        for kind in ("micro_perforated", "perforated"):
            assert defaults.json()["material_form"][kind]["fields"]["hole_pattern"]["options"] == HOLE_PATTERN_WORDS
        preview = await client.post("/api/input-preview", json=data)
        assert preview.status_code == 200, preview.text
        saved = await client.put(f"/api/schemes/{name}", json=data)
        assert saved.status_code == 200, saved.text
        loaded = await client.get(f"/api/schemes/{name}")
        assert loaded.status_code == 200
        assert loaded.json()["scheme"]["scene"]["surface_zones_by_wall"]["floor"][0]["material"]["layers"][0] == layer
        assert (await client.post("/api/input-preview", json=loaded.json()["scheme"])).status_code == 200


def test_hole_pattern_options_are_plain_chinese() -> None:
    forms = material_form_spec()
    for kind in ("micro_perforated", "perforated"):
        fields = cast(dict[str, dict[str, object]], forms[kind]["fields"])
        assert fields["hole_pattern"]["options"] == HOLE_PATTERN_WORDS


@pytest.mark.parametrize("name", PATTERN_LAYERS)
def test_pattern_route_api_save_reload_preview(tmp_path: Path, name: str) -> None:
    """孔距＋排法或縫距那條路：存進去、讀回逐欄相等、讀回再預覽也收。"""
    asyncio.run(_pattern_api_roundtrip(tmp_path, name))


# 小松纖維模型流阻 3000 Pa·s/m²：比手動下限低（數字考卷自填，不是哪一種真材料）。
LOW_FLOW_WALL: dict[str, object] = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05,
     "flow_resistivity_pa_s_m2": 3000.0}]}


def test_flow_resistivity_out_of_range_is_named_on_the_wall_behind_a_mounted_layer() -> None:
    """Astra 審第二步第 3 組 2-15：同一筆超出小松範圍的流阻，直接當牆會被網頁點名；包成貼層背後的原牆，修前網頁放行，
    要到實算求阻抗才拒收。網頁檢查要走跟求解同一個結構，點名到原牆那一層。"""
    mounted: dict[str, object] = {"kind": "mounted_on_wall", "layers": [{"kind": "air", "thickness_m": 0.02}], "wall": deepcopy(LOW_FLOW_WALL)}
    problems = web_scheme_problems(preset_document(mounted), capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert ("scene.surface_zones_by_wall.floor.0.material.mounted_on_wall.wall.assembly.layers.0.porous.flow_resistivity_pa_s_m2"
            in [problem.path for problem in problems])


def test_flow_resistivity_out_of_range_is_named_on_a_slanted_wall() -> None:
    """2-15 另一半：切角房的斜牆自己給的材料（``scene.plan.corner_materials``）不在六面分區裡，修前網頁檢查不看它。"""
    document = _planned("cut", {"back_left": _corner(_constant(2100.0))}).model_dump(mode="json")
    document["scene"]["plan"]["corner_materials"]["back_left"]["material"] = deepcopy(LOW_FLOW_WALL)
    problems = web_scheme_problems(document, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert ("scene.plan.corner_materials.back_left.material.assembly.layers.0.porous.flow_resistivity_pa_s_m2"
            in [problem.path for problem in problems])


def _flow_problem(problems: tuple[SchemeProblem, ...], path: str) -> SchemeProblem:
    found = [problem for problem in problems if problem.path == path]
    assert len(found) == 1, [problem.path for problem in problems]
    return found[0]


def test_flow_resistivity_behind_a_mounted_layer_names_the_original_wall_in_words() -> None:
    """Fable 審丙丁 M1（2-15 的字）：貼層背後原牆那一層流阻超出範圍，修前畫面寫「地板材料構造 › 第 1 層 › 流阻」，
    看起來是貼層的第 1 層（這裡是空氣層，沒有流阻），沒講是原本的牆；輸入頁每改一下都被這一句拒收。"""
    mounted: dict[str, object] = {"kind": "mounted_on_wall", "layers": [{"kind": "air", "thickness_m": 0.02}], "wall": deepcopy(LOW_FLOW_WALL)}
    document = preset_document(mounted)
    problems = web_scheme_problems(document, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    problem = _flow_problem(problems, "scene.surface_zones_by_wall.floor.0.material.mounted_on_wall.wall.assembly.layers.0"
                                      ".porous.flow_resistivity_pa_s_m2")
    expected = f"地板材料構造 › 原本的牆 › 第 1 層 › 流阻，Pa·s/m²：{problem.message}"
    assert [row["text"] for row in plain_problems((problem,), document)] == [expected]
    with pytest.raises(InputShapeError) as refused:
        check_input_shape(document, CAPABILITIES, DIRECTIVITY)
    assert expected in str(refused.value)


def test_flow_resistivity_on_a_slanted_wall_names_the_corner_in_words() -> None:
    """Fable 審丙丁 M1（2-15 的字）：切角房斜牆自己的材料流阻超出範圍，修前畫面寫英文鍵名
    （「房間與材料 › plan › corner_materials › back_left › …」）。斜牆照結果頁施工清單的叫法（左後斜牆）。"""
    document = _planned("cut", {"back_left": _corner(_constant(2100.0))}).model_dump(mode="json")
    document["scene"]["plan"]["corner_materials"]["back_left"]["material"] = deepcopy(LOW_FLOW_WALL)
    problems = web_scheme_problems(document, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    problem = _flow_problem(problems, "scene.plan.corner_materials.back_left.material.assembly.layers.0.porous.flow_resistivity_pa_s_m2")
    expected = f"左後斜牆材料構造 › 第 1 層 › 流阻，Pa·s/m²：{problem.message}"
    assert [row["text"] for row in plain_problems((problem,), document)] == [expected]
