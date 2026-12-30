"""最佳化材料的開跑預覽與材料（#2216）：每一區的做法、材料庫、深度上限、門窗紀錄從存檔一路到搜尋命令列。

拒收的一律從網址打進去：預覽就講明原因、一個服務都沒開。放行的核命令列真的收到的那一串，不只看預覽說了什麼。
材料、房間與數字全是編的。
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.gradient import cli
from aosr.gradient.fixed_surfaces import parse_fixed_surfaces, parse_max_depths
from aosr.gradient.start_config import SETTINGS_CHANGED_TEXT, refuse_changed_settings
from aosr.gui.gradient_plan import DirectRequest, builtin_depth_targets
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.gui.zone_targets import default_candidates
from aosr.geometry.shoebox import Wall
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._corner_zoning_cases import BACK_CUT, cell, constant, plan_document, scheme as cut_scheme
from tests.engine._direct_gui_cases import VIEW, DirectPage, _direct_data, _direct_room, _direct_serve, _flags, _refused
from tests.engine._gradient_gui_cases import NAME, SEARCH, SETTINGS, Record, _scheme
from tests.engine._library_entry_cases import _ENTRY, FIXED, MEASURED, _fixed, _measured
from tests.engine._opening_cases import CURTAIN, DOOR, GLASS, GYPSUM, PANEL, PLAIN, design as opening_design, room as opening_room, surface
from tests.engine._surface_zone_cases import NEW, OLD, room109_document, zone_document

ROCK, BUILT, CARPET = "rock_wool_60k", "panel_built", "carpet_on_concrete"
WOOL, WOOL_START = "glass_wool_48k", "glass_wool_48k_50mm_gap50"
Zones = dict[str, dict[str, Record]]


def _rock(**changes: object) -> library.LibraryEntry:
    """使用者自己填的可調岩棉；``changes`` 換掉其中幾格。"""
    return _ENTRY.validate_python({
        "kind": "optimizable", "id": ROCK, "label": "60K 岩棉（自填）", "provenance": "model", "source": "使用者自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15} | changes)


def _built() -> library.LibraryEntry:
    """使用者自己組的固定吸音板：多層構造，不是實測表。"""
    return _ENTRY.validate_python({
        "kind": "fixed", "id": BUILT, "label": "自組吸音板（自填）", "provenance": "model", "source": "自填構造",
        "material": {"kind": "assembly", "backing": "rigid", "layers": [
            {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 15000.0, "material_class": "fibrous"},
            {"kind": "air", "thickness_m": 0.05}]}})


def _stock(data_dir: Path, *entries: library.LibraryEntry) -> Path:
    """使用者材料庫換成這幾筆。"""
    path = user_library_path(data_dir)
    path.write_text(library.dump_user_library(entries), encoding="utf-8")
    return path


def _raw(data_dir: Path, scheme_id: str, zones: Zones, **fields: object) -> Path:
    """分區做法照這一份原樣寫成檔（不經產品存檔那一支：要考的就是檔裡寫了什麼）。"""
    path = data_dir / "designs" / f"{scheme_id}.json"
    path.write_text(json.dumps({"scheme_id": scheme_id, "zones": zones, **fields}, ensure_ascii=False), encoding="utf-8")
    return path


def _allow(data_dir: Path, *allowed: str, **more: object) -> None:
    """切成 2×2 的前牆兩區交給搜尋：第一區只准用 ``allowed``，第二區只准 48K 玻璃棉。"""
    _raw(data_dir, NAME, {"x0": {"r0_c0": {"mode": "search", "allowed": list(allowed), **more}, "r1_c1": {"mode": "search", "allowed": [WOOL]}}})


def _starts(shown: Record) -> dict[str, str | None]:
    plan = cast(dict[str, list[str]], shown["plan"])
    return dict(zip(plan["surfaces"], cast("list[str | None]", plan["presets"]), strict=True))


def _nothing_opened(page: DirectPage) -> bool:
    return page.launcher.launched == [] and page.job_ids() == []


# ---- 頁面與命令列 ----

def test_the_page_and_every_file_it_loads_are_served(tmp_path: Path) -> None:
    """頁面引用的每一個樣式與程式檔都拿得到（少一個就整頁空白）；03 頁有連過來。"""
    with _direct_serve(_direct_data(tmp_path)) as page:
        answer = page.client.get("/gradient")
        assert answer.status_code == 200 and "<title>最佳化材料</title>" in answer.text
        files = re.findall(r'(?:src|href)="(/static/[^"]+)"', answer.text)
        assert {"gradient.js", "gradient.css"} <= {file.partition("?")[0].rpartition("/")[2] for file in files}
        assert {file: page.client.get(file).status_code for file in files} == dict.fromkeys(files, 200)
        assert "`/gradient?scheme=" in page.client.get(f"/static/{'zone_modes' + '.js'}").text


def test_the_search_gets_a_byte_for_byte_copy_and_a_machine_set_for_one_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """方案檔換行混雜也原封不動凍一份；命令列走包一層的執行入口，讀的是凍住的那份，照規定表比對、單緒、編譯結果留著下次用。"""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    data_dir = _direct_data(tmp_path)
    saved = data_dir / "schemes" / f"{NAME}.json"
    lines = json.dumps(json.loads(saved.read_bytes()), indent=2).split("\n")
    raw = "".join(line + ("\n", "\r\n", "\r")[index % 3] for index, line in enumerate(lines)).encode()
    saved.write_bytes(raw)
    with _direct_serve(data_dir) as page:
        directory = data_dir / "gradient" / page.opened(max_steps=5)
        (_, argv, env, cwd), = page.launcher.launched
        command = page.command()
    assert (directory / "scheme.json").read_bytes() == raw == saved.read_bytes()
    assert argv[1:3] == ["-m", "aosr.gui.gradient_exec"]
    at = argv.index("--") + 1
    assert argv[at:at + 4] == [sys.executable, "-m", "aosr.gradient.cli", "start"]
    sent = {name: _flags(command, name) for name in ("--scheme", "--root", "--purpose", "--engine-commit", "--max-steps")}
    assert sent == {"--scheme": [str(directory / "scheme.json")], "--root": [str(directory / "root")], "--purpose": [_scheme().purpose],
                    "--engine-commit": ["a" * 40], "--max-steps": ["5"]}
    assert "--compute-check" in command and "--materials" not in command  # 沒有自己的材料就不提材料庫
    assert {env[name] for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")} == {"1"}
    assert env["JAX_COMPILATION_CACHE_DIR"] == str(tmp_path / "cache" / "aosr" / "jax-compile") and (cwd / "pyproject.toml").is_file()


@pytest.mark.parametrize(("kind", "design"), [("zoned", SEARCH), ("whole", {"x0": {"whole_wall": "search"}})])
def test_a_scheme_without_a_low_frequency_axis_is_searched_on_the_formal_one(
        tmp_path: Path, kind: str, design: dict[str, dict[str, str]]) -> None:
    """網頁存的方案沒寫低頻軸：預覽與開跑都照正式搜尋那一條，交給搜尋的快照寫著它；原檔一個位元都不動。"""
    data_dir = _direct_data(tmp_path, kind, design)
    saved = data_dir / "schemes" / f"{NAME}.json"
    document = json.loads(saved.read_bytes())
    assert document["scene"].pop("low_frequency_axis") == LowFrequencyAxis.SEARCH_48.value
    saved.write_text(json.dumps(document), encoding="utf-8")
    before = saved.read_bytes()
    with _direct_serve(data_dir) as page:
        page.opened()
        scheme, = _flags(page.command(), "--scheme")
    assert Scheme.model_validate_json(Path(scheme).read_bytes()) == _scheme(kind) and saved.read_bytes() == before


@pytest.mark.parametrize("allowed", [(), (WOOL, "glass_wool_24k"), (WOOL, ROCK)], ids=["everything", "built in only", "with my own"])
@pytest.mark.parametrize("steps", [None, 7])
def test_the_page_and_the_search_agree_on_which_settings_they_read(tmp_path: Path, allowed: tuple[str, ...], steps: int | None) -> None:
    """預覽記的設定指紋，就是命令列照它收到的參數讀出來的那一份；有沒有用到自己的材料、改過步數都一樣。檔案換了命令列就不跑。"""
    data_dir = _direct_data(tmp_path)
    _stock(data_dir, _rock())
    if allowed:
        _allow(data_dir, *allowed)
    with _direct_serve(data_dir) as page:
        job_id = page.opened(**({} if steps is None else {"max_steps": steps}))
        args = cli._parser().parse_args(page.command())
        started = json.loads((data_dir / "gradient" / job_id / "job.json").read_bytes())["started_with"]
    settings = load_material_gradient_settings(args.settings)
    assert started["settings"] == args.settings_fingerprint == settings.full_fingerprint and args.max_steps == steps
    refuse_changed_settings(settings, args.settings_fingerprint)
    other = settings.model_copy(update={"templates": settings.templates.model_copy(update={"max_seconds": settings.templates.max_seconds + 1})})
    with pytest.raises(ValueError, match=SETTINGS_CHANGED_TEXT):
        refuse_changed_settings(other, args.settings_fingerprint)


# ---- 排不出來的 ----

@pytest.mark.parametrize(("design", "parameters", "said"), [
    ({}, {}, "沒有任何一區交給搜尋"),
    ({"x0": {"r0_c0": "keep_original"}}, {}, "沒有任何一區交給搜尋"),
    ({"x0": {"r9": "search"}}, {}, "對不上"),
    (SEARCH, {"family": "missing"}, "家族代號不認識"),
    (SEARCH, {"max_depths": {"x0": {"r0_c1": 0.1}}}, "不是交給搜尋的區"),
    (SEARCH, {"max_depths": {"x0": {"r9": 0.1}}}, "方案裡沒有"),
])
def test_a_plan_that_cannot_be_made_says_why(tmp_path: Path, design: dict[str, dict[str, str]], parameters: Record, said: str) -> None:
    """一區都沒交給搜尋、做法對不上方案、家族不認識、深度上限給錯區：預覽當場講，不會開出一跑。"""
    data_dir = _direct_data(tmp_path)
    _raw(data_dir, NAME, {wall: {zone: {"mode": mode} for zone, mode in zones.items()} for wall, zones in design.items()})
    with _direct_serve(data_dir) as page:
        assert said in _refused(page.plan(**parameters), 400, "refused_input") and _nothing_opened(page)


@pytest.mark.parametrize("fields", [{"max_steps": 0}, {"max_steps": 1.5}, {"max_depths": {"x0": {"r0_c0": 0.0}}},
                                    {"max_depths": {"x0": {"r0_c0": math.inf}}}, {"device": "tpu"}, {"steps": 3}, {"frequency_batch": 0}],
                         ids=lambda fields: next(iter(fields)))
def test_options_that_mean_nothing_are_refused(tmp_path: Path, fields: Record) -> None:
    """步數不是正整數、深度上限不是正的有限數、沒聽過的裝置、格子名打錯：請求那一層就不收，網址送進來也一樣。"""
    with pytest.raises(ValueError, match=next(iter(fields))):
        DirectRequest.model_validate(fields)
    with _direct_serve(_direct_data(tmp_path)) as page:
        text = json.dumps({"parameters": fields})  # 無限大照寫成 Infinity 送
        answer = page.client.post(f"/api/gradient/schemes/{NAME}/plan", content=text, headers=VIEW | {"content-type": "application/json"})
        assert answer.status_code == 400 and answer.json()["error"]["code"] in ("bad_request", "refused_input") and _nothing_opened(page)


@pytest.mark.parametrize(("kind", "zone", "surface_id"), [("whole", "whole_wall", "x0"), ("single", "all", "x0@all")])
def test_an_uncut_wall_and_one_full_rectangle_keep_their_own_names(tmp_path: Path, kind: str, zone: str, surface_id: str) -> None:
    """整面一區叫牆名，一塊矩形蓋滿整面叫「牆@區」；只有交給搜尋的那一片有起點，其餘固定照方案的材料。"""
    with _direct_serve(_direct_data(tmp_path, kind, {"x0": {zone: "search"}})) as page:
        shown = page.shown()
        page.opened()
        fixed = parse_fixed_surfaces(_flags(page.command(), "--fixed-surface"))
    starts = _starts(shown)
    assert {name: start for name, start in starts.items() if start is not None} == {surface_id: WOOL_START} and len(starts) == 6
    assert fixed == dict.fromkeys(set(starts) - {surface_id}, "scheme-material")


# ---- 使用者自己的材料 ----

def test_my_own_material_is_offered_last_and_the_search_gets_its_own_copy(tmp_path: Path) -> None:
    """自己填的可調材料排在內建的後面、選了就從它開始；固定的不當成可以微調的一種。交給搜尋的是材料庫那一刻的一份，之後改材料庫不影響。"""
    data_dir = _direct_data(tmp_path)
    mine = _stock(data_dir, _fixed(), _rock())
    before = mine.read_bytes()
    with _direct_serve(data_dir) as page:
        shown = page.shown(family=ROCK)
        defaults = cast(Record, shown["defaults"])
        families = cast(list[str], defaults["families"])
        assert families[-1] == ROCK and FIXED not in families and defaults["family"] == ROCK
        assert {start for start in _starts(shown).values() if start} == {ROCK}
        assert {start["start"] for start in cast(list[Record], shown["starts"])} == {"60K 岩棉（自填）"}
        copy = data_dir / "gradient" / page.opened(family=ROCK) / "materials.json"
        assert _flags(page.command(), "--materials") == [str(copy)]
        _stock(data_dir)
        assert copy.read_bytes() == before


def test_only_what_each_zone_may_use_goes_to_the_search(tmp_path: Path) -> None:
    """准用清單寫代號：可調的照代號、固定成品換成 ``fixed:`` 的寫法；起點從清單裡挑，選定的那一種不准用就換一種。
    沒寫清單的面照那面牆本來就准用的，跟平常一樣的不多寫。"""
    walls = [wall.wall_name() for wall in Wall.all()]
    data_dir = _direct_data(tmp_path, "whole", {wall: {"whole_wall": "search"} for wall in walls})
    _stock(data_dir, _measured(imaginary=False))
    plain: Zones = {wall: {"whole_wall": {"mode": "search"}} for wall in walls}
    listed = {"x0": ["glass_wool_24k", MEASURED], "floor": ["none", CARPET], "ceiling": [WOOL, "none"]}
    with _direct_serve(data_dir) as page:
        _raw(data_dir, NAME, plain | {wall: {"whole_wall": {"mode": "search", "allowed": allowed}} for wall, allowed in listed.items()},
             left_right_symmetry="off")
        shown = page.shown()
        starts = _starts(shown)
        assert (starts["x0"], starts["floor"], starts["ceiling"]) == ("glass_wool_24k_50mm", None, WOOL_START)
        page.opened()
        wanted = {"ceiling": f"{WOOL},none", "floor": f"none,fixed:{CARPET}", "x0": f"glass_wool_24k,fixed:{MEASURED}"}
        sent = dict(item.split("=", 1) for item in _flags(page.command(), "--allowed"))
        assert {wall: sent[wall] for wall in wanted} == wanted
        page.launcher.active.clear()

        _raw(data_dir, NAME, plain, left_right_symmetry="off")
        targets = builtin_depth_targets(SETTINGS)
        usual = {wall: default_candidates(targets, wall) for wall in walls}
        unusual = {wall: list(found) for wall, found in usual.items() if found != default_candidates(targets)}
        assert unusual and cast(Record, page.shown()["plan"]).get("allowed", {}) == unusual


@pytest.mark.parametrize("entry", [_built(), _measured(imaginary=False)], ids=["built", "measured table"])
def test_a_finished_product_from_my_library_reaches_the_search(tmp_path: Path, entry: library.LibraryEntry) -> None:
    """准用清單列了自己的固定成品（自組的、實測表的）：清單與材料庫那一份都交給搜尋，一樣照規定表比對。"""
    data_dir = _direct_data(tmp_path)
    _stock(data_dir, entry)
    _allow(data_dir, WOOL, entry.id)
    with _direct_serve(data_dir) as page:
        copy = data_dir / "gradient" / page.opened() / "materials.json"
        command = page.command()
    assert _flags(command, "--materials") == [str(copy)] and entry.id in copy.read_text(encoding="utf-8") and "--compute-check" in command
    assert _flags(command, "--allowed") == [f"x0@r0_c0={WOOL},fixed:{entry.id}", f"x0@r1_c1={WOOL}"]


def test_a_library_or_a_choice_that_cannot_be_used_says_why(tmp_path: Path) -> None:
    """固定成品不能當微調的那一種、每一區都寫了清單也不准給沒聽過的家族、清單只剩固定成品或寫了庫裡沒有的、材料庫壞掉：各講各的。"""
    data_dir = _direct_data(tmp_path)
    mine = _stock(data_dir, _fixed())
    with _direct_serve(data_dir) as page:
        assert re.search("固定材料.*整塊選或不選", _refused(page.plan(family=FIXED), 400, "refused_input"))
        _allow(data_dir, WOOL)
        assert "家族代號不認識：missing_family；可選：" in _refused(page.plan(family="missing_family"), 400, "refused_input")
        _allow(data_dir, FIXED)
        assert "只放了固定成品，程式沒得選" in _refused(page.plan(), 400, "refused_input")
        _allow(data_dir, "no_such")
        said = _refused(page.plan(), 400, "refused_input")
        assert "「no_such」材料庫裡找不到" in said
        _allow(data_dir, WOOL)
        mine.write_text("{", encoding="utf-8")
        assert "使用者材料庫（materials.json）讀不進來" in _refused(page.plan(), 400, "refused_input")
        assert _nothing_opened(page)


_THIN = _rock(id="idle_rock", label="閒置岩棉", cavity={"adjustable": True, "range_m": [0.0005, 0.1], "initial_m": 0.04})
_LOOSE = _rock(id="idle_flow", label="閒置流阻棉", porous={"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 3000.0,
                                                    "material_class": "fibrous"})
_LINKED = _rock(id="idle_linked", label="閒置掛預設棉", preset_members=["glass_wool_48k_50mm"])


def test_a_bad_material_stops_only_the_search_that_may_use_it(tmp_path: Path) -> None:
    """材料庫裡有算不了的材料：沒有一區用得到就照開，提醒略過了哪一筆，就算選單正好選著它，起點也換成准用的；用得到就不給開。"""
    data_dir = _direct_data(tmp_path)
    _allow(data_dir, WOOL)
    with _direct_serve(data_dir) as page:
        old = page.shown()
        _stock(data_dir, _THIN, _LOOSE, _LINKED)  # 預覽之後別的分頁存進來：這一刻用不到它，照樣先看過新的預覽
        assert _refused(page.start(old), 409, "plan_changed") and _nothing_opened(page)

        shown = page.shown(family="idle_rock")
        notes = cast(list[str], shown["warnings"])
        assert len(notes) == 3 and all("略過" in note and "搜尋都開不了" not in note for note in notes)
        thin, loose, linked = notes
        assert "閒置岩棉" in thin and "請到材料頁" in thin and "閒置流阻棉" in loose and "3000" in loose and "閒置掛預設棉" in linked
        assert {start for start in _starts(shown).values() if start} == {WOOL_START}
        page.opened(family="idle_rock")
        page.launcher.active.clear()

        for entry, word in ((_THIN, "空腔"), (_LOOSE, "3000"), (_LINKED, "preset_members")):
            _allow(data_dir, WOOL, entry.id)
            for parameters in ({}, {"family": entry.id}):
                said = _refused(page.plan(**parameters), 400, "refused_input")
                assert entry.label in said and entry.id in said and word in said
            assert _refused(page.start(shown), 409, "plan_changed")  # 拿之前的預覽照按也開不了
        assert len(page.launcher.launched) == 1


def test_the_range_someone_set_for_a_zone_reaches_the_search(tmp_path: Path) -> None:
    """這一區的 48K 玻璃棉只准 5～10 公分、空腔 0～8 公分：計畫只記有設的那一區，命令列多一個 ``--range``；沒設的不多寫。"""
    data_dir = _direct_data(tmp_path)
    with _direct_serve(data_dir) as page:
        page.opened()
        assert _flags(page.command(), "--range") == []
        page.launcher.active.clear()
        _raw(data_dir, NAME, {"x0": {"r0_c0": {"mode": "search", "ranges": {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]}}},
                                     "r1_c1": {"mode": "search"}}})
        planned = cast(dict[str, dict[str, dict[str, Record]]], page.shown()["plan"])["ranges"]
        assert list(planned) == ["x0@r0_c0"] and list(planned["x0@r0_c0"]) == [WOOL]
        assert {key: planned["x0@r0_c0"][WOOL][key] for key in ("porous_m", "cavity_m")} == {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]}
        page.opened()
        assert _flags(page.command(), "--range") == [f"x0@r0_c0={WOOL}:0.05,0.1:0.0,0.08"]


# ---- 切角的房間 ----

def test_the_treatment_saved_on_a_slanted_wall_is_frozen_with_the_run(tmp_path: Path) -> None:
    """斜牆已經挑好的材料跟著方案一起凍住；開跑後改存檔不影響它，存檔也沒被動過。"""
    treatment: Record = {"kind": "mounted_on_wall", "wall": {"kind": "constant_impedance", "impedance_pa_s_m": 12000.0}, "layers": [
        {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0, "model": "komatsu", "material_class": "fibrous"}]}
    cut = {"along_end_m": 0.4, "along_side_m": 0.4}
    room = cut_scheme("slanted", plan_document(cuts={"front_left": cut, "front_right": cut}, corner_materials={"front_left": {"material": treatment}}))
    data_dir = _direct_room(tmp_path / "data", room, DesignSettings.model_validate(
        {"scheme_id": "slanted", "zones": {"y0": {"whole_wall": {"mode": "search"}}}}))
    saved = data_dir / "schemes" / "slanted.json"
    before = saved.read_bytes()
    with _direct_serve(data_dir) as page:
        job_id = str(page.start(page.shown("slanted")).json()["job_id"])
        assert saved.read_bytes() == before
        saved.write_text(cut_scheme("slanted", plan_document()).model_dump_json(), encoding="utf-8")
        frozen = Scheme.model_validate_json((data_dir / "gradient" / job_id / "scheme.json").read_bytes())
    assert frozen.scene.plan is not None and frozen.scene.plan.corner_materials is not None
    assert frozen.scene.plan.corner_materials["front_left"].material.model_dump(mode="json") == treatment


# ---- 整塊在切角外的分區，與排不進這間房的切面（#2243） ----

def _clipped(tmp_path: Path, inside: str, outside: str = "search", *, edge: float = 2.4, pasted: bool = False) -> Path:
    """後左切一角：左牆 2.4 公尺之後那一區整塊在切角外。右牆照原本的牆不動。``edge`` 往前一點，那一區在房裡就剩一條；
    ``pasted``：那一區的牆上貼著 5 公分棉加 5 公分空腔。"""
    plan = plan_document(cuts={"back_left": BACK_CUT}, corner_materials={"back_left": {"material": constant(5000.0)}})
    out = cell("out", (edge, 3.0), (0.0, 1.5), 5000.0)
    if pasted:
        out["material"] = {"kind": "mounted_on_wall", "wall": constant(5000.0), "layers": [
            {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 15000.0, "material_class": "fibrous"}, {"kind": "air", "thickness_m": 0.05}]}
    room = cut_scheme("clipped", plan, side_wall_zones=[cell("in", (0.0, edge), (0.0, 1.5), 5000.0), out])
    return _direct_room(tmp_path / "data", room, DesignSettings.model_validate({"scheme_id": "clipped", "zones": {
        "y0": {"in": {"mode": inside}, "out": {"mode": outside}}}}))


def test_a_searched_zone_outside_the_room_neither_stops_the_page_nor_searches_alone(tmp_path: Path) -> None:
    """切角外那一區設成搜尋：房裡還有一區在搜就照開；只剩它一區，預覽當場講是哪一區、為什麼，一個服務都沒開。"""
    with _direct_serve(_clipped(tmp_path / "some", "search")) as page:
        assert page.start(page.shown("clipped")).status_code == 200 and len(page.launcher.launched) == 1
    with _direct_serve(_clipped(tmp_path / "none", "keep_original")) as page:
        said = _refused(page.plan("clipped"), 400, "unsupported")
        assert said.startswith("左牆") and "在房間裡沒有牆面" in said and "沒有一區可以搜" in said and "y0" not in said
        assert _nothing_opened(page)


def test_the_preview_refuses_a_deep_material_the_final_run_would_refuse(tmp_path: Path) -> None:
    """左牆尾端在房裡只剩 0.05 公釐、又貼著有厚度的材料：最後的正式計算一定拒收，預覽就講是哪一區、怎麼改，一個服務都沒開。
    同一條沒貼東西、或貼著的那一區整塊在切角外，照開。"""
    with _direct_serve(_clipped(tmp_path, "search", "keep_original", edge=2.39995, pasted=True)) as page:
        said = _refused(page.plan("clipped"), 400, "unsupported")
        assert said.startswith("左牆「out」") and "在房間裡太窄" in said and "加寬" in said and not re.search(r"y0|@|weld|layer", said), said
        assert _nothing_opened(page)
        for edge, pasted in ((2.39995, False), (2.4, True)):
            _clipped(tmp_path, "search", "keep_original", edge=edge, pasted=pasted)
            assert page.plan("clipped").status_code == 200, (edge, pasted)


@pytest.mark.parametrize(("zone", "cut", "word"), [("out", (0.05,), "不在房間殼裡"), ("in", (0.1, 50.0), "超過房間那個方向的深度")])
def test_the_preview_refuses_cuts_the_room_cannot_take(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zone: str, cut: tuple[float, ...], word: str) -> None:
    """切面跟這間房對不上（排到沒有牆的那一區，或比房間還深）：計算一開始就會停的，預覽就要講，用牆名、不露代號。"""
    from aosr.geometry.patch_keys import patch_key
    from aosr.gradient import direct_cuts, direct_plan

    def misplaced(setup: direct_plan.SearchSetup) -> direct_cuts.WallCuts:
        found = direct_cuts.wall_cuts(setup)
        return found._replace(slabs=found.slabs | {patch_key(f"y0@{zone}"): (cut, cut[-1])})

    with _direct_serve(_clipped(tmp_path, "search")) as page:
        assert page.plan("clipped").status_code == 200
        monkeypatch.setattr("aosr.gui.gradient_direct.wall_cuts", misplaced)
        said = _refused(page.plan("clipped"), 400, "unsupported")
        assert "左牆" in said and word in said and not re.search(r"y0|面片|'|_", said), said
        assert _nothing_opened(page)


# ---- 深度上限與選料紀錄 ----

REED = construction("rigid", id="reed_panel", label="蘆葦試片", layers=[
    {"kind": "fabric", "surface_mass_kg_m2": 0.23, "flow_resistance_pa_s_m": 175.0}, {"kind": "air", "thickness_m": 0.081}])
_TOO_DEEP = ("總深 0.081 公尺", "超過", "0.05 公尺", "這一塊")


def _reed_room(tmp_path: Path, *, original: str = "none", picked: bool = True, cap: float = 0.05, built: bool = True) -> Path:
    """前牆固定貼著一塊 8.1 公分深的蘆葦板、後牆交給搜尋。``original``：做法檔指的原方案沒有、不見了、同位置是別種牆、同位置就是它；
    ``picked``：做法檔記不記得挑的是材料庫哪一筆；``built=False`` 牆上其實還是原本那片固定阻抗，只有紀錄說挑過。"""
    data_dir = tmp_path / "data"
    now = zone_document() | {"scheme_id": "reed"}
    cast(Record, now["scene"]).update(room_m={"Lx": 6.1, "Ly": 4.4, "Lz": 2.9}, low_frequency_axis=LowFrequencyAxis.SEARCH.value)
    before = json.loads(json.dumps(now)) | {"scheme_id": "reed_before"}
    panel = {"kind": "assembly", "backing": REED["backing"], "layers": REED["layers"]}
    for document, on_wall in ((now, built), (before, original == "same")):
        if on_wall:
            cast(dict[str, list[Record]], cast(Record, document["scene"])[NEW])["x0"][0]["material"] = panel
    _direct_room(data_dir, Scheme.model_validate(now))
    if original in ("same", "different"):
        _direct_room(data_dir, Scheme.model_validate(before))
    fixed: Record = {"mode": "fixed", "max_depth_m": cap} | ({"picked_entry": REED["id"]} if picked else {})
    _raw(data_dir, "reed", {"x0": {"whole_wall": fixed}, "xL": {"whole_wall": {"mode": "search"}}},
         original_scheme_id=None if original == "none" else "reed_before", left_right_symmetry="off")
    _stock(data_dir, _ENTRY.validate_python(REED))
    return data_dir


def _limits(page: DirectPage, scheme: str) -> Record:
    """分區頁對存著的這一份方案與做法怎麼說。"""
    order = {key: json.loads((page.data_dir / folder / f"{scheme}.json").read_bytes()) for key, folder in (("scheme", "schemes"), ("design", "designs"))}
    answer = page.client.post("/api/zone-limits", json=order)
    assert answer.status_code == 200, answer.text
    return cast(Record, answer.json())


def _saved(data_dir: Path) -> list[bytes]:
    return [path.read_bytes() for folder in ("schemes", "designs") for path in sorted((data_dir / folder).iterdir())]


@pytest.mark.parametrize("deleted", [False, True], ids=["in library", "deleted"])
@pytest.mark.parametrize(("original", "cap"), [("none", 0.05), ("missing", 0.05), ("different", 0.05), ("same", 0.05), ("none", 0.09)])
def test_a_fixed_panel_is_held_to_its_depth_from_the_saved_file_to_the_search(tmp_path: Path, original: str, cap: float, deleted: bool) -> None:
    """貼上去的板超過這一塊的上限：分區頁標紅、開跑講同一句，從材料庫刪掉那一筆也不放行。本來就是那片牆、或放得下，才開得了，
    命令列照方案的材料固定它、不另給深度上限。"""
    data_dir = _reed_room(tmp_path, original=original, cap=cap)
    if deleted:
        _stock(data_dir)
    before, fine = _saved(data_dir), original == "same" or cap > 0.081
    with _direct_serve(data_dir) as page:
        limits = _limits(page, "reed")
        if not fine:
            red, = cast(list[str], limits["refusals"])
            assert red.startswith("A-1：") and all(word in red for word in _TOO_DEEP)
            assert ("這一區現在的構造總深" if deleted else "蘆葦試片：不可用") in red
            assert red.replace("A-1：", "前牆「整面」：", 1) in _refused(page.plan("reed"), 400, "refused_input") and _nothing_opened(page)
        else:
            assert limits["refusals"] == []
            if original == "same":
                state = {} if deleted else {"whole_wall": {"state": "original", "id": "reed_panel", "label": "蘆葦試片"}}
                assert cast(dict[str, Record], limits.get("picked_constructions", {})).get("x0", {}) == state
                assert cast(Record, page.shown("reed")["fixed_depths"])["x0"] == {"cap": {"value_m": 0.05, "level": "zone"}, "lines": []}
            assert page.start(page.shown("reed")).status_code == 200
            args = cli._parser().parse_args(page.command())
            assert args.scheme.read_bytes() == (data_dir / "schemes" / "reed.json").read_bytes()
            asked = DesignSettings.model_validate_json((data_dir / "designs" / "reed.json").read_bytes())
            assert DesignSettings.model_validate_json((args.scheme.parent / "design.json").read_bytes()) == asked
            assert parse_fixed_surfaces(args.fixed_surface)["x0"] == "scheme-material" and "x0" not in parse_max_depths(args.max_depth)
    assert _saved(data_dir) == before


def test_deleting_the_picked_panel_does_not_open_the_door(tmp_path: Path) -> None:
    """挑料、存檔、再從材料庫刪掉：拿放得下時的預覽去按也不開；紀錄說挑過、牆上卻看不出是什麼時，請人回 03 重選。"""
    data_dir = _reed_room(tmp_path, cap=0.09)
    with _direct_serve(data_dir) as page:
        document = json.loads((data_dir / "schemes" / "reed.json").read_bytes())
        url = f"/api/materials/{REED['id']}"
        assert page.client.put(url, json=REED).status_code == 200
        pick = page.client.post("/api/zone-material", json={"scheme": document, "wall": "x0", "zone": "whole_wall", "choice": "fixed",
                                                             "material_id": REED["id"]}).json()
        assert pick["picked_entry"] == REED["id"] and pick["material"] == document["scene"][NEW]["x0"][0]["material"]
        shown = page.shown("reed")
        assert page.client.post(f"{url}/delete", json={}).status_code == 200
        _raw(data_dir, "reed", {"x0": {"whole_wall": {"mode": "fixed", "picked_entry": pick["picked_entry"], "max_depth_m": 0.05}},
                                "xL": {"whole_wall": {"mode": "search"}}}, left_right_symmetry="off")
        _refused(page.start(shown), 409, "plan_changed")
        assert all(word in _refused(page.plan("reed"), 400, "refused_input") for word in _TOO_DEEP) and _nothing_opened(page)

    data_dir = _reed_room(tmp_path / "blank", built=False)
    _stock(data_dir)
    with _direct_serve(data_dir) as page:
        red, = cast(list[str], _limits(page, "reed")["refusals"])
        said = _refused(page.plan("reed"), 400, "refused_input")
        assert red.partition("：")[2] in said and all(word in said for word in ("看不出", "「03 材料」", "重選")) and _nothing_opened(page)


def test_a_design_from_before_picks_were_recorded_is_judged_by_the_original_wall(tmp_path: Path) -> None:
    """舊做法檔沒記挑了哪一筆：原方案同一個位置是別種牆，就看得出是後來貼的，照樣拒收；刪掉材料庫那一筆也一樣。"""
    data_dir = _reed_room(tmp_path, original="different", picked=False)
    before = _saved(data_dir)
    with _direct_serve(data_dir) as page:
        for _ in range(2):
            assert all(word in _refused(page.plan("reed"), 400, "refused_input") for word in _TOO_DEEP)
            _stock(data_dir)
        assert _nothing_opened(page) and _saved(data_dir) == before


@pytest.mark.parametrize("picked", [False, True], ids=["no pick recorded", "pick deleted"])
@pytest.mark.parametrize("save", [False, True], ids=["only opened", "saved again"])
def test_opening_and_saving_an_old_design_keeps_what_the_depth_check_needs(tmp_path: Path, picked: bool, save: bool) -> None:
    """只打開不會改檔；存回去只把整間的上限折進每一區，挑過哪一筆原樣留著。留著的照樣擋，沒記過的照樣只提醒比不了。"""
    data_dir = _reed_room(tmp_path, picked=picked)
    _stock(data_dir)
    path = data_dir / "designs" / "reed.json"
    initial, scheme = path.read_bytes(), (data_dir / "schemes" / "reed.json").read_bytes()
    zones = cast(Zones, json.loads(initial)["zones"])
    with _direct_serve(data_dir) as page:
        url = "/api/designs/reed"
        found = page.client.get(url).json()
        design = found["design"]
        assert design["zones"] == zones and found["problems"] == []
        if save:
            assert page.client.put(url, json=design | {"room_max_depth_m": 0.12}).status_code == 200
            written = json.loads(path.read_bytes())
            assert written["room_max_depth_m"] == 0.12 and written["zones"] == zones
            again = page.client.get(url).json()["design"]
            assert "room_max_depth_m" not in again
            for wall, items in cast(Zones, again["zones"]).items():
                for key, item in items.items():
                    kept = zones.get(wall, {}).get(key, {"mode": "fixed"})  # 檔裡沒寫的區是預設做法「指定」
                    assert item == kept | {"max_depth_m": min(cast(float, kept.get("max_depth_m", 0.12)), 0.12)}, (wall, key)
            assert page.client.put(url, json=again).status_code == 200
        else:
            assert path.read_bytes() == initial
        if picked:
            assert "總深 0.081 公尺" in _refused(page.plan("reed"), 400, "refused_input")
        else:
            line, = cast(dict[str, dict[str, list[Record]]], page.shown("reed")["fixed_depths"])["x0"]["lines"]
            assert line["level"] == "note" and "比不了" in str(line["text"])
    assert (data_dir / "schemes" / "reed.json").read_bytes() == scheme


def _room109(data_dir: Path, material: object, zones: dict[str, Record], **fields: object) -> Scheme:
    """109 那間房：前牆左下切一塊 z1 放 ``material``，其餘兩塊自動補滿、是原本的牆。"""
    document = room109_document()
    scene = cast(Record, document["scene"])
    walls = cast(dict[str, list[Record]], scene[NEW])
    walls["x0"] = cast(list[Record], cut_wall(document, "x0", [CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])["zones"])
    next(zone for zone in walls["x0"] if zone["id"] == "z1")["material"] = material
    scene["low_frequency_axis"] = LowFrequencyAxis.SEARCH.value
    room = Scheme.model_validate(document)
    _direct_room(data_dir, room)
    _raw(data_dir, "room109", {"x0": zones}, **fields)
    return room


def test_a_fixed_measured_table_is_judged_with_the_same_words_on_both_pages(tmp_path: Path) -> None:
    """固定區挑了材料庫的實測表：開跑預覽寫的跟分區頁一字不差（照底構造算總深），不寫成沒加東西；保留原牆的那一區沒有話要說。"""
    data_dir, table = tmp_path / "data", _measured(imaginary=False)
    _room109(data_dir, table.surface_material().model_dump(mode="json"), {
        "z1": {"mode": "fixed", "max_depth_m": 0.05, "replaced_entry": table.id}, "auto1": {"mode": "search"}, "auto2": {"mode": "keep_original"}})
    _stock(data_dir, table)
    with _direct_serve(data_dir) as page:
        line, = cast(dict[str, dict[str, list[Record]]], _limits(page, "room109")["zones"])["x0"]["z1"]
        assert line["code"] == "depth_fits" and "總深 0.05 公尺，放得進深度上限 0.05 公尺" in str(line["text"])
        shown = cast(dict[str, dict[str, list[Record]]], page.shown("room109")["fixed_depths"])
        assert [(found["level"], found["text"]) for found in shown["x0@z1"]["lines"]] == [(line["level"], line["text"])]
        assert shown.get("x0@auto2", {"lines": []})["lines"] == []


def test_a_broken_original_scheme_stops_only_what_needs_it(tmp_path: Path) -> None:
    """原方案的散射係數壞了：換回原本的牆要用到它，照實拒收；開跑用不到，照樣排得出來，深度那一句講明看不出來與原因。"""
    data_dir, panel = tmp_path / "data", construction("air", id="test_panel", label="試作面板")
    room = _room109(data_dir, {"kind": "assembly", "layers": panel["layers"], "backing": "air"}, {
        "z1": {"mode": "fixed", "max_depth_m": 0.05}, "auto1": {"mode": "search"}}, original_scheme_id="before")
    _stock(data_dir, _ENTRY.validate_python(panel))
    before = Scheme.model_validate(room109_document("before")).model_dump(mode="json")
    before["scene"]["scattering_by_wall"] = dict.fromkeys(before["scene"][OLD], 0.2) | {"x0": 1.2}
    (data_dir / "schemes" / "before.json").write_text(json.dumps(before), encoding="utf-8")
    with _direct_serve(data_dir) as page:
        change = page.client.post("/api/zone-material", json={"scheme": room.model_dump(mode="json"), "wall": "x0", "zone": "z1", "choice": "original",
                                                               "original_scheme_id": "before"})
        reason = change.json()["error"]
        assert change.status_code == 400 and reason == "原方案「before」讀不進來：前牆散射係數：要在 0 到 1 之間"
        limits = _limits(page, "room109")
        assert limits["refusals"] == [] and cast(dict[str, dict[str, Record]], limits["picked_constructions"])["x0"]["z1"]["state"] == "unknown"
        line, = cast(dict[str, dict[str, list[Record]]], limits["zones"])["x0"]["z1"]
        assert (line["level"], line["text"]) == (
            "note", "看不出：跟材料庫「試作面板」一樣，總深 0.063 公尺，超過深度上限 0.05 公尺（這一塊的上限）；" + reason)
        assert page.start(page.shown("room109")).status_code == 200


# ---- 門窗 ----

_LAYERS = [{"kind": "porous", "thickness_m": 0.025, "flow_resistivity_pa_s_m2": 9000.0, "material_class": "fibrous", "model": "miki"}]
_BOARD = library.ConstructionEntry.model_validate(construction("rigid", "wall", id="exam_board", label="自編纖維板", layers=_LAYERS))
_OWN_DOOR = library.ConstructionEntry.model_validate(construction("air", "door_window", id="exam_door", label="自編隔音門", layers=_LAYERS))
_OWN_WINDOW = library.ConstructionEntry.model_validate(construction("air", "door_window", id="exam_window", label="自編隔音窗"))


def _whole(entry: library.ConstructionEntry) -> Record:
    return entry.preview_assembly().model_dump(mode="json")


def _openings(data_dir: Path, now: Record, design: Record, before: Record | None = None) -> str:
    """前牆 ``a`` 那一格放 ``now``；``before`` 是原方案同一格放的東西。回方案代號。"""
    rooms = [opening_room(now)] + ([] if before is None else [opening_room(before, scheme_id="before")])
    name = str(rooms[0]["scheme_id"])
    for folder in ("schemes", "designs"):
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
    for room in rooms:
        (data_dir / "schemes" / f"{room['scheme_id']}.json").write_text(json.dumps(room, ensure_ascii=False), encoding="utf-8")
    (data_dir / "designs" / f"{name}.json").write_text(json.dumps(design, ensure_ascii=False), encoding="utf-8")
    return name


def test_a_panel_for_the_door_face_reaches_the_search(tmp_path: Path) -> None:
    """門扇上准貼自己的纖維板：預覽把它當候選，命令列也真的帶到，背後的材料庫一起交過去。"""
    data_dir = tmp_path / "data"
    name = _openings(data_dir, surface(DOOR), opening_design(
        {"mode": "search", "allowed": ["none", _BOARD.id], "opening": {"kind": "door", "door_faces": [_BOARD.id]}}))
    _stock(data_dir, _BOARD)
    with _direct_serve(data_dir) as page:
        shown = page.shown(name)
        assert cast(dict[str, Record], shown["plan"])["allowed"] == {"x0@a": ["none", f"fixed:{_BOARD.id}"]}
        assert page.start(shown).status_code == 200
        assert _flags(page.command(), "--allowed") == [f"x0@a=none,fixed:{_BOARD.id}"] and len(_flags(page.command(), "--materials")) == 1


@pytest.mark.parametrize(("entry", "word"), [(_OWN_DOOR, "（門）"), (_OWN_WINDOW, "（窗）")])
def test_a_door_or_window_of_my_own_design_can_be_searched_on(tmp_path: Path, entry: library.ConstructionEntry, word: str) -> None:
    """設計器做的門窗放上去：分區頁認得是門是窗，記著挑過才說得出是哪一筆；交給搜尋排得出來。"""
    data_dir = tmp_path / "data"
    with _direct_serve(data_dir) as page:
        _stock(data_dir, _BOARD, _OWN_DOOR, _OWN_WINDOW)
        for recorded, state in (({}, "unknown"), ({"picked_entry": entry.id}, "picked")):
            name = _openings(data_dir, _whole(entry), opening_design({"mode": "fixed", **recorded}))
            limits = _limits(page, name)
            assert limits["refusals"] == []
            assert cast(dict[str, Record], limits["picked_constructions"])["x0"]["a"] == {"state": state, "id": entry.id, "label": entry.label}
        _openings(data_dir, _whole(entry), opening_design({"mode": "fixed", "opening": {"panels": ["gone_panel"]}}))
        said, = (text for text in cast(list[str], _limits(page, name)["refusals"]) if "gone_panel" in text)
        assert said.partition("：")[0].endswith(word)
        _openings(data_dir, _whole(entry), opening_design({"mode": "search"}))
        assert page.start(page.shown(name)).status_code == 200


@pytest.mark.parametrize("before", [None, PLAIN, surface(CURTAIN), surface(DOOR), _whole(_OWN_DOOR), surface(GLASS)],
                         ids=["no original", "unknown", "curtain", "door", "own door", "window"])
def test_a_door_face_is_offered_unless_the_original_shows_a_window(tmp_path: Path, before: Record | None) -> None:
    """紀錄只說要貼門面：原方案看不出那裡是窗就照開、候選有那塊板；看得出是窗就不開，也不把板交出去。"""
    data_dir = tmp_path / "data"
    with _direct_serve(data_dir) as page:
        _stock(data_dir, _BOARD, _OWN_DOOR, _OWN_WINDOW)
        for record in ({"door_faces": [PANEL]}, {"treatment": {"kind": "door_face_absorber", "panel_entry": PANEL}}):
            design = opening_design({"mode": "search", "opening": record}, **({} if before is None else {"original_scheme_id": "before"}))
            name = _openings(data_dir, surface(DOOR), design, before)
            red = cast(list[str], _limits(page, name)["refusals"])
            if before == surface(GLASS):
                assert any("只給門" in text for text in red) and "只給門" in _refused(page.plan(name), 400, "refused_input")
            else:
                assert red == [] and cast(dict[str, Record], page.shown(name)["plan"])["allowed"] == {"x0@a": ["none", f"fixed:{PANEL}"]}


@pytest.mark.parametrize(("now", "code"), [(surface(GLASS), None), (surface(GYPSUM), "bad_request"), (PLAIN, "refused_input")],
                         ids=["the same window", "a wall we know", "a wall we do not"])
def test_what_an_opening_used_to_be_is_checked_against_the_saved_original(tmp_path: Path, now: Record, code: str | None) -> None:
    """做法檔說這一格處置之前是 ``now``，存著的原方案同一格是玻璃：真的一樣才排得出來，把牆說成門窗就拒收。"""
    data_dir = tmp_path / "data"
    name = _openings(data_dir, now, opening_design({"mode": "fixed", "opening": {"original": now}}, original_scheme_id="before"), surface(GLASS))
    with _direct_serve(data_dir) as page:
        answer = page.plan(name)
        assert answer.status_code == 200 if code is None else "門窗" in _refused(answer, 400, code)
        assert _nothing_opened(page)
