"""沒指原方案時，交給搜尋、准用清單有固定材料的區也要在開跑前點名（Astra 補審第十二批 #1141 r1-1）。

固定材料（准用清單裡材料庫的固定材料）是整塊取代那一區的牆：搜尋選上它，存成的方案那一區就是那份材料本身，結果頁找不到
原牆、當成沒動，改善與施工清單都算不進來。修前第三階段頁的提醒只看方案現在的材料（開跑前那一區還是原牆），一句都沒講。
期望值手寫。後半（#2260 退修）：成品、或 03 記著是選上去的那一塊，外面貼了一層照樣不當原牆；新房間預設的硬牆面才是，貼著、拆掉、
裸著都一樣，使用者材料庫有同一面牆的異名副本時也一樣。
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest

from aosr.gui import gradient_direct
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import source_treated
from aosr.gui.input_setup import NEW_ROOM_SURFACE, on_hard_walls
from aosr.gui.material_editor import user_library_path
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_areas import zone_areas, zone_has_area
from aosr.gui.zone_design import DesignSettings, ZoneDesign, read_design, write_design
from aosr.gui.zone_result import baseline_warning, candidate_unseen, candidate_unseen_text, replaced_unseen, replaced_unseen_note, replaced_unseen_text
from aosr.gui.zone_result_routes import ORIGINAL_SNAPSHOT, UNWRAP_NOTE, unwrap_notes
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import FixedEntry, LibraryEntry, builtin_entries, catalog_entries, catalog_stand_in, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._corner_zoning_2026_room import corner_design, treated_document, wool
from tests.engine._direct_gui_cases import (
    VIEW, _direct_answer_zone, _direct_data, _direct_follow, _direct_jobs, _direct_press, _direct_recalculated, _direct_serve, _direct_zone,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, Record, _scheme
from tests.engine._library_entry_cases import _fixed
from tests.engine._zone_result_cases import original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0

CANDIDATE = next(entry for entry in builtin_entries() if isinstance(entry, FixedEntry) and entry.id == "glass_wool_24k_50mm")


def _design(allowed: tuple[str, ...] | None, mode: str = "search", original: str | None = None) -> DesignSettings:
    a = ZoneDesign.model_validate({"mode": mode, **({"allowed": list(allowed)} if allowed else {})})
    return DesignSettings(scheme_id="plain", zones={"x0": {"a": a, "b": ZoneDesign(mode="fixed")}},
                          original_scheme_id=original)


def test_a_search_zone_that_may_take_a_fixed_material_is_named_before_the_run() -> None:
    """抓 r1-1：x0 的 a 交給搜尋、准用「不貼」與材料庫的固定材料 24K 50 mm，沒指原方案：修前提醒是 None。"""
    scheme = with_x0(split_x0(original_x0(), original_x0()))
    library = builtin_entries()
    design = _design(("none", CANDIDATE.id))
    zones = candidate_unseen(scheme, design, library)
    assert zones == (f"{wall_words(scheme)['x0']} a（准用「{CANDIDATE.label}」）",)
    assert baseline_warning(scheme, design, rigid=False, library=library) == candidate_unseen_text(zones)
    assert "原方案" in candidate_unseen_text(zones) and "施工清單" in candidate_unseen_text(zones)


def test_families_only_other_modes_and_a_set_original_stay_quiet() -> None:
    """對照：准用清單只有家族與不貼、沒寫清單、固定區、指了原方案，都不多講。"""
    scheme = with_x0(split_x0(original_x0(), original_x0()))
    library = builtin_entries()
    for design in (_design(("none", "glass_wool_48k")), _design(None), _design(("none", CANDIDATE.id), original="room")):
        assert candidate_unseen(scheme, design, library) == ()
        assert baseline_warning(scheme, design, rigid=False, library=library) is None
    assert candidate_unseen(scheme, None, library) == ()


# ---- 從開跑走到放進 04（#2260） ----

def _stored(data_dir: Path, name: str) -> tuple[DesignSettings, Scheme]:
    design = read_design(data_dir, name)
    assert design is not None
    return design, Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_bytes())


def _room(tmp_path: Path, design: dict[str, str]) -> tuple[GradientJobs, FakeLauncher, Path]:
    """使用者材料庫有一筆自己填的固定吸音板。"""
    data_dir, launcher = _direct_data(tmp_path, design={"x0": design}), FakeLauncher()
    user_library_path(data_dir).write_text(dump_user_library((_fixed(),)), encoding="utf-8")
    return _direct_jobs(data_dir, launcher), launcher, data_dir / "schemes" / f"{NAME}.json"


def _preview(jobs: GradientJobs, name: str = NAME) -> Record:
    return gradient_direct.preview(jobs, name, gradient_direct.PlanParameters())


def _pasted(wall: object) -> Record:
    return {"kind": "mounted_on_wall", "wall": wall, "layers": [
        {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 9000.0}]}


LIBRARY = (*builtin_entries(), _fixed())
SURFACES = {entry.id: entry.surface_material() for entry in LIBRARY if isinstance(entry, FixedEntry)}
# 使用者材料庫裡 13 筆內建原有牆面的副本：材料逐位一樣，代號與名字都不同。
COPIES = tuple(entry.model_copy(update={"id": f"copy_{entry.id}", "label": f"副本{entry.label}"}) for entry in catalog_entries())
COPIED_LIBRARY: tuple[LibraryEntry, ...] = (*LIBRARY, *COPIES)


def _layered(wall: SurfaceMaterial) -> MountedOnWall:
    return MountedOnWall.model_validate(_pasted(wall.model_dump(mode="json")))


def _marked(material: SurfaceMaterial, **setting: object) -> tuple[Scheme, DesignSettings]:
    """小房 x0 的 a 放 ``material``、做法照 ``setting``；b 是原本的牆。"""
    zones = {"x0": {"a": ZoneDesign.model_validate({"mode": "fixed", **setting}), "b": ZoneDesign(mode="fixed")}}
    return with_x0(split_x0(material, original_x0())), DesignSettings(scheme_id="plain", zones=zones)


CURTAIN, CONCRETE, PRODUCT = "curtain_heavy_cotton_draped", "concrete_smooth", _fixed().id
MODES = ("fixed", "search", "keep_original")
HUNG = {"treatment": {"kind": "heavy_curtain"}}  # 03 門窗面板掛上窗簾留的紀錄（沒有 replaced_entry）
REPLACED: list[tuple[bool, str, Mapping[str, object]]] = [  # （貼著一層嗎、那一塊是哪一筆、設計設定那一區）
    *((True, PRODUCT, {"mode": mode}) for mode in MODES),
    *((True, CONCRETE, {"mode": mode, "replaced_entry": CONCRETE}) for mode in MODES),
    (True, CONCRETE, {"mode": "fixed", "picked_entry": CONCRETE}),
    (True, CONCRETE, {"mode": "fixed", "replaced_entry": "deleted_one"}),
    (False, CURTAIN, {"mode": "keep_original", "replaced_entry": CURTAIN}),
    *((lined, CURTAIN, {"mode": "fixed", "opening": HUNG}) for lined in (False, True)),
]


@pytest.mark.parametrize(("lined", "code", "setting"), REPLACED,
                         ids=[" ".join([code, *(f"{key}={value}" if isinstance(value, str) else f"{key} lined={lined}" for key, value in setting.items())])
                              for lined, code, setting in REPLACED])
def test_a_replaced_wall_is_named_under_a_lining_and_when_the_zone_keeps_its_wall(lined: bool, code: str, setting: Mapping[str, object]) -> None:
    """抓（#2260 第 2 輪退修）：成品、或記著是選上去的那一塊（內建牆面也算，那一筆刪了印代號）外面貼一層就不點名；保留原牆的區不看
    選料紀錄；門窗面板掛上的窗簾紀錄在門窗那一格。不管哪一種做法，預覽那一句、04 附註都點名，也都算動過牆。"""
    scheme, design = _marked(_layered(SURFACES[code]) if lined else SURFACES[code], **setting)
    named = setting.get("replaced_entry", code)
    expected = (f"{wall_words(scheme)['x0']} a「{next((entry.label for entry in LIBRARY if entry.id == named), str(named))}」",)
    assert replaced_unseen(scheme, design, LIBRARY) == expected
    assert baseline_warning(scheme, design, rigid=False, library=LIBRARY) == replaced_unseen_text(expected)
    assert unwrap_notes(None, scheme, design, LIBRARY) == [UNWRAP_NOTE, replaced_unseen_note(expected)]
    assert source_treated(scheme, design, (_fixed(),))


def test_an_original_wall_under_a_lining_or_kept_as_it_is_stays_quiet() -> None:
    """對照：內建的原有牆面（13 筆）外面貼一層又沒有選料紀錄、沒有紀錄的保留原牆、窗簾拿掉了紀錄還在的玻璃窗、記著背後換之前那一面、
    指了原方案，都不點名；
    只是保留原牆也不算動過牆。"""
    standing = [surface for surface in SURFACES.values() if catalog_stand_in(surface)]
    assert len(standing) == 13
    for surface in standing:
        for mode in MODES:
            assert replaced_unseen(*_marked(_layered(surface), mode=mode), LIBRARY) == ()
    hard, product = SURFACES[NEW_ROOM_SURFACE], _layered(SURFACES[PRODUCT])
    scheme, design = _marked(hard, mode="keep_original")
    assert replaced_unseen(scheme, design, LIBRARY) == () and not source_treated(scheme, design, (_fixed(),))
    assert replaced_unseen(*_marked(SURFACES["glass_single_3mm"], opening=HUNG), LIBRARY) == ()
    assert replaced_unseen(*_marked(product, mode="search", backing_entry=PRODUCT, backing_wall=hard.model_dump(mode="json")), LIBRARY) == ()
    scheme, design = _marked(product)
    assert replaced_unseen(scheme, design.model_copy(update={"original_scheme_id": "room"}), LIBRARY) == ()


def test_a_copy_of_an_original_wall_in_the_user_library_changes_nothing_unless_it_was_picked() -> None:
    """抓（#2260 停合重排）：13 筆內建原有牆面在使用者材料庫各有一筆異名副本，沒有選料紀錄的牆貼著、裸著、哪一種做法都不點名副本，
    裸著的也不算動過牆。真的在 03 選了副本（記著代號）才點名副本，也算動過牆。"""
    assert len(COPIES) == 13 and not {entry.id for entry in COPIES} & {entry.id for entry in LIBRARY}
    for entry in COPIES:
        bare = entry.surface_material()
        assert bare == SURFACES[entry.id.removeprefix("copy_")]
        for material, mode in ((material, mode) for material in (bare, _layered(bare)) for mode in MODES):
            case, (scheme, design) = f"{entry.id} {material.kind} {mode}", _marked(material, mode=mode)
            assert replaced_unseen(scheme, design, COPIED_LIBRARY) == (), case
            assert source_treated(scheme, design, (_fixed(), *COPIES)) is (material is not bare), case
            for field in ("replaced_entry", "picked_entry") if mode == "fixed" else ("replaced_entry",):
                scheme, design = _marked(material, **{"mode": mode, field: entry.id})
                assert replaced_unseen(scheme, design, COPIED_LIBRARY) == (f"{wall_words(scheme)['x0']} a「{entry.label}」",), f"{case} {field}"
                assert source_treated(scheme, design, (_fixed(), *COPIES)), f"{case} {field}"


def test_a_lined_product_outside_the_room_is_not_named() -> None:
    """切角房前牆那一角外面的一小塊天花（面積 0）：那裡沒有牆面，成品外面貼一層也不點名；同一塊放到房裡就點名。"""
    document = treated_document("x0", "front")
    scene = cast(Record, document["scene"])
    zones, room = cast(Record, scene["surface_zones_by_wall"]), cast(dict[str, float], scene["room_m"])
    hard, lined = (item.model_dump(mode="json") for item in (SURFACES[NEW_ROOM_SURFACE], _layered(SURFACES[PRODUCT])))
    for inside in (False, True):
        cells = [("a", (0.0, 0.2), (0.0, 0.2), hard if inside else lined), ("b", (0.2, room["Lx"]), (0.0, 0.2), hard),
                 ("c", (0.0, room["Lx"]), (0.2, room["Ly"]), lined if inside else hard)]
        zones["ceiling"] = [{"area": "rectangle", "id": key, "u_m": u, "v_m": v, "material": material} for key, u, v, material in cells]
        scheme = Scheme.model_validate(document)
        assert not zone_has_area(zone_areas(scheme), "ceiling", "a") and zone_has_area(zone_areas(scheme), "ceiling", "c")
        assert list(replaced_unseen(scheme, None, (_fixed(),))) == ([f"天花 c「{_fixed().label}」"] if inside else [])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("code", [PRODUCT, CONCRETE, NEW_ROOM_SURFACE])
def test_a_corner_zone_lined_over_a_replaced_wall_is_named_too(code: str, mode: str) -> None:
    """斜牆切了分區的那一區同一套：貼層背後是成品、或記著是選上去的（混凝土）才點名；背後是一般硬牆面、沒有紀錄的不點。"""
    document, asked = treated_document("x0", "front"), corner_design("front")
    corners = cast(dict[str, list[Record]], cast(Record, cast(Record, document["scene"])["plan"])["corner_zones"])
    zone, = (item for item in corners["front_left"] if item["id"] == "auto1")
    zone["material"] = {**wool(document), "wall": SURFACES[code].model_dump(mode="json")}
    record = {"replaced_entry": code} if code == CONCRETE else {}
    cast(dict[str, dict[str, Record]], asked["zones"])["front_left"]["auto1"] = {"mode": mode, **record}
    found = replaced_unseen(Scheme.model_validate(document), DesignSettings.model_validate(asked), LIBRARY)
    label = next(entry.label for entry in LIBRARY if entry.id == code)
    assert [item for item in found if item.startswith("左前斜牆 auto1")] == ([] if code == NEW_ROOM_SURFACE else [f"左前斜牆 auto1「{label}」"])


def test_a_finished_product_is_still_named_after_the_next_search_covers_it(tmp_path: Path) -> None:
    """來源唯一的貼層第一輪換成整區成品，第二輪又在成品外面貼一層，第三輪固定那一區、改搜旁邊那一區：成品不是原牆，不自動指回去；
    預覽、明細、採用的回覆與採用之後講同一句、點名那一區的成品，04 也點名。人指了原方案才不講。"""
    jobs, launcher, source = _room(tmp_path, {"r0_c0": "search"})
    follow, name, product = _direct_follow(jobs), NAME, _fixed().surface_material().model_dump(mode="json")
    _direct_zone(source, "x0", "r0_c0", material=_pasted({"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}))
    for turn, (zone, answer) in enumerate((("r0_c0", product), ("r0_c0", _pasted(product)), ("r0_c1", _pasted(original_x0().model_dump(mode="json")))), 1):
        if turn == 3:
            design, scheme = _stored(jobs.data_dir, name)
            cells = {"r0_c0": design.zones["x0"]["r0_c0"].model_copy(update={"mode": "fixed"}), zone: ZoneDesign(mode="search")}
            write_design(jobs.data_dir, design.model_copy(update={"zones": {"x0": cells}}), scheme)
        shown, job_id = _preview(jobs, name), _direct_press(jobs, name)
        _direct_answer_zone(_direct_recalculated(jobs, launcher, job_id), "x0", zone, material=answer, scattering=None)
        before, reply = follow.detail(job_id)["baseline_warning"], follow.adopt(job_id)
        name = str(cast(Record, reply["adopted"])["scheme_id"])
        design, scheme = _stored(jobs.data_dir, name)
        assert design.original_scheme_id is None and cast(Record, shown["plan"])["source_was_treated"] is True
        if turn > 1:
            warned = str(shown["baseline_warning"])
            assert warned.startswith("設計設定沒有指原方案") and f"前牆 r0_c0「{_fixed().label}」" in warned, turn
            assert [before, reply["baseline_warning"], follow.detail(job_id)["baseline_warning"]] == [warned] * 3, turn
        assert f"前牆 r0_c0「{_fixed().label}」" in unwrap_notes(None, scheme, design, LIBRARY)[-1], turn
    write_design(jobs.data_dir, design.model_copy(update={"original_scheme_id": NAME}), scheme)
    assert follow.detail(job_id)["baseline_warning"] is None


@pytest.mark.parametrize("searched", ["r0_c0", "r0_c1"])
def test_an_original_wall_under_a_lining_stays_quiet_from_the_preview_to_04(tmp_path: Path, searched: str) -> None:
    """抓（#2260 停合重排）：r0_c0 是一般硬牆面外面貼一層，沒有選料紀錄，材料庫另有異名副本。重搜這一區（開跑前拆成裸面）或固定它改搜
    旁邊，預覽、明細、採用的回覆、採用之後與 04 附註一處都不點名；來源貼過層，照舊不自動指原方案。"""
    jobs, launcher, source = _room(tmp_path, {"r0_c0": "fixed", "r0_c1": "fixed", searched: "search"})
    user_library_path(jobs.data_dir).write_text(dump_user_library((_fixed(), *COPIES)), encoding="utf-8")
    wall, follow = SURFACES[NEW_ROOM_SURFACE].model_dump(mode="json"), _direct_follow(jobs)
    _direct_zone(source, "x0", "r0_c0", material=_pasted(wall))
    shown, job_id = _preview(jobs), _direct_press(jobs)
    _direct_answer_zone(_direct_recalculated(jobs, launcher, job_id), "x0", searched, scattering=None,
                        material=_pasted(wall if searched == "r0_c0" else original_x0().model_dump(mode="json")))
    before, reply = follow.detail(job_id), follow.adopt(job_id)
    design, scheme = _stored(jobs.data_dir, str(cast(Record, reply["adopted"])["scheme_id"]))
    assert [said["baseline_warning"] for said in (shown, before, reply, follow.detail(job_id))] == [None] * 4
    assert unwrap_notes(None, scheme, design, COPIED_LIBRARY) == [UNWRAP_NOTE]
    assert cast(Record, shown["plan"])["source_was_treated"] is True and design.original_scheme_id is None


@pytest.mark.parametrize(("code", "window"), [(CURTAIN, False), (COPIES[0].id, False), (CURTAIN, True)])
def test_a_wall_picked_in_03_is_not_an_original_even_when_the_zone_keeps_it(tmp_path: Path, code: str, window: bool) -> None:
    """走網址：03 把 r0_c0 換成厚吸音窗簾（或原有牆面的異名副本），之後那一區改成「保留原牆」、選料紀錄留著（#2260 第 2 輪退修）：
    預覽、採用、04 附註都點名選的那一筆，不自動指回去，也不把它封存成原牆。玻璃窗從門窗面板掛上窗簾走另一個網址，一樣點名。"""
    data_dir = _direct_data(tmp_path, design={"x0": {"r0_c0": "fixed", "r0_c1": "search"}})
    user_library_path(data_dir).write_text(dump_user_library(COPIES), encoding="utf-8")
    named = f"前牆 r0_c0「{next(entry.label for entry in COPIED_LIBRARY if entry.id == code)}」"
    source = data_dir / "schemes" / f"{NAME}.json"
    with _direct_serve(data_dir) as page:
        if window:
            _direct_zone(source, "x0", "r0_c0", material=SURFACES["glass_single_3mm"].model_dump(mode="json"))
        asked = {"scheme": json.loads(source.read_bytes()), "wall": "x0", "zone": "r0_c0"}
        picked = page.client.post("/api/zone-opening/treat" if window else "/api/zone-material", headers=VIEW, json={
            **asked, **(HUNG if window else {"choice": "fixed", "material_id": code})}).json()
        _direct_zone(source, "x0", "r0_c0", material=picked["material"])
        design = _stored(data_dir, NAME)[0].model_dump(mode="json")
        design["zones"]["x0"]["r0_c0"] = (
            {"mode": "fixed", "opening": picked["opening"]} if window else {"mode": "keep_original", "replaced_entry": picked["replaced_entry"]})
        assert page.client.put(f"/api/designs/{NAME}", json=design, headers=VIEW).status_code == 200
        shown = page.shown()
        job_id, warned = str(page.start(shown).json()["job_id"]), str(shown["baseline_warning"])
        _direct_recalculated(page.jobs, page.launcher, job_id)
        reply = page.adopt(job_id).json()
    kept, scheme = _stored(data_dir, reply["adopted"]["scheme_id"])
    assert named in warned and reply["baseline_warning"] == warned
    assert named in unwrap_notes(None, scheme, kept, COPIED_LIBRARY)[-1]
    assert kept.original_scheme_id is None and not (data_dir / "runs" / reply["adopted"]["run_id"] / ORIGINAL_SNAPSHOT).exists()


def test_a_new_room_of_ordinary_hard_walls_is_still_its_own_original(tmp_path: Path) -> None:
    """開新房間的預設牆（材料庫的一般硬牆面）是原有牆面、不是成品（同 03 認原牆那一條，#2025）：什麼都沒貼的房間照舊自動指回去，搜尋把
    一區整塊換成成品，04 照原本那面牆比、不提醒；開跑前的預覽也不點名這些裸牆，材料庫有異名副本也一樣。有一面是人在 03 從材料庫
    換上去的（設計設定記著那一筆），就算動過牆、預覽點名它。"""
    jobs, launcher, source = _room(tmp_path, {"r0_c0": "search", "r0_c1": "fixed"})
    user_library_path(jobs.data_dir).write_text(dump_user_library((_fixed(), *COPIES)), encoding="utf-8")
    document = _scheme().model_dump(mode="json")
    hard = on_hard_walls(_scheme("whole")).model_dump(mode="json")["scene"]["surface_zones_by_wall"]["x0"][0]["material"]
    for zones in document["scene"]["surface_zones_by_wall"].values():
        for zone in zones:
            zone["material"] = hard
    scheme = Scheme.model_validate(document)
    source.write_text(scheme.model_dump_json(), encoding="utf-8")
    bare = _stored(jobs.data_dir, NAME)[0]
    picked = bare.zones["x0"] | {"r0_c1": bare.zones["x0"]["r0_c1"].model_copy(update={"replaced_entry": NEW_ROOM_SURFACE})}
    treated, warned = [], []
    for design in (bare.model_copy(update={"zones": {"x0": picked}}), bare):
        write_design(jobs.data_dir, design, scheme)
        shown = _preview(jobs)
        treated.append(cast(Record, shown["plan"]).get("source_was_treated", False))
        warned.append(shown["baseline_warning"])
    assert warned == [replaced_unseen_text([f"前牆 r0_c1「{next(entry.label for entry in LIBRARY if entry.id == NEW_ROOM_SURFACE)}」"]), None]
    job_id = _direct_press(jobs)
    _direct_answer_zone(_direct_recalculated(jobs, launcher, job_id), "x0", "r0_c0", material=_fixed().surface_material().model_dump(mode="json"))
    reply = _direct_follow(jobs).adopt(job_id)
    design = _stored(jobs.data_dir, str(cast(Record, reply["adopted"])["scheme_id"]))[0]
    assert (design.original_scheme_id, reply["baseline_warning"], treated) == (NAME, None, [True, False])
