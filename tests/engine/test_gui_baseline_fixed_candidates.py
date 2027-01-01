"""沒指原方案時，交給搜尋、准用清單有固定材料的區也要在開跑前點名（Astra 補審第十二批 #1141 r1-1）。

固定材料（准用清單裡材料庫的固定材料）是整塊取代那一區的牆：搜尋選上它，存成的方案那一區就是那份材料本身，結果頁找不到
原牆、當成沒動，改善與施工清單都算不進來。修前第三階段頁的提醒只看方案現在的材料（開跑前那一區還是原牆），一句都沒講。
期望值手寫。後半兩題（#2260 第 1 輪退修）從開跑走到放進 04：成品不當原牆，新房間預設的硬牆面才是。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from aosr.gui import gradient_direct
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.input_setup import NEW_ROOM_SURFACE, on_hard_walls
from aosr.gui.material_editor import user_library_path
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings, ZoneDesign, read_design, write_design
from aosr.gui.zone_result import baseline_warning, candidate_unseen, candidate_unseen_text
from aosr.materials.library import FixedEntry, builtin_entries, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._direct_gui_cases import (
    _direct_answer_zone, _direct_data, _direct_follow, _direct_jobs, _direct_press, _direct_recalculated, _direct_zone,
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


def test_a_finished_product_is_still_named_after_the_next_search_covers_it(tmp_path: Path) -> None:
    """來源唯一的貼層第一輪換成整區成品，第二輪又在成品外面貼一層：成品不是原牆，不自動指回去；預覽、明細、採用的回覆與採用之後
    講同一句、點名那一區的成品。人指了原方案才不講。"""
    jobs, launcher, source = _room(tmp_path, {"r0_c0": "search"})
    follow, name, product = _direct_follow(jobs), NAME, _fixed().surface_material().model_dump(mode="json")
    _direct_zone(source, "x0", "r0_c0", material=_pasted({"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}))
    warned: object = None
    for answer in (product, _pasted(product)):
        warned, job_id = _preview(jobs, name)["baseline_warning"], _direct_press(jobs, name)
        _direct_answer_zone(_direct_recalculated(jobs, launcher, job_id), "x0", "r0_c0", material=answer, scattering=None)
        before, reply = follow.detail(job_id)["baseline_warning"], follow.adopt(job_id)
        name = str(cast(Record, reply["adopted"])["scheme_id"])
        assert _stored(jobs.data_dir, name)[0].original_scheme_id is None
    assert str(warned).startswith("設計設定沒有指原方案") and f"前牆 r0_c0「{_fixed().label}」" in str(warned)
    assert [before, reply["baseline_warning"], follow.detail(job_id)["baseline_warning"]] == [warned] * 3
    design, scheme = _stored(jobs.data_dir, name)
    write_design(jobs.data_dir, design.model_copy(update={"original_scheme_id": NAME}), scheme)
    assert follow.detail(job_id)["baseline_warning"] is None


def test_a_new_room_of_ordinary_hard_walls_is_still_its_own_original(tmp_path: Path) -> None:
    """開新房間的預設牆（材料庫的一般硬牆面）是原有牆面、不是成品（同 03 認原牆那一條，#2025）：什麼都沒貼的房間照舊自動指回去，搜尋把
    一區整塊換成成品，04 照原本那面牆比、不提醒。有一面是人在 03 從材料庫換上去的（設計設定記著那一筆），就算動過牆。"""
    jobs, launcher, source = _room(tmp_path, {"r0_c0": "search", "r0_c1": "fixed"})
    document = _scheme().model_dump(mode="json")
    hard = on_hard_walls(_scheme("whole")).model_dump(mode="json")["scene"]["surface_zones_by_wall"]["x0"][0]["material"]
    for zones in document["scene"]["surface_zones_by_wall"].values():
        for zone in zones:
            zone["material"] = hard
    scheme = Scheme.model_validate(document)
    source.write_text(scheme.model_dump_json(), encoding="utf-8")
    bare = _stored(jobs.data_dir, NAME)[0]
    picked = bare.zones["x0"] | {"r0_c1": bare.zones["x0"]["r0_c1"].model_copy(update={"replaced_entry": NEW_ROOM_SURFACE})}
    treated = []
    for design in (bare.model_copy(update={"zones": {"x0": picked}}), bare):
        write_design(jobs.data_dir, design, scheme)
        treated.append(cast(Record, _preview(jobs)["plan"]).get("source_was_treated", False))
    job_id = _direct_press(jobs)
    _direct_answer_zone(_direct_recalculated(jobs, launcher, job_id), "x0", "r0_c0", material=_fixed().surface_material().model_dump(mode="json"))
    reply = _direct_follow(jobs).adopt(job_id)
    design = _stored(jobs.data_dir, str(cast(Record, reply["adopted"])["scheme_id"]))[0]
    assert (design.original_scheme_id, reply["baseline_warning"], treated) == (NAME, None, [True, False])
