"""把搜尋的結果放進 04（直解，#1108、#1742、#2208、#2216）：只存核過的那一份、只開一筆、不蓋別人存的，結果頁的原牆是開跑那一刻的房間。

搜尋與完整重算由假的服務層當作做完；存方案、設計設定、開一般計算、結果頁的分區附表都是產品自己做的，一般計算的執行程式什麼都不做。
"""
from __future__ import annotations

import base64
import errno
import hashlib
import json
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import cast

import httpx
import pytest
from pydantic import BaseModel

from aosr.config.frequency_axis import GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ, LowFrequencyAxis
from aosr.geometry.shoebox import Point
from aosr.gradient import folder_files
from aosr.gui import gradient_direct, gradient_follow, zone_design
from aosr.gui.gradient_carry import ADOPTED_FILE
from aosr.gui.gradient_follow import ADOPTED_FROM, GradientFollow, adopted_name
from aosr.gui.gradient_jobs import AUTO_ORIGINAL_DIR, AUTO_ORIGINAL_FILE, ActionRefused, AutoOriginal, GradientJobs
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.gui.zone_design import (
    SAVING_DIR, UNFINISHED_WORDS, DesignSettings, chosen_original, chosen_relative, read_design, restore_unfinished_swaps, write_design,
)
from aosr.gui.zone_result import derive_baseline
from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT
from aosr.materials import library
from aosr.materials.scattering import MaterialScattering
from aosr.physics.reflection_screen import ReflectionScreen, WallPairRow
from aosr.physics.report_io import CapabilitySection, ReportOutput, SceneSection, TopFields
from aosr.physics.report_source import SourceModelKind, SourceModelSection, SourceModelSpec
from aosr.physics.third_octave_decay import ThirdOctaveDecay
from aosr.reporting.result import RESULT_SCHEMA_VERSION, PairResult, PurposeSettings, ResultOrigin, SchemeResult, Timings
from aosr.reporting.scheme import Scheme, expected_pairs, pair_input_document
from aosr.scoring.contract import CONTRACT_SCHEMA_VERSION, CandidateEvaluation
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._corner_zoning_2026_room import corner_design, treated_document
from tests.engine._direct_gui_cases import (
    RUNS, DirectPage, _current_program, _direct_answer_zone, _direct_data, _direct_exported, _direct_folder, _direct_follow, _direct_forget_original,
    _direct_jobs, _direct_press, _direct_recalculated, _direct_room, _direct_serve, _direct_zone,
    steady_program as steady_program,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, Record, _scheme
from tests.engine._library_entry_cases import _ENTRY, FIXED, _fixed
from tests.engine._reflection_fixtures import _band

pytestmark = pytest.mark.usefixtures("steady_program")

def _design_runs(data_dir: Path, job_id: str) -> list[str]:
    """由這一跑「放進 04」開的一般計算（原牆那一筆不算）。"""
    found = [json.loads(path.read_bytes()) for path in (data_dir / "runs").glob("*.json")]
    return [str(state["run_id"]) for state in found if state.get(ADOPTED_FROM) == job_id]


def _saved(data_dir: Path, name: str) -> Scheme:
    return Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_bytes())


def _zone_of(scheme: Scheme, wall: str, zone_id: str) -> BaseModel:
    zone, = (item for item in (scheme.scene.surface_zones_by_wall or {})[wall] if getattr(item, "id", None) == zone_id)
    return cast(BaseModel, zone.material)


def _done(tmp_path: Path) -> tuple[GradientFollow, str]:
    """一份搜尋做完、完整重算也做完，等著放進 04。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job_id)
    return _direct_follow(jobs), job_id


def _folder(follow: GradientFollow, job_id: str) -> Path:
    return Path(str(follow.gradient.get(job_id)["folder"]))


def _raised(document: Record) -> Record:
    """同一份方案、喇叭高 10 公分：內容不同的另一份。"""
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    return document | {"speakers": {key: {**point, "z": point["z"] + 0.1} for key, point in speakers.items()}}


def test_adopt_saves_the_recalculated_scheme_with_its_design_and_starts_one_run(tmp_path: Path) -> None:
    """重算做完才收；存成新方案、設計設定跟著過去、只開一筆一般計算，再按一次回同一筆，網址指到它。"""
    data_dir = _direct_data(tmp_path)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        early = page.adopt(job_id)
        assert early.status_code == 409 and "終點做完" in early.json()["error"]
        _direct_recalculated(page.jobs, page.launcher, job_id)
        first, again = page.adopt(job_id), page.adopt(job_id)
        assert first.status_code == again.status_code == 200, first.text
        adopted = first.json()["adopted"]
        assert adopted["scheme_id"] == adopted_name(NAME, job_id) == f"{NAME}-search-{job_id[:8]}"
        assert adopted["result_url"] == f"/results/{adopted['run_id']}" and again.json()["adopted"]["run_id"] == adopted["run_id"]
        saved, design, original = _saved(data_dir, adopted["scheme_id"]), read_design(data_dir, adopted["scheme_id"]), read_design(data_dir, NAME)
        assert saved.scheme_id == adopted["scheme_id"] and saved.scene == _scheme().scene
        assert design is not None and original is not None and design.zones == original.zones and design.scheme_id == saved.scheme_id
        assert _design_runs(data_dir, job_id) == [adopted["run_id"]]
        record = json.loads((data_dir / "gradient" / job_id / ADOPTED_FILE).read_bytes())
        assert (record["run_id"], record["scheme_id"]) == (adopted["run_id"], saved.scheme_id)
        for unknown in ("..", "0" * 32):
            assert page.adopt(unknown).status_code == 404
        assert page.client.get(f"{RUNS}/{'0' * 32}/detail").status_code == 404


@pytest.mark.parametrize(("broken", "said"), [
    ("not a room", "過不了網頁的方案檢查"), ("swapped afterwards", "SHA-256"), ("design snapshot gone", "設計設定快照")])
def test_adopt_refuses_an_answer_it_cannot_trust_and_saves_nothing(tmp_path: Path, broken: str, said: str) -> None:
    """匯出的方案過不了檢查、跟重算寫的那一份不同、或開跑時的設計設定不見了：不收，不存方案、不開計算、不記採用。"""
    data_dir = _direct_data(tmp_path)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        exported = folder / folder_files.EXPORTED_SCHEME_FILE
        document = json.loads(exported.read_bytes())
        if broken == "not a room":
            document["scene"]["room_m"] = "不是房間"
            _direct_exported(folder, scene=document["scene"])
        elif broken == "swapped afterwards":
            exported.write_text(json.dumps(_raised(document)), encoding="utf-8")
        else:
            (folder.parents[1] / "design.json").unlink()
        answer = page.adopt(job_id)
        assert answer.status_code in (400, 409) and said in answer.json()["error"], answer.text
        assert _nothing_saved(data_dir, job_id) and not (data_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").exists()


def _nothing_saved(data_dir: Path, job_id: str) -> bool:
    return not list((data_dir / "runs").glob("*.json")) and not (data_dir / "gradient" / job_id / ADOPTED_FILE).exists()


@pytest.mark.parametrize("when", ["already there", "saved in the same moment"])
def test_adopt_never_overwrites_a_scheme_of_the_same_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """已經有一份同名、內容不同的方案：不蓋掉。別的分頁剛好在「看過不在」與「換上去」之間存進來的也一樣。"""
    follow, job_id = _done(tmp_path)
    data_dir, name = follow.gradient.data_dir, adopted_name(NAME, job_id)
    path = data_dir / "schemes" / f"{name}.json"
    other = json.dumps(_raised(json.loads((data_dir / "schemes" / f"{NAME}.json").read_bytes())) | {"scheme_id": name})
    real = tempfile.mkstemp

    def other_tab_saves_first(suffix: str, prefix: str, dir: Path) -> tuple[int, str]:
        if prefix.startswith(f".{name}.") and not path.exists():
            path.write_text(other, encoding="utf-8")
        return real(suffix=suffix, prefix=prefix, dir=dir)

    if when == "already there":
        path.write_text(other, encoding="utf-8")
    else:
        monkeypatch.setattr(tempfile, "mkstemp", other_tab_saves_first)
    with pytest.raises(ActionRefused, match="內容不同"):
        follow.adopt(job_id)
    assert path.read_text(encoding="utf-8") == other and _nothing_saved(data_dir, job_id)


@pytest.mark.parametrize("left", ["nothing yet", "a design file", "another file stuck"])
def test_adopt_waits_for_a_half_finished_save_of_the_new_name(tmp_path: Path, left: str) -> None:
    """新名字還留著「換到一半、放不回去」的紀錄：寫任何檔之前就拒絕。紀錄一個位元不動，方案、做法檔、計算與採用紀錄都不長出來。"""
    data_dir = _direct_data(tmp_path)
    launcher = FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job_id)
    name = adopted_name(NAME, job_id)
    design = data_dir / "designs" / f"{name}.json"
    if left == "a design file":
        design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": name, "zones": {}}), encoding="utf-8")
    before = design.read_bytes() if design.exists() else None
    stuck = data_dir / "designs" / ("keep.json" if left == "another file stuck" else f"places/{name}.json")
    stuck.mkdir(parents=True)  # 這一格現在是資料夾，開網頁時放不回原本的，紀錄就留著
    journal = data_dir / SAVING_DIR / f"{name}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({design.relative_to(data_dir).as_posix(): None if before is None else base64.b64encode(before).decode(),
                                   stuck.relative_to(data_dir).as_posix(): base64.b64encode(b"{}").decode()}), encoding="utf-8")
    record = journal.read_bytes()
    with _direct_serve(data_dir, launcher) as page:
        answer = page.adopt(job_id)
    assert answer.status_code == 400 and UNFINISHED_WORDS in answer.json()["error"], answer.text
    assert _nothing_saved(data_dir, job_id) and not (data_dir / "schemes" / f"{name}.json").exists()
    assert journal.read_bytes() == record and (design.read_bytes() if design.exists() else None) == before


# ---- 做到一半中斷，再按一次 ----

def _dies_before_its_record(follow: GradientFollow, job_id: str) -> None:
    """方案、設計設定、一般計算都做了，採用紀錄落盤前中斷。"""
    real = gradient_follow._write_atomic

    def dies(path: Path, text: str) -> None:
        if path.name == ADOPTED_FILE:
            raise OSError("模擬採用紀錄落盤前中斷")
        real(path, text)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gradient_follow, "_write_atomic", dies)
        with pytest.raises(OSError, match="落盤前中斷"):
            follow.adopt(job_id)
    assert not (follow.gradient.root / job_id / ADOPTED_FILE).exists()


@pytest.mark.parametrize("meanwhile", [False, True], ids=["pressed again", "after a run from the home page"])
def test_a_retried_adopt_takes_back_only_the_run_it_started(tmp_path: Path, meanwhile: bool) -> None:
    """中斷後再按：接回自己開的那一筆，不再開第二筆；使用者中間從首頁把同名方案改了數字算的那一筆，不准當成這一跑的結果。"""
    follow, job_id = _done(tmp_path)
    data_dir, name = follow.gradient.data_dir, adopted_name(NAME, job_id)
    _dies_before_its_record(follow, job_id)
    mine, = _design_runs(data_dir, job_id)
    if meanwhile:
        path = data_dir / "schemes" / f"{name}.json"
        saved = path.read_bytes()
        path.write_text(json.dumps(_raised(json.loads(saved))), encoding="utf-8")
        assert follow.jobs.start(path)["run_id"] != mine
        path.write_bytes(saved)
    assert cast(Record, follow.adopt(job_id)["adopted"])["run_id"] == mine and _design_runs(data_dir, job_id) == [mine]


@pytest.mark.parametrize("stopped", ["before its record", "the run did not start"])
def test_a_retried_adopt_keeps_the_design_saved_meanwhile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: str) -> None:
    """中斷、或一般計算開不起來之後，人在新方案上改了深度上限存好：再按一次不准拿開跑時的快照蓋回去。"""
    follow, job_id = _done(tmp_path)
    data_dir, name = follow.gradient.data_dir, adopted_name(NAME, job_id)
    if stopped == "before its record":
        _dies_before_its_record(follow, job_id)
    else:
        def refuse(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise RuntimeError("模擬一般計算開不起來")

        with monkeypatch.context() as patch:
            patch.setattr(follow.jobs, "start", refuse)
            with pytest.raises(RuntimeError, match="開不起來"):
                follow.adopt(job_id)
    carried = read_design(data_dir, name)
    assert carried is not None and carried.room_max_depth_m is None
    edited = carried.model_copy(update={"room_max_depth_m": 0.08})
    write_design(data_dir, edited, _saved(data_dir, name))
    follow.adopt(job_id)
    assert read_design(data_dir, name) == edited and len(_design_runs(data_dir, job_id)) == 1


# ---- 結果頁的原牆：開跑那一刻的房間 ----

def _pair(scheme: Scheme, speaker: str, receiver_id: str, role: str) -> PairResult:
    """一對喇叭與座位的空報告：只填格式，不算任何物理。"""
    source = scheme.speakers[speaker]
    receiver = Point(*next(point.position_m for point in scheme.receiver_set.points if point.receiver_id == receiver_id))
    scene = SceneSection(scene_fingerprint="a" * 64, source_m=source, receiver_m=receiver,
                         source_model=SourceModelSection.from_spec(SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL), None))
    report = ReportOutput(
        scene=scene, capability=CapabilitySection(frequency_hz=(), outputs=(), status="experimental", evidence=()),
        top=TopFields(f_s_hz=200.0, crossover_lower_hz=100.0, crossover_upper_hz=300.0, capped_by_upper_limit=False, reflection_order_k=3,
                      low_frequency_axis=LowFrequencyAxis.SEARCH, eyring_t60_by_band_s={}, room_volume_m3=72.0, schroeder_band_count=0),
        bands=tuple(_band(center) for center in GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ))
    walls = (("x", ("x0", "xL")), ("y", ("y0", "yL")), ("z", ("floor", "ceiling")))
    screen = ReflectionScreen(scene_fingerprint=scene.scene_fingerprint, source_m=source, receiver_m=receiver, reflection_order_k=3,
                              frequencies_hz=(1000.0,), pairs=tuple(WallPairRow.model_validate({
                                  "pair": axis, "faces": faces, "distance_m": 3.0, "round_trip_delay_s": 0.02,
                                  "face_retained_energy": ((0.5,), (0.5,)), "round_trip_retained_energy": (0.25,)}) for axis, faces in walls))
    return PairResult(role=role, speaker_id=speaker, receiver_id=receiver_id, report_id=f"report-{speaker}-{receiver_id}", report=report,
                      screen=screen, third_octave_decay=ThirdOctaveDecay(scene_fingerprint=scene.scene_fingerprint, rows=()),
                      input_document=pair_input_document(scheme, source, receiver, {"kind": "omnidirectional"}))


def _zones(page: DirectPage, run_id: str, scheme: Scheme) -> Record:
    """放一份格式完整、數字是空的結果檔，回結果頁的分區附表。"""
    heard = scheme.model_copy(update={"source_model": "omnidirectional"})
    result = SchemeResult(
        schema_version=RESULT_SCHEMA_VERSION, scheme=heard, engine_commit="a" * 40, program_fingerprint="calc-v1:" + "b" * 64,
        physics_identity=_current_program()[0], origin=ResultOrigin(kind="run"), scope="stage_two_subset", run_date=date(2026, 12, 7),
        purpose_settings=PurposeSettings(purpose=heard.purpose, fingerprint=hashlib.sha256(b"{}").hexdigest(), content={}),
        quality_targets_fingerprint="d" * 64, timings=Timings(solve_s=0.0, output_s=0.0, evaluate_s=0.0, total_s=1.0),
        pairs=tuple(_pair(heard, *names) for names in expected_pairs(heard)),
        candidate=CandidateEvaluation(schema_version=CONTRACT_SCHEMA_VERSION, candidate_id=heard.scheme_id, scene_fingerprint="a" * 64,
                                      evaluations=()))
    (page.data_dir / "results").mkdir(exist_ok=True)
    (page.data_dir / "results" / f"{run_id}.json").write_text(result.model_dump_json(), encoding="utf-8")
    answer: httpx.Response = page.client.get(f"/api/results/{run_id}/zones")
    assert answer.status_code == 200, answer.text
    return cast(Record, answer.json())


def _notes(view: Record) -> str:
    return "\n".join(cast(list[str], view["notes"]))


def _constant(value: float) -> Record:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def test_the_original_walls_are_the_room_as_it_was_when_the_search_started(tmp_path: Path) -> None:
    """沒指原方案時自動指回開跑那一刻的房間：原方案之後改過、整個刪掉，原牆那一筆與結果頁都還是那一刻的牆，不說沒指原方案。"""
    data_dir = _direct_data(tmp_path)
    source = data_dir / "schemes" / f"{NAME}.json"
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        started = (folder.parents[1] / "scheme.json").read_bytes()
        _direct_answer_zone(folder, "x0", "r0_c0", material=_constant(1500.0))
        _direct_zone(source, "x0", "r0_c0", material=_constant(9999.0))
        detail = page.adopt(job_id).json()
        adopted, was = detail["adopted"], _zone_of(Scheme.model_validate_json(started), "x0", "r0_c0")
        design = read_design(data_dir, adopted["scheme_id"])
        assert design is not None and design.original_scheme_id == NAME and detail["baseline_warning"] is None
        frozen = data_dir / "runs" / adopted["run_id"]
        assert (frozen / DESIGN_SNAPSHOT).is_file() and (frozen / ORIGINAL_SNAPSHOT).read_bytes() == started
        alongside, = (path for path in (data_dir / "runs").glob("*.json") if json.loads(path.read_bytes()).get("zone_baseline_for") == adopted["run_id"])
        assert _zone_of(Scheme.model_validate_json((alongside.with_suffix("") / "scheme.json").read_bytes()), "x0", "r0_c0") == was
        new = _saved(data_dir, adopted["scheme_id"])
        moved = _zones(page, adopted["run_id"], new)
        assert "開算之後改過或刪掉了" in _notes(moved) and "沒有指原方案" not in _notes(moved)
        source.unlink()
        gone = _zones(page, adopted["run_id"], new)
        assert gone["state"] != "refused" and gone["rows"] == moved["rows"] and "沒有指原方案" not in _notes(gone)
        row, = (row for row in cast(list[Record], gone["rows"]) if row["zone"] == "r0_c0" and row["changed"])
        assert "9,999" not in str(row["baseline_detail"]) and "1,646" in str(row["baseline_detail"]) and "1,500" in str(row["design_detail"])


def test_the_starting_room_is_frozen_before_the_run_is_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一般計算一開、網頁立刻中斷：開跑那一刻的房間在開算之前就寫好了，原方案刪掉之後結果頁照樣推得出原牆。"""
    data_dir = _direct_data(tmp_path)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        started = (folder.parents[1] / "scheme.json").read_bytes()
        follow, frozen = _direct_follow(page.jobs), list[bool]()
        real = follow.jobs.start

        def start_and_die(scheme_path: Path, *, run_id: str, **fields: object) -> dict[str, object]:
            place = data_dir / "runs" / run_id
            frozen.append((place / DESIGN_SNAPSHOT).is_file() and (place / ORIGINAL_SNAPSHOT).read_bytes() == started)
            real(scheme_path, run_id=run_id, **fields)  # type: ignore[arg-type]  # expires=2027-06-26 reason=照原樣轉交產品給的那幾格
            raise RuntimeError("模擬開算之後網頁中斷")

        monkeypatch.setattr(follow.jobs, "start", start_and_die)
        with pytest.raises(RuntimeError, match="網頁中斷"):
            follow.adopt(job_id)
        run_id, = _design_runs(data_dir, job_id)
        assert frozen == [True]
        (data_dir / "schemes" / f"{NAME}.json").unlink()
        assert _zones(page, run_id, _saved(data_dir, adopted_name(NAME, job_id)))["state"] != "refused"


def test_an_unchanged_source_without_a_low_frequency_axis_is_not_called_changed(tmp_path: Path) -> None:
    """原方案沒寫低頻軸、開跑時自動補上：沒改過就不說「開算之後改過」；真的改了才說。"""
    data_dir = _direct_data(tmp_path)
    source = data_dir / "schemes" / f"{NAME}.json"
    document = json.loads(source.read_bytes())
    document["scene"]["low_frequency_axis"] = None
    source.write_text(json.dumps(document, indent=2), encoding="utf-8")
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        assert json.loads((folder.parents[1] / "scheme.json").read_bytes())["scene"]["low_frequency_axis"] is not None
        adopted = page.adopt(job_id).json()["adopted"]
        new = _saved(data_dir, adopted["scheme_id"])
        assert "開算之後改過" not in _notes(_zones(page, adopted["run_id"], new))
        _direct_zone(source, "x0", "r0_c0", material=_constant(8888.0))
        assert "開算之後改過" in _notes(_zones(page, adopted["run_id"], new))


def test_adopt_keeps_the_original_scheme_the_design_points_at(tmp_path: Path) -> None:
    """設計設定本來就指了原方案：照帶過去，不改成開跑那一份；新方案也記成人指的，同一間房程式替別份指過、之後又改過，也不攔它。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    (data_dir / "schemes" / "manual-room.json").write_text(_scheme().model_copy(update={"scheme_id": "manual-room"}).model_dump_json(), encoding="utf-8")
    design = read_design(data_dir, NAME)
    assert design is not None
    write_design(data_dir, design.model_copy(update={"original_scheme_id": "manual-room"}), _scheme())
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job_id)
    adopted = cast(Record, _direct_follow(jobs).adopt(job_id)["adopted"])
    saved = read_design(data_dir, str(adopted["scheme_id"]))
    assert saved is not None and saved.original_scheme_id == "manual-room"
    name = str(adopted["scheme_id"])
    _pointing(data_dir, "automatic", "manual-room", by="program", sigma=5000.0)
    _direct_zone(data_dir / "schemes" / "manual-room.json", "x0", "r0_c0", material=_constant(3333.0))
    assert chosen_original(data_dir, name, "manual-room") and jobs.start_inputs(name).original is None


def test_adopt_remembers_the_wall_scattering_under_the_layer_the_search_put_on(tmp_path: Path) -> None:
    """搜尋在那一區貼了一層，朝房間的散射換成那一層的；原牆自己的散射要記進設計設定，拆掉貼層的原牆基準才放得回去。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    own: Record = {"value": 0.42, "source": "考卷自填"}
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c0", scattering=own)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    folder = _direct_recalculated(jobs, launcher, job_id)
    wall = _zone_of(Scheme.model_validate_json((folder.parents[1] / "scheme.json").read_bytes()), "x0", "r0_c0").model_dump(mode="json")
    layer = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}
    _direct_answer_zone(folder, "x0", "r0_c0", scattering={"value": 0.9, "source": "考卷自填"},
                        material={"kind": "mounted_on_wall", "wall": wall, "layers": [layer]})
    _direct_follow(jobs).adopt(job_id)
    name = adopted_name(NAME, job_id)
    carried = read_design(data_dir, name)
    assert carried is not None and carried.zones["x0"]["r0_c0"].mounted_wall_scattering == MaterialScattering.model_validate(own)
    row, = (row for row in derive_baseline(_saved(data_dir, name), settings=carried).zones if (row.wall, row.zone_id) == ("x0", "r0_c0"))
    assert row.baseline_scattering == MaterialScattering.model_validate(own)


# ---- 從採用過的方案再搜尋一次（#2260） ----

OWN: Record = {"value": 0.42, "source": "考卷自填"}
LINING: Record = {"value": 0.9, "source": "考卷自填"}


def _lined(wall: object, sigma: float) -> Record:
    layer = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": sigma}
    return {"kind": "mounted_on_wall", "wall": wall, "layers": [layer]}


def _cell(document: Record, zone_id: str) -> Record:
    zones = cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])["x0"]
    return next(zone for zone in zones if zone["id"] == zone_id)


def _adopted_once(jobs: GradientJobs, launcher: FakeLauncher, name: str, answer: Record) -> tuple[Path, str]:
    """``name`` 搜尋、重算、放進 04；``answer`` 是前牆 r0_c0 換成什麼。回工作資料夾與存成的方案名。"""
    job_id = _direct_press(jobs, name)
    folder = _direct_recalculated(jobs, launcher, job_id)
    _direct_answer_zone(folder, "x0", "r0_c0", **answer)
    return folder.parents[1], str(cast(Record, _direct_follow(jobs).adopt(job_id)["adopted"])["scheme_id"])


@pytest.mark.parametrize("answer", ["lined again", "bare"])
def test_an_adopted_result_can_be_searched_again_from_the_original_wall(tmp_path: Path, answer: str) -> None:
    """採用過的方案再搜尋、再採用：開跑快照跟第一次一樣是原牆與它自己的散射，不搜的那一區貼著的從頭到尾不動，存著的兩個檔不改；
    再採用只有一層、背後是原牆，「不貼」就是原牆，也不留上一次的散射紀錄。"""
    data_dir, launcher = _direct_data(tmp_path, design={"x0": {"r0_c0": "search", "r0_c1": "fixed"}}), FakeLauncher()
    source = data_dir / "schemes" / f"{NAME}.json"
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    fixed = _lined(_cell(json.loads(source.read_bytes()), "r0_c1")["material"], 7000.0)
    _direct_zone(source, "x0", "r0_c0", scattering=OWN)
    _direct_zone(source, "x0", "r0_c1", material=fixed, scattering=LINING)
    jobs = _direct_jobs(data_dir, launcher)
    first, name = _adopted_once(jobs, launcher, NAME, {"material": _lined(wall, 16000.0), "scattering": LINING})
    stored = [data_dir / kind / f"{name}.json" for kind in ("schemes", "designs")]
    before = [path.read_bytes() for path in stored]
    assert _cell(json.loads(before[0]), "r0_c0")["material"] == _lined(wall, 16000.0)

    given: Record = {"material": _lined(wall, 9000.0), "scattering": LINING} if answer == "lined again" else {"material": wall, "scattering": OWN}
    second, again = _adopted_once(jobs, launcher, name, given)
    started = [json.loads((folder / "scheme.json").read_bytes()) for folder in (first, second)]
    assert started[0]["scene"] == started[1]["scene"] and (_cell(started[1], "r0_c0")["material"], _cell(started[1], "r0_c0")["scattering"]) == (wall, OWN)
    plans = [json.loads((folder / "job.json").read_bytes())["plan"] for folder in (first, second)]
    # 存著的那一份逐位沒變、那一區還貼著：「照現在牆上貼的算一次」直接讀這個檔，算的還是牆上的貼層。
    assert plans[0] == plans[1] and [path.read_bytes() for path in stored] == before

    saved, design = _saved(data_dir, again), read_design(data_dir, again)
    assert _zone_of(saved, "x0", "r0_c0").model_dump(mode="json") == given["material"]
    assert _zone_of(saved, "x0", "r0_c1") == _zone_of(_saved(data_dir, NAME), "x0", "r0_c1")
    assert design is not None and design.original_scheme_id == NAME
    assert design.zones["x0"]["r0_c0"].mounted_wall_scattering == (MaterialScattering.model_validate(OWN) if answer == "lined again" else None)


def _lined_source(data_dir: Path) -> object:
    """來源方案 r0_c0 本來就貼著一層（散射是貼層的，原牆自己的記在設計設定裡），沒指原方案。回那一區背後的原牆。"""
    source = data_dir / "schemes" / f"{NAME}.json"
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    _direct_zone(source, "x0", "r0_c0", material=_lined(wall, 16000.0), scattering=LINING)
    _set_cell(data_dir, mounted_wall_scattering=MaterialScattering.model_validate(OWN))
    return wall


def _set_cell(data_dir: Path, **changes: object) -> None:
    """來源方案的設計設定裡 r0_c0 那一格換掉幾項。"""
    design = read_design(data_dir, NAME)
    assert design is not None
    cell = design.zones["x0"]["r0_c0"].model_copy(update=changes)
    write_design(data_dir, design.model_copy(update={"zones": {**design.zones, "x0": {**design.zones["x0"], "r0_c0": cell}}}), _saved(data_dir, NAME))


def _compared(page: DirectPage, adopted: Record, zone_id: str = "r0_c0") -> tuple[Record, str]:
    """04 分區附表裡那一區的一列，與整張表的說明。"""
    shown = _zones(page, str(adopted["run_id"]), _saved(page.data_dir, str(adopted["scheme_id"])))
    row, = (row for row in cast(list[Record], shown["rows"]) if row["zone"] == zone_id and row["changed"])
    return row, _notes(shown)


@pytest.mark.parametrize(("source_was", "edit"), [
    ("lined", "untouched"), ("lined", "design"), ("lined", "neighbour"), ("lined", "lined later"), ("bare", "lined later")])
def test_two_searches_compare_with_the_wall_the_first_one_started_from(tmp_path: Path, source_was: str, edit: str) -> None:
    """沒指原方案，搜尋、採用、從採用的那一份再搜尋、再採用（#2260）：兩次 04 的原牆都是第一次開跑那一刻的牆。來源本來就貼著一層、
    或第一次開跑之後才改（做法改固定、隔壁換材料、那一區貼上別的），都不會把舊的貼層或後來的樣子當原牆。"""
    data_dir = _direct_data(tmp_path)
    source = data_dir / "schemes" / f"{NAME}.json"
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    if source_was == "lined":
        assert _lined_source(data_dir) == wall
    else:
        _direct_zone(source, "x0", "r0_c0", scattering=OWN)
    name = NAME
    with _direct_serve(data_dir) as page:
        for turn in (1, 2):
            job_id = str(page.start(page.shown(name)).json()["job_id"])
            assert page.jobs.get(job_id)["edited_since"] is False
            folder = _direct_recalculated(page.jobs, page.launcher, job_id)
            started = _cell(json.loads((folder.parents[1] / "scheme.json").read_bytes()), "r0_c0")
            assert (started["material"], started["scattering"]) == (wall, OWN)
            _direct_answer_zone(folder, "x0", "r0_c0", material=_lined(wall, 9000.0 + 1000.0 * turn), scattering=LINING)
            if turn == 1 and edit == "design":
                _set_cell(data_dir, mode="fixed")
            elif turn == 1 and edit == "neighbour":
                _direct_zone(source, "x0", "r1_c0", material=_constant(8888.0))
            elif turn == 1 and edit == "lined later":
                _direct_zone(source, "x0", "r0_c0", material=_lined(wall, 30000.0), scattering=LINING)
            before = source.read_bytes()
            adopted = page.adopt(job_id).json()["adopted"]
            name = adopted["scheme_id"]
            row, notes = _compared(page, adopted)
            assert row["baseline_detail"] == "固定阻抗；阻抗 1,646.4 Pa·s/m" and "沒有指原方案" not in notes, (turn, row["baseline_detail"])
            frozen = _cell(json.loads((data_dir / "runs" / adopted["run_id"] / ORIGINAL_SNAPSHOT).read_bytes()), "r0_c0")
            assert (frozen["material"], frozen["scattering"]) == (wall, OWN) and source.read_bytes() == before
            carried = read_design(data_dir, name)
            assert carried is not None and carried.zones["x0"]["r0_c0"].mounted_wall_scattering == MaterialScattering.model_validate(OWN)


def test_a_lined_source_swapped_for_a_finished_product_is_compared_with_the_wall_behind(tmp_path: Path) -> None:
    """來源那一區貼著一層、沒指原方案，搜尋把它整塊換成指定成品（#1742、#2260）：成品拆不出原牆，04 要拿拆掉貼層那一刻的房間比；
    固定那一區貼著的不是搜尋換的，留在原牆那一邊。來源之後改過也一樣。"""
    data_dir = _direct_data(tmp_path, design={"x0": {"r0_c0": "search", "r0_c1": "fixed"}})
    source, wall = data_dir / "schemes" / f"{NAME}.json", _lined_source(data_dir)
    kept = _lined(_cell(json.loads(source.read_bytes()), "r0_c1")["material"], 7000.0)
    _direct_zone(source, "x0", "r0_c1", material=kept, scattering=LINING)
    product = next(item for item in library.builtin_entries() if isinstance(item, library.FixedEntry)).surface_material()
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        _direct_answer_zone(folder, "x0", "r0_c0", material=product.model_dump(mode="json"), scattering=None)
        _direct_zone(source, "x0", "r1_c0", material=_constant(8888.0))
        reply = page.adopt(job_id).json()
        row, notes = _compared(page, reply["adopted"])
    assert row["baseline_detail"] == "固定阻抗；阻抗 1,646.4 Pa·s/m" and "沒有指原方案" not in notes and reply["baseline_warning"] is None
    carried = read_design(data_dir, reply["adopted"]["scheme_id"])
    assert carried is not None and carried.original_scheme_id is not None and carried.original_scheme_id != NAME
    room = _saved(data_dir, carried.original_scheme_id)
    assert _zone_of(room, "x0", "r0_c0").model_dump(mode="json") == wall and _zone_of(room, "x0", "r0_c1").model_dump(mode="json") == kept
    assert _zone_of(room, "x0", "r1_c0") != _zone_of(_saved(data_dir, NAME), "x0", "r1_c0")


def test_a_lined_source_keeps_the_original_a_person_pointed_at(tmp_path: Path) -> None:
    """來源那一區貼著一層、人自己指了原方案：兩次採用都照帶那一份，不另外存房間；04 照那一份當時的檔比，之後人改了它，下一次照改過的。"""
    data_dir = _direct_data(tmp_path)
    wall, manual = _lined_source(data_dir), data_dir / "schemes" / "manual-room.json"
    manual.write_text(_scheme().model_copy(update={"scheme_id": "manual-room"}).model_dump_json(), encoding="utf-8")
    design = read_design(data_dir, NAME)
    assert design is not None
    write_design(data_dir, design.model_copy(update={"original_scheme_id": "manual-room"}), _saved(data_dir, NAME))
    name = NAME
    with _direct_serve(data_dir) as page:
        for value, words in ((2222.0, "2,222"), (3333.0, "3,333")):
            _direct_zone(manual, "x0", "r0_c0", material=_constant(value))
            job_id = str(page.start(page.shown(name)).json()["job_id"])
            folder = _direct_recalculated(page.jobs, page.launcher, job_id)
            _direct_answer_zone(folder, "x0", "r0_c0", material=_lined(wall, 9000.0), scattering=LINING)
            adopted = page.adopt(job_id).json()["adopted"]
            name = adopted["scheme_id"]
            carried = read_design(data_dir, name)
            assert carried is not None and carried.original_scheme_id == "manual-room"
            assert words in str(_compared(page, adopted)[0]["baseline_detail"])
    assert not list((data_dir / "schemes").glob("*-base-*.json"))


def test_a_corner_zone_starts_twice_from_its_own_scattering(tmp_path: Path) -> None:
    """切了分區的斜牆跟六面同一套（#2260）：第一次貼上去時記住那一區原牆自己的散射，第二次開跑放得回來。"""
    scheme = Scheme.model_validate(treated_document("x0", "front"))
    data_dir, launcher = _direct_room(tmp_path / "data", scheme, DesignSettings.model_validate(corner_design("front"))), FakeLauncher()
    source = data_dir / "schemes" / f"{scheme.scheme_id}.json"

    def corner(document: Record) -> Record:
        plan = cast(Record, cast(Record, document["scene"])["plan"])
        return next(zone for zone in cast(dict[str, list[Record]], plan["corner_zones"])["front_left"] if zone["id"] == "auto1")

    document = json.loads(source.read_bytes())
    corner(document).update(scattering=OWN)
    source.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    wall, jobs, name = corner(document)["material"], _direct_jobs(data_dir, launcher), scheme.scheme_id
    for sigma in (16000.0, 9000.0):
        job_id = _direct_press(jobs, name)
        folder = _direct_recalculated(jobs, launcher, job_id)
        started = json.loads((folder.parents[1] / "scheme.json").read_bytes())
        assert (corner(started)["material"], corner(started)["scattering"]) == (wall, OWN), sigma
        corner(started).update(material=_lined(wall, sigma), scattering=LINING)
        _direct_exported(folder, scene=started["scene"])
        name = str(cast(Record, _direct_follow(jobs).adopt(job_id)["adopted"])["scheme_id"])
        carried = read_design(data_dir, name)
        assert carried is not None and carried.zones["front_left"]["auto1"].mounted_wall_scattering == MaterialScattering.model_validate(OWN)
        assert corner(json.loads((data_dir / "schemes" / f"{name}.json").read_bytes()))["material"] == _lined(wall, sigma)


def test_a_backing_piece_keeps_its_own_scattering_across_two_searches(tmp_path: Path) -> None:
    """背後換過材料庫一筆的區（#1330）：第一次貼上去之後，那一筆自己的散射也記得住，第二次從它開始；換之前的原牆照舊另記。
    前面還能貼多深也一樣：上限照舊扣掉背後那一筆。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    source, piece = data_dir / "schemes" / f"{NAME}.json", {"value": 0.61, "source": "背後那一筆"}
    entry = next(item for item in library.builtin_entries() if item.id == FITTED_VPR_IDS[0])
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    material = library.fixed_surface(entry)
    assert material is not None
    _direct_zone(source, "x0", "r0_c0", material=material.model_dump(mode="json"), scattering=piece)
    design = read_design(data_dir, NAME)
    assert design is not None
    document = json.loads(design.model_dump_json())
    document["zones"]["x0"]["r0_c0"].update(backing_entry=entry.id, backing_wall=wall, backing_scattering=OWN, max_depth_m=0.3)
    write_design(data_dir, type(design).model_validate(document), Scheme.model_validate_json(source.read_bytes()))
    jobs = _direct_jobs(data_dir, launcher)
    behind = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    first, name = _adopted_once(jobs, launcher, NAME, {"material": _lined(behind, 16000.0), "scattering": LINING})
    second, again = _adopted_once(jobs, launcher, name, {"material": _lined(behind, 9000.0), "scattering": LINING})
    started = [_cell(json.loads((folder / "scheme.json").read_bytes()), "r0_c0") for folder in (first, second)]
    assert started[0] == started[1] and started[1]["scattering"] == piece
    depths = [json.loads((folder / "job.json").read_bytes())["plan"]["max_depths"]["x0@r0_c0"] for folder in (first, second)]
    assert depths[0] == depths[1] == pytest.approx(0.199)
    carried = read_design(data_dir, again)
    assert carried is not None and carried.zones["x0"]["r0_c0"].backing_scattering == MaterialScattering.model_validate(OWN)
    row, = (row for row in derive_baseline(_saved(data_dir, again), settings=carried).zones if (row.wall, row.zone_id) == ("x0", "r0_c0"))
    assert row.baseline_scattering == MaterialScattering.model_validate(OWN) and row.baseline.model_dump(mode="json") == wall


# ---- 人指的跟程式指的分開記（#2260） ----

KEPT, EDITED = "固定阻抗；阻抗 1,646.4 Pa·s/m", "固定阻抗；阻抗 3,333 Pa·s/m"


def _rooms(data_dir: Path) -> list[str]:
    """拆掉貼層那一刻另存的房間。"""
    return sorted(path.stem for path in (data_dir / "schemes").glob("*-base-*.json"))


def _link(data_dir: Path, name: str) -> str | None:
    design = read_design(data_dir, name)
    assert design is not None
    return design.original_scheme_id


def _round(page: DirectPage, name: str, wall: object, sigma: float = 9000.0) -> Record:
    """``name`` 從預覽開跑、重算做完、前牆那一區貼上一層、放進 04。"""
    started = page.start(page.shown(name))
    assert started.status_code == 200, started.text
    job_id = str(started.json()["job_id"])
    folder = _direct_recalculated(page.jobs, page.launcher, job_id)
    _direct_answer_zone(folder, "x0", "r0_c0", material=_lined(wall, sigma), scattering=LINING)
    answer = page.adopt(job_id)
    assert answer.status_code == 200, answer.text
    return cast(Record, answer.json()["adopted"])


def _single(page: DirectPage, name: str) -> Record:
    """之後從首頁再單次計算一次那一份。"""
    answer = page.client.post("/api/runs", json={"scheme_id": name})
    assert answer.status_code == 200, answer.text
    return {"scheme_id": name, "run_id": answer.json()["run_id"]}


def _edit_room(data_dir: Path) -> str:
    """把程式另存的那個房間的前牆改成 3333；回它的名字。"""
    room, = _rooms(data_dir)
    _direct_zone(data_dir / "schemes" / f"{room}.json", "x0", "r0_c0", material=_constant(3333.0))
    return room


@pytest.mark.parametrize("way", ["baseline", "design"])
@pytest.mark.parametrize("where", ["source", "adopted"])
def test_a_room_picked_by_hand_is_used_as_it_is_now(tmp_path: Path, where: str, way: str) -> None:
    """程式另存的房間被人改過、再由人親手指定（「原本的房間」那一格或存設計設定）：照它現在的牆比，不退回當初封存的那一刻、
    也不說開算後改過；之後再單次計算也是。採用過的那一份本來就指著同一個名字，人再指一次一樣算人指的。"""
    data_dir = _direct_data(tmp_path)
    wall = _lined_source(data_dir)
    with _direct_serve(data_dir) as page:
        first = _round(page, NAME, wall)
        room, name = _edit_room(data_dir), NAME if where == "source" else str(first["scheme_id"])
        assert _link(data_dir, name) == (None if where == "source" else room)
        if way == "baseline":
            picked = page.client.post(f"/api/gradient/schemes/{name}/baseline", json={"original_scheme_id": room})
        else:
            design = read_design(data_dir, name)
            assert design is not None
            picked = page.client.put(f"/api/designs/{name}", json=design.model_dump(mode="json") | {"original_scheme_id": room})
        assert picked.status_code == 200, picked.text
        again = _round(page, name, wall, 12000.0)
        assert _link(data_dir, str(again["scheme_id"])) == room and _rooms(data_dir) == [room]
        for run in (again, _single(page, str(again["scheme_id"]))):
            row, notes = _compared(page, run)
            assert row["baseline_detail"] == EDITED and "開算之後改過" not in notes, (row["baseline_detail"], notes)


@pytest.mark.parametrize(("saved", "wanted"), [("depth only", KEPT), ("pointed away and back", EDITED)], ids=["depth only", "away and back"])
def test_saving_on_the_zone_page_only_counts_as_picking_when_the_original_changes(tmp_path: Path, saved: str, wanted: str) -> None:
    """分區頁連方案一起存：只改深度上限、原方案那一格照舊，仍是程式指的，房間之後被改也照當時的牆比；
    把原方案換成別份再換回來，就是人指的，照現在的檔比。"""
    data_dir = _direct_data(tmp_path)
    wall = _lined_source(data_dir)
    (data_dir / "schemes" / "manual-room.json").write_text(_scheme().model_copy(update={"scheme_id": "manual-room"}).model_dump_json(), encoding="utf-8")

    def save(page: DirectPage, name: str, **changes: object) -> None:
        design = read_design(data_dir, name)
        assert design is not None
        shown = page.client.get(f"/api/schemes/{name}").json()
        sent = shown["scheme"] | {"zone_design": {"settings": design.model_dump(mode="json") | changes, "version": None}}
        answer = page.client.put(f"/api/schemes/{name}", json=sent, headers={"if-match": shown["version"]})
        assert answer.status_code == 200, answer.text

    with _direct_serve(data_dir) as page:
        name = str(_round(page, NAME, wall)["scheme_id"])
        room = _edit_room(data_dir)
        if saved == "depth only":
            save(page, name, room_max_depth_m=0.3)
        else:
            save(page, name, original_scheme_id="manual-room")
            save(page, name, original_scheme_id=room)
        again = _round(page, name, wall, 12000.0)
        assert _link(data_dir, str(again["scheme_id"])) == room
        row, notes = _compared(page, again)
        assert row["baseline_detail"] == wanted and ("開算之後改過" in notes) is (wanted == KEPT), (row["baseline_detail"], notes)


@pytest.mark.parametrize("taken_by", ["the same room", "another room", "a broken file"])
def test_a_saved_room_never_points_at_someone_elses_scheme(tmp_path: Path, taken_by: str) -> None:
    """拆掉貼層的房間要另存，名字已經有人用：內容一樣就沿用；不一樣、讀不懂的不動它也不指它，換一個名字存。
    04 與之後單次計算比的都是開跑那一刻的牆。"""
    data_dir = _direct_data(tmp_path)
    wall = _lined_source(data_dir)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        folder = _direct_recalculated(page.jobs, page.launcher, job_id)
        _direct_answer_zone(folder, "x0", "r0_c0", material=_lined(wall, 9000.0), scattering=LINING)
        started = (folder.parents[1] / "scheme.json").read_bytes()
        name = f"{NAME}-base-{hashlib.sha256(started).hexdigest()[:8]}"
        taken = data_dir / "schemes" / f"{name}.json"
        taken.write_text(json.dumps(json.loads(started) | {"scheme_id": name}), encoding="utf-8")
        if taken_by == "another room":
            _direct_zone(taken, "x0", "r0_c0", material=_constant(8888.0))
        elif taken_by == "a broken file":
            taken.write_text("{半份", encoding="utf-8")
        before = taken.read_bytes()
        answer = page.adopt(job_id)
        assert answer.status_code == 200, answer.text
        adopted = answer.json()["adopted"]
        wanted = name if taken_by == "the same room" else f"{name}-2"
        assert _link(data_dir, adopted["scheme_id"]) == wanted and taken.read_bytes() == before
        assert _rooms(data_dir) == sorted({name, wanted}) and _zone_of(_saved(data_dir, wanted), "x0", "r0_c0").model_dump(mode="json") == wall
        for run in (adopted, _single(page, adopted["scheme_id"])):
            row, notes = _compared(page, run)
            assert row["baseline_detail"] == KEPT and "開算之後改過" not in notes, (row["baseline_detail"], notes)


@pytest.mark.parametrize("source_was", ["bare", "lined"])
def test_the_third_round_still_knows_the_wall_after_the_first_is_archived(tmp_path: Path, source_was: str) -> None:
    """第一輪、第二輪都放進 04 之後，程式指的那一份被改成別面牆、第一輪那一份封存掉：第三輪不必回頭找第一輪，
    照第二輪封存的牆比、照講那一份開算之後改過。"""
    data_dir = _direct_data(tmp_path)
    wall = _lined_source(data_dir) if source_was == "lined" else _cell(json.loads((data_dir / "schemes" / f"{NAME}.json").read_bytes()), "r0_c0")["material"]
    with _direct_serve(data_dir) as page:
        first = _round(page, NAME, wall)
        second = _round(page, str(first["scheme_id"]), wall, 10000.0)
        link = _link(data_dir, str(second["scheme_id"]))
        assert link == (_rooms(data_dir)[0] if source_was == "lined" else NAME)
        _direct_zone(data_dir / "schemes" / f"{link}.json", "x0", "r0_c0", material=_constant(8888.0))
        answer = page.client.post(f"/api/schemes/{first['scheme_id']}/archive", json={})
        assert answer.status_code == 200 and not (data_dir / "schemes" / f"{first['scheme_id']}.json").exists(), answer.text
        third = _round(page, str(second["scheme_id"]), wall, 11000.0)
        assert _link(data_dir, str(third["scheme_id"])) == link
        row, notes = _compared(page, third)
        assert row["baseline_detail"] == KEPT and "開算之後改過或刪掉了" in notes, (row["baseline_detail"], notes)


def test_a_retried_adopt_of_a_lined_source_keeps_the_room_it_saved(tmp_path: Path) -> None:
    """來源貼著一層，採用紀錄落盤前中斷，中間那個房間又被改過：再按一次接回同一筆、指同一份，不另存第二個房間。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    wall = _lined_source(data_dir)
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job_id)
    follow = _direct_follow(jobs)
    _dies_before_its_record(follow, job_id)
    mine, = _design_runs(data_dir, job_id)
    room = _edit_room(data_dir)
    adopted = cast(Record, follow.adopt(job_id)["adopted"])
    assert adopted["run_id"] == mine and _rooms(data_dir) == [room] and _link(data_dir, str(adopted["scheme_id"])) == room
    assert _cell(json.loads((data_dir / "runs" / mine / ORIGINAL_SNAPSHOT).read_bytes()), "r0_c0")["material"] == wall


def test_a_scheme_adopted_before_this_record_existed_keeps_its_frozen_wall(tmp_path: Path) -> None:
    """這一版之前放進 04 的方案沒有另外那份紀錄：從它再開跑，照存成它的那一跑封存的房間，來源之後改過的不算。"""
    data_dir = _direct_data(tmp_path)
    source = data_dir / "schemes" / f"{NAME}.json"
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    with _direct_serve(data_dir) as page:
        name = str(_round(page, NAME, wall)["scheme_id"])
        (data_dir / AUTO_ORIGINAL_DIR / f"{name}.json").unlink(missing_ok=True)
        _direct_zone(source, "x0", "r0_c0", material=_constant(8888.0))
        again = _round(page, name, wall, 12000.0)
        assert _link(data_dir, str(again["scheme_id"])) == NAME and _compared(page, again)[0]["baseline_detail"] == KEPT


def test_an_unreadable_record_stops_the_next_search_until_someone_picks(tmp_path: Path) -> None:
    """程式記的那一份壞了：預覽講明、不默默改拿現在的檔比，從它開過的工作照樣看得到；人選好原本的房間之後照選的開。"""
    data_dir = _direct_data(tmp_path)
    wall = _lined_source(data_dir)
    with _direct_serve(data_dir) as page:
        name = str(_round(page, NAME, wall)["scheme_id"])
        _round(page, name, wall)
        earlier = next(job_id for job_id in page.job_ids() if page.view(job_id)["scheme_id"] == name)
        kept = data_dir / AUTO_ORIGINAL_DIR / f"{name}.json"
        kept.parent.mkdir(exist_ok=True)
        kept.write_text("{半份", encoding="utf-8")
        refused, shown = page.plan(name), page.view(earlier)
        assert shown["edited_since"] is None and shown["state"] == "done" and page.detail(earlier)["adopted"] is not None
        assert refused.status_code in (400, 409) and "原牆讀不出來" in refused.text and "原本的房間" in refused.text, refused.text
        picked = page.client.post(f"/api/gradient/schemes/{name}/baseline", json={"original_scheme_id": _edit_room(data_dir)})
        assert picked.status_code == 200, picked.text
        assert _compared(page, _round(page, name, wall))[0]["baseline_detail"] == EDITED


# ---- 原方案是誰指的：複製、壞掉、寫不進去（#2260） ----

ROOM = "first-room"


def _pointing(data_dir: Path, name: str, room: str = ROOM, *, by: str | None, sigma: float = 16000.0) -> None:
    """不開搜尋，直接存成放進 04 之後的樣子：前牆那一區貼著一層、原方案指 ``room``。``by`` 是程式定的、人指的，None 是照網頁
    第一次存一份新方案（複製）那樣存，兩份紀錄都不特別給。"""
    place = data_dir / "schemes" / f"{room}.json"
    if not place.exists():
        place.write_text(_scheme().model_copy(update={"scheme_id": room}).model_dump_json(), encoding="utf-8")
    document = json.loads((data_dir / "schemes" / f"{NAME}.json").read_bytes()) | {"scheme_id": name}
    _cell(document, "r0_c0").update(material=_lined(_cell(document, "r0_c0")["material"], sigma), scattering=LINING)
    scheme, design = Scheme.model_validate(document), read_design(data_dir, NAME)
    assert design is not None
    record = AutoOriginal(scheme_id=name, original_scheme_id=room, room=place.read_text(encoding="utf-8")).model_dump_json()
    write_design(data_dir, design.model_copy(update={"scheme_id": name, "original_scheme_id": room}), scheme,
                 chosen=by == "person", record=record if by == "program" else None)
    (data_dir / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")


def _wall_to_compare(jobs: GradientJobs, name: str) -> float | None:
    """從 ``name`` 開跑要拿來比的前牆（程式定的那一份）；照原方案現在的檔比的是 None。"""
    original = jobs.start_inputs(name).original
    return None if original is None else cast(float, cast(Record, _cell(json.loads(original.room), "r0_c0")["material"])["impedance_pa_s_m"])


@pytest.mark.parametrize("gone", [False, True], ids=["source kept", "source removed"])
@pytest.mark.parametrize(("copied", "changed", "wanted"), [
    ("whole", True, 1646.4), ("edited", False, 1646.4), ("edited", True, None), ("whole, of one picked by hand", True, "as it is now")])
def test_a_copy_of_an_adopted_scheme_never_swaps_its_wall_in_silence(
        tmp_path: Path, copied: str, changed: bool, wanted: float | str | None, gone: bool) -> None:
    """複製放進 04 過的方案：照抄的帶走來源那一刻的牆；複製完又改過的，原方案沒改就一樣，改過就停下請人選，選了照選的。
    來源是人指的，複製的也照現在的檔。來源之後封存走了（方案連紀錄一起不見）都一樣。"""
    data_dir = _direct_data(tmp_path)
    jobs = _direct_jobs(data_dir, FakeLauncher())
    _pointing(data_dir, "source", by="person" if "picked" in copied else "program")
    _pointing(data_dir, "copy", by=None, sigma=8000.0 if copied == "edited" else 16000.0)
    if changed:
        _direct_zone(data_dir / "schemes" / f"{ROOM}.json", "x0", "r0_c0", material=_constant(3333.0))
    if gone:
        for path in list(data_dir.rglob("source.json")):
            path.unlink()
    if wanted is not None:
        assert _wall_to_compare(jobs, "copy") == (None if isinstance(wanted, str) else wanted)
        return
    with pytest.raises(ActionRefused, match="後來改過.*「原本的房間」"):
        jobs.start_inputs("copy")
    jobs.set_baseline("copy", ROOM)
    assert _wall_to_compare(jobs, "copy") is None


def test_a_copy_whose_sources_disagree_asks_and_an_unrelated_one_does_not(tmp_path: Path) -> None:
    """兩份一模一樣、一份程式定的一份人指的：複製的分不出跟哪一份，要人選。程式沒替誰指過那間房，就照現在的檔、不攔。"""
    data_dir = _direct_data(tmp_path)
    jobs = _direct_jobs(data_dir, FakeLauncher())
    _pointing(data_dir, "plain", "other-room", by=None)
    assert _wall_to_compare(jobs, "plain") is None
    _pointing(data_dir, "source", by="program")
    _pointing(data_dir, "twin", by="person")
    _pointing(data_dir, "copy", by=None)
    with pytest.raises(ActionRefused, match="「原本的房間」"):
        jobs.start_inputs("copy")
    assert _wall_to_compare(jobs, "plain") is None


def test_the_page_copies_an_adopted_scheme_with_the_wall_it_was_compared_with(tmp_path: Path) -> None:
    """「複製這一間」那一條請求不說從哪一份來：存好之後改原方案、開跑，工作記下的還是來源放進 04 那一刻的牆。"""
    data_dir = _direct_data(tmp_path)
    _pointing(data_dir, "source", by="program")
    with _direct_serve(data_dir) as page:
        design = page.client.get("/api/designs/source").json()["design"] | {"scheme_id": "copy"}
        sent = page.client.get("/api/schemes/source").json()["scheme"] | {"scheme_id": "copy", "zone_design": {"settings": design, "version": None}}
        answer = page.client.put("/api/schemes/copy", json=sent, headers={"if-none-match": "*"})
        assert answer.status_code == 200, answer.text
        _direct_zone(data_dir / "schemes" / f"{ROOM}.json", "x0", "r0_c0", material=_constant(3333.0))
        started = page.start(page.shown("copy"))
        assert started.status_code == 200, started.text
        kept = json.loads((data_dir / "gradient" / started.json()["job_id"] / AUTO_ORIGINAL_FILE).read_bytes())
    assert kept["original_scheme_id"] == ROOM and _cell(json.loads(kept["room"]), "r0_c0")["material"] == _constant(1646.4)


def _record_variants(raw: Record) -> dict[str, str | None]:
    """程式定的那一份壞掉的樣子；None 是打不開。"""
    room = json.loads(cast(str, raw["room"]))
    return {"half": "{半份", "empty": "{}", "no room": json.dumps({key: value for key, value in raw.items() if key != "room"}),
            "no original": json.dumps(raw | {"original_scheme_id": None}), "someone else's": json.dumps(raw | {"scheme_id": "other"}),
            "other original": json.dumps(raw | {"original_scheme_id": "other"}), "room is half": json.dumps(raw | {"room": "{半份"}),
            "room is not a room": json.dumps(raw | {"room": json.dumps({"scheme_id": ROOM})}),
            "room of another": json.dumps(raw | {"room": json.dumps(room | {"scheme_id": "other"})}),
            "both of another": json.dumps(raw | {"original_scheme_id": "other", "room": json.dumps(room | {"scheme_id": "other"})}), "cannot open": None}


def test_a_record_that_cannot_be_trusted_stops_the_start_and_says_what_to_do(tmp_path: Path) -> None:
    """程式定的那一份壞掉、缺格、寫的是別份、房間讀不懂、打不開、是連結：開跑前就停下講明，不改照現在的檔，也不寫任何檔。"""
    data_dir = _direct_data(tmp_path)
    jobs = _direct_jobs(data_dir, FakeLauncher())
    _pointing(data_dir, "source", by="program")
    place = data_dir / AUTO_ORIGINAL_DIR / "source.json"
    whole = place.read_text(encoding="utf-8")
    for which, text in _record_variants(json.loads(whole)).items():
        place.unlink()
        place.mkdir() if text is None else place.write_text(text, encoding="utf-8")
        with pytest.raises(ActionRefused) as refused:
            jobs.start_inputs("source")
        assert "先在「原本的房間」選好" in str(refused.value), (which, str(refused.value))
        place.rmdir() if text is None else place.unlink()
        place.write_text(whole, encoding="utf-8")
    outside = tmp_path / "outside.json"
    place.rename(outside)
    place.symlink_to(outside)
    with pytest.raises(ActionRefused, match="是連結"):
        jobs.start_inputs("source")
    place.unlink()
    outside.rename(place)
    assert _wall_to_compare(jobs, "source") == 1646.4 and not (data_dir / "gradient-plans").exists()


def _stored(data_dir: Path) -> dict[str, bytes]:
    """放進 04 會寫的那幾個資料夾現在有哪些檔。"""
    return {path.relative_to(data_dir).as_posix(): path.read_bytes() for folder in ("schemes", "designs", AUTO_ORIGINAL_DIR, "runs")
            for path in (data_dir / folder).rglob("*") if path.is_file() and not path.is_symlink()}


def test_untrusted_records_answer_409_and_the_history_stays_readable(tmp_path: Path) -> None:
    """走真的網址：兩份紀錄壞掉或打不開，預覽、開跑都回 409 與一句白話（不帶路徑），不是 500；開過的工作在清單、檢視、明細照樣看得到。"""
    data_dir = _direct_data(tmp_path)
    _pointing(data_dir, "source", by="program")
    auto, mark = data_dir / AUTO_ORIGINAL_DIR / "source.json", data_dir / chosen_relative("source")
    with _direct_serve(data_dir) as page:
        job_id, unsent = str(page.start(page.shown("source")).json()["job_id"]), page.shown("source", max_steps=7)
        mark.parent.mkdir(exist_ok=True)
        for place, text in ((auto, "{半份"), (auto, None), (mark, "{}"), (mark, None)):
            kept = place.read_bytes() if place.exists() else None
            place.unlink(missing_ok=True)
            place.mkdir() if text is None else place.write_text(text, encoding="utf-8")
            before = _stored(data_dir)
            for answer in (page.plan("source"), page.start(unsent)):
                assert answer.status_code == 409 and answer.json()["error"]["code"] == "refused", answer.text
                said = answer.json()["error"]["message"]
                assert "原本的房間" in said and str(data_dir) not in said and _stored(data_dir) == before
            assert page.view(job_id)["edited_since"] is None and page.detail(job_id)["state"] and job_id in page.items()
            place.rmdir() if text is None else place.unlink()
            if kept is not None:
                place.write_bytes(kept)
        assert page.job_ids() == [job_id] and page.plan("source").status_code == 200
        plans = data_dir / gradient_direct.PLANS_DIR
        plans.rename(data_dir / "plans-aside")
        plans.write_text("這裡該是資料夾", encoding="utf-8")  # 預覽自己也寫不進去：一樣是 409 與白話
        answer = page.plan("source")
        assert answer.status_code == 409 and "助理檢查權限" in answer.json()["error"]["message"] and str(data_dir) not in answer.text, answer.text


def test_adopting_checks_what_the_start_wrote_down_before_saving_anything(tmp_path: Path) -> None:
    """開跑時另外記的原牆不見了、半份、整份換成別的牆，或新名字底下留著一份信不過的：
    放進 04 回 409、一個檔都不多，明細照樣看得到；放回去就收。"""
    data_dir = _direct_data(tmp_path)
    _lined_source(data_dir)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        _direct_recalculated(page.jobs, page.launcher, job_id)
        place, before = data_dir / "gradient" / job_id / AUTO_ORIGINAL_FILE, _stored(data_dir)
        whole = place.read_text(encoding="utf-8")
        room = json.loads(json.loads(whole)["room"])
        _cell(room, "r0_c0")["material"] = _constant(7777.0)
        for text in (None, "{半份", "{}", json.dumps(json.loads(whole) | {"room": json.dumps(room)})):
            place.unlink(missing_ok=True)
            if text is not None:
                place.write_text(text, encoding="utf-8")
            answer = page.adopt(job_id)
            assert answer.status_code == 409 and "原牆" in answer.json()["error"], (text, answer.text)
            assert _stored(data_dir) == before and page.detail(job_id)["adopted"] is None and page.view(job_id)["state"] == "done"
        place.write_text(whole, encoding="utf-8")
        name = adopted_name(NAME, job_id)
        left = data_dir / AUTO_ORIGINAL_DIR / f"{name}.json"  # 新名字底下留著一份（上次做到一半），但信不過
        left.parent.mkdir()
        unnamed = AutoOriginal(scheme_id=name, original_scheme_id=None, room=json.dumps(room | {"scheme_id": name}))
        for text in ("{}", whole, unnamed.model_dump_json()):
            left.write_text(text, encoding="utf-8")
            before = _stored(data_dir)
            answer = page.adopt(job_id)
            assert answer.status_code == 409 and "原牆" in answer.json()["error"] and _stored(data_dir) == before, (text, answer.text)
        left.unlink()
        assert page.adopt(job_id).status_code == 200


@contextmanager
def _stuck_at(where: str, error: BaseException) -> Iterator[None]:
    """寫到路徑裡有 ``where`` 的那一份就丟 ``error``，其餘照產品寫。"""
    def failing[T](real: Callable[[Path, str], T]) -> Callable[[Path, str], T]:
        def write(path: Path, text: str) -> T:
            if where in path.as_posix():
                raise error
            return real(path, text)

        return write

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(zone_design, "_replace", failing(zone_design._replace))
        patch.setattr(gradient_follow, "_create_new", failing(gradient_follow._create_new))
        yield


def test_an_adopt_that_cannot_finish_writing_leaves_nothing_behind(tmp_path: Path) -> None:
    """放進 04 要存四份（方案、另存的房間、設計設定、程式定的原牆），哪一份存不進去都回 409、一份都不留；行程停在中間的，重開網頁
    時也收乾淨。紀錄的資料夾是連結也一樣，外面不多檔。之後修好了再按，照常放進去。"""
    data_dir, outside = _direct_data(tmp_path), tmp_path / "outside"
    outside.mkdir()
    _lined_source(data_dir)
    with _direct_serve(data_dir) as page:
        job_id = page.opened()
        _direct_recalculated(page.jobs, page.launcher, job_id)
        before, records = _stored(data_dir), data_dir / AUTO_ORIGINAL_DIR
        name = adopted_name(NAME, job_id)
        records.symlink_to(outside, target_is_directory=True)
        linked = page.adopt(job_id)
        assert linked.status_code == 400 and "是連結" in linked.json()["error"] and not list(outside.iterdir()), linked.text
        records.unlink()
        records.write_text("這裡該是資料夾", encoding="utf-8")
        assert page.adopt(job_id).status_code == 409
        records.unlink()
        assert _stored(data_dir) == before
        for where in (f"schemes/{name}", "-base-", f"designs/{name}", f"places/{name}", f"{AUTO_ORIGINAL_DIR}/{name}"):
            with _stuck_at(where, PermissionError(errno.EACCES, "Permission denied", f"/srv/{where}")):
                answer = page.adopt(job_id)
            assert answer.status_code == 409 and "沒有寫入權限" in answer.json()["error"] and "/srv" not in answer.text, (where, answer.text)
            assert _stored(data_dir) == before, where
        with _stuck_at(f"{AUTO_ORIGINAL_DIR}/{name}", SystemExit("考卷：行程停在最後一份之前")), pytest.raises(SystemExit):
            _direct_follow(page.jobs).adopt(job_id)
        assert set(_stored(data_dir)) > set(before)  # 前提：真的停在一半，前面幾份已經換上了
        restore_unfinished_swaps(data_dir)
        assert _stored(data_dir) == before
        adopted = page.adopt(job_id)
        assert adopted.status_code == 200, adopted.text
        new = set(_stored(data_dir)) - set(before)
        assert {f"schemes/{name}.json", f"designs/{name}.json", f"{AUTO_ORIGINAL_DIR}/{name}.json"} <= new and len(_rooms(data_dir)) == 1
        # 採用紀錄沒寫成、幾份檔都在，紀錄的資料夾又被換成連結：再按一次也不照外面那一份接著算
        (data_dir / "gradient" / job_id / ADOPTED_FILE).unlink()
        records.rename(outside / "moved")
        records.symlink_to(outside / "moved", target_is_directory=True)
        again = page.adopt(job_id)
        assert again.status_code == 400 and "是連結" in again.json()["error"] and page.detail(job_id)["adopted"] is None, again.text


# ---- 「結果頁會把哪些區當成沒動」 ----

def _warned(jobs: GradientJobs) -> object:
    return gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters())["baseline_warning"]


@pytest.mark.parametrize("source_was", ["bare", "lined"])
def test_the_warning_is_the_same_before_during_and_after_until_an_original_is_named(tmp_path: Path, source_was: str) -> None:
    """固定區整塊換過、又沒指原方案：預覽、明細講同一句；放進 04 自動指好就不講，指的那一格被清掉又照講，人替它指了就停。
    來源本來就貼著一層（#2260）也一樣：放進 04 之前，開跑快照不先填一個還沒存的名字，也不先長出那一份方案。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    if source_was == "lined":
        _lined_source(data_dir)
    entry = next(item for item in library.builtin_entries() if isinstance(item, library.FixedEntry))
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=entry.surface_material().model_dump(mode="json"))
    jobs = _direct_jobs(data_dir, launcher)
    warning = str(_warned(jobs))
    assert warning.startswith("設計設定沒有指原方案") and f"「{entry.label}」" in warning and "r0_c1" in warning
    job_id = _direct_press(jobs)
    assert json.loads((jobs.root / job_id / "design.json").read_bytes())["original_scheme_id"] is None
    assert _direct_follow(jobs).detail(job_id)["baseline_warning"] == warning
    _direct_recalculated(jobs, launcher, job_id)
    follow = _direct_follow(jobs)
    assert follow.detail(job_id)["baseline_warning"] == warning and not _rooms(data_dir)
    name = str(cast(Record, follow.adopt(job_id)["adopted"])["scheme_id"])
    assert follow.detail(job_id)["baseline_warning"] is None
    _direct_forget_original(data_dir, name)
    assert follow.detail(job_id)["baseline_warning"] == warning
    design = read_design(data_dir, name)
    assert design is not None
    (data_dir / "schemes" / "room-original.json").write_text(_scheme().model_copy(update={"scheme_id": "room-original"}).model_dump_json(), encoding="utf-8")
    write_design(data_dir, design.model_copy(update={"original_scheme_id": "room-original"}), _saved(data_dir, name))
    assert follow.detail(job_id)["baseline_warning"] is None


def test_a_zone_the_search_swapped_for_a_finished_product_is_named_after_adopting(tmp_path: Path) -> None:
    """搜尋把一區整塊換成指定成品：開跑時的方案沒有，照存成的那一份點名。"""
    follow, job_id = _done(tmp_path)
    entry = next(item for item in library.builtin_entries() if isinstance(item, library.FixedEntry))
    folder = _folder(follow, job_id)
    _direct_answer_zone(folder, "x0", "r0_c0", material=entry.surface_material().model_dump(mode="json"))
    assert follow.detail(job_id)["baseline_warning"] is None
    name = str(cast(Record, follow.adopt(job_id)["adopted"])["scheme_id"])
    _direct_forget_original(follow.gradient.data_dir, name)
    warning = str(follow.detail(job_id)["baseline_warning"])
    assert "r0_c0" in warning and f"「{entry.label}」" in warning


@pytest.mark.parametrize("broken", [False, True])
def test_before_adopting_the_warning_compares_with_the_library_of_that_run(tmp_path: Path, broken: bool) -> None:
    """開跑之後同代號的材料改了阻抗又改了名：照那一場的材料庫比、印當時的名字，不會默默不講；快照讀不進來才退回現在的。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=_fixed().surface_material().model_dump(mode="json"))
    user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    jobs = _direct_jobs(data_dir, launcher)
    job_id = _direct_press(jobs)
    _direct_folder(data_dir, job_id)
    changed = cast(library.FixedEntry, _ENTRY.validate_python(_fixed().model_dump(mode="json") | {"label": "後來改過的板", "material": _constant(6000.0)}))
    if broken:
        (jobs.root / job_id / USER_LIBRARY_NAME).write_text("{壞掉的 JSON", encoding="utf-8")
    else:
        user_library_path(data_dir).write_text(library.dump_user_library((changed,)), encoding="utf-8")
    warning = str(_direct_follow(jobs).detail(job_id)["baseline_warning"])
    assert f"「{_fixed().label}」" in warning and "r0_c1" in warning and "後來改過的板" not in warning and _fixed().id == FIXED
