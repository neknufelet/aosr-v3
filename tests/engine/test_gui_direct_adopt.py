"""把搜尋的結果放進 04（直解，#1108、#1742、#2208、#2216）：只存核過的那一份、只開一筆、不蓋別人存的，結果頁的原牆是開跑那一刻的房間。

搜尋與完整重算由假的服務層當作做完；存方案、設計設定、開一般計算、結果頁的分區附表都是產品自己做的，一般計算的執行程式什麼都不做。
"""
from __future__ import annotations

import base64
import hashlib
import json
import tempfile
from datetime import date
from pathlib import Path
from typing import cast

import httpx
import pytest
from pydantic import BaseModel

from aosr.config.frequency_axis import GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ, LowFrequencyAxis
from aosr.geometry.shoebox import Point
from aosr.gradient import folder_files
from aosr.gui import gradient_direct, gradient_follow
from aosr.gui.gradient_carry import ADOPTED_FILE
from aosr.gui.gradient_follow import ADOPTED_FROM, GradientFollow, adopted_name
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.gui.zone_design import SAVING_DIR, UNFINISHED_WORDS, read_design, write_design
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
from tests.engine._direct_gui_cases import (
    RUNS, DirectPage, _current_program, _direct_answer_zone, _direct_data, _direct_exported, _direct_folder, _direct_follow, _direct_forget_original,
    _direct_jobs, _direct_press, _direct_recalculated, _direct_serve, _direct_zone,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, Record, _scheme
from tests.engine._library_entry_cases import _ENTRY, FIXED, _fixed
from tests.engine._reflection_fixtures import _band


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
    """設計設定本來就指了原方案：照帶過去，不改成開跑那一份。"""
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


def test_a_source_that_was_lined_itself_is_not_taken_for_the_original_walls(tmp_path: Path) -> None:
    """沒指原方案、來源自己那一區就貼著：採用時不把來源指成原方案（它那一區是舊的貼層，不是原牆），結果頁拿貼層背後那面牆比，
    也不說來源改過；來源開跑之後真的改過，才照舊指回開跑那一刻的房間。"""
    data_dir = _direct_data(tmp_path)
    source = data_dir / "schemes" / f"{NAME}.json"
    wall = _cell(json.loads(source.read_bytes()), "r0_c0")["material"]
    _direct_zone(source, "x0", "r0_c0", material=_lined(wall, 16000.0), scattering=LINING)
    design = read_design(data_dir, NAME)
    assert design is not None
    cell = design.zones["x0"]["r0_c0"].model_copy(update={"mounted_wall_scattering": MaterialScattering.model_validate(OWN)})
    write_design(data_dir, design.model_copy(update={"zones": {**design.zones, "x0": {**design.zones["x0"], "r0_c0": cell}}}),
                 Scheme.model_validate_json(source.read_bytes()))
    with _direct_serve(data_dir) as page:
        for edited in (False, True):
            job_id = page.opened()
            folder = _direct_recalculated(page.jobs, page.launcher, job_id)
            _direct_answer_zone(folder, "x0", "r0_c0", material=_lined(wall, 9000.0), scattering=LINING)
            if edited:
                _direct_zone(source, "x0", "r1_c0", material=_constant(8888.0))
            adopted = page.adopt(job_id).json()["adopted"]
            saved, carried = _saved(data_dir, adopted["scheme_id"]), read_design(data_dir, adopted["scheme_id"])
            assert carried is not None and carried.original_scheme_id == (NAME if edited else None)
            assert carried.zones["x0"]["r0_c0"].mounted_wall_scattering == MaterialScattering.model_validate(OWN)
            shown = _zones(page, adopted["run_id"], saved)
            assert ("開算之後改過" in _notes(shown)) is edited
            row, = (row for row in cast(list[Record], shown["rows"]) if row["zone"] == "r0_c0" and row["changed"])
            assert "1,646" in str(row["baseline_detail"])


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


# ---- 「結果頁會把哪些區當成沒動」 ----

def _warned(jobs: GradientJobs) -> object:
    return gradient_direct.preview(jobs, NAME, gradient_direct.PlanParameters())["baseline_warning"]


def test_the_warning_is_the_same_before_during_and_after_until_an_original_is_named(tmp_path: Path) -> None:
    """固定區整塊換過、又沒指原方案：預覽、明細講同一句；放進 04 自動指好就不講，指的那一格被清掉又照講，人替它指了就停。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    entry = next(item for item in library.builtin_entries() if isinstance(item, library.FixedEntry))
    _direct_zone(data_dir / "schemes" / f"{NAME}.json", "x0", "r0_c1", material=entry.surface_material().model_dump(mode="json"))
    jobs = _direct_jobs(data_dir, launcher)
    warning = str(_warned(jobs))
    assert warning.startswith("設計設定沒有指原方案") and f"「{entry.label}」" in warning and "r0_c1" in warning
    job_id = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job_id)
    follow = _direct_follow(jobs)
    assert follow.detail(job_id)["baseline_warning"] == warning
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
