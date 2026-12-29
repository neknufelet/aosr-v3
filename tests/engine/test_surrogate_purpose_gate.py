"""#1628：替身准用閘門帶用途、收據綁這個用途整節的設定、網頁替身格子分用途、六類順序只有一份。

閘門與收據都走產品原碼（``run.gated_surrogate``、``save_validation_receipt``、登記簿真的兩個用途）；替身是一階的合成小模型，
留出分數直接給「算得出、誤差 0」：這一支考的是收據認不認用途與設定，不是替身準不準。設定改動一律改記憶體裡的登記簿，不碰正式檔。
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from aosr.config import quality_targets
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, QualityTargets, load_quality_targets
from aosr.gradient import endpoint_six, holdout_score, run, surrogate_build
from aosr.gradient.surrogate_coverage import _bind_training
from aosr.gradient.surrogate_scoring_change import receipt_scoring_problems
from aosr.gui.gradient_jobs import NeedsSurrogate
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX, SurrogateBuilds
from aosr.gui.surrogate_slots import slot_dir, slot_key
from aosr.physics import fem_reduced_check
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_check import PRESSURE_SCORE_CATEGORIES, HoldoutScore, ValidationReport, points_hex
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated, ScoreBasis, receipt_path, save_validation_receipt
from aosr.physics.fem_reduced_store import computation_digest, matrices_digest, save_reduced
from aosr.reporting.scheme import Scheme
from tests.engine._material_gradient_zones_case import scheme as build_scheme
from tests.engine.test_endpoint_input_guards import _model
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _finish, _jobs, _place_surrogate, _scheme_document
from tests.engine.test_surrogate_original_walls import _trained

HOME = "dedicated_two_channel_listening_room"
CONTROL_ROOM = "professional_control_room_rfz"
SOURCE = Path(run.__file__).resolve().parents[1]
COMPUTED = HoldoutScore("算得出", 0.0, (), (), None, None)
Built = tuple[Path, Scheme, ReducedModel]


@functools.cache
def receipt_text(purpose: str) -> str:
    """假替身的收據：只有網頁會讀的那一節（評分依據），照這個用途現在的設定寫；其餘由真閘門的考卷管。"""
    basis = holdout_score.score_basis(purpose)
    return json.dumps({"format_version": 5, "score": {"basis": {
        "purpose": basis.purpose, "objective_fingerprint": basis.objective_fingerprint, "formula_digest": basis.formula_digest,
        "category_weights": [{"hex": value.hex(), "decimal": value} for value in basis.category_weights]}}})


# ---- 准用閘門 ----

def _synthetic(purpose: str, base: Scheme | None = None) -> tuple[Scheme, ReducedModel, ValidationReport]:
    """一階合成替身與一份對得上它、誤差全零的留出報告。"""
    scheme = (build_scheme() if base is None else base).model_copy(update={"purpose": purpose})
    model = dataclasses.replace(_model(scheme), training_group_digests=("a" * 64,))
    pressure = np.ones((1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names)), dtype=np.complex128)
    speaker = next(iter(scheme.speakers.values()))
    report = ValidationReport(
        frequency_db_by_seat=dict.fromkeys(model.receiver_names, 0.0), band_db_by_seat=dict.fromkeys(model.receiver_names, 0.0),
        partial_band_db_by_seat={}, bands=(), holdout_group_digests=("b" * 64,), full_solves=len(model.frequencies_hz),
        full_pressure=pressure, reduced_pressure=pressure.copy(), model_digest=matrices_digest(model.matrices),
        computation_digest=computation_digest(model), source_points=points_hex(scheme.speakers),
        receiver_points=points_hex({point.receiver_id: dataclasses.replace(
            speaker, x=point.position_m[0], y=point.position_m[1], z=point.position_m[2]) for point in scheme.receiver_set.points}))
    return scheme, model, report


def _built(folder: Path, purpose: str, base: Scheme | None = None, *, scored: bool = True) -> Built:
    """照 ``purpose`` 現在的設定驗過、寫好第 5 版收據的替身；``scored=False`` 寫分數尺之前的第 2 版（不記用途）。"""
    scheme, model, report = _synthetic(purpose, base)
    path = folder / "surrogate.npz"
    save_reduced(model, path)
    save_validation_receipt(path, report, rulers=run.holdout_rulers(purpose), seconds=1.0,
                            score_records=(COMPUTED,) if scored else None)
    return path, scheme, model


def _gate(built: Built, purpose: str) -> ReducedModel:
    path, scheme, model = built
    return run.gated_surrogate(path, mesh_hash=model.mesh_hash, physics_identity=model.physics_identity,
                               points=run.scheme_points_hex(scheme), purpose=purpose)


@pytest.mark.parametrize(("built_for", "asked"), [(HOME, CONTROL_ROOM), (CONTROL_ROOM, HOME)],
                         ids=["home-to-control", "control-to-home"])
def test_the_gate_refuses_a_surrogate_validated_for_the_other_purpose(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built_for: str, asked: str) -> None:
    """真的兩個用途互送：同一用途收、另一個用途拒，訊息講是用途。兩個用途的六類權重相同，只靠比權重擋不住。"""
    built = _built(tmp_path, built_for)
    assert _gate(built, built_for).mesh_hash == built[2].mesh_hash
    with pytest.raises(ReducedModelNotValidated, match="用途"):
        _gate(built, asked)
    # 控制組：閘門讀尺時不帶用途（#1628 怕的那個改壞），同一份收據就會放行——上面的拒收確實只靠帶用途。
    real = run.holdout_rulers
    monkeypatch.setattr(run, "holdout_rulers", lambda purpose=None: real())
    assert _gate(built, asked).mesh_hash == built[2].mesh_hash


def test_the_gate_refuses_when_the_category_weights_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一個用途換一組六類權重：舊收據的分數誤差是用舊權重加的，不算數；講權重改過，不講成用途換了。"""
    built = _built(tmp_path, HOME)
    real = holdout_score.score_basis

    def reweighted(purpose: str) -> ScoreBasis:
        basis = real(purpose)
        return dataclasses.replace(basis, category_weights=(*basis.category_weights[:-1], 2.0 * basis.category_weights[-1]))

    monkeypatch.setattr(holdout_score, "score_basis", reweighted)
    with pytest.raises(ReducedModelNotValidated, match="用途") as caught:
        _gate(built, HOME)
    assert "六類權重改過" in str(caught.value) and "方案的用途換了" not in str(caught.value)


def _changed(section: QualityPurpose, key: str) -> QualityPurpose:
    """只改一格的值（數字加 0.5、一串數字每個加 0.5），其餘逐字不動。"""
    old = getattr(section.entry(key), "value")
    new = tuple(item + 0.5 for item in old) if isinstance(old, tuple) else old + 0.5
    return section.model_copy(update={table: tuple(
        row.model_copy(update={"value": new}) if row.key == key else row for row in getattr(section, table))
        for table in ("setting", "target", "qualification")})


def _use_registry(monkeypatch: pytest.MonkeyPatch, part: str, purpose: str, key: str) -> None:
    """這一題之後讀到的登記簿：``purpose`` 那一節（``part`` 是用途區段或第一階段區段）的 ``key`` 改掉。"""
    registry = load_quality_targets(config_path("quality_targets.toml"))
    sections = tuple(_changed(item, key) if item.name == purpose else item for item in getattr(registry, part))
    assert sections != getattr(registry, part)
    changed = registry.model_copy(update={part: sections})

    def load(path: Path) -> QualityTargets:
        return changed

    monkeypatch.setattr(quality_targets, "load_quality_targets", load)


@pytest.mark.parametrize(("part", "key"), [
    ("purposes", "reflections_and_echo.zone_threshold_db.front"),
    ("stage_one_sections", "stage_one_low_frequency.own_line_ripple_rms_db"),
    ("stage_one_sections", "low_frequency_three_axis.trim_per_end"),
    ("purposes", "reverberation.target_t20_nominal_s_by_band"),
    ("purposes", "ranking.eligibility.min_valid_bands"),
    ("purposes", "low_frequency_decay.reference_anchor_t60_s"),
], ids=["early-reflection", "low-frequency", "three-axis", "reverberation", "reverberation-eligibility", "low-frequency-decay"])
def test_an_old_receipt_is_refused_after_any_setting_of_its_purpose_changed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str, key: str) -> None:
    """同一用途、同一組六類權重，只改一格目標設定：舊收據要拒。"""
    built = _built(tmp_path, HOME)
    _use_registry(monkeypatch, part, HOME, key)
    with pytest.raises(ReducedModelNotValidated, match="設定") as caught:
        _gate(built, HOME)
    assert "這個用途的評分設定改過" in str(caught.value) and "六類權重改過" not in str(caught.value)


@pytest.mark.parametrize(("part", "purpose", "key"), [
    ("purposes", CONTROL_ROOM, "reflections_and_echo.zone_threshold_db.front"),
    ("stage_one_sections", CONTROL_ROOM, "low_frequency_three_axis.trim_per_end"),
], ids=["other-purpose", "other-purpose-three-axis"])
def test_settings_the_surrogate_score_never_reads_do_not_void_the_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str, purpose: str, key: str) -> None:
    """控制組：別的用途的設定（六類與三項低頻尺）改了，這一份收據照收，不白白重算替身。"""
    built = _built(tmp_path, HOME)
    _use_registry(monkeypatch, part, purpose, key)
    assert _gate(built, HOME).mesh_hash == built[2].mesh_hash


def test_a_receipt_from_before_the_whole_purpose_was_bound_is_refused(tmp_path: Path) -> None:
    """#1841 那一版收據記的是搜尋目標指紋（沒綁整節設定）：不能當成已經綁好，要重驗。"""
    built = _built(tmp_path, HOME)
    receipt = receipt_path(built[0])
    document = json.loads(receipt.read_text(encoding="utf-8"))
    document["score"]["basis"]["objective_fingerprint"] = run.search_objective_settings(HOME).fingerprint
    receipt.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="或收據是舊的記法"):
        _gate(built, HOME)


def test_other_refusals_are_not_blamed_on_the_purpose(tmp_path: Path) -> None:
    """控制組：評分依據沒變、只是網格不同，照舊講網格，不推給用途。"""
    path, scheme, model = _built(tmp_path, HOME)
    with pytest.raises(ReducedModelNotValidated) as caught:
        run.gated_surrogate(path, mesh_hash="f" * 64, physics_identity=model.physics_identity,
                            points=run.scheme_points_hex(scheme), purpose=HOME)
    assert "用途" not in str(caught.value) and type(caught.value) is ReducedModelNotValidated


# ---- 建替身 ----

@pytest.mark.parametrize("matches", [False, True], ids=["different", "same"])
def test_building_refuses_to_record_weights_the_score_was_not_computed_with(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matches: bool) -> None:
    """評分常數的六類權重跟收據要記的不同：建替身直接拒、講明是用途的權重，一份收據都不留；相同時照寫（控制組）。"""
    scheme, model, report = _synthetic(HOME)
    path = tmp_path / "surrogate.npz"
    save_reduced(model, path)
    recorded = holdout_score.score_basis(HOME).category_weights
    used = recorded if matches else tuple(reversed(recorded))
    assert matches == (used == recorded)
    monkeypatch.setattr(fem_reduced_check, "validate_reduced", lambda *args, **kwargs: report)
    monkeypatch.setattr(endpoint_six, "scoring_context",
                        lambda *args, **kwargs: SimpleNamespace(constants=SimpleNamespace(category_weights=used)))
    monkeypatch.setattr(holdout_score, "holdout_set_score_records", lambda *args: (COMPUTED,))
    job = cast(surrogate_build._Run, SimpleNamespace(
        scheme=scheme, workers=1, dense_threads=1, device="cpu", progress=SimpleNamespace(validation=lambda *args: None)))
    prepared = cast(surrogate_build._Prepared, SimpleNamespace(operators=None, holdout=[{}], sets=None, holdout_sets=()))
    if matches:
        assert surrogate_build._validate(job, prepared, model, path, config_path("capabilities.toml"))[3] is True
        assert receipt_path(path).is_file()
        return
    with pytest.raises(ValueError, match="六類權重跟收據要記的.*用途"):
        surrogate_build._validate(job, prepared, model, path, config_path("capabilities.toml"))
    assert not receipt_path(path).exists()


# ---- 網頁 ----

def _with_purpose(purpose: str) -> Scheme:
    return _axis_scheme().model_copy(update={"purpose": purpose})


def test_the_slot_follows_the_purpose_and_home_slots_keep_their_name() -> None:
    """用途不同就是不同格；家用那一格的名字跟 #1628 之前逐字相同，已經放好的替身不會忽然找不到。"""
    document = _scheme_document("zoned")
    home, control = (slot_key(Scheme.model_validate(document | {"purpose": purpose})) for purpose in (HOME, CONTROL_ROOM))
    assert home == "71b2ec24f8acf3750c90ccf5d67ebedeb46fe5ebe10d759c9db97d5d0886cfbe"
    assert control != home


@pytest.mark.parametrize(("built_for", "asked"), [(HOME, CONTROL_ROOM), (CONTROL_ROOM, HOME)],
                         ids=["home-to-control", "control-to-home"])
def test_switching_the_purpose_says_rebuild_before_starting(tmp_path: Path, built_for: str, asked: str) -> None:
    """換用途後不必先開跑去撞閘門：預覽就講要重建、講是用途換了；按開始就替新用途建，不蓋掉原來那一份。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    kept = _place_surrogate(data_dir, _with_purpose(built_for))
    scheme_path = data_dir / "schemes" / f"{NAME}.json"
    jobs = _jobs(data_dir, launcher)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=10.0)
    try:
        scheme_path.write_text(_with_purpose(built_for).model_dump_json(), encoding="utf-8")
        assert "用途" not in str(cast(Record, prepare.preview(NAME, GradientRequest())["surrogate"])["message"])
        scheme_path.write_text(_with_purpose(asked).model_dump_json(), encoding="utf-8")
        surrogate = cast(Record, prepare.preview(NAME, GradientRequest())["surrogate"])
        assert surrogate["found"] is False and surrogate.get("needs_rebuild") is True
        message = str(surrogate["message"])
        assert "用途" in message and "重建" in message and asked not in message and built_for not in message
        started = prepare.start(NAME, GradientRequest())
        assert started["preparing"] is True and len(launcher.launched) == 1
        unit, argv, _, _ = launcher.launched[0]
        assert unit.startswith(BUILD_UNIT_PREFIX) and "--replace" not in argv
        assert argv[argv.index("--slot") + 1] == str(slot_dir(data_dir, _with_purpose(asked)))
        assert kept.is_file()
    finally:
        prepare.close()


def test_a_slot_that_was_never_built_is_not_called_a_purpose_change(tmp_path: Path) -> None:
    """控制組：哪個用途都沒建過，照舊講「要先建替身」，不說是用途換了。"""
    data_dir = _data(tmp_path, surrogate=False)
    (data_dir / "schemes" / f"{NAME}.json").write_text(_with_purpose(CONTROL_ROOM).model_dump_json(), encoding="utf-8")
    surrogate = cast(Record, _jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest())["surrogate"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert surrogate["message"] == "要先建替身" and "needs_rebuild" not in surrogate


def _refused_state(tmp_path: Path, line: str) -> Record:
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    (data_dir / "gradient" / str(view["job_id"]) / "steps" / "0.log").write_text(line + "\n", encoding="utf-8")
    _finish(data_dir, launcher, view, 1)
    return jobs.get(str(view["job_id"]))


@pytest.mark.parametrize("change", ["purpose", "setting"])
def test_a_job_refused_for_its_scoring_says_so_in_plain_words(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """閘門真的拒收的那一句照命令列的寫法進紀錄：畫面照舊是「替身核不過、要重建」，而且講得出是用途還是設定。"""
    built = _built(tmp_path, HOME)
    with monkeypatch.context() as patch, pytest.raises(ReducedModelNotValidated) as caught:
        if change == "setting":
            _use_registry(patch, "purposes", HOME, "reflections_and_echo.zone_threshold_db.front")
        _gate(built, CONTROL_ROOM if change == "purpose" else HOME)
    view = _refused_state(tmp_path, f"梯度搜尋開始失敗：{type(caught.value).__name__}：{caught.value}")
    text = str(view["state_text"])
    assert view["state"] == "surrogate_refused"
    assert "替身核不過" in text and "重建" in text and HOME not in text and CONTROL_ROOM not in text
    assert ("方案的用途換了" if change == "purpose" else "這個用途的評分設定改過") in text
    assert change == "purpose" or "方案的用途換了" not in text


def test_the_general_refusal_words_mention_the_purpose(tmp_path: Path) -> None:
    """講不出是哪一種時，那句通用的話也要把用途與評分設定列進可能的原因。"""
    view = _refused_state(tmp_path, "梯度搜尋開始失敗：ReducedModelNotValidated：替身讀不進來或對不上，拒用：物理身分不同")
    assert view["state"] == "surrogate_refused"
    assert "用途" in str(view["state_text"]) and "評分設定" in str(view["state_text"])


# ---- 網頁先讀收據：跟閘門同一個答案（#1992 第 1 輪返工） ----

def _install(data_dir: Path, slot_purpose: str, purpose: str, *, scored: bool = True) -> Built:
    """把照 ``purpose`` 驗過的真替身（模型、說明檔、收據、綁好的訓練說明）放進 ``slot_purpose`` 那一格。"""
    folder = slot_dir(data_dir, _with_purpose(slot_purpose))
    folder.mkdir(parents=True)
    built = _built(folder, purpose, _axis_scheme(), scored=scored)
    _trained(folder, _with_purpose(purpose))
    _bind_training(folder, built[0])
    return built


def _edit_receipt(built: Built, **basis: object) -> None:
    """只改收據「評分依據」那一節的幾格，其餘逐字不動。"""
    receipt = receipt_path(built[0])
    document = json.loads(receipt.read_text(encoding="utf-8"))
    document["score"]["basis"].update(basis)
    receipt.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _as_main_wrote_it(built: Built, purpose: str) -> None:
    """改成 #1628 之前主線寫的樣子：設定那一格只記搜尋目標指紋、評分程式摘要是當時的。"""
    _edit_receipt(built, objective_fingerprint=run.search_objective_settings(purpose).fingerprint,
                  formula_digest="holdout-score-v2:" + "0" * 64)


def _accepted(built: Built, purpose: str) -> bool:
    try:
        _gate(built, purpose)
    except ReducedModelNotValidated:
        return False
    return True


@contextmanager
def _page(data_dir: Path, launcher: FakeLauncher) -> Iterator[tuple[GradientPrepare, Callable[[str], Record]]]:
    """網頁那一層，與「方案改成這個用途之後，預覽怎麼講替身」。"""
    jobs = _jobs(data_dir, launcher)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=10.0)

    def preview(purpose: str) -> Record:
        (data_dir / "schemes" / f"{NAME}.json").write_text(_with_purpose(purpose).model_dump_json(), encoding="utf-8")
        return cast(Record, prepare.preview(NAME, GradientRequest())["surrogate"])

    try:
        yield prepare, preview
    finally:
        prepare.close()


def _must_rebuild(surrogate: Record) -> str:
    """預覽說這份替身不能用、要重建；回那一句（不露用途代號）。"""
    assert surrogate["found"] is False and surrogate.get("needs_rebuild") is True, surrogate
    message = str(surrogate["message"])
    assert "重建" in message and HOME not in message and CONTROL_ROOM not in message, message
    return message


def _starts_a_build(prepare: GradientPrepare, launcher: FakeLauncher, *, replace: bool) -> None:
    """按開始是先建替身，不是拿不能用的替身開跑搜尋；直接叫開跑那一層也一樣拒。"""
    with pytest.raises(NeedsSurrogate, match="重建"):
        prepare.jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched == []
    assert prepare.start(NAME, GradientRequest())["preparing"] is True
    (unit, argv, _, _), = launcher.launched
    assert unit.startswith(BUILD_UNIT_PREFIX) and ("--replace" in argv) is replace


@pytest.mark.parametrize("asked", [HOME, CONTROL_ROOM], ids=["to-home", "to-control"])
def test_a_control_room_surrogate_in_the_old_shared_slot_is_read_not_guessed(tmp_path: Path, asked: str) -> None:
    """升級前兩個用途共用現在家用那一格：裡面是控制室的收據。切家用要講用途換了、不准直接開跑；切控制室是同一個用途的
    舊替身，要重建但不能說成「別的用途」。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = _install(data_dir, HOME, CONTROL_ROOM)
    assert _accepted(built, CONTROL_ROOM)
    _as_main_wrote_it(built, CONTROL_ROOM)
    assert not _accepted(built, HOME) and not _accepted(built, CONTROL_ROOM)
    with _page(data_dir, launcher) as (prepare, preview):
        message = _must_rebuild(preview(asked))
        if asked == HOME:
            assert "方案的用途換了" in message
        else:
            assert "舊" in message and "別的用途" not in message and "用途換了" not in message
        _starts_a_build(prepare, launcher, replace=asked == HOME)


@pytest.mark.parametrize(("change", "reason"), [
    ("objective_fingerprint", "這個用途的評分設定改過，或收據是舊的記法"),
    ("category_weights", "六類權重改過"),
    ("formula_digest", "評分程式更新過"),
])
@pytest.mark.parametrize("expired", [HOME, CONTROL_ROOM], ids=["home", "control"])
def test_an_expired_receipt_is_caught_in_the_preview_and_the_other_slot_still_works(
        tmp_path: Path, expired: str, change: str, reason: str) -> None:
    """兩個用途各有一格、三件都在，其中一張收據過期：那一格預覽就講原因、按開始先重建；另一格照用。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = {purpose: _install(data_dir, purpose, purpose) for purpose in (HOME, CONTROL_ROOM)}
    valid = CONTROL_ROOM if expired == HOME else HOME
    old: dict[str, object] = {
        "objective_fingerprint": run.search_objective_settings(expired).fingerprint,
        "category_weights": [{"hex": value.hex(), "decimal": value}
                             for value in reversed(holdout_score.score_basis(expired).category_weights)],
        "formula_digest": "holdout-score-v2:" + "0" * 64}
    _edit_receipt(built[expired], **{change: old[change]})
    assert _accepted(built[valid], valid) and not _accepted(built[expired], expired)
    with _page(data_dir, launcher) as (prepare, preview):
        assert preview(valid)["found"] is True
        message = _must_rebuild(preview(expired))
        assert reason in message and "用途換了" not in message and "別的用途" not in message
        _starts_a_build(prepare, launcher, replace=True)


def test_two_valid_slots_both_stay_usable_when_switching_back_and_forth(tmp_path: Path) -> None:
    """控制組：兩格都有效，來回切換都可以直接開搜尋，不叫人重建。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = {purpose: _install(data_dir, purpose, purpose) for purpose in (HOME, CONTROL_ROOM)}
    with _page(data_dir, launcher) as (prepare, preview):
        for purpose in (HOME, CONTROL_ROOM, HOME):
            surrogate = preview(purpose)
            assert surrogate["found"] is True and surrogate["message"] is None and "needs_rebuild" not in surrogate
            assert _accepted(built[purpose], purpose)
        assert prepare.start(NAME, GradientRequest())["state"] == "checking"


@pytest.mark.parametrize(("built_for", "asked"), [(HOME, CONTROL_ROOM), (CONTROL_ROOM, HOME)],
                         ids=["home-to-control", "control-to-home"])
def test_only_the_other_purposes_valid_slot_says_the_purpose_changed(tmp_path: Path, built_for: str, asked: str) -> None:
    """只有另一個用途那一格有真的、有效的替身：講照別的用途驗的、要重建，原來那一份不動。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = _install(data_dir, built_for, built_for)
    with _page(data_dir, launcher) as (prepare, preview):
        assert preview(built_for)["found"] is True
        assert "照別的用途驗的，方案的用途換了" in _must_rebuild(preview(asked))
        _starts_a_build(prepare, launcher, replace=False)
    assert _accepted(built, built_for)


BROKEN: dict[str, Callable[[Record], object]] = {
    "not-json": lambda document: None,
    "not-a-record": lambda document: [],
    "unknown-version": lambda document: document | {"format_version": 99},
    "no-score": lambda document: {key: value for key, value in document.items() if key != "score"},
    "no-purpose": lambda document: document | {"score": cast(Record, document["score"]) | {"basis": {}}},
}


@pytest.mark.parametrize("slot_purpose", [HOME, CONTROL_ROOM], ids=["own-slot", "other-slot"])
@pytest.mark.parametrize("broken", sorted(BROKEN))
def test_an_unreadable_receipt_is_never_called_usable(tmp_path: Path, broken: str, slot_purpose: str) -> None:
    """收據壞掉或格式不符：預覽照實講讀不出來、要重建，不當成可以用，也不猜它是哪個用途的。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = _install(data_dir, slot_purpose, slot_purpose)
    receipt = receipt_path(built[0])
    content = BROKEN[broken](json.loads(receipt.read_text(encoding="utf-8")))
    receipt.write_text("{壞掉" if content is None else json.dumps(content), encoding="utf-8")
    assert not _accepted(built, slot_purpose)
    with _page(data_dir, launcher) as (prepare, preview):
        message = _must_rebuild(preview(HOME))
        assert "驗證收據讀不出來" in message and "用途" not in message
        _starts_a_build(prepare, launcher, replace=slot_purpose == HOME)


def test_receipts_from_before_the_score_ruler_are_not_judged_by_purpose(tmp_path: Path) -> None:
    """控制組：分數尺之前的第 2 版收據不記用途，閘門照收，預覽也不因此擋。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = _install(data_dir, HOME, HOME, scored=False)
    assert json.loads(receipt_path(built[0]).read_text(encoding="utf-8"))["format_version"] == 2 and _accepted(built, HOME)
    with _page(data_dir, launcher) as (_, preview):
        assert preview(HOME)["found"] is True
        # 控制室自己那一格還沒有；那一份沒記用途，只講是舊的，不猜成「別的用途」。
        message = _must_rebuild(preview(CONTROL_ROOM))
        assert "舊" in message and "別的用途" not in message


def test_the_precheck_notices_a_registry_edited_while_the_page_is_running(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """預覽沿用上一次算的評分依據（省半秒），登記簿檔在網頁開著時改了要馬上看得到；改回去就又能用。"""
    built = _built(tmp_path, HOME)
    original = config_path("quality_targets.toml").read_text(encoding="utf-8")
    registry = tmp_path / "quality_targets.toml"
    registry.write_text(original, encoding="utf-8")
    monkeypatch.setattr("aosr.config.paths.config_path", lambda name: registry if name == registry.name else config_path(name))
    assert receipt_scoring_problems(built[0], HOME) == () == receipt_scoring_problems(built[0], HOME)
    head, tail = original.split('key = "reflections_and_echo.window_upper_ms"\nvalue = 20.0', 1)
    registry.write_text(f'{head}key = "reflections_and_echo.window_upper_ms"\nvalue = 21.0{tail}', encoding="utf-8")
    assert receipt_scoring_problems(built[0], HOME) == ("這個用途的評分設定改過，或收據是舊的記法",)
    registry.write_text(original, encoding="utf-8")
    assert receipt_scoring_problems(built[0], HOME) == ()


def test_a_purpose_missing_from_the_registry_does_not_break_the_preview(tmp_path: Path) -> None:
    """控制組：登記簿沒有這個用途時沒有東西可比，預覽照舊回得來（開跑由命令列照實拒），不變成伺服器錯誤。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    built = _install(data_dir, "home_theater", HOME)
    _edit_receipt(built, purpose="home_theater")
    with _page(data_dir, launcher) as (_, preview):
        assert preview("home_theater")["found"] is True


# ---- 拒收說明不採信收據裡的文字 ----

FORGED = "六類權重改過；評分程式更新過"


@pytest.mark.parametrize("purpose", [
    FORGED,
    f"x\n梯度搜尋開始失敗：SurrogateScoringChanged：替身驗證時的用途或評分設定跟這次不同（{FORGED}），要重建替身",
    "x\n梯度搜尋開始失敗：SurrogateNotTrainedOn：沒訓練過",
], ids=["reason-words", "forged-line", "forged-kind"])
def test_words_inside_the_receipt_are_not_taken_for_reasons(tmp_path: Path, purpose: str) -> None:
    """閘門原句會照抄收據寫的用途：裡面塞了原因的字、甚至換行偽造一整行，畫面也只報真的換了的那一樣。"""
    built = _built(tmp_path, HOME)
    _edit_receipt(built, purpose=purpose)
    with pytest.raises(ReducedModelNotValidated) as caught:
        _gate(built, HOME)
    view = _refused_state(tmp_path, f"梯度搜尋開始失敗：{type(caught.value).__name__}：{caught.value}")
    assert view["state"] == "surrogate_refused"
    text = str(view["state_text"])
    assert "方案的用途換了" in text
    assert "六類權重改過" not in text and "評分程式更新過" not in text and "沒訓練過" not in text


# ---- 六類順序 ----

def test_the_six_category_order_is_written_once() -> None:
    """照分數順序寫六個類名的字面值，整個引擎只准一份；留出分數取的四格要對到物理層那四個名字。"""
    names = list(endpoint_six.CATEGORY_NAMES)
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Tuple, ast.List)) and [getattr(item, "value", None) for item in node.elts] == names:
                found.append(path.relative_to(SOURCE.parents[1]).as_posix())
    assert found == ["src/aosr/scoring/_six_category_constants.py"]
    assert tuple(names[index] for index in holdout_score._PRESSURE_CATEGORIES) == PRESSURE_SCORE_CATEGORIES
