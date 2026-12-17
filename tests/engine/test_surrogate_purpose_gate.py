"""#1628：替身准用閘門帶用途、收據綁這個用途整節的設定、網頁替身格子分用途、六類順序只有一份。

閘門與收據都走產品原碼（``run.gated_surrogate``、``save_validation_receipt``、登記簿真的兩個用途）；替身是一階的合成小模型，
留出分數直接給「算得出、誤差 0」：這一支考的是收據認不認用途與設定，不是替身準不準。設定改動一律改記憶體裡的登記簿，不碰正式檔。
"""
from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from aosr.config import quality_targets
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, QualityTargets, load_quality_targets
from aosr.gradient import endpoint_six, holdout_score, run, surrogate_build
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

HOME = "dedicated_two_channel_listening_room"
CONTROL_ROOM = "professional_control_room_rfz"
SOURCE = Path(run.__file__).resolve().parents[1]
COMPUTED = HoldoutScore("算得出", 0.0, (), (), None, None)
Built = tuple[Path, Scheme, ReducedModel]


# ---- 准用閘門 ----

def _synthetic(purpose: str) -> tuple[Scheme, ReducedModel, ValidationReport]:
    """一階合成替身與一份對得上它、誤差全零的留出報告。"""
    scheme = build_scheme().model_copy(update={"purpose": purpose})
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


def _built(folder: Path, purpose: str) -> Built:
    """照 ``purpose`` 現在的設定驗過、寫好第 5 版收據的替身。"""
    scheme, model, report = _synthetic(purpose)
    path = folder / "surrogate.npz"
    save_reduced(model, path)
    save_validation_receipt(path, report, rulers=run.holdout_rulers(purpose), seconds=1.0, score_records=(COMPUTED,))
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
    ("purposes", "reverberation.target_t20_nominal_s_by_band"),
    ("purposes", "ranking.eligibility.min_valid_bands"),
    ("purposes", "low_frequency_decay.reference_anchor_t60_s"),
], ids=["early-reflection", "low-frequency", "reverberation", "reverberation-eligibility", "low-frequency-decay"])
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
    ("stage_one_sections", HOME, "low_frequency_three_axis.trim_per_end"),
], ids=["other-purpose", "three-axis"])
def test_settings_the_surrogate_score_never_reads_do_not_void_the_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str, purpose: str, key: str) -> None:
    """控制組：別的用途的設定、第三階段不讀的三項低頻尺（2026-12-16 定案）改了，這一份收據照收，不白白重算替身。"""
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
    surrogate = cast(Record, _jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest())["surrogate"])
    assert surrogate["message"] == "要先建替身" and "needs_rebuild" not in surrogate


def _refused_state(tmp_path: Path, line: str) -> Record:
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())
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
