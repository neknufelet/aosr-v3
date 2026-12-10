"""完整模型逐位指紋與跨物理身分沿用；獨立完整解守算式漂移。"""
from __future__ import annotations

import dataclasses
import errno
import json
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.physics import fem_reduced as reduced
from aosr.physics import fem_reduced_check as check
from aosr.physics import fem_reduced_store as store
from aosr.physics.fem_reduced import FullOperators, ReducedModel, even_indices
from aosr.physics.fem_reduced_check import ValidationReport, points_hex
from aosr.physics.fem_reduced_boundary import BoundaryImpedances, PatchKeys, boundary_patches
from aosr.physics.fem_reduced_receipt import (
    ReducedModelNotValidated, load_validated_reduced, receipt_path, save_validation_receipt,
)
from tests.engine.test_fem_reduced import AXIS, HOLDOUT, holdout_report, model, operators
from tests.engine.test_fem_reduced_receipt import RULERS, VALIDATION_SECONDS, _saved

OTHER_IDENTITY = "phys-v1:" + "1" * 64


@pytest.mark.parametrize("damage", ("missing", "digest"))
def test_carried_search_rechecks_the_stamp_on_resume(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """3a agy 新-03：搜尋沿用舊身分替身；開跑後指紋小檔消失或被換掉，接續必須拒用。

    方案與搜尋設定用既有案例；隔離與本題無關的幾何／頻率涵蓋核對，准用閘門與指紋讀取走產品原碼。
    """
    from aosr.gradient import run
    from aosr.config.paths import config_path
    from tests.engine.test_material_gradient_cli import _schemes
    from tests.engine.test_material_gradient_mount import _project

    path, scheme_path = tmp_path / "rom.npz", tmp_path / "scheme.json"
    stamp = _stamped(path, model, holdout_report, operators)
    scheme_path.write_text(_schemes()["scheme.json"].model_dump_json(), encoding="utf-8")
    points = run.SchemePoints(points_hex(operators.source_points), points_hex(operators.receiver_points))
    settings = run.project_settings(_project().model_copy(update={"settings_path": str(config_path("material_gradient.toml"))}))
    project = _project().model_copy(update={
        "scheme_path": str(scheme_path), "scheme_sha256": run.file_sha256(scheme_path), "surrogate_path": str(path),
        "surrogate_manifest_sha256": run.manifest_sha256(path), "receipt_sha256": run.file_sha256(receipt_path(path)),
        "source_points": points.sources, "receiver_points": points.receivers, "mesh_hash": model.mesh_hash,
        "physics_identity": OTHER_IDENTITY, "surrogate_physics_identity": model.physics_identity,
        "operators_digest": reduced.operators_digest(operators), "settings_fingerprint": settings.fingerprint,
        "objective_settings_fingerprint": run.search_objective_settings(_project().purpose).fingerprint})
    monkeypatch.setattr(run, "holdout_rulers", lambda purpose: RULERS)
    monkeypatch.setattr(run, "scheme_points_hex", lambda scheme: points)
    monkeypatch.setattr(run, "project_settings", lambda project: settings)
    monkeypatch.setattr(run, "check_surrogate_matches_scheme", lambda *args: None)
    monkeypatch.setattr(run, "check_surrogate_axis_covers_scoring", lambda *args: None)
    assert run.check_inputs(project, allow_legacy_objective=True)[1].physics_identity == model.physics_identity
    if damage == "missing":
        stamp.unlink()
    else:
        document = json.loads(stamp.read_text(encoding="utf-8"))
        document["operators_digest"] = "f" * 64
        stamp.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="指紋"):
        run.check_inputs(project, allow_legacy_objective=True)


def test_digest_canonical_sparse_and_identity(operators: FullOperators) -> None:
    """抓顯式零、索引寬度、映射順序或身分造成假差異；不能改動原矩陣。"""
    original = reduced.operators_digest(operators)
    matrix = operators.stiffness.copy()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    absent = next((i, j) for i in range(matrix.shape[0]) for j in range(matrix.shape[1]) if matrix[i, j] == 0)
    extra = csr_matrix((np.append(matrix.data, 0.0),
                        (np.append(rows, absent[0]), np.append(matrix.indices, absent[1]))), shape=matrix.shape)
    extra.indices = extra.indices.astype(np.int64)
    extra.indptr = extra.indptr.astype(np.int64)
    changed = dataclasses.replace(operators, p2=dataclasses.replace(operators.p2, stiffness=extra),
                                  physics_identity=OTHER_IDENTITY, sources=dict(reversed(tuple(operators.sources.items()))))
    assert reduced.operators_digest(changed) == original == reduced.operators_digest(operators)
    assert extra.nnz == matrix.nnz + 1


@pytest.mark.parametrize("field", ("stiffness", "patch_keys", "sources", "receivers", "density", "speed", "mesh"))
def test_digest_changes_with_full_model(operators: FullOperators, field: str) -> None:
    """抓漏雜湊任何一個完整模型輸出。"""
    changed = operators
    if field == "stiffness":
        matrix = operators.stiffness.copy()
        matrix.data[0] = np.nextafter(matrix.data[0], np.inf)
        changed = dataclasses.replace(operators, p2=dataclasses.replace(operators.p2, stiffness=matrix))
    elif field == "patch_keys":
        changed = dataclasses.replace(operators, patch_keys=tuple(reversed(operators.patch_keys)))
    elif field == "sources":
        loads = {name: row.copy() for name, row in operators.sources.items()}
        loads[next(iter(loads))][0] += 1
        changed = dataclasses.replace(operators, sources=loads)
    elif field == "receivers":
        probes = {name: row.copy() for name, row in operators.receivers.items()}
        probes[next(iter(probes))][0] += 1
        changed = dataclasses.replace(operators, receivers=probes)
    elif field == "density":
        changed = dataclasses.replace(operators, density_kg_m3=np.nextafter(operators.density_kg_m3, np.inf))
    elif field == "speed":
        changed = dataclasses.replace(operators, sound_speed_m_s=np.nextafter(operators.sound_speed_m_s, np.inf))
    else:
        changed = dataclasses.replace(operators, mesh_hash="different")
    assert reduced.operators_digest(changed) != reduced.operators_digest(operators)


def _stamped(path: Path, model: ReducedModel, report: ValidationReport, operators: FullOperators) -> Path:
    _saved(model, report, path)
    return store.save_operators_stamp(path, operators, rulers=RULERS)


def test_stamp_roundtrip_exclusive(model: ReducedModel, holdout_report: ValidationReport,
                                  operators: FullOperators, tmp_path: Path) -> None:
    path = tmp_path / "rom.npz"
    stamp = _stamped(path, model, holdout_report, operators)
    assert stamp == path.with_suffix(".operators.json")
    document = store.load_operators_stamp(path)
    manifest = json.loads(store.manifest_path(path).read_text())
    assert document["manifest_sha256"] == manifest["manifest_sha256"]
    assert document["npz_sha256"] == manifest["npz_sha256"]
    assert document["physics_identity"] == document["stamped_physics_identity"] == model.physics_identity
    assert document["operators_digest"] == reduced.operators_digest(operators)
    before = stamp.read_bytes()
    assert store.save_operators_stamp(path, operators, rulers=RULERS) == stamp
    assert stamp.read_bytes() == before
    document["operators_digest"] = "f" * 64
    stamp.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="不同|覆寫"):
        store.save_operators_stamp(path, operators, rulers=RULERS)


def test_identity_change_equal_digest_passes_other_checks(model: ReducedModel, holdout_report: ValidationReport,
                                                         operators: FullOperators, tmp_path: Path) -> None:
    path = tmp_path / "rom.npz"
    _stamped(path, model, holdout_report, operators)
    loaded = load_validated_reduced(path, rulers=RULERS, expected_physics_identity=OTHER_IDENTITY,
                                    current_operators_digest=reduced.operators_digest(operators))
    assert loaded.physics_identity == model.physics_identity
    with pytest.raises(ReducedModelNotValidated, match="網格"):
        load_validated_reduced(path, rulers=RULERS, expected_mesh_hash="wrong", expected_physics_identity=OTHER_IDENTITY,
                               current_operators_digest=reduced.operators_digest(operators))
    moved = points_hex(operators.source_points)
    moved["left"] = ("0x0.0p+0", *moved["left"][1:])
    with pytest.raises(ReducedModelNotValidated, match="座標"):
        load_validated_reduced(path, rulers=RULERS, expected_physics_identity=OTHER_IDENTITY,
                               current_operators_digest=reduced.operators_digest(operators), expected_source_points=moved)
    receipt = receipt_path(path)
    document = json.loads(receipt.read_text())
    document["within_contract"] = False
    receipt.write_text(json.dumps(document))
    with pytest.raises(ReducedModelNotValidated, match="within_contract"):
        load_validated_reduced(path, rulers=RULERS, expected_physics_identity=OTHER_IDENTITY,
                               current_operators_digest=reduced.operators_digest(operators))


@pytest.mark.parametrize("damage", ("missing", "digest", "npz_sha256", "manifest_sha256", "physics_identity", "version", "field"))
def test_carryover_rejects_bad_stamp(model: ReducedModel, holdout_report: ValidationReport,
                                   operators: FullOperators, tmp_path: Path, damage: str) -> None:
    path = tmp_path / "rom.npz"
    stamp = _stamped(path, model, holdout_report, operators)
    document = json.loads(stamp.read_text())
    reason = "指紋"
    if damage == "missing":
        stamp.unlink()
        reason = "沒有指紋小檔.*重建"
    else:
        if damage == "digest":
            document["operators_digest"] = "f" * 64
            reason = "完整模型指紋不同.*完整模型真的變了.*重建"
        elif damage == "version":
            document["format_version"] = 999
        elif damage == "field":
            document.pop("stamped_physics_identity")
        else:
            document[damage] = "wrong"
        stamp.write_text(json.dumps(document))
    with pytest.raises(ReducedModelNotValidated, match=reason):
        load_validated_reduced(path, rulers=RULERS, expected_physics_identity=OTHER_IDENTITY,
                               current_operators_digest=reduced.operators_digest(operators))


def test_same_identity_never_reads_stamp(model: ReducedModel, holdout_report: ValidationReport,
                                         operators: FullOperators, tmp_path: Path) -> None:
    path = tmp_path / "rom.npz"
    stamp = _stamped(path, model, holdout_report, operators)
    stamp.write_text("invalid json")
    assert load_validated_reduced(path, rulers=RULERS, expected_physics_identity=model.physics_identity,
                                  current_operators_digest="wrong").physics_identity == model.physics_identity


@pytest.mark.parametrize("damage", ("identity", "receipt", "patches", "points"))
def test_stamp_requires_original_complete_gate(model: ReducedModel, holdout_report: ValidationReport,
                                               operators: FullOperators, tmp_path: Path, damage: str) -> None:
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    if damage == "identity":
        operators = dataclasses.replace(operators, physics_identity=OTHER_IDENTITY)
    elif damage == "receipt":
        receipt_path(path).unlink()
    elif damage == "patches":
        operators = dataclasses.replace(operators, patch_keys=tuple(reversed(operators.patch_keys)))
    else:
        operators = dataclasses.replace(operators, source_points={**operators.source_points, "left": operators.source_points["right"]})
    with pytest.raises(ValueError):
        store.save_operators_stamp(path, operators, rulers=RULERS)
    assert not path.with_suffix(".operators.json").exists()


@pytest.mark.parametrize("flip", (False, True), ids=("product", "reversed_system_coefficients"))
def test_spot_check_detects_equation_drift(model: ReducedModel, operators: FullOperators,
                                          monkeypatch: pytest.MonkeyPatch, flip: bool) -> None:
    indices = even_indices(8, len(AXIS))
    axis = tuple(AXIS[i] for i in indices)
    walls = {key: tuple(values[i] for i in indices)
             for key, values in reduced.impedance_rows([HOLDOUT[0]], AXIS)[0].items()}
    if flip:
        original = reduced.system_coefficients

        def reversed_coefficients(frequency_hz: float, wall_impedances: BoundaryImpedances, *,
                                   density_kg_m3: float, sound_speed_m_s: float,
                                   patch_keys: PatchKeys = boundary_patches()
                                   ) -> tuple[float, np.typing.NDArray[np.complex128]]:
            k, coefficients = original(frequency_hz, wall_impedances, density_kg_m3=density_kg_m3,
                                       sound_speed_m_s=sound_speed_m_s, patch_keys=patch_keys)
            return -k, -coefficients

        monkeypatch.setattr(check, "system_coefficients", reversed_coefficients)
    result = check.spot_check_reduced(model, operators, walls, axis, ruler_name=RULERS.frequency.name,
                                      frequency_db=RULERS.frequency.value)
    assert result.frequencies_hz == axis
    assert result.ruler_name == RULERS.frequency.name and result.ruler_value == RULERS.frequency.value
    assert result.seconds > 0
    assert result.passed is (not flip), dataclasses.asdict(result)
    if flip:
        sys.stdout.write(f"植錯抽查：最大差 {result.max_db} dB > 尺 {result.ruler_value} dB；passed={result.passed}\n")


@pytest.mark.parametrize("replacement", ("npz", "identity"))
def test_stamp_rejects_replacement_valid_artifacts(model: ReducedModel, holdout_report: ValidationReport,
                                                  operators: FullOperators, tmp_path: Path, replacement: str) -> None:
    """保留小檔，整組換成各自合法的替身、manifest、收據，不能只核小檔自己抄的綁定。"""
    path = tmp_path / "rom.npz"
    _stamped(path, model, holdout_report, operators)
    if replacement == "npz":
        other = dataclasses.replace(model, matrices=dataclasses.replace(model.matrices, stiffness=model.matrices.stiffness * 2))
    else:
        other = dataclasses.replace(model, physics_identity=OTHER_IDENTITY)
    report = dataclasses.replace(holdout_report, model_digest=store.matrices_digest(other.matrices),
                                 computation_digest=store.computation_digest(other))
    alternate = tmp_path / "alternate.npz"
    _saved(other, report, alternate)
    for old, new in ((path, alternate), (store.manifest_path(path), store.manifest_path(alternate)),
                     (receipt_path(path), receipt_path(alternate))):
        old.write_bytes(new.read_bytes())
    # 三件組本身合法；原小檔綁定到先前那一組，所以跨身分沿用仍須拒收。
    assert store.load_reduced(path).physics_identity == other.physics_identity
    with pytest.raises(ReducedModelNotValidated, match="指紋小檔綁定不同"):
        load_validated_reduced(path, rulers=RULERS, expected_physics_identity="another-current",
                               current_operators_digest=reduced.operators_digest(operators))


@pytest.mark.parametrize("workers", (1, 2))
def test_spot_check_aligns_names_independent_of_mapping_order(model: ReducedModel, operators: FullOperators, workers: int) -> None:
    """名字排序的同指紋必須可沿用，完整解的插入序不能把喇叭或座位配錯。"""
    reordered = dataclasses.replace(operators, sources=dict(reversed(tuple(operators.sources.items()))),
                                    receivers=dict(reversed(tuple(operators.receivers.items()))))
    assert reduced.operators_digest(reordered) == reduced.operators_digest(operators)
    indices = even_indices(8, len(AXIS))
    axis = tuple(AXIS[i] for i in indices)
    walls = {key: tuple(values[i] for i in indices)
             for key, values in reduced.impedance_rows([HOLDOUT[0]], AXIS)[0].items()}
    reference = check.spot_check_reduced(model, operators, walls, axis, ruler_name=RULERS.frequency.name,
                                         frequency_db=RULERS.frequency.value)
    actual = check.spot_check_reduced(model, reordered, walls, axis, ruler_name=RULERS.frequency.name,
                                      frequency_db=RULERS.frequency.value, workers=workers)
    assert actual.passed and reference.passed
    assert actual.max_db.hex() == reference.max_db.hex()


@pytest.mark.parametrize("kind", ("sources", "receivers"))
def test_spot_check_rejects_missing_name(model: ReducedModel, operators: FullOperators, kind: str) -> None:
    if kind == "sources":
        operators = dataclasses.replace(operators, sources={})
    else:
        operators = dataclasses.replace(operators, receivers={})
    with pytest.raises(ValueError, match="喇叭或座位"):
        check.spot_check_reduced(model, operators, HOLDOUT[0], AXIS, ruler_name=RULERS.frequency.name,
                                 frequency_db=RULERS.frequency.value)


@pytest.mark.parametrize("air", ("density", "speed"))
def test_stamp_refuses_operators_with_other_air(model: ReducedModel, holdout_report: ValidationReport,
                                                operators: FullOperators, tmp_path: Path, air: str) -> None:
    """3c 5（與第二輪新-1 同一條）：空氣密度或聲速不同時網格完全相同，補指紋只核網格、座標、面片與斜牆，錯的空氣也寫成
    正式指紋小檔；之後拿正確的方案補章反而被「內容不同，不覆寫」擋住。錯空氣要拒、不留檔，正確的照樣補得上。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    wrong = (dataclasses.replace(operators, density_kg_m3=operators.density_kg_m3 * 1.5) if air == "density"
             else dataclasses.replace(operators, sound_speed_m_s=operators.sound_speed_m_s + 1.0))
    assert wrong.mesh_hash == operators.mesh_hash
    with pytest.raises(ValueError, match="空氣"):
        store.save_operators_stamp(path, wrong, rulers=RULERS)
    assert not store.operators_path(path).exists()
    assert store.save_operators_stamp(path, operators, rulers=RULERS) == store.operators_path(path)
    assert store.load_operators_stamp(path)["operators_digest"] == reduced.operators_digest(operators)


class _HalfWritten:
    """寫進去前四個字就拋「磁碟滿」，模擬寫到一半中斷；其餘照原檔案物件。"""

    def __init__(self, handle: object) -> None:
        self._handle = handle

    def __enter__(self) -> _HalfWritten:
        return self

    def __exit__(self, *exc: object) -> None:
        getattr(self._handle, "close")()

    def write(self, data: str | bytes) -> int:
        getattr(self._handle, "write")(data[:4])  # 文字或位元組照原檔案物件的模式
        getattr(self._handle, "flush")()
        raise OSError(errno.ENOSPC, "No space left on device")

    def __getattr__(self, name: str) -> object:
        return getattr(self._handle, name)


@pytest.mark.parametrize("interrupted", ("npz", "manifest", "receipt", "stamp"))
def test_interrupted_write_leaves_nothing_and_retry_succeeds(
        model: ReducedModel, holdout_report: ValidationReport, operators: FullOperators, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, interrupted: str) -> None:
    """3c 6（與第二輪新-2 同一條）：替身 npz、manifest、驗證收據、指紋小檔寫到一半中斷（磁碟滿、行程被砍），
    不准留下半份正式檔占住檔名：之後同一路徑重試要成功（現在分別撞「已存在，不覆寫」或讀半截 JSON 失敗），
    寫 npz 本身失敗也不准留半份 npz。"""
    path = tmp_path / "rom.npz"
    names = {"npz": path.name, "manifest": store.manifest_path(path).name, "receipt": receipt_path(path).name,
             "stamp": store.operators_path(path).name}
    steps: list[Callable[[], Path]] = [
        lambda: store.save_reduced(model, path),
        lambda: save_validation_receipt(path, holdout_report, rulers=RULERS, seconds=VALIDATION_SECONDS),
        lambda: store.save_operators_stamp(path, operators, rulers=RULERS)]
    first = {"npz": 0, "manifest": 0, "receipt": 1, "stamp": 2}[interrupted]
    for step in steps[:first]:
        step()
    before = sorted(tmp_path.iterdir())
    original: Callable[..., object] = Path.open
    hits: list[Path] = []

    def half_open(self: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        handle = original(self, mode, *args, **kwargs)
        if names[interrupted] in self.name and any(flag in mode for flag in "wxa"):
            hits.append(self)
            return _HalfWritten(handle)
        return handle

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", half_open)
        with pytest.raises(OSError):
            steps[first]()
    assert hits, "沒有打到要中斷的那一份寫檔"
    assert sorted(tmp_path.iterdir()) == before  # 中斷不留任何新檔（含半份正式檔）
    for step in steps[first:]:
        step()
    assert load_validated_reduced(path, rulers=RULERS).physics_identity == model.physics_identity
    assert store.load_operators_stamp(path)["operators_digest"] == reduced.operators_digest(operators)


def test_npz_published_without_manifest_is_cleared_on_retry(model: ReducedModel, tmp_path: Path) -> None:
    """3c 6 補：npz 已發布、manifest 還沒發布之間行程被砍（不會有例外，來不及收回 npz），只剩一份 npz。
    沒有 manifest 的 npz 讀不進來、也沒有收據指得到它，是沒做完：同一路徑重試要清掉重做，不准撞「已存在」擋住。"""
    path = tmp_path / "rom.npz"
    store.save_reduced(model, path)
    store.manifest_path(path).unlink()  # 留下的就是砍在兩次發布之間的樣子
    assert store.save_reduced(model, path) == store.manifest_path(path)
    assert store.load_reduced(path).ledger == model.ledger
    assert sorted(item.name for item in tmp_path.iterdir()) == sorted((path.name, store.manifest_path(path).name))


def test_publish_without_hard_links_still_exclusive(model: ReducedModel, holdout_report: ValidationReport,
                                                    operators: FullOperators, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """3c 6 補：檔案系統不支援硬連結（``os.link`` 拋 OSError）時，四份正式檔照樣寫得成、不留暫存檔；
    已存在的正式檔照樣不覆寫、內容不動。換掉的 ``os.link`` 要真的被叫到（四份各一次），不然考的不是退路。"""
    links: list[tuple[object, ...]] = []

    def no_links(*args: object, **kwargs: object) -> None:
        links.append(args)
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    store.save_operators_stamp(path, operators, rulers=RULERS)
    assert len(links) == 4, links
    names = (path.name, store.manifest_path(path).name, receipt_path(path).name, store.operators_path(path).name)
    assert sorted(item.name for item in tmp_path.iterdir()) == sorted(names)
    assert load_validated_reduced(path, rulers=RULERS).physics_identity == model.physics_identity
    manifest = store.manifest_path(path)
    text = manifest.read_bytes()
    with pytest.raises(FileExistsError):
        store.publish_exclusive(manifest, b"{}")
    assert manifest.read_bytes() == text
    assert sorted(item.name for item in tmp_path.iterdir()) == sorted(names)


def test_directory_sync_failure_does_not_strand_published_files(model: ReducedModel, holdout_report: ValidationReport,
                                                                operators: FullOperators, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """3c 6 補：發布後替資料夾落盤失敗（有的檔案系統不給資料夾 fsync）時，正式檔已經整份發布好了；不准因此報錯，
    讓 save_reduced 收掉 npz、留下只有 manifest 的樣子，之後每次重試都撞「已存在」。四份照樣寫得成、讀得回。"""
    real_fsync = os.fsync

    def no_directory_sync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "Invalid argument")
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", no_directory_sync)
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    store.save_operators_stamp(path, operators, rulers=RULERS)
    assert load_validated_reduced(path, rulers=RULERS).physics_identity == model.physics_identity
    assert store.load_operators_stamp(path)["operators_digest"] == reduced.operators_digest(operators)


@pytest.mark.parametrize("failure", ("interrupt", "temporary_cleanup"))
def test_failure_after_manifest_published_leaves_retry_open(model: ReducedModel, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """G戊 Fable M1：manifest 已經用硬連結發布之後才出事——替資料夾落盤時按了 Ctrl-C（KeyboardInterrupt），或收暫存檔時
    拋 OSError——save_reduced 只收掉 npz、留下 manifest，之後每次重試都撞「替身檔已存在，不覆寫」。
    出事之後不准只剩其中一份；中斷的那次報錯可以，但同一路徑重試要寫得成、讀得回。"""
    path = tmp_path / "rom.npz"
    manifest = store.manifest_path(path)
    if failure == "interrupt":
        original_sync = store._fsync_directory

        def interrupted(directory: Path) -> None:
            if manifest.exists():  # manifest 已發布，正在替資料夾落盤
                raise KeyboardInterrupt
            original_sync(directory)

        monkeypatch.setattr(store, "_fsync_directory", interrupted)
        with pytest.raises(KeyboardInterrupt):
            store.save_reduced(model, path)
    else:
        original_unlink = Path.unlink

        def unlink(self: Path, missing_ok: bool = False) -> None:
            if self.name.startswith(f".{manifest.name}.") and self.name.endswith(".tmp"):
                raise OSError(errno.EBUSY, "Device or resource busy")
            original_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        store.save_reduced(model, path)  # 正式檔已整份發布；暫存檔收不掉不算這次沒寫成
    monkeypatch.undo()
    assert path.exists() == manifest.exists(), sorted(item.name for item in tmp_path.iterdir())
    if not manifest.exists():
        store.save_reduced(model, path)
    assert store.load_reduced(path).ledger == model.ledger


def test_operators_digest_without_physics_identity_is_refused(model: ReducedModel, holdout_report: ValidationReport,
                                                               tmp_path: Path) -> None:
    """3c 第二輪新-3（未驗）：給了完整模型指紋卻沒給物理身分，閘門整段跳過指紋比對照樣放行（沒有指紋小檔、指紋是假的也過）。
    這種參數組合要明拒。同身分給指紋不讀小檔是刻意的（見 test_same_identity_never_reads_stamp），這一題不管那一半。"""
    path = tmp_path / "rom.npz"
    _saved(model, holdout_report, path)
    assert not store.operators_path(path).exists()
    with pytest.raises(ReducedModelNotValidated, match="物理身分"):
        load_validated_reduced(path, rulers=RULERS, current_operators_digest="0" * 64)
