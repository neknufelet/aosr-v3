"""#2208 M2：計算行程真的跑一場——六項前檢、定名、搜尋、停下、從快取接續、跑完；檢不過的講第幾項、哪一片。

這裡只把網格換粗（每個波長一格，約三百個節點）、頻率軸用一組 24 點那一檔、反射只算一次，其餘跟正式搜尋同一條：切網格、直接求解、六類評分、
左右斜率、兩本帳、結果檔。正式疏密的那一場在顯卡短驗與雲端代跑。
"""
from __future__ import annotations

import functools
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Final, NamedTuple, cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.paths import config_path
from aosr.geometry.patch_keys import SlabMeshSettings
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, PorousLayer
from tests.engine import _direct_case as case
from tests.engine._old_job_case import Record, nothing_written
from tests.engine._scheme_cache import shared_json

START: Final = "glass_wool_48k_50mm_gap50"
# 產品設定只把輪數改少：往下走一步、重調一步、各一輪、每輪一個候選；尺寸、門檻與步長都沒動。
# 開跑請求帶來的那一把 04 物理身分：故意不是現在這一把，搜尋行程自己另外量就會露餡。
HANDED: Final = "phys-v1:" + "a" * 64
SHORTER: Final = (("steps = 5", "steps = 1"), ("max_rounds = 10", "max_rounds = 1"), ("max_rounds = 6", "max_rounds = 1"),
                  ("max_per_round = 3", "max_per_round = 1"))


@pytest.fixture(autouse=True, scope="module")
def coarse() -> Iterator[None]:
    from aosr.gradient import direct_start
    from aosr.reporting.scheme_coordinates import scheme_slab_room

    with pytest.MonkeyPatch.context() as patch, jax.enable_x64():
        patch.setattr(direct_start, "scheme_slab_room", functools.partial(scheme_slab_room, mesh=SlabMeshSettings(300.0, 1, 343.0, 1, 1e-4)))
        yield


def _staged(root: Path, document: Record, **changes: object) -> Path:
    """命令列父行程交過來的樣子：點開頭的資料夾裡一份開跑請求。"""
    from aosr.gradient.depth_fit import ZoneRange
    from aosr.gradient.result_documents import StartRequest, write_json_atomic

    root.mkdir(parents=True, exist_ok=True)
    document["scene"] = cast(Record, document["scene"]) | {"low_frequency_axis": "search_octave_24", "reflection_order_k": 1}
    (root / "scheme.json").write_text(json.dumps(document), encoding="utf-8")
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    for old, new in SHORTER:
        assert old in text
        text = text.replace(old, new)
    (root / "settings.toml").write_text(text, encoding="utf-8")
    staging = root / ".start-考卷"
    staging.mkdir()
    fields: Record = {
        "input_version": "v-a", "scheme_path": str(root / "scheme.json"), "purpose": document["purpose"], "settings_path": str(root / "settings.toml"),
        "capabilities_path": str(config_path("capabilities.toml")), "presets": tuple(START if name == "x0@a" else None for name in case.NAMES),
        "mount": "on_wall", "fixed_surfaces": {name: "scheme-material" for name in case.NAMES if name != "x0@a"}, "max_steps": 1, "physics_identity": HANDED,
        "allowed_targets": {"x0@a": ("glass_wool_48k", "none")}, "ranges": {"x0@a": {"glass_wool_48k": ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))}}}
    write_json_atomic(staging / "start-request.json", StartRequest.model_validate(fields | changes))
    return staging


def _folders(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir() if path.is_dir())


# ---- 真的跑一場：開始、停下、接續、跑完 ----

class _Run(NamedTuple):
    root: Path
    folder: Path
    stopped: dict[str, bytes]
    points: list[tuple[bool, tuple[float, ...]]]
    codes: tuple[int, int]


def _real_run(base: Path) -> str:
    """真的跑一場，檔案都留在 ``base``：回傳各次求解的參數與兩次的離開碼。

    第三次求解之後放停止記號，計算行程在下一次求值之前停；接著從快取把模型拿回來跑完。接續那一段不准重切網格。
    """
    from aosr.gradient import cli, direct_start, worker
    from aosr.gradient.direct_cache import ManagedRoot

    root, cache = base / "root", base / "cache"
    cache.mkdir(parents=True)
    staging = _staged(root, case.scheme_document(bare=True), model_cache=str(cache), may_clean_cache=True)
    points: list[tuple[bool, list[float]]] = []
    solve = direct_start.DirectChainObjective._solve

    def counted(self: direct_start.DirectChainObjective, theta: NDArray[np.float64], *, need: bool) -> object:
        points.append((need, theta.tolist()))
        if len(points) == 3:
            (folder,) = (path for path in root.iterdir() if path.is_dir())
            cli._write_stop_marker(folder / "stop")
        return solve(self, theta, need=need)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start.DirectChainObjective, "_solve", counted)
        first = worker.run_worker(staging, "start")
        (folder,) = (path for path in root.iterdir() if path.is_dir())
        shutil.copytree(folder, base / "stopped")
        (folder / "stop").unlink()
        patch.setattr(direct_start, "_build", lambda plan: pytest.fail("接續時快取裡明明有，卻重切了網格"))
        second = worker.run_worker(folder, "resume", cache=ManagedRoot(cache, may_clean=True))
    return json.dumps({"base": str(base), "points": points, "codes": (first, second)})


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> _Run:
    """同一次測試只跑一場，平行的工人各拿一份複本：有的題會改資料夾裡的檔，不能共用同一份。"""
    def produce() -> str:
        return _real_run(tmp_path_factory.mktemp("run") / "kept")

    record = json.loads(shared_json(tmp_path_factory, worker_id, "direct-start-run", produce))
    kept, mine = Path(record["base"]), tmp_path_factory.mktemp("mine") / "root"
    shutil.copytree(kept / "root", mine)
    (folder,) = (path for path in mine.iterdir() if path.is_dir())
    return _Run(mine, folder, {path.name: path.read_bytes() for path in (kept / "stopped").iterdir()},
                [(need, tuple(theta)) for need, theta in record["points"]], tuple(record["codes"]))


def test_a_stopped_search_keeps_its_name_and_its_evidence(run: _Run) -> None:
    """前檢過了才定名；停下時狀態、帳本、專案檔與六項證據都在，資料夾名就是照輸入算的那一個。"""
    from aosr.gradient.direct_checks import CHECK_NAMES, StartCheck
    from aosr.gradient.folder_files import GradientStatus
    from aosr.gradient.result_documents import DirectProject

    assert run.codes == (3, 0) and _folders(run.root) == [run.folder.name] and not (run.root / "start-refused.json").exists()
    status = GradientStatus.model_validate_json(run.stopped["status.json"])
    assert status.state == "stopped" and "search-progress.json" not in run.stopped and "result.json" not in run.stopped
    project, check = DirectProject.model_validate_json(run.stopped["project.json"]), StartCheck.model_validate_json(run.stopped["preflight.json"])
    assert project.gradient_id == run.folder.name and project.device == "cpu" and project.slab_cuts == {"x0@a": (0.05, 0.1, 0.18)}
    assert [item.number for item in check.checks] == list(CHECK_NAMES) and check.checks[3].status == "not_applicable"
    assert project.start_check.max_residual <= project.residual_limit and str(check.model_digest).endswith(project.direct_model_digest)


def test_the_search_keeps_the_physics_identity_it_was_handed(run: _Run) -> None:
    """物理身分連 JAX 用哪個平台都算在內：搜尋行程可能在顯卡上，自己量的那一把跟正式 04 永遠對不上，所以照開跑請求帶來的記。"""
    from aosr.gradient.material_gradient_ledger import read_ledger
    from aosr.gradient.result_documents import read_direct_project

    header, _ = read_ledger(run.folder / "ledger.jsonl")
    assert (read_direct_project(run.folder).physics_identity, header.physics_identity) == (HANDED, HANDED)


def test_a_request_without_the_physics_identity_never_starts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """沒帶那一把就不開跑：搜完接不到 04 要在開跑前講，不是等搜完。"""
    from aosr.gradient import worker

    staging = _staged(tmp_path / "root", case.scheme_document(bare=True), physics_identity=None)
    assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    assert "物理身分" in capsys.readouterr().err and _folders(tmp_path / "root") == [staging.name]


def test_the_page_can_read_how_far_the_checks_went(tmp_path: Path, run: _Run) -> None:
    """網頁「檢查中 第幾件／共幾件」讀的就是計算行程寫的這一份。"""
    from aosr.gui.gradient_progress import check_progress

    (tmp_path / "root").symlink_to(run.root)
    seen = check_progress(tmp_path)
    assert seen is not None and (seen.done, seen.total, seen.failures) == (6, 6, ())


def test_resume_finishes_from_the_cached_model(run: _Run) -> None:
    """接續用快取裡的同一份模型跑完；結果檔由帳本重建得出來，選定的方案換上搜到的那一種材料。"""
    from aosr.gradient.direct_start import final_schemes
    from aosr.gradient.folder_files import GradientStatus
    from aosr.gradient.material_gradient_ledger import read_ledger

    status = GradientStatus.model_validate_json((run.folder / "status.json").read_bytes())
    assert status.state == "finished" and status.template_rounds_done == 1
    header, rows = read_ledger(run.folder / "ledger.jsonl")
    assert header.solver == "direct" and rows[0].theta_hex == ((0.05).hex(), (0.05).hex())
    assert all(row.max_residual is not None and row.max_residual <= 1e-9 for row in rows)
    found = final_schemes(run.folder)
    assert found.result.value <= rows[0].value and found.chosen != found.original
    assert run.stopped["ledger.jsonl"] == (run.folder / "ledger.jsonl").read_bytes()[:len(run.stopped["ledger.jsonl"])]


def test_one_point_never_gets_two_scores(run: _Run) -> None:
    """「不貼」先只算分數、進重調時才補算斜率：求解了兩次，帳本裡兩列的分數與分項逐位相同。"""
    from aosr.gradient.template_ledger import read_template_ledger

    assert [need for need, theta in run.points if theta == ()] == [False, True]
    _, rows = read_template_ledger(run.folder / "templates.jsonl")
    bare = [row for row in rows if row.theta_hex == () and row.phase in ("quick_score", "candidate_retune")]
    assert len(bare) == 2 and bare[0].value == bare[1].value and bare[0].components == bare[1].components


def test_changed_evidence_stops_the_resume(run: _Run) -> None:
    """前檢證據被改過（裝置對不上）就不接續：狀態寫失敗、帳本一個位元都不動。"""
    from aosr.gradient import worker

    kept = {path.name: path.read_bytes() for path in run.folder.iterdir()}
    try:
        record = json.loads(kept["preflight.json"])
        (run.folder / "preflight.json").write_text(json.dumps(record | {"model_digest": "fixed-model:" + "0" * 64}), encoding="utf-8")
        assert worker.run_worker(run.folder, "resume") == worker.EXIT_FAILED
        assert json.loads((run.folder / "status.json").read_bytes())["state"] == "failed"
        assert all((run.folder / name).read_bytes() == kept[name] for name in ("ledger.jsonl", "templates.jsonl", "result.json"))
    finally:
        for name, content in kept.items():
            (run.folder / name).write_bytes(content)


# ---- 檢不過、被中斷、同一組輸入 ----

def _speaker_inside_the_lining() -> Record:
    """左喇叭離前牆 15 cm，正對著要搜的那一區：那一區最深可以貼到 18 cm。"""
    document = cast(Record, json.loads(json.dumps(case.scheme_document(bare=True))))
    cast(Record, document["speakers"])["left"] = {"x": 0.15, "y": 1.3, "z": 1.2}
    return document


def _wool_that_makes_energy() -> Record:
    """後牆貼的棉用三木模型、流阻率很高：最低頻會憑空生出能量。公式沒有動，是真的壞例。"""
    bad = MountedOnWall(layers=(PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=60000.0, material_class="fibrous", model="miki"),),
                        wall=ConstantImpedance(impedance_pa_s_m=50000.0))
    document = cast(Record, json.loads(json.dumps(case.scheme_document(bare=True))))
    zones = cast("dict[str, list[Record]]", cast(Record, document["scene"])["surface_zones_by_wall"])
    zones["xL"][0]["material"] = bad.model_dump(mode="json")
    return document


@pytest.mark.parametrize(("document", "number", "kind", "surface", "words"), [
    (_speaker_inside_the_lining, 2, "too_deep", "x0@a", "太厚，會碰到喇叭。"),
    (_wool_that_makes_energy, 3, "material", "xL", "的材料在這裡算不準。")], ids=["喇叭在貼材裡", "材料會生能量"])
def test_a_failed_check_names_the_zone_and_leaves_no_folder(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], document: object, number: int, kind: str, surface: str, words: str) -> None:
    """檢不過：離開碼 1、不定名、不寫專案檔；第幾項、哪一片、哪一種原因寫給網頁，完整證據另外一份。"""
    from aosr.gradient import worker
    from aosr.gradient.direct_checks import StartCheck
    from aosr.gui.gradient_progress import check_progress, trouble_of

    staging = _staged(tmp_path / "root", document())  # type: ignore[operator]  # expires=2027-12-31 reason=參數化交進來的是上面兩支函式，pytest 的參數沒有型別
    assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    assert _folders(tmp_path / "root") == [staging.name] and {path.name for path in staging.iterdir()} == {"start-request.json"}
    seen = check_progress(tmp_path)
    assert seen is not None and [(item.kind, item.surfaces) for item in seen.failures] == [(kind, (surface,))]
    evidence = StartCheck.model_validate_json((tmp_path / "root" / "start-refused.json").read_bytes())
    assert [item.number for item in evidence.checks if item.status == "failed"] == [number]
    (trouble,) = trouble_of("failed", seen, capsys.readouterr().err.splitlines(), {})
    assert trouble.surfaces == (surface,) and trouble.said == words


def test_an_interrupted_check_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """前檢途中按停：離開碼 3、不定名，也沒有「沒過」的紀錄；上一次開跑留下的進度不會被當成這一次的。"""
    from aosr.gradient import direct_start, worker

    staging = _staged(tmp_path / "root", case.scheme_document(bare=True))
    for name in ("start-check.json", "start-refused.json"):
        (tmp_path / "root" / name).write_text("上一次留下的", encoding="utf-8")

    def interrupted(plan: object) -> object:
        raise KeyboardInterrupt
    monkeypatch.setattr(direct_start, "_build", interrupted)
    assert worker.run_worker(staging, "start") == worker.EXIT_STOPPED
    assert "沒有留下搜尋資料夾" in capsys.readouterr().err and _folders(tmp_path / "root") == [staging.name]
    assert json.loads((tmp_path / "root" / "start-check.json").read_bytes())["failures"] == []
    assert not (tmp_path / "root" / "start-refused.json").exists()


def test_the_same_input_never_overwrites_a_search(run: _Run) -> None:
    """同一組輸入再開一次：前檢過了才發現名字已經在，拒收、原資料夾一格不動。"""
    from aosr.gradient import worker
    from aosr.gradient.direct_start import Prepared
    from aosr.gradient.result_documents import read_direct_project

    staging = run.root / ".start-又一次"
    staging.mkdir()
    ready = cast(Prepared, SimpleNamespace(project=read_direct_project(run.folder)))
    try:
        with nothing_written(run.folder), pytest.raises(ValueError, match="要接續用 resume"):
            worker._named(staging, ready)
        assert not list(staging.iterdir())
    finally:
        staging.rmdir()


def test_start_only_takes_a_folder_without_records(run: _Run, capsys: pytest.CaptureFixture[str]) -> None:
    """拿已經有紀錄的資料夾叫「開始」：什麼都不動就拒絕，上一層的前檢進度也不清。"""
    from aosr.gradient import worker

    with nothing_written(run.root):
        assert worker.run_worker(run.folder, "start") == worker.EXIT_FAILED
    assert "要接續用 resume" in capsys.readouterr().err


def test_the_worker_refuses_the_wrong_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """要顯卡、行程生效的卻是處理器：不改用處理器，直接停。"""
    from aosr import runtime
    from aosr.gradient import worker

    monkeypatch.setattr(runtime, "jax_settings", lambda: ("cpu", True))
    staging = _staged(tmp_path / "root", case.scheme_document(bare=True), device="gpu")
    assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    assert "梯度子行程的 JAX" in capsys.readouterr().err and _folders(tmp_path / "root") == [staging.name]
