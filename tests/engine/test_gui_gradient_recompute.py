"""#2208 K3：舊搜尋結果「另外算 04」走新位置，舊資料夾一個位元都不變。

一般採用會在工作裡記 ``adopted.json``，舊工作不准這樣做。另算以來源快照識別去重、在 ``gradient-04/`` 上鎖、記收據、開一般計算；
資料不全只列缺哪幾樣，不回填舊終點。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import cast

import fcntl
import httpx
import pytest

from aosr.config.paths import config_path
from aosr.gradient import folder_files, job_actions, legacy_documents
from aosr.gui import gradient_follow
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_follow import GradientFollow
from aosr.gui.gradient_jobs import ActionRefused
from aosr.gui.jobs import JobManager
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._old_job_case import Record, nothing_written, write_job, write_search
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._gradient_gui_cases import NAME, _jobs

JOB, OTHER = "1" * 32, "2" * 32


def _done(data_dir: Path, job_id: str = JOB) -> Path:
    directory = write_job(data_dir, job_id, NAME, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(directory, exported=(data_dir / "schemes" / f"{NAME}.json").read_bytes())
    return directory


def _follow(data_dir: Path) -> GradientFollow:
    runs = JobManager(data_dir, (sys.executable, "-c", "pass"), "c" * 40, config_path("capabilities.toml"))
    return GradientFollow(_jobs(data_dir, FakeLauncher()), runs, problems=lambda document: [])


def _runs(data_dir: Path) -> list[str]:
    return sorted(path.stem for path in (data_dir / "runs").glob("*.json"))


def test_an_old_endpoint_is_recomputed_in_a_new_place_once(tmp_path: Path) -> None:
    """用終點匯出的方案開一般計算；收據、鎖都在新位置；按兩次、換一個網頁行程再按，都是同一筆。"""
    data_dir = _direct_data(tmp_path)
    directory = _done(data_dir)
    with nothing_written(data_dir / "gradient"):
        first = _follow(data_dir).recompute(JOB)
        assert _follow(data_dir).recompute(JOB) == first
    source = folder_files.recompute_source(directory)
    name = gradient_follow.recomputed_name(NAME, source.digest)
    assert first["scheme_id"] == name and first["source"] == "endpoint" and _runs(data_dir) == [first["run_id"]]
    assert first["result_url"] == f"/results/{first['run_id']}"
    saved = json.loads((data_dir / "schemes" / f"{name}.json").read_bytes())
    assert saved["scene"] == json.loads((directory / "scheme.json").read_bytes())["scene"]
    place, = (data_dir / folder_files.RECOMPUTE_DIR).iterdir()
    receipt = folder_files.read_receipt(place)
    assert receipt is not None and receipt.job_id == JOB and receipt.source_digest == source.digest and receipt.files == source.files
    assert [path.name for path in place.iterdir()] == [folder_files.RECEIPT_FILE]


def test_a_finished_search_without_an_endpoint_uses_its_own_chosen_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """做完搜尋、沒補終點的：照選定結果重建的那一份方案另算，不回舊資料夾補一份終點。"""
    data_dir = _direct_data(tmp_path)
    directory = write_job(data_dir, JOB, NAME)
    folder = write_search(directory)
    asked: list[Path] = []

    def rebuilt(where: Path) -> bytes:
        asked.append(where)
        return (directory / "scheme.json").read_bytes()
    monkeypatch.setattr(gradient_follow, "rebuilt_scheme", rebuilt)
    with nothing_written(data_dir / "gradient"):
        answer = _follow(data_dir).recompute(JOB)
    assert answer["source"] == "result" and asked == [folder] and not (folder / "endpoint.json").exists()


def _real_choice(data_dir: Path) -> tuple[Path, tuple[str, ...]]:
    """一份照產品自己的設計算出摘要與變數名的舊結果：兩面貼內建棉板、其餘照原牆；回（搜尋資料夾, 變數名）。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.gradient import start_config
    from aosr.gradient.export_materials import design_digest
    from aosr.gradient.descent import baseline_theta, design_names
    from aosr.gradient.start_config import scene_wall_materials
    from aosr.reporting.scheme import Scheme

    directory = write_job(data_dir, JOB, NAME)
    folder = write_search(directory)
    scheme = Scheme.model_validate_json((directory / "scheme.json").read_bytes())
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    kept = scene_wall_materials(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    presets = (settings.family[0].template_preset, None, None, settings.family[0].template_preset, None, None)
    designs = start_config.designs_for(presets, settings, kept=kept, table=start_config.presets_table())
    names = design_names(designs)
    project = json.loads((folder / "project.json").read_bytes()) | {
        "presets": presets, "settings_path": str(config_path("material_gradient.toml")), "capabilities_path": str(config_path("capabilities.toml")),
        "purpose": scheme.purpose}
    (folder / "project.json").write_text(json.dumps(project), encoding="utf-8")
    old = json.loads((folder / "result.json").read_bytes())
    result = {"format_version": "aosr.material_gradient_result.v4", "gradient_id": old["gradient_id"],
              "surfaces": [{"surface_id": design.surface_id, "preset_id": preset, "thickness_m": None, "cavity_m": None,
                            "material_digest": design_digest(design)} for design, preset in zip(designs, presets, strict=True)],
              "variable_names": names, "theta_hex": [float(value).hex() for value in baseline_theta(designs)], "value": 1.5, "screening_total": 1.25,
              "components": {"own_line_ripple_rms_db": 1.0, "seat_robustness_rms_db": 2.0, "big_peak_proxy_db": 3.0},
              "round_stop_reason": "沒有候選", "stop_reason": "沒有可換的樣板", "evaluations": 3, "rounds": 1, "template_rounds": 1,
              "template_evaluations": 0, "ledger_sha256": old["ledger_sha256"], "template_ledger_sha256": old["template_ledger_sha256"]}
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return folder, names


def test_the_chosen_result_is_really_rebuilt_without_the_surrogate(tmp_path: Path) -> None:
    """真的開子行程照舊結果重建方案：替身早就不在，貼的兩面換成棉板、其餘照原牆；構造摘要被改過就拒收，不拿現在的頂替。"""
    from aosr.gui.gradient_completion import rebuilt_scheme

    data_dir = _direct_data(tmp_path, "whole", {})
    folder, names = _real_choice(data_dir)
    assert names
    with nothing_written(data_dir):
        rebuilt = json.loads(rebuilt_scheme(folder))
    original = json.loads((folder.parent.parent / "scheme.json").read_bytes())
    assert rebuilt["scene"]["room_m"] == original["scene"]["room_m"] and rebuilt["purpose"] == original["purpose"]
    materials = {name: value for name, value in rebuilt["scene"].items() if value != original["scene"].get(name)}
    assert materials, "選定的材料沒有放進重建的方案"
    result = json.loads((folder / "result.json").read_bytes())
    result["surfaces"][0]["material_digest"] = "0" * 64
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with nothing_written(data_dir), pytest.raises(ValueError, match="重建不出同一份"):
        rebuilt_scheme(folder)


@pytest.mark.parametrize(("gone", "words"), (
    (("design.json",), "開跑時每一區的做法"), (("{f}:templates.jsonl", "{f}:result.json"), "換材料種類的帳本、搜尋選定的結果"),
    (("{f}:project.json",), "搜尋的輸入紀錄")))
def test_missing_parts_are_only_listed(tmp_path: Path, gone: tuple[str, ...], words: str) -> None:
    """資料不全：講缺哪幾樣就停，不建新位置、不存方案、不開計算。"""
    data_dir = _direct_data(tmp_path)
    directory = write_job(data_dir, JOB, NAME)
    write_search(directory)
    for name in gone:
        (directory / name.replace("{f}:", "root/" + "f" * 32 + "/")).unlink()
    follow = _follow(data_dir)
    with nothing_written(data_dir), pytest.raises(ActionRefused, match=words):
        follow.recompute(JOB)
    assert not (data_dir / folder_files.RECOMPUTE_DIR).exists()


def test_a_job_that_is_not_old_or_not_there_is_refused(tmp_path: Path) -> None:
    data_dir = _direct_data(tmp_path)
    directory = _done(data_dir)
    follow = _follow(data_dir)
    with pytest.raises(FileNotFoundError):
        follow.recompute(OTHER)
    (directory / "root" / ("f" * 32) / "result.json").write_text('{"format_version":"aosr.material_gradient_result.v10"}', encoding="utf-8")
    with nothing_written(data_dir), pytest.raises(ActionRefused, match="混在一起"):
        follow.recompute(JOB)


def test_a_swapped_export_is_refused_and_leaves_no_receipt(tmp_path: Path) -> None:
    """終點匯出的方案被換過：跟終點檔記的摘要對不上，不拿它開算。"""
    data_dir = _direct_data(tmp_path)
    directory = _done(data_dir)
    exported = directory / "root" / ("f" * 32) / "scheme-endpoint.json"
    exported.write_bytes(exported.read_bytes() + b" ")
    with nothing_written(data_dir / "gradient"), pytest.raises(ValueError):
        _follow(data_dir).recompute(JOB)
    assert folder_files.read_receipts(data_dir / folder_files.RECOMPUTE_DIR) == {} and _runs(data_dir) == []


# ---- 核心：去重、搶鎖、來源變動、開一半 ----

def test_the_same_source_opens_once_even_when_two_ask_together(tmp_path: Path) -> None:
    """兩個行程同時要：後到的要嘛說「正在另外算」，要嘛拿到同一張收據；計算只開一次。"""
    data_dir = _direct_data(tmp_path)
    directory, store = _done(data_dir), data_dir / folder_files.RECOMPUTE_DIR
    opened, entered, release = [], threading.Event(), threading.Event()

    def launch(source: folder_files.RecomputeSource, place: Path) -> tuple[str, str]:
        opened.append(source.digest)
        entered.set()
        assert release.wait(30)
        return "new", "a" * 32
    got: list[folder_files.RecomputeReceipt] = []
    first = threading.Thread(target=lambda: got.append(folder_files.recompute(directory, store, launch)))
    first.start()
    assert entered.wait(30)
    with pytest.raises(ValueError, match=folder_files.RECOMPUTE_BUSY_TEXT):
        folder_files.recompute(directory, store, launch)
    release.set()
    first.join(30)
    assert folder_files.recompute(directory, store, launch) == got[0] and len(opened) == 1


def test_a_source_changed_while_waiting_is_not_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """拿到鎖之後來源已經不是剛才那一份：不照舊的識別開。"""
    data_dir = _direct_data(tmp_path)
    directory, store = _done(data_dir), data_dir / folder_files.RECOMPUTE_DIR
    real = fcntl.flock

    def swap(handle: int, operation: int) -> None:
        real(handle, operation)
        (directory / "root" / ("f" * 32) / "extra.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(fcntl, "flock", swap)
    with pytest.raises(ValueError, match=folder_files.SOURCE_CHANGED_TEXT):
        folder_files.recompute(directory, store, lambda source, place: pytest.fail("來源變了還是開算"))
    monkeypatch.undo()
    assert folder_files.read_receipts(store) == {}


def test_a_failed_launch_can_be_asked_again(tmp_path: Path) -> None:
    """開計算那一刻失敗：不留收據，再按一次照樣開得起來。"""
    data_dir = _direct_data(tmp_path)
    directory, store = _done(data_dir), data_dir / folder_files.RECOMPUTE_DIR

    def broken(source: folder_files.RecomputeSource, place: Path) -> tuple[str, str]:
        raise OSError("開不起來")
    with nothing_written(directory):
        with pytest.raises(OSError, match="開不起來"):
            job_actions.recompute_stage_four(directory, store, broken)
        assert folder_files.read_receipts(store) == {}
        assert job_actions.recompute_stage_four(directory, store, lambda source, place: ("new", "a" * 32)).run_id == "a" * 32


def test_the_exported_scheme_is_read_back_only_when_its_digest_matches(tmp_path: Path) -> None:
    data_dir = _direct_data(tmp_path)
    source = folder_files.recompute_source(_done(data_dir))
    assert legacy_documents.exported_scheme(source).scheme_id == NAME
    exported = source.folder / "scheme-endpoint.json"
    exported.write_bytes(exported.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="摘要對不上"):
        legacy_documents.exported_scheme(source)


# ---- 網址與新頁清單 ----

VIEW = {"X-AOSR-View": "1"}


def _ask(data_dir: Path, *calls: tuple[str, str, dict[str, str]]) -> list[httpx.Response]:
    async def go() -> list[httpx.Response]:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=FakeLauncher(),
                                     runner=(sys.executable, "-c", "pass")))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            return [await client.request(method, url, headers=headers, json={} if method == "POST" else None) for method, url, headers in calls]
    return asyncio.run(go())


def test_the_page_can_ask_for_it_and_sees_the_result_link(tmp_path: Path) -> None:
    """按下去的網址、拒絕的回法（409、白話）、新頁單筆看得到結果連結；原工作從頭到尾不變。"""
    data_dir = _direct_data(tmp_path)
    _done(data_dir)
    write_job(data_dir, OTHER, NAME, codes=(None,))
    with nothing_written(data_dir / "gradient"):
        before, done, short, after, adopt, shared, detail = _ask(
            data_dir, ("GET", f"/api/gradient/jobs/{JOB}", VIEW), ("POST", f"/api/gradient/runs/{JOB}/recompute", {}),
            ("POST", f"/api/gradient/runs/{OTHER}/recompute", {}), ("GET", f"/api/gradient/jobs/{JOB}", VIEW),
            ("POST", f"/api/gradient/runs/{JOB}/adopt", {}), ("GET", "/api/gradient/jobs", {}), ("GET", f"/api/gradient/runs/{JOB}/detail", {}))
    assert shared.status_code == 200 and detail.status_code == 200, (shared.text, detail.text)
    assert before.json()["actions"]["recompute"] is True and before.json()["result_url"] is None
    assert done.status_code == 200, done.text
    assert short.status_code == 409 and "缺：" in short.json()["error"]
    assert after.json()["result_url"] == cast(Record, done.json())["result_url"]
    assert adopt.status_code == 409 and folder_files.LEGACY_TEXT in adopt.json()["error"]


def test_nothing_is_locked_when_the_work_is_over(tmp_path: Path) -> None:
    """另算結束就放鎖：留著的描述子會讓下一次永遠說「正在另外算」。"""
    data_dir = _direct_data(tmp_path)
    directory, store = _done(data_dir), data_dir / folder_files.RECOMPUTE_DIR
    folder_files.recompute(directory, store, lambda source, place: ("new", "a" * 32))
    place, = store.iterdir()
    handle = os.open(place, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(handle)
