"""直解斜牆房真顯卡端到端（本機重考卷，雲端不收，要真顯卡）：開跑 → 停止 → 接續 → 終點 → 報告，一路真的命令列（#2216）。

房間是公開合成的 3.6 × 2.7 × 1.8 m 小房，前兩角與後左角各切 0.4 × 0.4 m：前兩片斜牆各是一片可調分區、後左那片是固定的多層構造、
後右不切；六面外框與後左維持原牆。整條只跑一次，後面每一題都讀同一個資料夾。

pytest 自己不碰顯卡（請帶 ``JAX_PLATFORMS=cpu``）：用什麼算由命令列的 ``--device gpu`` 決定，計算行程自己挑。沒有顯卡就是跑不了，
開跑那一段會失敗、整支紅，不跳過。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import pytest

from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL
from aosr.geometry.patch_keys import surface_ids
from aosr.gradient import folder_files
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient.direct_checks import StartCheck
from aosr.gradient.direct_start import final_schemes
from aosr.gradient.formal_records import FORMAL_CATEGORIES
from aosr.gradient.gpu import SIX_CATEGORY_CONTRACT, DirectSweepComparison, PrecisionComparison, require_direct_rulers, require_precision
from aosr.gradient.result_documents import read_direct_endpoint, read_direct_project, read_result
from aosr.gradient.search_steps import pre_loop_complete
from aosr.materials.construction_models import MountedOnWall
from aosr.reporting.scheme import Scheme, load_scheme
from aosr.reporting.scheme_coordinates import scheme_patch_keys
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.six_category_jax import build_constants
from tests.engine import _direct_engine_cases as case
from tests.engine._corner_zoning_cases import plan_document
from tests.engine._directivity import DIRECTIVITY
from tests.engine._formal_case import CUT, PURPOSE
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._precision_contracts import contract_value

DEVICE: Final = "gpu"
TUNED: Final = ("front_left@wool", "front_right@wool")
SLANTED: Final = "back_left"
START, FAMILY = "glass_wool_48k_50mm_gap50", "glass_wool_48k"
SEARCHED_ON_CARD, FORMAL_ON_CARD = "第三階段搜材料 實際：顯卡 1 張", "算終點 實際：顯卡"
WALL: Final[case.Record] = {"kind": "constant_impedance", "impedance_pa_s_m": 20.0 * 411.6}
LAYERS: Final[case.Record] = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0},
    {"kind": "air", "thickness_m": 0.05}]}


def angled_room() -> Scheme:
    document = case.scored_room("direct-angled").model_dump(mode="json")
    zone: case.Record = {"area": "rectangle", "id": "wool", "u_m": [0.0, math.hypot(*CUT["front_left"].values())], "v_m": [0.0, document["scene"]["room_m"]["Lz"]], "material": WALL}
    corners = (*(name.partition("@")[0] for name in TUNED), SLANTED)
    document["scene"]["plan"] = plan_document(cuts={name: CUT[name] for name in corners}, corner_materials={SLANTED: {"material": LAYERS}},
                                              corner_zones={name: [zone] for name in corners[:2]})
    # 喇叭往房間裡站：可調斜牆最深會長到 0.3 m，離斜牆太近前檢就不收。
    for speaker, y in zip(document["speakers"].values(), (0.75, document["scene"]["room_m"]["Ly"] - 0.75), strict=True):
        speaker |= {"x": 0.75, "y": y}
    return Scheme.model_validate(document)


def pids_on_card() -> frozenset[int]:
    """現在佔著顯卡的行程；問不到就直接失敗，不當成沒有人用。"""
    done = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True)
    return frozenset(int(line) for line in done.stdout.split() if line.isdecimal())


def ours_on_card(directory: Path) -> frozenset[int]:
    """其中暫存資料夾（``TMPDIR``）就是這一輪那一個的，才是這支考卷開的；別的工作不算。

    這一格由 ``CommandLine`` 寫進環境，計算行程與它再開的行程一路繼承，上一層先走了也還在；工作目錄不能拿來認：
    命令列一律從程式庫的根目錄起計算行程。"""
    mark, found = b"TMPDIR=" + os.fsencode(directory), set()
    for pid in pids_on_card():
        try:
            environment = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:  # 剛結束，或是別的使用者的行程
            continue
        found |= {pid} if mark in environment.split(b"\0") else set()
    return frozenset(found)


class Seen(NamedTuple):
    """跑到一半看到的一眼：進度，與那一刻換樣板帳本有幾行。"""

    progress: folder_files.SearchProgress
    template_lines: int


class Runs(NamedTuple):
    folder: Path
    stopped: Path
    started: tuple[folder_files.SearchProgress, ...]
    resumed: tuple[Seen, ...]
    left_on_card: frozenset[int]
    working_on_card: frozenset[int]
    said: dict[str, case.Finished]


def _watched_resume(command: case.CommandLine, folder: Path) -> tuple[tuple[Seen, ...], frozenset[int]]:
    """接續，邊跑邊讀進度檔、邊看顯卡上有沒有這支考卷的行程。"""
    seen: list[Seen] = []
    working: frozenset[int] = frozenset()
    asked = time.monotonic()
    with command.segment("resume", "resume", str(folder), "--compute-check") as process:
        while process.poll() is None and time.monotonic() < asked + case.WAIT_S:
            time.sleep(0.02)
            try:
                now = folder_files.SearchProgress.model_validate_json((folder / folder_files.SEARCH_PROGRESS_FILE).read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            book = folder / folder_files.TEMPLATES_FILE
            if not seen or seen[-1].progress != now:
                seen.append(Seen(now, len(book.read_bytes().splitlines()) if book.exists() else 0))
                working |= ours_on_card(command.directory)
    return tuple(seen), working


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    directory = tmp_path_factory.mktemp("direct-angled").resolve()
    command, root, scheme = case.CommandLine(directory), directory / "root", angled_room()
    (directory / "scheme.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    names = surface_ids(scheme_patch_keys(scheme))
    kept = (item for name in names if name not in TUNED for item in ("--fixed-surface", f"{name}={SCHEME_MATERIAL}"))
    folder, started = command.stopped_at_rounds(
        root, "start", "--scheme", str(directory / "scheme.json"), "--purpose", PURPOSE, "--root", str(root), "--input-version", "v-angled",
        "--presets", ",".join(START if name in TUNED else "none" for name in names), "--mount", "on_wall", "--device", DEVICE, "--compute-check",
        "--settings", str(case.small_settings(directory / "settings.toml")), "--max-steps", "3",
        *(item for name in TUNED for item in ("--allowed", f"{name}={FAMILY},none")), *kept)
    left = ours_on_card(directory)
    stopped = Path(shutil.copytree(folder, directory / "stopped" / folder.name))
    resumed, working = _watched_resume(command, folder)
    command.run("endpoint", "endpoint", str(folder), "--device", DEVICE, "--compute-check")
    command.run("report", "report", "--folder", str(folder))
    return Runs(folder, stopped, tuple(started), resumed, left, working, command.done)


def test_the_room_really_uses_the_slanted_angles(runs: Runs) -> None:
    """夾具本身：兩片可調斜牆與固定那片都被反射路徑以不只一種斜角打到，而且帳本搜的就是那兩片；變回長方形後面就白考。"""
    scheme = load_scheme(runs.folder.parent.parent / "scheme.json")
    with case.doubles():
        _, pairs = checked_scheme_inputs(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
        found = build_constants(scheme, pair_inputs={key: item[1] for key, item in pairs.items()})
    hit = {str(name): np.asarray(found.angles_deg)[int(first):int(last)]
           for name, first, last in zip(found.patch_ids, found.angle_offsets[:-1], found.angle_offsets[1:], strict=True)}
    hit |= {str(name): np.asarray(found.fixed_angles_deg)[int(first):int(last)]
            for name, first, last in zip(found.fixed_patch_ids, found.fixed_angle_offsets[:-1], found.fixed_angle_offsets[1:], strict=True)}
    for name in (*TUNED, SLANTED):
        assert len(np.unique(hit[name])) > 1 and 0.0 <= hit[name].min() < hit[name].max() < 90.0, (name, hit[name])
    header, _ = ledger.read_ledger(runs.stopped / folder_files.LEDGER_FILE)
    assert {name: start for name, start in header.surfaces if start is not None} == dict.fromkeys(TUNED, START)


def test_start_passes_the_single_precision_gate_on_the_card(runs: Runs) -> None:
    """真顯卡上的六項前檢全部通過：聲壓、伴隨梯度與六類單雙精度各在登記的尺內，而且兩邊真的是不同精度算的（差不是 0）。"""
    assert SEARCHED_ON_CARD in runs.said["start"].said.splitlines(), runs.said["start"].said
    check = StartCheck.model_validate_json((runs.stopped / folder_files.PREFLIGHT_FILE).read_text(encoding="utf-8"))
    assert check.device == read_direct_project(runs.stopped).device == DEVICE and check.cpu_verification is None
    assert [(item.number, item.status) for item in check.checks] == [(number, "passed") for number in range(1, 7)]
    require_direct_rulers(DirectSweepComparison.model_validate(check.checks[3].values["comparison"]))
    found = PrecisionComparison.model_validate(check.checks[4].values["comparison"])
    require_precision(found)
    assert found.contract == SIX_CATEGORY_CONTRACT == "six_category_search_gpu_single_vs_cpu_double"
    assert 0.0 < abs(found.gpu_single - found.cpu_double) == found.absolute_difference <= contract_value(SIX_CATEGORY_CONTRACT)


def test_progress_is_written_while_the_card_is_computing(runs: Runs) -> None:
    """往下走那一段進度一直動：段落照順序、次數只增不減，算過的都有每次幾秒。"""
    assert list(dict.fromkeys(item.phase for item in runs.started)) == ["prepare", "descent", "retune", "rounds"]
    counts = [item.evaluations for item in runs.started if item.phase == "descent"]
    assert counts == sorted(counts) and len(set(counts)) > 1, counts
    assert all(item.last_seconds is not None and item.usual_seconds is not None for item in runs.started if item.evaluations)


def test_the_progress_file_moves_before_a_template_round_is_written(runs: Runs) -> None:
    """換材料種類那一輪一列都還沒寫進帳本，進度檔已經看得到算了幾次；跑完不留進度檔。"""
    found = [item for item in runs.resumed if item.progress.phase == "templates"]
    counts = [item.progress.evaluations for item in found if item.template_lines <= 1]
    assert counts == sorted(counts) and len(set(counts)) > 1, [(item.progress.evaluations, item.template_lines) for item in found]
    assert not (runs.folder / folder_files.SEARCH_PROGRESS_FILE).exists()


def test_stop_leaves_a_clean_resumable_folder(runs: Runs) -> None:
    """真的按停止：離開碼 3、狀態是停止、沒有結果檔也不留進度檔，帳本剛好停在前段收好的地方；顯卡上不留這支考卷的行程
    （接續時看得到自己的行程，證明這個查法查得到）。"""
    assert runs.said["stop"].code == 0 and runs.said["start"].code == 3, runs.said["start"].said
    status = folder_files.GradientStatus.model_validate_json((runs.stopped / folder_files.STATUS_FILE).read_text(encoding="utf-8"))
    assert status.state == "stopped" and status.stop_reason is None and (status.message or "").startswith("停止記號"), status
    names = {path.name for path in runs.stopped.iterdir()}
    assert folder_files.STOP_FILE in names and not names & {folder_files.RESULT_FILE, folder_files.TEMPLATES_FILE, folder_files.SEARCH_PROGRESS_FILE}, names
    rows = ledger.read_ledger(runs.stopped / folder_files.LEDGER_FILE)[1]
    assert pre_loop_complete(rows) and all(row.round is None for row in rows), [row.phase for row in rows]
    assert not runs.left_on_card and runs.working_on_card


def test_resume_continues_after_the_written_ledger(runs: Runs) -> None:
    """接著算、不是重算：停下時的帳本逐位元組是跑完那本的開頭，專案檔沒有改寫；接續照樣用顯卡，換樣板段真的求過值，結果讀得回來。"""
    assert runs.said["resume"].code == 0 and SEARCHED_ON_CARD in runs.said["resume"].said.splitlines(), runs.said["resume"].said
    before, after = ((folder / folder_files.LEDGER_FILE).read_bytes() for folder in (runs.stopped, runs.folder))
    assert after.startswith(before) and len(after) > len(before)
    assert (runs.stopped / folder_files.PROJECT_FILE).read_bytes() == (runs.folder / folder_files.PROJECT_FILE).read_bytes()
    status = folder_files.GradientStatus.model_validate_json((runs.folder / folder_files.STATUS_FILE).read_text(encoding="utf-8"))
    assert status.state == "finished" and not (runs.folder / folder_files.STOP_FILE).exists(), status
    quick = [row for row in templates.read_template_ledger(runs.folder / folder_files.TEMPLATES_FILE)[1] if row.phase == "quick_score"]
    assert quick and all(row.value is not None and math.isfinite(row.value) for row in quick)
    result = read_result(runs.folder)
    assert result.gradient_id == runs.folder.name and math.isfinite(result.value)


def test_endpoint_recomputes_the_full_model_on_the_card(runs: Runs) -> None:
    """終點真的在顯卡上跑兩次正式 04：選定規格與原牆的報告都寫明低頻用顯卡算、六類都有數字；報告印得出終點那一節。"""
    assert runs.said["endpoint"].code == 0 and FORMAL_ON_CARD in runs.said["endpoint"].said, runs.said["endpoint"].said
    record = read_direct_endpoint(runs.folder)
    assert record.device == DEVICE and record.gradient_id == runs.folder.name
    for run in (record.chosen, record.original):
        assert json.loads((runs.folder / run.report_file).read_text(encoding="utf-8"))["fem_device"] == DEVICE
        assert run.reused is not True and run.scores is not None and set(run.scores.categories) == set(FORMAL_CATEGORIES)
        assert all(value is not None and math.isfinite(value) for value in run.scores.categories.values()), run.scores
    assert runs.said["report"].code == 0 and "終點正式 04 重算" in runs.said["report"].said


def test_the_exported_lining_on_the_original_wall_runs_through_the_formal_report(runs: Runs) -> None:
    """貼在原牆上的匯出方案：還貼著的那幾片背後就是原本那面牆、固定的多層斜牆一字不差，跟搜尋交出來的同一份，而且正式 04 三段都跑完。"""
    assert read_direct_project(runs.folder).mount == MOUNT_ON_WALL
    original, exported = load_scheme(runs.folder.parent.parent / "scheme.json").scene.plan, load_scheme(runs.folder / "scheme-endpoint.json").scene.plan
    assert original is not None and exported is not None and exported.corner_materials == original.corner_materials
    assert original.corner_zones is not None and exported.corner_zones is not None
    lined = {item.surface_id for item in read_result(runs.folder).surfaces if item.preset_id is not None}
    before, after = ({f"{corner}@{cell.id}": cell.material for corner, cells in zones.items() for cell in cells}
                     for zones in (original.corner_zones, exported.corner_zones))
    assert before.keys() == after.keys() == set(TUNED)
    for name in TUNED:
        found, plain = after[name], before[name]
        assert (isinstance(found, MountedOnWall) and found.wall == plain) if name in lined else found == plain, name
    assert lined, "兩片都換成不貼，這一題就沒考到"
    with case.doubles():
        chosen = final_schemes(runs.folder).chosen
    assert chosen.scene.plan == exported
