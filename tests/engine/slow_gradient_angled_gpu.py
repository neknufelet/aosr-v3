"""#2150 真顯卡端到端短測試（本機重考卷，雲端不收）：斜牆房的第三階段搜尋，開始 → 停止 → 接續 → 終點，一路走顯卡。

動到搜尋核心時本機跑一次就知道「真房間開跑好幾個鐘頭之前，顯卡那條路還通不通」。四段都是產品命令列
（``python -m aosr.gradient.cli``，旗標照網頁開跑那一條：貼在原牆上、固定片用方案材料、每片准用清單、``--compute-check``）：

1. ``start --device gpu``：開跑前同一個起點比顯卡單精度跟處理器雙精度，過登記的尺才往下算，差值寫進 ``project.json``；
2. 走到調厚度那一輪（前段三批已進帳本）放停止記號：離開碼 3、狀態 ``stopped``，帳本停在前段；
3. ``resume``：接著調厚度、換樣板，寫 ``result.json``；前段那幾列一個位元組都不准動；
4. ``endpoint --device gpu``：完整模型在顯卡上重算改後與原牆，六類評分照正式管線對一次。

房間是考卷自己編的 3.2×2.6×2.2 m，三個角各切 0.6 m，不是任何真實房間：前面兩面斜牆各是一片可調的面片，後左那面斜牆是固定的多層
構造。反射路徑真的以不只一種角度打到它們（#2077 的逐角阻抗）由帳本標頭的評分常數指紋證明。替身在子行程裡用顯卡建一份
小的（訓練材料抽少、停止殘差放鬆），仍要過產品的准用閘門；產品那一條建替身這間房要 5 分鐘，不在這裡考。

判定都寫成吃「資料夾＋那一段輸出」的函式（``check_…``），換一份弄壞的資料夾叫同一支就會紅。每一段的秒數、起點單精度差值與
顯卡記憶體峰值只印出來、記進收據，不設門檻。峰值是 ``nvidia-smi`` 看到的整張卡：搜尋那兩段含 JAX 一開始就先佔走的池（約七成五），
不等於真正用到的量。

整條在一張 RTX 3060 上約 10 分鐘：編譯與開跑前對照、終點六類對照（處理器）佔大半。本機跑請給 ``-n 0`` 與 ``--basetemp``（例如 ``/tmp/2150-angled``）。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self, cast

import numpy as np
import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ, LowFrequencyAxis
from aosr.config.material_gradient import SCHEME_MATERIAL
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import folder_files, gpu_cards, run
from aosr.gradient.boundary import scheme_patch_keys, surface_ids
from aosr.gradient.endpoint_run import completed_files, read_endpoint, read_result
from aosr.gradient.gpu import SIX_CATEGORY_CONTRACT, PrecisionComparison, require_precision
from aosr.gradient.material_gradient_ledger import MaterialGradientHeader, objective_fingerprint, read_ledger
from aosr.gradient.report import ENDPOINT_HEADING, STALE_ENDPOINT_LINE
from aosr.materials.construction_models import MountedOnWall
from aosr.physics.fem_reduced import FrequencyPatchImpedances
from aosr.physics.fem_reduced_boundary import PatchKeys
from aosr.physics.fem_reduced_build import build_reduced_model
from aosr.physics.fem_reduced_check import validate_reduced
from aosr.physics.fem_reduced_receipt import HoldoutRulers, Ruler, save_validation_receipt
from aosr.physics.fem_reduced_store import save_reduced
from aosr.reporting.fem_reduced_scheme import export_operators
from aosr.reporting.scheme import Scheme, load_scheme
from aosr.runtime import child_process_env
from aosr.scoring.receiver_set import primary_cross
from tests.engine import _six_category_jax_cases as cases
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gradient_outcomes import checked_outcome
from tests.engine._precision_contracts import contract_value
from tests.engine._six_category_plan_probe import ASSEMBLY, constants
from tests.engine.test_fem_reduced import TEST_STOP_RESIDUAL
from tests.engine.test_material_gradient import PURPOSE
from tests.engine.test_material_gradient_cli import (
    BAND_NAME, FREQUENCY_NAME, NARROWED_STEPS, WAIT_S, _command, _env, _first_folder, _paused, _settings_text,
)

type Record = dict[str, object]

ROOM_M = {"Lx": 3.2, "Ly": 2.6, "Lz": 2.2}
CUT_M = 0.6
RHO_C = 411.6
ORIGINAL_WALL = 20.0 * RHO_C
TUNED = ("front_left@wool", "front_right@wool")
SLANTED = "back_left"
START_PRESET = "glass_wool_48k_50mm_gap50"
FAMILY = "glass_wool_48k"
# 只為了快：下降兩步、重調一步、調厚度一輪一個候選、換樣板一輪一個候選（前左那一片換成不貼）。
STEPS = {**NARROWED_STEPS, "descent.max_steps": 2, "retune.steps": 1, "templates.max_evaluations": 100,
         "templates.max_rounds": 1, "templates.max_per_round": 1}
SEGMENTS = ("start", "resume", "endpoint")
SEARCHED_ON_CARD = "第三階段搜材料 實際：顯卡 1 張"  # ``--compute-check`` 印的那一行，一字不差
CARD_QUERY_TIMEOUT_S = 5.0

pytestmark = pytest.mark.skipif(0 not in (gpu_cards.card_numbers() or ()), reason="要真顯卡（nvidia-smi -L 列不出卡）")  # expires=2027-03-25 reason=沒顯卡的機器（含雲端）算不了顯卡搜尋


# ---- 輸入：合成切角房、小替身、考卷自己量的角度 ----

def angled_scheme() -> Scheme:
    """合成切角房：外框六面同一種硬牆，前兩角整面各一片（可調）、後左角是固定的多層構造、後右角不切。"""
    document = cases.scheme_case("whole").model_dump(mode="json")
    scene = document["scene"]
    scene.pop("surface_zones_by_wall", None)
    wall = {"kind": "constant_impedance", "impedance_pa_s_m": ORIGINAL_WALL}
    cut, flat = ({"along_end_m": size, "along_side_m": size} for size in (CUT_M, 0.0))
    inset = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    zone = [{"area": "rectangle", "id": "wool", "u_m": [0.0, math.hypot(CUT_M, CUT_M)], "v_m": [0.0, ROOM_M["Lz"]], "material": wall}]
    scene.update(room_m=ROOM_M, impedance_pa_s_per_m_by_wall=dict.fromkeys(Wall.wall_names(), ORIGINAL_WALL),
                 low_frequency_axis=LowFrequencyAxis.SEARCH.value,
                 plan={"front_wall": "x0", "left": inset, "right": inset, "front_left": cut, "front_right": cut,
                       "back_left": cut, "back_right": flat, "corner_zones": {"front_left": zone, "front_right": zone},
                       "corner_materials": {SLANTED: {"material": ASSEMBLY}}})
    left, right = (channel["speaker_id"] for channel in document["channel_group"]["channels"])
    document["speakers"] = {left: {"x": 0.7, "y": 0.78, "z": 1.0}, right: {"x": 0.7, "y": 1.82, "z": 1.0}}
    document["receiver_set"] = primary_cross(primary_position_m=(2.2, 1.25, 1.0), offset_m=0.1).model_dump(mode="json")
    return Scheme.model_validate({**document, "scheme_id": "angled-gpu", "purpose": PURPOSE})


def _materials(keys: PatchKeys, seed: int, count: int) -> list[FrequencyPatchImpedances]:
    """訓練／留出材料：抽法同 ``test_fem_reduced``（阻力加彈簧），換成這間房的面片與整條正式有限元素軸。"""
    rng, axis = np.random.default_rng(seed), np.asarray(FEM_LANE_FREQUENCIES_HZ)
    return [{key: tuple(complex(z) for z in RHO_C * (math.exp(rng.uniform(math.log(1.5), math.log(60.0)))
                                                      - 1j * rng.uniform(0.0, 5.0) * 100.0 / axis)) for key in keys}
            for _ in range(count)]


def _surrogate(scheme: Scheme, path: Path) -> None:
    """照方案自己的完整模型建一份小替身（完整解走顯卡），留出驗證寫收據；准不准用由產品開跑那一道閘門判。"""
    operators = export_operators(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    settings = load_reduced_model_settings(config_path("fem_reduced.toml")).model_copy(update={"stop_residual": TEST_STOP_RESIDUAL})
    model = build_reduced_model(operators, FEM_LANE_FREQUENCIES_HZ, _materials(operators.patch_keys, 1, 12), settings=settings, device="gpu")
    clock = time.perf_counter()
    report = validate_reduced(model, operators, _materials(operators.patch_keys, 99, 1), device="gpu")
    path.parent.mkdir()
    save_reduced(model, path, bind_training_note=False)
    rulers = HoldoutRulers(frequency=Ruler(FREQUENCY_NAME, contract_value(FREQUENCY_NAME)),
                           band=Ruler(BAND_NAME, contract_value(BAND_NAME)))
    save_validation_receipt(path, report, rulers=rulers, seconds=time.perf_counter() - clock)


def angle_facts(scheme: Scheme) -> Record:
    """這間房每一片（可調面片與固定斜牆）被反射路徑打到幾種角度、最小與最大幾度；連同逐角評分常數的指紋，與把可調面片的角
    全壓成 0°（#2077 之前的做法）之後的指紋。"""
    c = constants(scheme)
    found = {str(name): c.angles_deg[int(first):int(last)]
             for name, first, last in zip(c.patch_ids, c.angle_offsets[:-1], c.angle_offsets[1:], strict=True)}
    found.update({str(name): c.fixed_angles_deg[int(first):int(last)]
                  for name, first, last in zip(c.fixed_patch_ids, c.fixed_angle_offsets[:-1], c.fixed_angle_offsets[1:], strict=True)})
    count = len(c.patch_ids)
    flat = c._replace(bounce_angle=np.zeros_like(c.bounce_angle), angle_offsets=np.arange(count + 1),
                      angles_deg=np.zeros(count), cosines=np.ones(count))
    return {"angles": {name: [len(np.unique(values)), float(np.min(values)), float(np.max(values))] for name, values in found.items()},
            "fingerprint": objective_fingerprint(c), "zero_angle_fingerprint": objective_fingerprint(flat)}


def prepare(directory: Path) -> None:
    """子行程（處理器雙精度的 JAX）做的準備：方案、縮小步數的設定、替身、角度；pytest 自己不碰顯卡。"""
    scheme = angled_scheme()
    (directory / "scheme.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    (directory / "settings.toml").write_text(_settings_text(STEPS), encoding="utf-8")
    (directory / "facts.json").write_text(json.dumps(angle_facts(scheme)), encoding="utf-8")
    _surrogate(scheme, directory / "good" / "rom.npz")


# ---- 跑：每一段一個子行程，旁邊每半秒量一次顯卡記憶體 ----

class _CardMemory:
    """``with`` 期間每半秒問一次 ``nvidia-smi`` 整張 0 號卡用了多少（MiB），留最大值；
    問不到、或那一次逾時就跳過，一次都沒問到就是 None。查卡卡住不准拖住考卷。"""

    def __init__(self) -> None:
        self.peak: int | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._done.wait(0.5):
            try:
                asked = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, check=False, timeout=CARD_QUERY_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                continue
            if asked.returncode == 0 and asked.stdout.strip().isdecimal():
                self.peak = max(self.peak or 0, int(asked.stdout))

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self._done.set()
        self._thread.join(timeout=2 * CARD_QUERY_TIMEOUT_S)  # 連殺都殺不掉的查卡指令就丟著（背景執行緒），不等它


@dataclass
class Runs:
    """整條跑完留下的東西：資料夾、每一段的離開碼／輸出／秒數／顯卡峰值，與停下來那一刻抄的檔。"""

    directory: Path
    folder: Path = field(init=False)
    facts: Record = field(init=False)
    segments: dict[str, Record] = field(default_factory=dict)
    progress: list[folder_files.SearchProgress] = field(default_factory=list)
    stopped: Path = field(init=False)

    def env(self) -> dict[str, str]:
        """命令列考卷的環境加上這一輪自己的編譯快取（落在 pytest 暫存），接續才不用整份重編譯。"""
        cached = forward_cpu_pins(child_process_env(jax_cache_dir=self.directory / "jax-compile"))
        return {**_env(self.directory), **{name: value for name, value in cached.items() if name.startswith("JAX_")}}

    @contextmanager
    def segment(self, name: str, argv: list[str]) -> Iterator[subprocess.Popen[str]]:
        """開一段、輸出寫檔（不用管線，盯進度時才不會塞住），離開區塊時等它跑完並記下結果。"""
        log, clock = self.directory / f"{name}.log", time.perf_counter()
        with log.open("w", encoding="utf-8") as output, _CardMemory() as memory:
            process = subprocess.Popen(argv, cwd=self.directory, env=self.env(), text=True, stdout=output, stderr=subprocess.STDOUT)
            try:
                yield process
                process.wait(timeout=WAIT_S)
            finally:
                if process.poll() is None:
                    process.terminate()  # 命令列收到就收掉自己的子行程，不留人佔著顯卡
                    process.wait(timeout=WAIT_S)
        self.segments[name] = {"code": process.returncode, "output": log.read_text(encoding="utf-8"),
                               "seconds": time.perf_counter() - clock, "card_peak_mib": memory.peak}

    def run(self, name: str, argv: list[str]) -> None:
        with self.segment(name, argv):
            pass


def _start_argv(directory: Path) -> list[str]:
    scheme = load_scheme(directory / "scheme.json")
    names = surface_ids(scheme_patch_keys(scheme))
    argv = _command("start", "--scheme", str(directory / "scheme.json"), "--surrogate", str(directory / "good" / "rom.npz"),
                    "--presets", ",".join(START_PRESET if name in TUNED else "none" for name in names), "--purpose", PURPOSE,
                    "--root", str(directory / "root"), "--settings", str(directory / "settings.toml"), "--engine-commit", "test",
                    "--mount", "on_wall", "--device", "gpu", "--compute-check",
                    "--allowed", f"{TUNED[0]}={FAMILY},none", "--allowed", f"{TUNED[1]}={FAMILY}")
    return [*argv, *(item for name in names if name not in TUNED for item in ("--fixed-surface", f"{name}={SCHEME_MATERIAL}"))]


def _until_rounds(folder: Path, process: subprocess.Popen[str]) -> list[folder_files.SearchProgress]:
    """盯 ``search-progress.json`` 到調厚度那一輪開始，回一路看到的每一份（檔是整份換名寫的，在就讀得懂）。"""
    seen: list[folder_files.SearchProgress] = []
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        try:
            now = folder_files.SearchProgress.model_validate_json((folder / folder_files.SEARCH_PROGRESS_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            now = None
        if now is not None and (not seen or now != seen[-1]):
            seen.append(now)
            if now.phase == "rounds":
                return seen
        if process.poll() is not None:
            break
        time.sleep(0.02)
    raise AssertionError(f"等不到調厚度那一輪；離開碼 {process.poll()}，看到的進度 {seen}")


def _stop_in_rounds(runs: Runs) -> None:
    """開跑，到調厚度那一輪就把子行程整群暫停、下 ``stop``、再放它走：下一次求值之前一定看得到停止記號。"""
    with runs.segment("start", _start_argv(runs.directory)) as process:
        runs.folder = _first_folder(runs.directory / "root", process)
        runs.progress = _until_rounds(runs.folder, process)
        with _paused(runs.folder, process):
            runs.run("stop", _command("stop", str(runs.folder)))


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    """整條只跑一次。停下來那一刻的資料夾整份抄一份，接續與終點在原資料夾往下跑。"""
    result = Runs(tmp_path_factory.mktemp("angled-gpu"))
    result.run("prepare", [sys.executable, "-m", "tests.engine.slow_gradient_angled_gpu", str(result.directory)])
    assert result.segments["prepare"]["code"] == 0, result.segments["prepare"]["output"]
    result.facts = cast(Record, json.loads((result.directory / "facts.json").read_text(encoding="utf-8")))
    _stop_in_rounds(result)
    result.stopped = result.directory / "stopped" / result.folder.name
    result.stopped.mkdir(parents=True)
    for path in result.folder.iterdir():
        (result.stopped / path.name).write_bytes(path.read_bytes())
    result.run("resume", _command("resume", str(result.folder), "--compute-check"))
    result.run("endpoint", _command("endpoint", str(result.folder), "--device", "gpu", "--compute-check"))
    result.run("report", _command("report", "--folder", str(result.folder)))
    return result


# ---- 判定：只吃資料夾與那一段的輸出 ----

def check_searched_on_card(folder: Path, segment: Record) -> None:
    """這一段搜尋回報的裝置只有顯卡，而且專案檔記的也是：沒回報、回報處理器、兩種都回報、兩邊對不上都紅。"""
    said = [line for line in str(segment["output"]).splitlines() if "第三階段搜材料" in line or "實際：" in line]
    device = run.read_project(folder).device
    assert said == [SEARCHED_ON_CARD] and device == "gpu", f"搜尋的裝置回報不是只有顯卡：{said}，專案檔記 {device}"


def check_precision(folder: Path) -> PrecisionComparison:
    """開跑前單精度對照：六類那一條契約、差值照兩邊原值重算相符、在登記的尺內，而且真的是兩種精度算的（差不是 0）。"""
    project = run.read_project(folder)
    found = project.precision_check
    assert project.device == "gpu" and isinstance(found, PrecisionComparison), found
    require_precision(found)
    assert found.contract == SIX_CATEGORY_CONTRACT
    assert 0.0 < abs(found.gpu_single - found.cpu_double) == found.absolute_difference <= contract_value(SIX_CATEGORY_CONTRACT), found
    return found


def check_angled(facts: Record, header: MaterialGradientHeader) -> None:
    """兩片可調斜牆與固定斜牆都被不只一種斜角打到；顯卡那一場記的評分常數就是這一組逐角的，不是全壓成 0° 的那一組。"""
    angles = cast(dict[str, list[float]], facts["angles"])
    assert {*TUNED, SLANTED} <= angles.keys(), sorted(angles)
    for name in (*TUNED, SLANTED):
        kinds, low, high = angles[name]
        assert kinds > 1 and 0.0 <= low < high < 90.0, (name, angles[name])
    assert dict(header.surfaces) == {name: START_PRESET if name in TUNED else None for name in angles if name != SLANTED}
    assert header.objective_fingerprint == facts["fingerprint"] != facts["zero_angle_fingerprint"]


def check_stopped(folder: Path, segment: Record) -> None:
    """停止記號停下來的（不是不可估、也不是失敗）：離開碼 3、狀態 stopped、沒有結果檔，帳本剛好停在前段收好的地方。"""
    assert segment["code"] == 3, segment["output"]
    status = folder_files.GradientStatus.model_validate_json((folder / folder_files.STATUS_FILE).read_text(encoding="utf-8"))
    assert status.state == "stopped" and status.stop_reason is None and (status.message or "").startswith("停止記號"), status
    names = {path.name for path in folder.iterdir()}
    assert folder_files.STOP_FILE in names, names
    assert not names & {folder_files.RESULT_FILE, folder_files.TEMPLATES_FILE, folder_files.SEARCH_PROGRESS_FILE}, names
    _, rows = read_ledger(folder / folder_files.LEDGER_FILE)
    assert run.pre_loop_complete(rows) and all(row.round is None for row in rows), [row.phase for row in rows]


def check_resumed(folder: Path, stopped: Path, segment: Record) -> None:
    """接著算、不是重算：停下來時的帳本逐位是跑完那本的開頭，起點對照沒有重寫；兩本帳與結果都過產品的正式讀檔；
    接續那一段自己回報的裝置也要是顯卡（專案檔只記開跑時要用什麼）。"""
    assert segment["code"] == 0, segment["output"]
    check_searched_on_card(folder, segment)
    before, after = ((path / folder_files.LEDGER_FILE).read_bytes() for path in (stopped, folder))
    assert after.startswith(before) and len(after) > len(before), "接續動到停下來之前寫好的帳本"
    assert (folder / folder_files.PROJECT_FILE).read_bytes() == (stopped / folder_files.PROJECT_FILE).read_bytes()
    status = folder_files.GradientStatus.model_validate_json((folder / folder_files.STATUS_FILE).read_text(encoding="utf-8"))
    assert status.state == "finished" and not (folder / folder_files.STOP_FILE).exists(), status
    checked_outcome(folder.parent)  # 換樣板段真的求過值，兩本帳、結果檔與它們記的雜湊互相對得上
    result = read_result(folder)
    assert completed_files(folder, endpoint=False) and result.gradient_id == folder.name and result.rounds == 1, result
    assert math.isfinite(result.value) and all(math.isfinite(float.fromhex(value)) for value in result.theta_hex), result


def _numbers(value: object) -> Iterator[object]:
    """攤平巢狀的格子，逐一交出最裡面的值（空值也交出去）。"""
    if isinstance(value, dict | list | tuple):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _numbers(item)
    else:
        yield value


def check_endpoint(folder: Path, segment: Record) -> None:
    """完整模型真的在顯卡上算、整條軸都解了；改後、原牆、改善三組六類與總分全部算得出來；匯出的方案還是那間切角房。"""
    assert segment["code"] == 0, segment["output"]
    record = read_endpoint(folder)
    assert record.device == "gpu" and record.max_refinement_steps is not None, (record.device, record.max_refinement_steps)
    assert completed_files(folder, endpoint=True), "終點檔、匯出方案跟現在的帳本與結果對不上"
    assert record.report.full_solves == record.baseline.full_solves == len(FEM_LANE_FREQUENCIES_HZ), record.baseline.full_solves
    six = record.six_category
    assert six is not None and six.endpoint.numpy_unavailable_reason is None and six.baseline.numpy_unavailable_reason is None, six
    groups = [part.model_dump() for item in (six.endpoint, six.baseline, six.improvement) for part in (item.reduced, item.full)]
    groups += [{"six": item.numpy_categories, "total": item.numpy_total} for item in (six.endpoint, six.baseline, six.improvement)]
    groups += [record.baseline.model_dump(include={"full_total", "full_components", "full_objective_total"})]
    for value in _numbers(groups):
        assert isinstance(value, float) and math.isfinite(value), groups
    exported, original = load_scheme(folder / record.exported_scheme), load_scheme(Path(run.read_project(folder).scheme_path))
    assert exported.scene.plan is not None and original.scene.plan is not None
    assert exported.scene.plan.corner_materials == original.scene.plan.corner_materials
    kept = exported.scene.plan.corner_zones or {}
    assert any(isinstance(cell.material, MountedOnWall) for cells in kept.values() for cell in cells), kept


# ---- 考卷 ----

def test_start_passes_the_single_precision_gate_on_the_card(runs: Runs, record_property: Callable[[str, object], None]) -> None:
    """抓：開跑沒走顯卡、閘門沒量或超尺照跑、差值沒寫進專案檔。"""
    check_searched_on_card(runs.stopped, runs.segments["start"])
    found = check_precision(runs.stopped)
    summary: Record = {"起點單精度差值": found.absolute_difference, "登記尺": contract_value(SIX_CATEGORY_CONTRACT),
                       **{f"{name} 秒": round(cast(float, item["seconds"]), 1) for name, item in runs.segments.items() if name != "stop"},
                       "整條秒": round(sum(cast(float, item["seconds"]) for name, item in runs.segments.items() if name != "stop"), 1),
                       **{f"{name} 顯卡峰值 MiB（整張卡）": runs.segments[name]["card_peak_mib"] for name in SEGMENTS}}
    for name, value in summary.items():
        record_property(name, value)
    sys.stderr.write("實測摘要：" + "；".join(f"{name}＝{value}" for name, value in summary.items()) + "\n")


def test_the_room_really_uses_the_slanted_angles(runs: Runs) -> None:
    """抓：房間悄悄變回長方形、斜牆沒被打到，或顯卡那一場拿的是垂直入射的阻抗（#2077 之前）。"""
    check_angled(runs.facts, read_ledger(runs.stopped / folder_files.LEDGER_FILE)[0])


def test_progress_is_written_while_the_card_is_computing(runs: Runs) -> None:
    """抓：搜尋途中不寫進度（#2137）：往下走那一段看得到至少算完一次、次數沒有倒退、有每次幾秒，段落照順序走到
    調厚度。輪詢不保證每一次都看到，所以不考看到幾份。"""
    phases = list(dict.fromkeys(item.phase for item in runs.progress))
    assert phases == ["prepare", "descent", "retune", "rounds"], phases
    counts = [item.evaluations for item in runs.progress if item.phase == "descent"]
    assert counts == sorted(counts) and counts[-1] > 0, counts
    assert all(item.last_seconds is not None and item.usual_seconds is not None for item in runs.progress if item.evaluations)


def test_stop_leaves_a_clean_resumable_folder(runs: Runs) -> None:
    """抓：停不下來、停成失敗或不可估、停下來還寫了結果、前段沒寫完整。"""
    assert runs.segments["stop"]["code"] == 0, runs.segments["stop"]["output"]
    check_stopped(runs.stopped, runs.segments["start"])


def test_resume_continues_after_the_written_ledger(runs: Runs) -> None:
    """抓：接續從頭重算、蓋掉前段、退回處理器，或跑完的帳本與結果讀不回來。"""
    check_resumed(runs.folder, runs.stopped, runs.segments["resume"])


def test_endpoint_recomputes_the_full_model_on_the_card(runs: Runs) -> None:
    """抓：終點退回處理器、原牆或改後有一類算不出來、報告讀不出終點那一節。"""
    assert "算終點 實際：顯卡" in str(runs.segments["endpoint"]["output"]), runs.segments["endpoint"]["output"]
    check_endpoint(runs.folder, runs.segments["endpoint"])
    report = runs.segments["report"]
    assert report["code"] == 0 and ENDPOINT_HEADING in str(report["output"]), report["output"]
    assert STALE_ENDPOINT_LINE not in str(report["output"]), report["output"]


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
