"""#2208：直接求解的終點——選定規格與原牆各送一次正式 04，核過才寫 ``endpoint.json``。

搜尋用手寫目標真的跑完一場（真的帳本、結果檔、方案），04 換成記下命令列的替身；真的 04 對照在測試埠實跑，數字寫在報告。
"""
from __future__ import annotations

import cmath
import json
import math
import shutil
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import cast

import jax
import numpy as np
import pytest

from tests.engine._old_job_case import Record, nothing_written

CHOSEN, ORIGINAL = "scheme-endpoint.json", "scheme-original.json"
REPORTS = {CHOSEN: "stage-four-chosen.json", ORIGINAL: "stage-four-original.json"}
WRITTEN = (CHOSEN, ORIGINAL, *REPORTS.values())
PARTS = ("fem_energy", "fem_pressure_real", "fem_pressure_imag")


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module", autouse=True)
def shared_plan() -> Iterator[None]:
    from tests.engine._direct_search_case import one_plan

    with one_plan():
        yield


@pytest.fixture(scope="module")
def finished_search(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """跑完的一場：從 12000 起步，手寫的分數在 16000 最低，選定 16000。"""
    from aosr.gradient.search_steps import start_search
    from tests.engine._direct_search_case import SIGMA, hand_problem, written_project
    from tests.engine._hand_objective import HandObjective

    folder = tmp_path_factory.mktemp("direct-finish") / "search"
    with jax.enable_x64():
        objective = HandObjective({SIGMA: [[8000.0, 14.0], [12000.0, 13.5], [16000.0, 13.0]]})
        start_search(folder, hand_problem(written_project(folder), objective), should_stop=None)
    return folder


@pytest.fixture
def folder(finished_search: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(finished_search, tmp_path / "search"))


def solved_pairs(scheme: Record) -> list[Record]:
    """04 自己逐頻解完的樣子：每支喇叭對每個座位一對，方案那條低頻軸逐點帶複數聲壓與它的能量，更高的頻點三格都空。

    聲壓是自編的：直達加一次反射，兩段路長隨那一對不同，相位隨頻率轉。"""
    from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies

    low, whole = low_frequency_axis_frequencies(LowFrequencyAxis(str(cast(Record, scheme["scene"])["low_frequency_axis"])))
    seats = [str(point["receiver_id"]) for point in cast(list[Record], cast(Record, scheme["receiver_set"])["points"])]
    pairs: list[Record] = []
    for speaker in cast(Record, scheme["speakers"]):
        for receiver in seats:
            path_m = 2.0 + 0.1 * len(pairs)
            points: list[Record] = []
            for frequency in whole:
                turn = -2j * cmath.pi * frequency / 343.0
                pressure = cmath.exp(turn * path_m) / path_m + 0.4 * cmath.exp(turn * 1.7 * path_m) / path_m
                values = (float(abs(pressure) ** 2), pressure.real, pressure.imag) if frequency in low else (None, None, None)
                points.append({"frequency_hz": frequency, **dict(zip(PARTS, values, strict=True))})
            pairs.append({"speaker_id": speaker, "receiver_id": receiver, "report": {"points": points}})
    return pairs


Tamper = Callable[[list[Record]], object]


class StageFour:
    """記下每一次的命令列，照方案檔寫一份報告；``changes`` 改報告裡的欄位，``tamper`` 就地改逐對的低頻，``code`` 是離開碼。"""

    def __init__(self, *, code: int = 0, write: bool = True, then: Callable[[Path], None] | None = None, tamper: Tamper | None = None,
                 **changes: object) -> None:
        self.asked: list[tuple[str, ...]] = []
        self._code, self._write, self._then, self._tamper, self._changes = code, write, then, tamper, changes

    def __call__(self, arguments: Sequence[str]) -> tuple[int, str]:
        self.asked.append(tuple(arguments))
        scheme, report = Path(arguments[1]), Path(arguments[3])
        assert not report.exists()  # 上一次留下的報告先收掉
        if self._write:
            given = cast(Record, json.loads(scheme.read_bytes()))
            pairs = solved_pairs(given)
            if self._tamper is not None:
                self._tamper(pairs)
            document = {"scheme": given, "physics_identity": "phys-hand", "fem_device": "cpu", "pairs": pairs} | self._changes
            report.write_text(json.dumps(document), encoding="utf-8")
        if self._then is not None:
            self._then(scheme)
        return self._code, "它印的最後一句"


def _wool(path: Path) -> object:
    zones = cast(Record, cast(Record, json.loads(path.read_bytes())["scene"])["surface_zones_by_wall"])
    zone = next(item for item in cast(list[Record], zones["x0"]) if item["id"] == "a")
    return cast(list[Record], cast(Record, zone["material"])["layers"])[0]["flow_resistivity_pa_s_m2"]


def test_endpoint_sends_both_schemes_to_the_formal_stage_four(folder: Path) -> None:
    """兩份各送一次、只帶方案與能力表；選定的是搜尋選的那個規格，原方案一格沒動；紀錄的摘要全對得上。"""
    from aosr.gradient.direct_finish import run_endpoint
    from aosr.gradient.result_documents import direct_finished, read_direct_endpoint, read_direct_project
    from aosr.reporting.scheme import scheme_from_document

    project, run = read_direct_project(folder), StageFour()
    assert direct_finished(folder, endpoint=False) and not direct_finished(folder, endpoint=True)
    record = run_endpoint(folder, run=run)
    assert [Path(asked[1]).name for asked in run.asked] == [CHOSEN, ORIGINAL]
    for asked, (scheme, report) in zip(run.asked, REPORTS.items(), strict=True):
        assert asked == ("run", str(folder / scheme), "--out", str(folder / report), "--capabilities", project.capabilities_path,
                         "--engine-commit", project.engine_commit)
    assert (_wool(folder / CHOSEN), _wool(folder / ORIGINAL)) == (16000.0, 8000.0)
    given = scheme_from_document(json.loads(Path(project.scheme_path).read_bytes()))
    assert json.loads((folder / ORIGINAL).read_bytes()) == given.model_dump(mode="json")
    assert record == read_direct_endpoint(folder) and direct_finished(folder, endpoint=True)
    assert not (folder / "endpoint-phase.json").exists()


@pytest.mark.parametrize("name", [*WRITTEN, "result.json", "ledger.jsonl", "templates.jsonl"])
def test_finished_check_notices_any_changed_file(folder: Path, name: str) -> None:
    """做完的終點，任何一份檔後來被改過一個位元組就不算做完。"""
    from aosr.gradient.direct_finish import run_endpoint
    from aosr.gradient.result_documents import direct_finished

    run_endpoint(folder, run=StageFour())
    with (folder / name).open("ab") as target:
        target.write(b" ")
    assert not direct_finished(folder, endpoint=True)


def test_finished_endpoint_is_never_rewritten(folder: Path) -> None:
    """算過的終點再叫一次就拒收，一個檔都不碰，也不再開 04。"""
    from aosr.gradient.direct_finish import run_endpoint

    run_endpoint(folder, run=StageFour())
    again = StageFour()
    with nothing_written(folder), pytest.raises(ValueError, match="已經算過"):
        run_endpoint(folder, run=again)
    assert again.asked == []


def low_points(pair: Record) -> list[Record]:
    return [point for point in cast(list[Record], cast(Record, pair["report"])["points"]) if point["fem_energy"] is not None]


def _only_energy(pairs: list[Record]) -> None:
    """有一對只剩能量：別處算好交進來的就是這個樣子。"""
    for point in low_points(pairs[-1]):
        point.update(fem_pressure_real=None, fem_pressure_imag=None)


def _touched(scheme: Path) -> None:
    scheme.write_bytes(scheme.read_bytes() + b"\n")


@pytest.mark.parametrize(("run", "said"), [
    (StageFour(code=1), "它印的最後一句"),
    (StageFour(write=False), "沒有算成"),
    (StageFour(scheme={"scheme_id": "別份"}), "算的不是"),
    (StageFour(physics_identity="phys-別版"), "物理身分"),
    (StageFour(fem_device="gpu"), "不是 04 自己用處理器算的"),
    (StageFour(fem_device=None), "不是 04 自己用處理器算的"),
    (StageFour(tamper=_only_energy), "別處交進來的能量"),
    (StageFour(pairs=[]), "別處交進來的能量"),
    (StageFour(then=_touched), "被改過")],
    ids=["離開碼不是零", "沒寫報告", "算了別份方案", "物理身分不同", "低頻用了顯卡", "沒說低頻用什麼算", "有一對是注入的能量", "一對都沒有", "方案途中被改"])
def test_endpoint_refuses_a_report_it_cannot_trust(folder: Path, run: StageFour, said: str) -> None:
    """報告對不上就不寫 ``endpoint.json``，也不往下算第二份；段落檔收掉，重跑照樣做得完。"""
    from aosr.gradient.direct_finish import FormalRunFailed, run_endpoint

    run.asked.clear()
    with pytest.raises(FormalRunFailed, match=said):
        run_endpoint(folder, run=run)
    assert len(run.asked) == 1
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}
    assert run_endpoint(folder, run=StageFour()).chosen.scheme_file == CHOSEN


def _phased(turn: complex) -> Tamper:
    """每一頻都換成「能量開根號再乘同一個相位」；能量照新的聲壓重算，兩格對得起來，只有相位是假的。"""
    def change(pairs: list[Record]) -> None:
        for point in low_points(pairs[-1]):
            pressure = math.sqrt(cast(float, point["fem_energy"])) * turn
            point.update(fem_energy=float(abs(pressure) ** 2), fem_pressure_real=pressure.real, fem_pressure_imag=pressure.imag)
    return change


def _flipping(pairs: list[Record]) -> None:
    """相位只在兩個相反的方向之間跳：實數的駐波乘上一個常數相位。"""
    for index, point in enumerate(low_points(pairs[-1])):
        pressure = math.sqrt(cast(float, point["fem_energy"])) * cmath.exp(0.7j) * (-1) ** (index // 5)
        point.update(fem_energy=float(abs(pressure) ** 2), fem_pressure_real=pressure.real, fem_pressure_imag=pressure.imag)


def _single_precision(pairs: list[Record]) -> None:
    """常數相位用單精度算過，每一頻只差一點捨入。"""
    _phased(cmath.exp(0.7j))(pairs)
    for point in low_points(pairs[-1]):
        real, imag = (float(np.float32(cast(float, point[name]))) for name in PARTS[1:])
        point.update(fem_energy=float(abs(complex(real, imag)) ** 2), fem_pressure_real=real, fem_pressure_imag=imag)


def _partly_flat(pairs: list[Record]) -> None:
    """只有中間三個低頻點的聲壓是能量開根號湊的，其餘都是真的。"""
    for point in low_points(pairs[-1])[90:93]:
        size = math.sqrt(cast(float, point["fem_energy"]))
        point.update(fem_energy=size**2, fem_pressure_real=size, fem_pressure_imag=0.0)


def _one(name: str, value: object) -> Tamper:
    """只換最後一對中間一個低頻點的一格。"""
    return lambda pairs: low_points(pairs[-1])[90].update({name: value})


def _next_energy(pairs: list[Record]) -> None:
    """能量只差最後一位。"""
    point = low_points(pairs[-1])[90]
    point["fem_energy"] = math.nextafter(cast(float, point["fem_energy"]), math.inf)


def _emptied(where: slice) -> Tamper:
    """最後一對的這幾個低頻點三格都不見。"""
    return lambda pairs: [point.update(dict.fromkeys(PARTS)) for point in low_points(pairs[-1])[where]]


def _cut(pairs: list[Record]) -> None:
    """最後一對少交一整列低頻點。"""
    cast(list[Record], cast(Record, pairs[-1]["report"])["points"]).pop(90)


def _beyond(**given: float) -> Tamper:
    """低頻軸以外的頻點也帶了東西。"""
    def change(pairs: list[Record]) -> None:
        cast(list[Record], cast(Record, pairs[-1]["report"])["points"])[len(low_points(pairs[-1]))].update(given)
    return change


FORGED: dict[str, tuple[Tamper, str]] = {
    "零相位": (_phased(1.0 + 0.0j), "相位"), "常數相位": (_phased(cmath.exp(0.7j)), "相位"), "相位只在兩頭跳": (_flipping, "相位"),
    "常數相位帶單精度捨入": (_single_precision, "相位"), "只有一段是零相位": (_partly_flat, "相位"),
    "有一點聲壓是零": (lambda pairs: low_points(pairs[-1])[90].update(dict.fromkeys(PARTS, 0.0)), "相位"),
    "能量是別的規格的": (_one("fem_energy", 999.0), "能量"), "能量差最後一位": (_next_energy, "能量"),
    "聲壓不是數": (_one("fem_pressure_real", math.nan), "有限"), "聲壓無限大": (_one("fem_pressure_imag", math.inf), "有限"),
    "能量不是數": (_one("fem_energy", math.nan), "有限"), "聲壓是文字": (_one("fem_pressure_real", "0.3"), "有限"),
    "聲壓是真假值": (_one("fem_pressure_imag", True), "有限"), "聲壓空了一格": (_one("fem_pressure_imag", None), "有限"),
    "整對沒有低頻": (_emptied(slice(None)), "低頻點"), "少一個低頻點": (_emptied(slice(90, 91)), "低頻點"), "少一列": (_cut, "低頻點"),
    "軸外也有低頻": (_beyond(fem_energy=0.25, fem_pressure_real=0.3, fem_pressure_imag=-0.4), "低頻點"),
    "軸外只有聲壓": (_beyond(fem_pressure_real=0.3), "低頻點"), "少一對": (lambda pairs: pairs.pop(), "每支喇叭對每個座位"),
    "用重複的一對頂替": (lambda pairs: pairs.__setitem__(-1, pairs[0]), "每支喇叭對每個座位"),
    "同一對交兩次": (lambda pairs: pairs.append(pairs[0]), "每支喇叭對每個座位"),
    "多出一對": (lambda pairs: pairs.append(pairs[0] | {"receiver_id": "別的"}), "每支喇叭對每個座位")}


@pytest.mark.parametrize("name", FORGED)
def test_endpoint_refuses_low_frequencies_it_did_not_solve(folder: Path, name: str) -> None:
    """除了動過的那一處，整份都是合格報告：混進別處的能量、編出來的相位、不是數的格子、缺對缺點，一律不寫 ``endpoint.json``。"""
    from aosr.gradient.direct_finish import FormalRunFailed, run_endpoint

    tamper, said = FORGED[name]
    with pytest.raises(FormalRunFailed, match=f"不是 04 自己逐頻解的.*{said}"):
        run_endpoint(folder, run=StageFour(tamper=tamper))
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}


def test_endpoint_phase_file_follows_each_formal_run(folder: Path) -> None:
    """畫面讀的那一格：算選定規格時是 ``endpoint``，算原牆時是 ``baseline``。"""
    from aosr.gradient.direct_finish import run_endpoint

    seen: list[object] = []
    run_endpoint(folder, run=StageFour(then=lambda scheme: seen.append(json.loads((folder / "endpoint-phase.json").read_bytes())["phase"])))
    assert seen == ["endpoint", "baseline"]


@pytest.mark.parametrize("given", [("--fem-parts", "x"), ("--fem-parts=x",), ("--room-prep", "x"), ("--room-prep=x",)])
def test_formal_run_refuses_energies_made_elsewhere(given: tuple[str, ...]) -> None:
    """命令列夾帶搜尋（或別處）算好的低頻聲壓、房間預備就不開行程；04 只准自己算。"""
    from aosr.gradient.direct_finish import FormalRunFailed, run_stage_four, stage_four_arguments

    arguments = stage_four_arguments(Path("a.json"), Path("b.json"), capabilities=Path("c.toml"), engine_commit=None)
    assert not any(item.startswith(("--fem-parts", "--room-prep", "--fem-device")) for item in arguments)
    with pytest.raises(FormalRunFailed, match="不准夾帶"):
        run_stage_four([*arguments, *given])


@pytest.mark.parametrize("name", ["result.json", "ledger.jsonl", "templates.jsonl"])
def test_endpoint_needs_a_result_rebuilt_from_the_books(folder: Path, name: str) -> None:
    """結果檔要由兩本帳重建得出來：少一份、被改過都拒收，04 一次都不開，段落檔不留。"""
    from aosr.gradient.direct_finish import run_endpoint

    path, run = folder / name, StageFour()
    if name == "result.json":
        path.write_text(path.read_text(encoding="utf-8").replace('"max_refinement_steps": 1', '"max_refinement_steps": 2')
                        .replace('"max_refinement_steps":1', '"max_refinement_steps":2'), encoding="utf-8")
    else:
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
    before = {item.name for item in folder.iterdir()}
    with pytest.raises(ValueError):
        run_endpoint(folder, run=run)
    assert run.asked == [] and {item.name for item in folder.iterdir()} == before


def test_inputs_check_names_what_changed(tmp_path: Path) -> None:
    """接續與終點共用的核對：沒變就過；方案、程式、評分目標、搜尋設定、換樣板設定、每片做法，變哪一份講哪一份。"""
    from aosr.gradient import direct_start
    from tests.engine._direct_search_case import written_project

    project = written_project(tmp_path / "search")
    assert direct_start.check_inputs(project).presets == project.presets
    given: dict[str, Record] = {
        "評分程式": {"program_fingerprint": "0" * 64}, "目標設定": {"objective_settings_fingerprint": "0" * 64},
        "搜尋設定": {"settings_fingerprint": "0" * 64}, "換樣板設定": {"template_settings_fingerprint": "0" * 64},
        "每一片的做法": {"fixed_surfaces": {}}}
    for said, changes in given.items():
        with pytest.raises(ValueError, match=said):
            direct_start.check_inputs(project.model_copy(update=changes))
    scheme = Path(project.scheme_path)
    scheme.write_bytes(scheme.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="方案檔"):
        direct_start.check_inputs(project)


def test_report_shows_a_direct_search_at_every_stage(folder: Path, tmp_path: Path) -> None:
    """文字報告：沒跑完、跑完沒終點、有終點、帳本被改過，各印自己的話；只讀。"""
    from aosr.gradient.direct_finish import run_endpoint
    from aosr.gradient.direct_report import report_text
    from tests.engine._direct_search_case import written_project

    waiting = tmp_path / "waiting"
    written_project(waiting)
    with nothing_written(waiting):
        assert "還沒有選定結果" in report_text(waiting)
    with nothing_written(folder):
        text = report_text(folder)
    assert "（直接求解）" in text and "搜尋總分 13，" in text and "x0@a：skeleton_wool_on_wall，厚 50 mm，空腔 50 mm" in text and "16000" in text
    assert "終點還沒做" in text and "最大殘差" in text
    run_endpoint(folder, run=StageFour())
    assert all(name in report_text(folder) for name in REPORTS.values())
    with (folder / "templates.jsonl").open("ab") as target:
        target.write(b" ")
    assert "templates.jsonl 改過" in report_text(folder) and "搜尋總分" not in report_text(folder)
