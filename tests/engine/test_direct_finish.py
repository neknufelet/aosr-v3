"""#2208：直接求解的終點——選定規格與原牆各送一次正式 04，核過才寫 ``endpoint.json``。

搜尋用手寫目標真的跑完一場（真的帳本、結果檔、方案），04 換成記下命令列的替身；真的 04 對照在測試埠實跑，數字寫在報告。
"""
from __future__ import annotations

import cmath
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import cast

import jax
import numpy as np
import pytest
from pydantic import BaseModel

from tests.engine._formal_case import StageFour, Tamper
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
    from tests.engine._formal_case import one_version

    with one_plan(), one_version():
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


def _searched_zone(path: Path) -> Record:
    zones = cast(Record, cast(Record, json.loads(path.read_bytes())["scene"])["surface_zones_by_wall"])
    return cast(Record, next(item for item in cast(list[Record], zones["x0"]) if item["id"] == "a")["material"])


def test_endpoint_sends_both_schemes_to_the_formal_stage_four(folder: Path) -> None:
    """兩份各送一次、只帶方案與能力表；選定的是搜尋選的那個規格，原方案一格沒動；紀錄的摘要全對得上。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import direct_finished, read_direct_endpoint, read_direct_project
    from aosr.reporting.scheme import scheme_from_document

    project, run = read_direct_project(folder), StageFour()
    assert direct_finished(folder, endpoint=False) and not direct_finished(folder, endpoint=True)
    record = run_direct_endpoint(folder, run=run)
    assert [Path(asked[1]).name for asked in run.asked] == [CHOSEN, ORIGINAL]
    for asked, (scheme, report) in zip(run.asked, REPORTS.items(), strict=True):
        assert asked == ("run", str(folder / scheme), "--out", str(folder / report), "--capabilities", project.capabilities_path,
                         "--engine-commit", project.engine_commit)
    chosen, original = _searched_zone(folder / CHOSEN), _searched_zone(folder / ORIGINAL)
    assert cast(list[Record], chosen["layers"])[0]["flow_resistivity_pa_s_m2"] == 16000.0
    assert chosen["kind"] == "mounted_on_wall" and chosen["wall"] == original and original["kind"] == "constant_impedance"
    given = scheme_from_document(json.loads(Path(project.scheme_path).read_bytes()))
    assert json.loads((folder / ORIGINAL).read_bytes()) == given.model_dump(mode="json")
    assert record == read_direct_endpoint(folder) and direct_finished(folder, endpoint=True)
    assert not (folder / "endpoint-phase.json").exists()


@pytest.mark.parametrize("name", [*WRITTEN, "result.json", "ledger.jsonl", "templates.jsonl"])
def test_finished_check_notices_any_changed_file(folder: Path, name: str) -> None:
    """做完的終點，任何一份檔後來被改過一個位元組就不算做完。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import direct_finished

    run_direct_endpoint(folder, run=StageFour())
    with (folder / name).open("ab") as target:
        target.write(b" ")
    assert not direct_finished(folder, endpoint=True)


def test_finished_endpoint_is_never_rewritten(folder: Path) -> None:
    """算過的終點再叫一次就拒收，一個檔都不碰，也不再開 04。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    run_direct_endpoint(folder, run=StageFour())
    again = StageFour()
    with nothing_written(folder), pytest.raises(ValueError, match="已經算過"):
        run_direct_endpoint(folder, run=again)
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
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.formal_04 import FormalRunFailed

    run.asked.clear()
    with pytest.raises(FormalRunFailed, match=said):
        run_direct_endpoint(folder, run=run)
    assert len(run.asked) == 1
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}
    assert run_direct_endpoint(folder, run=StageFour()).chosen.scheme_file == CHOSEN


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
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.formal_04 import FormalRunFailed

    tamper, said = FORGED[name]
    with pytest.raises(FormalRunFailed, match=f"不是 04 自己逐頻解的.*{said}"):
        run_direct_endpoint(folder, run=StageFour(tamper=tamper))
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}


def test_endpoint_phase_file_follows_each_formal_run(folder: Path) -> None:
    """畫面讀的那一格：算選定規格時是 ``endpoint``，算原牆時是 ``baseline``。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    seen: list[object] = []
    run_direct_endpoint(folder, run=StageFour(then=lambda scheme: seen.append(json.loads((folder / "endpoint-phase.json").read_bytes())["phase"])))
    assert seen == ["endpoint", "baseline"]


@pytest.mark.parametrize("given", [("--fem-parts", "x"), ("--fem-parts=x",), ("--room-prep", "x"), ("--room-prep=x",)])
def test_formal_run_refuses_energies_made_elsewhere(given: tuple[str, ...]) -> None:
    """命令列夾帶搜尋（或別處）算好的低頻聲壓、房間預備就不開行程；04 只准自己算。"""
    from aosr.gradient.direct_finish import run_stage_four, stage_four_arguments
    from aosr.gradient.formal_04 import FormalRunFailed

    arguments = stage_four_arguments(Path("a.json"), Path("b.json"), capabilities=Path("c.toml"), engine_commit=None)
    assert not any(item.startswith(("--fem-parts", "--room-prep", "--fem-device")) for item in arguments)
    with pytest.raises(FormalRunFailed, match="不准夾帶"):
        run_stage_four([*arguments, *given])


@pytest.mark.parametrize("name", ["result.json", "ledger.jsonl", "templates.jsonl"])
def test_endpoint_needs_a_result_rebuilt_from_the_books(folder: Path, name: str) -> None:
    """結果檔要由兩本帳重建得出來：少一份、被改過都拒收，04 一次都不開，段落檔不留。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    path, run = folder / name, StageFour()
    if name == "result.json":
        path.write_text(path.read_text(encoding="utf-8").replace('"max_refinement_steps": 1', '"max_refinement_steps": 2')
                        .replace('"max_refinement_steps":1', '"max_refinement_steps":2'), encoding="utf-8")
    else:
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
    before = {item.name for item in folder.iterdir()}
    with pytest.raises(ValueError):
        run_direct_endpoint(folder, run=run)
    assert run.asked == [] and {item.name for item in folder.iterdir()} == before


def test_inputs_check_names_what_changed(tmp_path: Path) -> None:
    """接續與終點共用的核對：沒變就過；方案、程式、評分目標、搜尋設定、換樣板設定、每片做法，變哪一份講哪一份。"""
    from aosr.gradient import direct_start
    from tests.engine._direct_search_case import written_project

    project = written_project(tmp_path / "search")
    setup = direct_start.check_inputs(project).setup
    assert tuple(design.preset_id for design in setup.designs) == project.presets and setup.fixed == project.fixed_surfaces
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
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.direct_report import report_text
    from tests.engine._direct_search_case import written_project

    waiting = tmp_path / "waiting"
    written_project(waiting)
    with nothing_written(waiting):
        assert "還沒有選定結果" in report_text(waiting)
    with nothing_written(folder):
        text = report_text(folder)
    assert "（直接求解）" in text and "搜尋總分 13，" in text and "x0@a：hand_wool_on_wall，厚 50 mm，空腔 50 mm" in text and "16000" in text
    assert "終點還沒做" in text and "最大殘差" in text
    run_direct_endpoint(folder, run=StageFour())
    assert all(name in report_text(folder) for name in REPORTS.values())
    with (folder / "templates.jsonl").open("ab") as target:
        target.write(b" ")
    assert "templates.jsonl 改過" in report_text(folder) and "搜尋總分" not in report_text(folder)


# ---- 重試不蓋掉使用者改過的匯出方案（#2216） ----

RECEIPT = "scheme-endpoint-written.json"
KEEP_FIRST = "改名保留.*重試"  # 停下來那一句要教人怎麼做


def _broken_off(folder: Path, broken: str) -> None:
    """終點做到一半沒做完、匯出的方案已經寫出來了：``broken`` 是 04 沒算成的那一份。選定規格算好的話，重試走「沿用」那一條，沒算好就走「重算」。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.formal_04 import FormalRunFailed

    good, bad = StageFour(), StageFour(code=1)
    with pytest.raises(FormalRunFailed, match="它印的最後一句"):
        run_direct_endpoint(folder, run=lambda arguments: (bad if Path(arguments[1]).name == broken else good)(arguments))
    assert (folder / CHOSEN).is_file() and not (folder / "endpoint.json").exists()


def _edit(path: Path) -> bytes:
    """使用者打開匯出的方案，把喇叭挪了 1 公分再存回去。"""
    document = json.loads(path.read_bytes())
    next(iter(document["speakers"].values()))["x"] += 0.01
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path.read_bytes()


def _true_for_one(text: str) -> str:
    """喇叭的位置從 1.0 改成 ``true``：Python 裡兩個相等。"""
    document = json.loads(text)
    assert document["speakers"]["left"]["x"] == 1.0
    document["speakers"]["left"]["x"] = True
    return json.dumps(document, ensure_ascii=False)


def _written(number: str) -> Callable[[str], str]:
    """把左喇叭的位置 1.0 換成這幾個字；直接換文字，考卷自己不先四捨五入。"""
    def change(text: str) -> str:
        document = json.loads(text)
        assert repr(document["speakers"]["left"]["x"]) == "1.0"
        document["speakers"]["left"]["x"] = "這一格"
        return json.dumps(document, ensure_ascii=False).replace('"這一格"', number)
    return change


def _negative_zero(text: str) -> str:
    changed, count = re.subn(r"(?<=[ \[])0\.0(?=[,\]}])", "-0.0", text, count=1)
    assert count == 1
    return changed


# 改了內容、但照平常的讀法比不出來的幾種。
SLY: dict[str, Callable[[str], str]] = {
    "數字改成真假值": _true_for_one, "小數改成整數": _written("1"), "第十六位小數": _written("1.0000000000000001"),
    "第四十位小數": _written("1." + "0" * 39 + "1"), "零改成負零": _negative_zero,
    "同一個鍵寫兩次": lambda text: text.replace("{", '{"speakers":{"MY EDIT":1},', 1)}


def _previous(folder: Path) -> list[Path]:
    """換新時另存的舊匯出。"""
    return [path for path in folder.iterdir() if path.name.startswith("scheme-endpoint-previous-")]


def _left(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_endpoint_records_what_it_exported(folder: Path) -> None:
    """匯出的方案旁邊有一張收據，記的就是寫出去那一份的摘要；收據不影響「做完了沒」。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import direct_finished, file_sha256

    record = run_direct_endpoint(folder, run=StageFour())
    assert RECEIPT in {path.name for path in folder.iterdir()}
    assert json.loads((folder / RECEIPT).read_bytes()) == {"sha256": file_sha256(folder / CHOSEN)} == {"sha256": record.exported_scheme_sha256}
    assert direct_finished(folder, endpoint=True)


@pytest.mark.parametrize("receipt", ["有收據", "沒有收據", "收據讀不懂"])
@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_untouched_export_is_written_again_on_retry(folder: Path, broken: str, receipt: str) -> None:
    """沒動過的匯出方案重試照樣做得完，內容不變。修這一條之前留下的資料夾沒有收據，也接得下去。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, broken)
    before = (folder / CHOSEN).read_bytes()
    if receipt == "沒有收據":
        (folder / RECEIPT).unlink(missing_ok=True)
    elif receipt == "收據讀不懂":
        (folder / RECEIPT).write_text("{", encoding="utf-8")
    record = run_direct_endpoint(folder, run=StageFour())
    assert record.chosen.reused == (broken == ORIGINAL) and (folder / CHOSEN).read_bytes() == before and _previous(folder) == []


@pytest.mark.parametrize("receipt", [True, False], ids=["有收據", "沒有收據"])
@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_retry_never_overwrites_an_edited_export(folder: Path, broken: str, receipt: bool) -> None:
    """使用者改過匯出的方案：重試就停，04 一次都不開、整個資料夾一個檔都不變，講明是哪個檔、怎麼做；改名保留之後就做得完，改過的那一份還在。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, broken)
    edited = _edit(folder / CHOSEN)
    if not receipt:
        (folder / RECEIPT).unlink(missing_ok=True)
    before, run = _left(folder), StageFour()
    with pytest.raises(ValueError, match=KEEP_FIRST) as refused:
        run_direct_endpoint(folder, run=run)
    assert CHOSEN in str(refused.value) and run.asked == [] and _left(folder) == before
    (folder / CHOSEN).rename(folder / "我改過的.json")
    record = run_direct_endpoint(folder, run=run)
    assert record.chosen.reused == (broken == ORIGINAL) and (folder / "我改過的.json").read_bytes() == edited
    assert (folder / CHOSEN).read_bytes() != edited


@pytest.mark.parametrize("change", SLY)
@pytest.mark.parametrize("receipt", [True, False], ids=["有收據", "沒有收據"])
@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_retry_keeps_an_edit_that_compares_equal(folder: Path, broken: str, receipt: bool, change: str) -> None:
    """改的地方讀起來跟原本相等（``true`` 對 1.0、四捨五入就不見的小數、同名鍵後面那個蓋掉前面的）也是改過：停下、04 不開、一個檔都不變。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, broken)
    path = folder / CHOSEN
    path.write_text(SLY[change](path.read_text(encoding="utf-8")), encoding="utf-8")
    if not receipt:
        (folder / RECEIPT).unlink()
    before, run = _left(folder), StageFour()
    with pytest.raises(ValueError, match=KEEP_FIRST):
        run_direct_endpoint(folder, run=run)
    assert run.asked == [] and _left(folder) == before


@pytest.mark.parametrize("receipt", [True, False], ids=["有收據", "沒有收據"])
@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_a_reformatted_export_is_used_as_it_is(folder: Path, broken: str, receipt: bool) -> None:
    """只重排空白換行、1.0 寫成 1.00 不算改：重試做得完，那個檔一個位元不動，收據與終點紀錄記的就是它。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.result_documents import direct_finished, file_sha256

    _broken_off(folder, broken)
    path = folder / CHOSEN
    path.write_text(json.dumps(json.loads(path.read_bytes()), ensure_ascii=False, indent=2).replace(": 1.0,", ": 1.00,", 1) + "\n\n", encoding="utf-8")
    if not receipt:
        (folder / RECEIPT).unlink()
    before = path.read_bytes()
    record = run_direct_endpoint(folder, run=StageFour())
    assert record.chosen.reused == (broken == ORIGINAL) and path.read_bytes() == before and _previous(folder) == []
    assert json.loads((folder / RECEIPT).read_bytes())["sha256"] == record.exported_scheme_sha256 == file_sha256(path)
    assert direct_finished(folder, endpoint=True)


@pytest.mark.parametrize("content", [b"", b"{not json", b"\xff\xfe\x00", b'{"user": "keep my edits"}\n'], ids=["空的", "不是 JSON", "不是文字", "別的內容"])
def test_retry_keeps_an_export_it_cannot_recognise(folder: Path, content: bytes) -> None:
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, CHOSEN)
    (folder / CHOSEN).write_bytes(content)
    with pytest.raises(ValueError, match=KEEP_FIRST):
        run_direct_endpoint(folder, run=StageFour())
    assert (folder / CHOSEN).read_bytes() == content


@pytest.mark.parametrize("given", [False, True], ids=["重算", "沿用"])
def test_an_edit_made_while_waiting_is_kept_too(folder: Path, given: bool) -> None:
    """開頭核過、輪到要寫的那一刻才被改的也不蓋：重算與沿用兩條寫檔的路各自再核一次。"""
    from aosr.gradient.direct_finish import run_direct_endpoint
    from aosr.gradient.formal_04 import FormalRunFailed
    from aosr.gradient.formal_records import FormalVersion
    from aosr.reporting.result import SchemeResult
    from aosr.reporting.scheme import Scheme
    from tests.engine._formal_case import report_for

    _broken_off(folder, CHOSEN)
    edits, run = list[bytes](), StageFour()

    def meanwhile(scheme: Scheme, version: FormalVersion) -> SchemeResult | None:
        edits.append(_edit(folder / CHOSEN))
        return SchemeResult.model_validate_json(report_for(scheme.model_dump_json())) if given else None
    with pytest.raises(FormalRunFailed, match=KEEP_FIRST):
        run_direct_endpoint(folder, reuse=meanwhile, run=run)
    assert len(edits) == 1 and (folder / CHOSEN).read_bytes() == edits[0] and run.asked == []
    assert not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}


@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_an_edit_between_the_check_and_the_write_is_kept(folder: Path, monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    """核完、正在記收據的那一刻才改的也留著：不蓋掉、不拿改過的去算 04，也不替它寫 ``endpoint.json``。"""
    from aosr.gradient import direct_finish
    from aosr.gradient.formal_04 import FormalRunFailed
    from aosr.gradient.result_documents import write_json_atomic

    _broken_off(folder, broken)
    edits, run = list[bytes](), StageFour()

    def meanwhile(path: Path, value: BaseModel) -> None:
        write_json_atomic(path, value)
        if path.name == RECEIPT:
            edits.append(_edit(folder / CHOSEN))
    monkeypatch.setattr(direct_finish, "write_json_atomic", meanwhile)
    with pytest.raises(FormalRunFailed, match=KEEP_FIRST):
        direct_finish.run_direct_endpoint(folder, run=run)
    assert len(edits) == 1 and (folder / CHOSEN).read_bytes() == edits[0]
    assert json.loads(edits[0])["speakers"]["left"]["x"] == 1.01
    assert run.asked == [] and not {"endpoint.json", "endpoint-phase.json"} & {path.name for path in folder.iterdir()}


@pytest.mark.parametrize("given", [False, True], ids=["第一次匯出", "換掉舊內容"])
def test_a_file_that_appears_while_exporting_is_kept(folder: Path, monkeypatch: pytest.MonkeyPatch, given: bool) -> None:
    """核的時候那個名字空著（或舊內容剛移開），落地前一刻別人放了一個檔：留著那個檔，自己停下，不留暫存檔。"""
    from aosr.gradient import direct_finish
    from aosr.gradient.formal_04 import FormalRunFailed
    from aosr.gradient.result_documents import file_sha256

    theirs, link = b'{"user": "keep my edits"}\n', os.link
    if given:
        _broken_off(folder, CHOSEN)
        _edit(folder / CHOSEN)
        (folder / RECEIPT).write_text(json.dumps({"sha256": file_sha256(folder / CHOSEN)}), encoding="utf-8")
    names = {path.name for path in folder.iterdir()}

    def beaten(source: Path, target: Path) -> None:
        target.write_bytes(theirs)
        link(source, target)
    monkeypatch.setattr("os.link", beaten)
    run = StageFour()
    with pytest.raises(FormalRunFailed, match=KEEP_FIRST):
        direct_finish.run_direct_endpoint(folder, run=run)
    assert (folder / CHOSEN).read_bytes() == theirs and run.asked == []
    assert {path.name for path in folder.iterdir()} - names <= {CHOSEN, "formal-04", *(path.name for path in _previous(folder))}
    assert len(_previous(folder)) == given


def test_an_edit_while_the_earlier_export_is_moved_away_is_put_back(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """要換掉程式自己寫的舊內容，移開的前一刻才被人改：放回原位、停下，一個字都不少。"""
    from aosr.gradient import direct_finish
    from aosr.gradient.formal_04 import FormalRunFailed
    from aosr.gradient.result_documents import file_sha256

    _broken_off(folder, CHOSEN)
    _edit(folder / CHOSEN)
    (folder / RECEIPT).write_text(json.dumps({"sha256": file_sha256(folder / CHOSEN)}), encoding="utf-8")
    names, clear, edits = {path.name for path in folder.iterdir()}, direct_finish._clear_earlier_export, list[bytes]()

    def meanwhile(where: Path, content: bytes) -> None:
        edits.append(_edit(folder / CHOSEN))
        clear(where, content)
    monkeypatch.setattr(direct_finish, "_clear_earlier_export", meanwhile)
    with pytest.raises(FormalRunFailed, match=KEEP_FIRST):
        direct_finish.run_direct_endpoint(folder, run=StageFour())
    assert len(edits) == 1 and (folder / CHOSEN).read_bytes() == edits[0]
    assert {path.name for path in folder.iterdir()} - names <= {"formal-04"}


def _superseded(folder: Path) -> bytes:
    """現在那份匯出換成「程式早先寫的、內容跟這次不同」：收據記的就是它。"""
    from aosr.gradient.result_documents import file_sha256

    earlier = _edit(folder / CHOSEN)
    (folder / RECEIPT).write_text(json.dumps({"sha256": file_sha256(folder / CHOSEN)}), encoding="utf-8")
    return earlier


def test_an_export_the_program_wrote_itself_may_be_replaced(folder: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """跟收據一字不差的就是程式自己寫的：就算跟這次要寫的不同，也換成新的；舊的另存在旁邊，講出檔名。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, CHOSEN)
    earlier = _superseded(folder)
    run_direct_endpoint(folder, run=StageFour())
    (kept,) = _previous(folder)
    assert (folder / CHOSEN).read_bytes() != earlier == kept.read_bytes()
    assert kept.name in capfd.readouterr().err


@pytest.mark.parametrize("broken", [CHOSEN, ORIGINAL], ids=["重算", "沿用"])
def test_a_save_from_an_editor_still_open_is_never_lost(folder: Path, monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    """使用者早就開著舊的匯出，程式移開、核過之後才按存檔：存的字寫進移開的那一份，做完之後在資料夾裡還找得到。"""
    from aosr.gradient.direct_finish import run_direct_endpoint

    _broken_off(folder, broken)
    document = json.loads(_superseded(folder))
    document["speakers"]["left"]["x"] = 1.02
    saved, read, saves = json.dumps(document, ensure_ascii=False).encode(), Path.read_bytes, list[str]()
    with (folder / CHOSEN).open("r+b") as editor:
        inode = os.fstat(editor.fileno()).st_ino

        def while_moved(path: Path) -> bytes:
            content = read(path)
            if not saves and path.parent == folder and path.name != CHOSEN and path.stat().st_ino == inode:
                saves.append(path.name)
                editor.seek(0)
                editor.write(saved)
                editor.truncate()
                editor.flush()
                os.fsync(editor.fileno())
            return content
        monkeypatch.setattr(Path, "read_bytes", while_moved)
        run_direct_endpoint(folder, run=StageFour())
        links = os.fstat(editor.fileno()).st_nlink
    assert len(saves) == 1 and links >= 1
    assert [path.name for path in folder.iterdir() if path.is_file() and read(path) == saved] == saves
    assert json.loads(read(folder / CHOSEN))["speakers"]["left"]["x"] == 1.0


# ---- 匯出前核每一片的構造真的是它寫的那個代號（#2216） ----

@pytest.mark.parametrize(("name", "swapped", "said"), [
    (None, False, "x0@a 有樣板構造但沒有 preset id"), ("沒有這一種", False, "x0@a 的 preset 沒有這一種 不在"),
    ("hand_wool_on_wall", True, "x0@a 的樣板構造跟 preset hand_wool_on_wall 的構造不同")], ids=["沒有代號", "代號不在清單", "構造被換掉"])
def test_export_refuses_a_material_unlike_its_name(folder: Path, monkeypatch: pytest.MonkeyPatch, name: str | None, swapped: bool,
                                                   said: str) -> None:
    """排好的設計跟材料清單對不上就不匯出，講明是哪一片；沒被動過的照常匯出。"""
    from dataclasses import replace

    from aosr.gradient import direct_start, search_steps
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.materials.construction_models import AirLayer, Assembly
    from tests.engine._direct_case import CAVITY_M, wool

    real = cast(Callable[..., tuple[SurfaceDesign, ...]], search_steps.final_designs)
    other = Assembly(layers=(wool(9000.0), AirLayer(thickness_m=CAVITY_M)), backing="rigid")

    def tampered(*given: object, **options: object) -> tuple[SurfaceDesign, ...]:
        return tuple(replace(one, preset_id=name, material=other if swapped else one.material) if one.surface_id == "x0@a" else one
                     for one in real(*given, **options))
    found = direct_start.final_schemes(folder)
    assert found.chosen != found.original
    monkeypatch.setattr(direct_start, "final_designs", tampered)
    with pytest.raises(ValueError, match=said):
        direct_start.final_schemes(folder)
