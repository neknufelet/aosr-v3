"""第一階段網頁投影；數值與提醒答案由原始細算文件獨立重算。"""
from pathlib import Path
from datetime import datetime, timezone, tzinfo
from typing import Self
import fcntl
import json
import math
import os
import re
import time
import uuid

import pytest

from aosr.gui import search_view as view
from aosr.reporting.stage_one_result import wall_assumption_text
from aosr.runtime import configure_calculation_jax
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, SettingEntry, load_quality_targets
from aosr.scoring.low_frequency_decay_reference import LowFrequencyDecayReference, load_reference
from aosr.search import ledger
from aosr.search.run import SearchStatus
from aosr.search.store import SearchStore
from aosr.search.stage_one_shortlist import PARETO_NOTICE, SHELL_NOTICE, REAL_WALLS_NOTICE, VARIABLE_ROOM, FIXED_ROOM
from aosr.search.room_proportions import PROPORTION_EXPLANATION
from tests.engine.test_stage_one_shortlist import _finished, _numbers, _real_axes
from tests.engine.test_stage_one_pareto import _peeled
from tests.engine.test_room_proportions_shortlist import _expected, WARNING, LABELS
from aosr.physics.modal_convention import ModalKind
from aosr.reporting.modal_diagnosis_model import ModalDiagnosis
from aosr.reporting.scheme import Scheme, load_scheme
from aosr.search.stage_one_post_check_report import PRIORITY, PRIORITY_KEY, RELATIVE
from tests.engine._stage_one_post_check_cases import prepared
from tests.engine.test_search_stage_one_post_check import run
from tests.engine._search_run_cases import make_store
from tests.engine._seat_locked_cases import LOCKED


HEADINGS = ("試算編號", "角色", "搜尋名次", "細算名次", "帕累托", "細算狀態", "房間 長×寬×高（公尺）", "地板面積 m²", "容積 m³",
    "空殼 1 Hz 超低頻／中低頻／座位穩定度", "換回真牆 1 Hz 超低頻／中低頻／座位穩定度（只對照）", "比例提醒")


def blocks(store: SearchStore) -> dict[str, view.Block]:
    result = view.build_search_view(store.path, server_physics=store.identity.physics_identity,
        server_program=store.identity.program_fingerprint)
    return {block.key: block for block in result.blocks}


def proportion(values: tuple[float, ...]) -> str:
    hits = _expected(values[:3])
    details = []
    for kind, ratio, value, integer in hits:
        label = f"{LABELS[ratio]} {float(value):.6f}"
        if kind == "band":
            details.append(label + " 在建議比例帶 1.1·w/h ≤ l/h ≤ 4.5·w/h − 4 之外（ITU-R BS.1116-3；EBU Tech 3276）")
        elif kind == "below":
            details.append(label + " 達到建議上限 3（建議小於此值）（ITU-R BS.1116-3；EBU Tech 3276）")
        else:
            details.append(label + f" 在整數 {integer} 的 ±5% 內（EBU Tech 3276）")
    return "；".join((WARNING, *details)) if hits else "無"


@pytest.mark.parametrize("variable", [True, False])
def test_shortlist_every_cell_from_raw_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: bool) -> None:
    store = _finished(tmp_path, monkeypatch, variable=variable)
    raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
    seats = {seat["trial_number"]: seat for seat in raw["selection"]["candidates"]}
    ranks = {seat["trial_number"]: seat["refine_rank"] for seat in raw["results"]}
    top = [n for n, seat in seats.items() if "top_n" in seat["roles"]]
    order = sorted(top, key=lambda n: ranks[n]) + [n for n in seats if n not in top]
    points = {n: _numbers(store, n)[5:8] for n in top}
    layers = _peeled({n: (value[0], value[1], value[2]) for n, value in points.items()})
    expected = []
    for n in order:
        seat, values = seats[n], _numbers(store, n)
        names = {"top_n": f"前 N（搜尋第 {seat['search_rank']} 名）", "big_peak_control": "大峰對照", "far_control": "較遠對照"}
        layer = "無" if n not in top else "前緣" if layers[n] == 1 else f"第 {layers[n]} 層"
        expected.append((f"試算 {n}", "、".join(names[role] for role in seat["roles"]), str(seat["search_rank"]),
            str(ranks[n]) if n in top else "無", layer, "已計分", "×".join(f"{v:.6f}" for v in values[:3]),
            *(f"{v:.6f}" for v in values[3:5]), "／".join(f"{v:.6f}" for v in values[5:8]),
            "／".join(f"{v:.6f}" for v in _real_axes(store, n)) if n in top else "不適用", proportion(values)))
    shown = blocks(store)["shortlist"]
    assert shown.red == "warning_only"
    assert shown.title == f"入選清單（細算後；前 {raw['selection']['top_n']} 席照細算名次，對照列出來、不算入選）"
    # 沒取到的對照照摘要的原因接在說明行後面（這份設定沒有面積門檻，只會有大峰、較遠兩種）。
    missing = raw["selection"]["missing"]
    assert set(missing) <= {"big_peak_control", "far_control"}
    reasons = tuple(text for key, text in (("big_peak_control", f"本次未取得大峰對照：{missing.get('big_peak_control')}"),
        ("far_control", "本次未取得較遠對照，不因此判定較遠區不好（選席分界：離前牆至少 0.8 m，工程暫定）")) if key in missing)
    assert shown.lines == (PARETO_NOTICE, SHELL_NOTICE, REAL_WALLS_NOTICE, VARIABLE_ROOM if variable else FIXED_ROOM,
        PROPORTION_EXPLANATION, *reasons)
    table = shown.model_dump()["table"]
    assert table == {"headings": HEADINGS, "rows": tuple(expected)}
    result = view.build_search_view(store.path, server_physics="測試", server_program="測試")
    keys = [block.key for block in result.blocks]
    assert keys[keys.index("search-best") + 1:keys.index("crossover")] == ["shortlist"]
    assert result.scope_text == ("第一階段：" + ("房間尺寸與" if variable else "")
        + "喇叭、座位擺位一起搜尋，只算 20～300 Hz 有限元素")


def _refine_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str,
                  held: bool) -> tuple[SearchStore, dict[str, view.Block]]:
    """把細算文件改成指定狀態（不存在、壞掉或改狀態欄），照要求拿著或放開資料夾鎖，組一次網頁。"""
    store = _finished(tmp_path, monkeypatch)
    path = store.path / "stage_one_refine.json"
    raw = json.loads(path.read_bytes())
    if state == "absent":
        path.unlink()
    elif state == "broken":
        path.write_text("{")
    else:
        raw.update(state=state, message="第一階段細算原始原因")
        if state == "selected":
            raw["results"] = []
        path.write_text(json.dumps(raw))
    descriptor = store.open_folder_lock()
    try:
        if held:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return store, blocks(store)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("state,held,label", [("absent", False, "未開始"), ("selected", True, "進行中"),
    ("selected", False, "細算中斷："), ("done", False, "完成"), ("interrupted", False, "中斷"),
    ("failed", False, "失敗"), ("broken", False, "讀不到：")])
def test_refine_states_counts_reasons_and_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   state: str, held: bool, label: str) -> None:
    store, shown = _refine_shown(tmp_path, monkeypatch, state, held)
    assert next(line for line in shown["stage"].lines if line.startswith("細算：")).startswith("細算：" + label)
    result = view.build_search_view(store.path, server_physics="測試", server_program="測試")
    if not held:
        assert "細算：" + label in result.stage_text
    assert shown["stage"].warning == (state == "broken")
    assert shown["counts"].warning == (state == "broken")
    assert shown["reasons"].warning == (state == "broken")
    assert shown["shortlist"].warning == (state == "broken")
    assert not shown["modal"].warning and not shown["identity"].warning
    if state == "absent":
        assert shown["shortlist"].lines == ("還沒細算",)
        assert "table" not in shown["shortlist"].model_dump()
        assert "細算：未開始" in shown["counts"].lines
        assert "細算訊息原文：未開始" in shown["reasons"].lines
    elif state == "broken":
        assert shown["shortlist"].lines[0].startswith("入選清單讀不回：")
        assert "table" not in shown["shortlist"].model_dump()
        assert any("讀不到" in line for line in shown["counts"].lines)
        assert any("讀不到" in line for line in shown["reasons"].lines)
    else:
        raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
        assert "細算訊息原文：第一階段細算原始原因" in shown["reasons"].lines
        assert f"第一階段細算：前 {raw['selection']['top_n']} 席設定；共 {len(raw['selection']['candidates'])} 席（含對照）" in shown["counts"].lines
        for status, text in (("pending", "尚未完成"), ("scored", "已計分"), ("unassessed", "不可估"),
                             ("incomparable", "不能同表"), ("unreadable", "讀不回")):
            count = sum(seat["state"] == status for seat in raw["results"])
            if status == "pending":
                count += len(raw["selection"]["candidates"]) - len(raw["results"])
            assert f"{text} {count} 席" in shown["counts"].lines[-1]
    assert ("細算時間：未開始" if state == "absent" else "第一階段細算的時間還沒上網頁") in shown["timings"].lines
    assert not any("各輪細算" in line or "搜尋＋細算合計" in line for line in shown["timings"].lines)


@pytest.mark.parametrize("state,held,expected", [("failed", False, ["停止段落：細算失敗"]),
    ("interrupted", False, ["停止段落：細算中斷"]), ("selected", False, ["停止段落：細算"]), ("selected", True, []),
    ("done", False, [])])
def test_stage_one_refine_stop_section(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, held: bool,
                                       expected: list[str]) -> None:
    # 細算失敗或中斷時，停止原因那一塊要寫是細算那一段停的；在跑而沒有行程拿著資料夾時寫細算加原因；
    # 有行程在跑或已完成就沒有這一行（植錯存活補的）。
    _, shown = _refine_shown(tmp_path, monkeypatch, state, held)
    stops = [line for line in shown["reasons"].lines if line.startswith("停止段落：細算")]
    if state == "selected" and not held:
        # 在跑卻沒有行程拿著資料夾那一格，後面接原因原文（中斷或讀不到行程），只核分號前那一段。
        assert [line.split("；")[0] for line in stops if "；" in line] == expected
    else:
        assert stops == expected


@pytest.mark.parametrize("broken_wall", [False, True])
def test_assumption_order_and_wall_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken_wall: bool) -> None:
    store = _finished(tmp_path, monkeypatch)
    wall = wall_assumption_text(store.project)
    if broken_wall:
        def broken(project: object) -> str:
            raise ValueError("牆面假設損壞")
        monkeypatch.setattr(view, "wall_assumption_text", broken)
    shown = blocks(store)
    lines = shown["stage"].lines
    ideal = lines.index("未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同")
    assert lines[ideal + 1] == ("牆面假設讀不到：牆面假設損壞" if broken_wall else wall)
    assert lines[ideal + 2] == "低頻拖尾不進自動排名，入選後要另外檢查"
    assert shown["stage"].warning == broken_wall
    assert all(not block.warning for key, block in shown.items() if key != "stage")


def test_unknown_process_does_not_claim_refine_is_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _finished(tmp_path, monkeypatch)
    path = store.path / "stage_one_refine.json"
    raw = json.loads(path.read_bytes())
    raw.update(state="selected", results=[])
    path.write_text(json.dumps(raw))
    monkeypatch.setattr(view, "folder_process", lambda folder: view.Process(None, "判不出有沒有行程在跑：考卷原因"))
    shown = blocks(store)
    assert "細算：判不出有沒有行程在跑：考卷原因" in shown["stage"].lines
    assert "細算：進行中" not in "\n".join(shown["stage"].lines)
    assert shown["stage"].warning
    assert not shown["counts"].warning and not shown["shortlist"].warning


@pytest.mark.parametrize("damage", ["content", "unreadable"])
def test_invalid_refine_summary_does_not_hide_other_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    store = _finished(tmp_path, monkeypatch)
    path = store.path / "stage_one_refine.json"
    if damage == "content":
        path.write_text("{}")
    else:
        path.unlink()
        path.mkdir()
    shown = blocks(store)
    assert {key for key, block in shown.items() if block.warning} == {"stage", "counts", "shortlist", "reasons"}
    assert shown["shortlist"].lines[0].startswith("入選清單讀不回：")


def test_unscored_shortlist_cells_have_no_fabricated_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _finished(tmp_path, monkeypatch)
    path = store.path / "stage_one_refine.json"
    raw = json.loads(path.read_bytes())
    raw.update(state="selected", results=[])
    path.write_text(json.dumps(raw))
    table = blocks(store)["shortlist"].model_dump()["table"]
    assert sorted(row[0] for row in table["rows"]) == sorted(f"試算 {seat['trial_number']}" for seat in raw["selection"]["candidates"])
    for row in table["rows"]:
        assert row[3:6] == ("無", "無", "尚未完成；細算結果尚未完成")
        assert row[6:] == ("無", "無", "無", "無", "不適用", "無數值，不判") and len(row) == len(HEADINGS)


def test_second_stage_refine_artifacts_cannot_override_first_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _finished(tmp_path, monkeypatch)
    before = blocks(store)
    raw = json.loads(store.status_path.read_bytes())
    raw["refine"] = {"state": "failed", "message": "不應顯示的第二階段細算原因"}
    store.status_path.write_text(json.dumps(raw))
    (store.path / "refine.jsonl").write_text("{")
    after = blocks(store)
    for key in ("stage", "counts", "timings", "reasons", "shortlist", "modal"):
        assert after[key] == before[key]


def test_counts_include_each_nonzero_seat_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _finished(tmp_path, monkeypatch)
    path = store.path / "stage_one_refine.json"
    original = path.read_bytes()
    labels = {"pending": "尚未完成", "scored": "已計分", "unassessed": "不可估", "incomparable": "不能同表", "unreadable": "讀不回"}
    for state in labels:
        raw = json.loads(original)
        if state != "scored":
            raw["results"][0].update(state=state, score=None, refine_rank=None, reason="考卷席次狀態")
        path.write_text(json.dumps(raw))
        expected = "；".join(f"{label} {sum(seat['state'] == code for seat in raw['results'])} 席" for code, label in labels.items())
        assert blocks(store)["counts"].lines[-1] == expected


@pytest.mark.parametrize("state", ["absent", "running", "done", "broken", "one_file", "quiet"])
def test_post_check_summary_from_diagnosis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    # 真網頁 main 先做同一設定，避免在行程內直接組頁時誤認為舊模態程式。
    configure_calculation_jax()
    store = prepared(tmp_path, monkeypatch)
    if state != "absent":
        run(store, tmp_path / "child")
        path = store.path / "stage-one-check" / "summary.json"
        raw = json.loads(path.read_bytes())
        _vary_fixture([path.parent / seat["diagnosis_file"] for seat in raw["seats"]], quiet=state == "quiet")
        _damage(path, raw, state)
    shown = blocks(store)
    modal = shown["modal"]
    assert modal.red == "warning_only" and all(block.red is None for key, block in shown.items() if key not in ("modal", "shortlist"))
    assert modal.title == "入選後檢查（低頻模態診斷）"
    assert modal.warning == (state in ("broken", "one_file"))
    if state == "quiet":
        assert modal.table is not None and all(row[1:] == ("這一席沒有超線共振", "", "", "", "", "", "") for row in modal.table.rows)
    assert all(not block.warning for key, block in shown.items() if key != "modal")
    assert not any(word in "\n".join(modal.lines) for word in ("原方案：", "搜尋第一名：", "細算第一名：", "舊版模態程式"))
    if state == "absent":
        assert modal.lines == ("入選後檢查還沒做",) and modal.table is None
    elif state == "broken":
        assert "摘要讀不回" in modal.lines[0] and modal.table is None
    else:
        assert modal.table is not None
        expected_rows: list[tuple[str, ...]] = []
        assert modal.lines[0].startswith("入選後檢查狀態：" + ("開始過、沒有收尾紀錄" if state == "running" else "已收尾"))
        registry = load_quality_targets(config_path("quality_targets.toml"))
        reference = load_reference(registry.purpose(store.settings.purpose))
        threshold = _threshold(registry, store.settings.purpose)
        for seat in raw["seats"]:
            line = next(line for line in modal.lines if line.startswith(f"試算 {seat['trial_number']}／"))
            if seat["state"] == "running":
                assert "開始過、沒有收尾紀錄" in line and "未評估" in line
                continue
            if state == "one_file" and seat == raw["seats"][0]:
                assert "診斷文件讀不回" in line
                continue
            document = json.loads((path.parent / seat["diagnosis_file"]).read_bytes())
            modes = document["room_layer"]["modes"]
            exceeding = [mode for mode in modes if (target := reference.target_at(mode["frequency_hz"]).t60_s) is not None
                and mode["t60_s"] is not None and mode["t60_s"] > target]
            scheme = json.loads((store.path / seat["scheme_file"]).read_bytes())
            room = scheme["scene"]["room_m"]
            assert "×".join(f"{room[key]:.6f}" for key in ("Lx", "Ly", "Lz")) in line
            assert f"房間層：共振 {len(modes)} 個；超過參考線 {len(exceeding)} 個" in line
            seat_rows = _resonance_rows(f"試算 {seat['trial_number']}", ModalDiagnosis.model_validate(document),
                                        load_scheme(store.path / seat["scheme_file"]), reference, threshold)
            _assert_priority_count(line, seat_rows)
            expected_rows.extend(seat_rows)
        assert modal.table.rows == tuple(expected_rows) and modal.table.headings[0] == "席"
        target_line = reference.target
        low = target_line.extension[0] if target_line.extension is not None else target_line.frequencies_hz[0]
        assert modal.lines[-3:] == ("下表每一席列出超過聽感參考線的共振：先列優先組、再列其餘超線，組內照超出量排序（席的角色見上面各行）；"
            f"參考線範圍（{low:g}～{target_line.frequencies_hz[-1]:g} Hz）以外的共振未評估，只在上面計個數", PRIORITY.format(threshold=threshold), RELATIVE)


def test_post_check_without_diagnosed_seat_has_no_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 每席都不是「已診斷」（範圍外）：沒有超線表，也沒有表的說明行；每席那一行照樣列（植錯存活補題）。
    configure_calculation_jax()
    store = prepared(tmp_path, monkeypatch)
    run(store, tmp_path / "child", state="out_of_scope")
    raw = json.loads((store.path / "stage-one-check" / "summary.json").read_bytes())
    modal = blocks(store)["modal"]
    assert modal.table is None and not modal.warning
    assert RELATIVE not in modal.lines and not any(line.startswith("優先組＝") for line in modal.lines)
    assert not any(line.startswith("下表") for line in modal.lines)
    for seat in raw["seats"]:
        line = next(line for line in modal.lines if line.startswith(f"試算 {seat['trial_number']}／"))
        assert seat["state"] == "out_of_scope" and "房間層" not in line


def _damage(path: Path, raw: dict[str, object], state: str) -> None:
    """摘要整份壞、第一席還在跑、第一席的診斷文件壞；其他狀態不動。"""
    seats = raw["seats"]
    assert isinstance(seats, list)
    if state == "broken":
        path.write_text("{")
    elif state == "running":
        raw.update(state="running", message="正在逐席檢查")
        seats[0].update(state="running", diagnosis_file=None)
        path.write_text(json.dumps(raw))
    elif state == "one_file":
        (path.parent / seats[0]["diagnosis_file"]).write_text("{")


def _vary_fixture(files: list[Path], *, quiet: bool) -> None:
    """測試資料每一對的大小都一樣，喇叭拿錯座位也看不出來（審查抓到）：每一對的大小乘上隨配對號長的斜率，相對 dB 各不相同。
    quiet：每席的共振都壓到參考線以下（同一間房，要每席一起改），表上每席一列「沒有超線共振」。"""
    for file in files:
        document = json.loads(file.read_bytes())
        for k, pair in enumerate(document["placement_layer"]["pairs"]):
            pair["resonance_magnitude"] = [m * (1 + 0.05 * i * (k + 1)) for i, m in enumerate(pair["resonance_magnitude"])]
        if quiet:
            for mode in document["room_layer"]["modes"]:
                if mode["kind"] == "oscillating_resonance":
                    mode["t60_s"] = 0.01
        file.write_text(json.dumps(document))


def _assert_priority_count(line: str, rows: list[tuple[str, ...]]) -> None:
    """每席那一行以優先組個數收尾，零個時多一句提醒；個數從獨立重算的表列數來。"""
    priority = [row for row in rows if row[1] == "優先組"]
    assert line.endswith(f"；優先組 {len(priority)} 個" + ("" if priority else "（優先組為零，不表示沒有問題）"))


def _threshold(registry: QualityTargets, purpose: str) -> float:
    entry = registry.stage_one(purpose).entry(PRIORITY_KEY)
    assert isinstance(entry, SettingEntry) and isinstance(entry.value, float)
    return entry.value


def _resonance_rows(label: str, document: ModalDiagnosis, scheme: Scheme, reference: LowFrequencyDecayReference,
                    threshold: float) -> list[tuple[str, ...]]:
    """從診斷文件原始欄位重算：只有振盪共振、超出參考線的列，照超出量排；主位參與＝自己對同一配對最強那根的 20·log10。
    兩支喇叭的有限值取較大、不低於門檻的先列（優先組），其餘超線接在後面，兩組各自照超出量排。"""
    assert document.room_layer is not None and document.placement_layer is not None
    over = []
    for mode in document.room_layer.modes:
        target = reference.target_at(mode.frequency_hz).t60_s
        if mode.kind is ModalKind.RESONANCE and target is not None and mode.t60_s is not None and mode.t60_s > target:
            over.append((mode, mode.t60_s, target))
    over.sort(key=lambda item: (-(item[1] - item[2]), item[0].frequency_hz, item[0].mode_index))
    roles = {channel.speaker_id: channel.role for channel in scheme.channel_group.channels}
    pairs = [pair for pair in document.placement_layer.pairs if pair.receiver_id == scheme.receiver_set.primary.receiver_id]
    first: list[tuple[str, ...]] = []
    rest: list[tuple[str, ...]] = []
    for mode, t60, target in over:
        parts, finite = [], []
        for pair in pairs:
            own = dict(zip(pair.resonance_indices, pair.resonance_magnitude, strict=True))[mode.mode_index]
            strongest = max(pair.resonance_magnitude)
            name = {"left": "左聲道喇叭", "right": "右聲道喇叭"}[roles[pair.speaker_id]]
            if own != 0 and strongest != 0:
                finite.append(20 * math.log10(own / strongest))
            parts.append(f"{name} " + (f"{finite[-1]:.1f}" if own != 0 and strongest != 0 else "無有限相對值"))
        group = first if finite and max(finite) >= threshold else rest
        group.append((label, "優先組" if group is first else "其餘超線", f"{mode.frequency_hz:.2f}", f"{t60:.3f}", f"{target:.3f}",
                      f"{t60 - target:.3f}", "／".join(parts), "尚未確認"))
    return [*first, *rest] or [(label, "這一席沒有超線共振", "", "", "", "", "", "")]


def second_stage(tmp_path: Path, locked: bool) -> SearchStore:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=2 if locked else 1))
        store, _ = make_store(tmp_path, layout_changes=LOCKED if locked else None)
    ledger.create_for(store)
    store.status_path.write_text(SearchStatus(state="budget_exhausted", message="考卷停止原因").model_dump_json())
    for path in (store.status_path, store.ledger_path):
        os.utime(path, (1700000000, 1700000000))
    return store


class UtcClock(datetime):
    """顯示時區固定在輸入端；不遮 JSON 裡的任何時間文字。"""

    def astimezone(self, tz: tzinfo | None = None) -> Self:
        return super().astimezone(timezone.utc if tz is None else tz)


def masked_json(store: SearchStore, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(time, "time", lambda: 1700000060.)
    monkeypatch.setattr(view, "datetime", UtcClock)
    monkeypatch.setattr(view, "folder_process", lambda path: view.Process(False, "沒有計算行程拿著這個資料夾"))
    output = view.build_search_view(store.path, server_physics="現在物理", server_program="現在程式").model_dump_json()
    return re.sub(r"-?\d+\.\d+", "#", output)


# dc475264 的 git archive 副本，兩種自建第二階段資料各獨立跑兩次相同才釘。
# 副本放在 PYTHONPATH 最前端，呼叫 second_stage 建一般與座位鎖定資料夾；
# 兩個新行程讀同一份資料，呼叫 masked_json，兩份 JSON 用 cmp 核相同後才錄入下表。
# 代號、檔案時間、顯示時鐘與時區在輸入端固定；輸出只遮小數，其餘逐字比。
SECOND_STAGE = {'False': '{"search_id":"00000000000000000000000000000001","name":"reference-room-original","fetched_text":"22:14:20","stage_text":"搜尋：因預算停止；第 1 輪；細算：未開始","blocks":[{"key":"stage","title":"目前階段","lines":["沒有計算行程拿著這個資料夾","搜尋：因預算停止；第 1 輪","細算：未開始","外圈結論：未判定","品質合格：本頁未判定；停止或細算完成不代表品質合格，也不是最終推薦","未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同"],"warning":false},{"key":"counts","title":"候選處理數量","lines":["問過 0 題（到狀態最後存檔為止）","算完 0 個；不合法 0 個","不合法各原因數：沒有","被淘汰或排除 0 個；各區數：沒有","細算帳：還沒有（細算還沒開始）"],"warning":false},{"key":"timings","title":"已用時間","lines":["到最後一次存檔為止；不是目前行程的即時計時","這個搜尋資料夾沒有時間紀錄（加上時間紀錄之前開的搜尋）","各輪搜尋花的時間：沒有紀錄（還沒跑，或是加上時間紀錄之前的程式跑的）","各輪細算花的時間：沒有紀錄（還沒跑，或是加上時間紀錄之前的程式跑的）","這個搜尋資料夾沒有時間紀錄（加上時間紀錄之前開的搜尋）"],"warning":false},{"key":"updated","title":"最後更新時間","lines":["最後更新：2023-11-14 22:13:20 UTC；距今 1 分 0 秒"],"warning":false},{"key":"search-best","title":"搜尋最佳","lines":["本次預算內最佳：沒有取得篩選分數的候選"],"warning":false},{"key":"refine-best","title":"細算最佳","lines":["尚無可排名的細算第一名"],"warning":false},{"key":"crossover","title":"300 Hz 交接敏感度（不改名次）","lines":["只看換接法時名次會不會變，正式接法、分數與名次不變","交接影響尚未驗證","未開始（搜尋正常收尾後才補）","距離近不等於聲音接近；這裡只看算法選擇對排名的影響，不是誤差界，也不是聽感比較"],"warning":false},{"key":"stability","title":"擺位穩定性（±2 公分，不改名次）","lines":["這場搜尋沒有擺位穩定性結果（這一段在 #699 合併後才有）"],"warning":false},{"key":"reasons","title":"停止或失敗原因","lines":["搜尋訊息原文：考卷停止原因","細算訊息原文：細算未開始：還沒有任何候選用驗證軸細算"],"warning":false},{"key":"modal","title":"低頻模態診斷（不計分）","lines":["不計分、不改名次；搜尋結果與外圈結論不受診斷影響","原方案：未開始（搜尋正常收尾後才補）","搜尋第一名：未開始（搜尋正常收尾後才補）","細算第一名：未開始（搜尋正常收尾後才補）","其他座位與完整排序放進結果清單後到網頁結果頁看"],"warning":false},{"key":"identity","title":"身分","lines":["伺服器現在的物理身分：現在物理","伺服器程式指紋：現在程式","資料夾物理身分：phys-v1:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","資料夾程式指紋：calc-v1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","這場搜尋用的是較舊的程式（指紋與伺服器不同；這是備查資訊）","這場搜尋的物理身分與伺服器不同（備查資訊）"],"warning":false}],"best_default":"search","best_versions":{"search":{"which":"search","candidate":"","result_file":"","version":"讀不到：尚無搜尋第一名","error":"讀不到：尚無搜尋第一名"},"refine":{"which":"refine","candidate":"","result_file":"","version":"讀不到：尚無細算第一名","error":"讀不到：尚無細算第一名"}}}', 'True': '{"search_id":"00000000000000000000000000000002","name":"reference-room-original","fetched_text":"22:14:20","stage_text":"搜尋：因預算停止；第 1 輪；細算：未開始","blocks":[{"key":"stage","title":"目前階段","lines":["沒有計算行程拿著這個資料夾","搜尋：因預算停止；第 1 輪","細算：未開始","外圈結論：未判定","品質合格：本頁未判定；停止或細算完成不代表品質合格，也不是最終推薦","未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同","座位：鎖定在原方案主位，只搜離前牆與間距，聆聽距離由座位推出"],"warning":false},{"key":"counts","title":"候選處理數量","lines":["問過 0 題（到狀態最後存檔為止）","算完 0 個；不合法 0 個","不合法各原因數：沒有","被淘汰或排除 0 個；各區數：沒有","細算帳：還沒有（細算還沒開始）"],"warning":false},{"key":"timings","title":"已用時間","lines":["到最後一次存檔為止；不是目前行程的即時計時","這個搜尋資料夾沒有時間紀錄（加上時間紀錄之前開的搜尋）","各輪搜尋花的時間：沒有紀錄（還沒跑，或是加上時間紀錄之前的程式跑的）","各輪細算花的時間：沒有紀錄（還沒跑，或是加上時間紀錄之前的程式跑的）","這個搜尋資料夾沒有時間紀錄（加上時間紀錄之前開的搜尋）"],"warning":false},{"key":"updated","title":"最後更新時間","lines":["最後更新：2023-11-14 22:13:20 UTC；距今 1 分 0 秒"],"warning":false},{"key":"search-best","title":"搜尋最佳","lines":["本次預算內最佳：沒有取得篩選分數的候選"],"warning":false},{"key":"refine-best","title":"細算最佳","lines":["尚無可排名的細算第一名"],"warning":false},{"key":"crossover","title":"300 Hz 交接敏感度（不改名次）","lines":["只看換接法時名次會不會變，正式接法、分數與名次不變","交接影響尚未驗證","未開始（搜尋正常收尾後才補）","距離近不等於聲音接近；這裡只看算法選擇對排名的影響，不是誤差界，也不是聽感比較"],"warning":false},{"key":"stability","title":"擺位穩定性（±2 公分，不改名次）","lines":["這場搜尋沒有擺位穩定性結果（這一段在 #699 合併後才有）"],"warning":false},{"key":"reasons","title":"停止或失敗原因","lines":["搜尋訊息原文：考卷停止原因","細算訊息原文：細算未開始：還沒有任何候選用驗證軸細算"],"warning":false},{"key":"modal","title":"低頻模態診斷（不計分）","lines":["不計分、不改名次；搜尋結果與外圈結論不受診斷影響","原方案：未開始（搜尋正常收尾後才補）","搜尋第一名：未開始（搜尋正常收尾後才補）","細算第一名：未開始（搜尋正常收尾後才補）","其他座位與完整排序放進結果清單後到網頁結果頁看"],"warning":false},{"key":"identity","title":"身分","lines":["伺服器現在的物理身分：現在物理","伺服器程式指紋：現在程式","資料夾物理身分：phys-v1:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","資料夾程式指紋：calc-v1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","這場搜尋用的是較舊的程式（指紋與伺服器不同；這是備查資訊）","這場搜尋的物理身分與伺服器不同（備查資訊）"],"warning":false}],"best_default":"search","best_versions":{"search":{"which":"search","candidate":"","result_file":"","version":"讀不到：尚無搜尋第一名","error":"讀不到：尚無搜尋第一名"},"refine":{"which":"refine","candidate":"","result_file":"","version":"讀不到：尚無細算第一名","error":"讀不到：尚無細算第一名"}}}'}


@pytest.mark.parametrize("state", ["skipped", "failed", "room_differs", "failed_then_stopped", "unexpected_error"])
def test_post_check_red_follows_states_not_reason_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    # 寫入端照規矩跳過細算結果讀不回的那一席，原因原文寫「讀不回」：不是這一塊的檢查失敗；診斷真的失敗才標紅。
    configure_calculation_jax()
    store = prepared(tmp_path, monkeypatch)
    if state == "skipped":
        store.refine_result_path(8).unlink()
    if state == "unexpected_error":
        # 寫入端在診斷途中遇到意外錯誤：摘要收成「有診斷失敗」，卻沒有任何一席是失敗；整塊照樣要紅（植錯存活補的）。
        from aosr.search import stage_one_post_check as module
        def broken(*args: object, **kwargs: object) -> None:
            raise OSError("disk failure")
        monkeypatch.setattr(module, "_diagnose", broken)
        with pytest.raises(OSError, match="disk failure"):
            run(store, tmp_path / "child")
    else:
        run(store, tmp_path / "child", state="failed" if state.startswith("failed") else "diagnosed_not_scored",
            stop_after=state == "failed_then_stopped")
    raw = json.loads((store.path / "stage-one-check" / "summary.json").read_bytes())
    if state == "failed_then_stopped":
        # 第一席診斷失敗之後收到停止：摘要收成「已停止」不是「有診斷失敗」，失敗那一席照樣要紅（植錯存活補的）。
        assert raw["state"] == "stopped" and [seat["state"] for seat in raw["seats"]][:2] == ["failed", "stopped"]
    if state == "unexpected_error":
        assert raw["state"] == "failed" and "failed" not in [seat["state"] for seat in raw["seats"]]
    if state == "room_differs":
        # 第二席的房間層被改過、其他欄位合法：跟命令列一樣算那一席讀不回（同一道核對）。
        target = store.path / "stage-one-check" / raw["seats"][1]["diagnosis_file"]
        doc = json.loads(target.read_bytes())
        doc["room_layer"]["modes"][1]["t60_s"] = 20.
        target.write_text(json.dumps(doc))
    modal = blocks(store)["modal"]
    assert modal.warning == (state != "skipped")
    for seat in raw["seats"]:
        line = next(line for line in modal.lines if line.startswith(f"試算 {seat['trial_number']}／"))
        scheme = json.loads((store.path / seat["scheme_file"]).read_bytes())
        dimensions = "×".join(f"{scheme['scene']['room_m'][key]:.6f}" for key in ("Lx", "Ly", "Lz"))
        if state == "failed" or (state == "failed_then_stopped" and seat == raw["seats"][0]):
            assert seat["state"] == "failed"
            assert line.endswith(f"：失敗；{seat['reason_text']}；房間 長×寬×高（公尺）：{dimensions}")
        elif state == "failed_then_stopped":
            assert seat["state"] == "stopped" and line.endswith(f"；{seat['reason_text']}；房間層尚無可讀診斷，未評估")
        elif state == "unexpected_error":
            assert seat["state"] in ("running", "not_started") and line.endswith("；房間層尚無可讀診斷，未評估")
        elif state == "room_differs" and seat == raw["seats"][1]:
            assert line.endswith("：失敗；診斷文件讀不回或內容不完整：這一席的房間層跟上面那份不同，不能共用同一張超線表")
        elif state == "skipped" and seat == raw["seats"][0]:
            assert seat["state"] == "skipped" and "讀不回" in seat["reason_text"]
            assert line == f"{line.split('：')[0]}：跳過；{seat['reason_text']}；房間層尚無可讀診斷，未評估"
        else:
            assert seat["state"] == "diagnosed_not_scored" and f"房間 長×寬×高（公尺）：{dimensions}；房間層：共振 " in line


STALE = "外圈結論：未判定（判定之後第一階段細算的狀態又變了）"


@pytest.mark.parametrize("state,held,expected", [("done", False, "外圈結論：細算完成"), ("failed", False, STALE),
    ("interrupted", False, STALE), ("absent", False, STALE), ("broken", False, STALE), ("selected", True, STALE),
    ("selected", False, "外圈結論：未判定（計算行程未確認）")])
def test_outer_conclusion_expires_when_stage_one_refine_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                state: str, held: bool, expected: str) -> None:
    # 外圈快照只記第二階段的細算：第一階段細算重跑、失敗或讀不回之後，舊的「細算完成」不准跟新的細算行並存（審查反例）。
    from aosr.search.outer import conclude
    store = _finished(tmp_path, monkeypatch)
    conclude(store, SearchStatus.model_validate_json(store.status_path.read_bytes()), "complete")
    path = store.path / "stage_one_refine.json"
    raw = json.loads(path.read_bytes())
    if state == "absent":
        path.unlink()
    elif state == "broken":
        path.write_text("{")
    else:
        path.write_text(json.dumps(raw | {"state": state}))
    # 重跑中（selected）有行程拿著資料夾時也不准留著舊的「細算完成」（複查反例）。
    descriptor = store.open_folder_lock()
    try:
        if held:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lines = blocks(store)["stage"].lines
    finally:
        os.close(descriptor)
    outer = [line for line in lines if line.startswith(("外圈結論：", "先前結論"))]
    assert outer == ([expected] if state == "done" else [expected, "先前結論（已過期）：細算完成"])


def test_unreadable_post_check_folder_only_breaks_its_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 入選後檢查的資料夾沒有權限時，只壞最後更新那一行與入選後檢查那一塊，整頁照樣組得出來（審查反例：exists() 會拋權限錯誤）。
    configure_calculation_jax()
    store = prepared(tmp_path, monkeypatch)
    run(store, tmp_path / "child")
    folder = store.path / "stage-one-check"
    folder.chmod(0)
    try:
        shown = blocks(store)
    finally:
        folder.chmod(0o755)
    # 最後更新照既有規矩：讀得到別的檔就不整塊標紅，讀不到的那一行寫出來（畫面照「讀不到」標紅那一行）。
    name = (folder / "summary.json").relative_to(store.path).as_posix()
    assert any(line.startswith(f"{name}：讀不到") for line in shown["updated"].lines)
    assert shown["modal"].warning and shown["modal"].lines[0].startswith("入選後檢查摘要讀不回或內容不完整")
    assert not any(block.warning for key, block in shown.items() if key != "modal")


def test_updated_follows_stage_one_refine_and_post_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 細算與入選後檢查各跑幾十分鐘、只寫自己的檔：最後更新時間要跟著它們動，不能停在搜尋收尾那一刻。
    configure_calculation_jax()
    store = prepared(tmp_path, monkeypatch)
    run(store, tmp_path / "child")
    refine, summary = store.path / "stage_one_refine.json", store.path / "stage-one-check" / "summary.json"
    base = int(time.time()) - 3600
    for file, offset in ((store.path / "status.json", 0), (store.path / "ledger.jsonl", 0), (refine, 600), (summary, 1200)):
        os.utime(file, (base + offset, base + offset))
    # 兩個檔依序拿掉（還沒做的檔本來就不存在）：最新時間跟著退回，也不寫讀不到。
    for newest, later in ((base + 1200, summary), (base + 600, refine), (base, None)):
        updated = blocks(store)["updated"]
        assert updated.lines[0].startswith(f"最後更新：{datetime.fromtimestamp(newest).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        assert updated.lines[1:] == () and not updated.warning
        if later is not None:
            later.unlink()


def test_search_list_reads_stage_one_refine_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _finished(tmp_path, monkeypatch)
    searches = view.list_searches(store.path.parent)["searches"]
    assert isinstance(searches, list)
    item = next(item for item in searches if item["search_id"] == store.path.name)
    assert "細算：完成" in item["stage_text"] and "細算：未開始" not in item["stage_text"]
    assert item["stage_text"] == "；".join(blocks(store)["stage"].lines[:3])


@pytest.mark.parametrize("locked", [False, True])
def test_second_stage_json_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked: bool) -> None:
    store = second_stage(tmp_path, locked)
    assert masked_json(store, monkeypatch) == SECOND_STAGE[str(locked)]
