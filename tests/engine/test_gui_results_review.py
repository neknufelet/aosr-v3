"""#1468 結果頁與原牆基準那一線的審查留下（函式層考卷）：第三階段預覽、原方案比對、改善表的提醒標記。

資料全是考卷自己編的：方案用現有工作考卷那份小房間與 109 號房的示範方案，材料用考卷自己的構造；服務是替身、不開真搜尋。
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui import gradient_jobs, zone_construction
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.zone_construction import ImpedanceWalls
from aosr.gui.zone_result import OriginalWalls
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._registry_text import purpose_count
from tests.engine.test_gui_gradient_jobs import FakeLauncher, _scheme
from tests.engine.test_gui_vpr_results import plain as plain


def test_original_walls_are_checked_with_the_capability_table_the_jobs_were_given(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1532-L4：第三階段的深度檢查比原方案時，六面阻抗的驗證要用網頁交給 ``GradientJobs`` 的那一張能力表
    （``capabilities``，能力與驗證範圍表），不是每次自己去磁碟讀預設那一張。修前 ``comparison_walls``（取原牆來比）
    不帶表，``validate_original_walls`` 就讀 ``config_path("capabilities.toml")``。"""
    table = tmp_path / "given-capabilities.toml"
    table.write_bytes(config_path("capabilities.toml").read_bytes())
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    original = _scheme("whole").model_copy(update={"scheme_id": "original"})
    assert original.scene.impedance_pa_s_per_m_by_wall is not None
    (data_dir / "schemes" / "original.json").write_text(original.model_dump_json(), encoding="utf-8")
    jobs = GradientJobs(data_dir, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=table,
                        scheme_lock=threading.RLock())
    loaded: list[Path] = []

    def spy(path: Path) -> object:
        loaded.append(Path(path).resolve())
        return load_capabilities(path)

    monkeypatch.setattr(zone_construction, "load_capabilities", spy)
    monkeypatch.setattr(gradient_jobs, "load_capabilities", spy)
    walls = jobs._read_original("original")
    assert isinstance(walls, ImpedanceWalls) and dict(walls.by_wall) == original.scene.impedance_pa_s_per_m_by_wall
    assert loaded and set(loaded) == {table.resolve()}, loaded


def _preview_with_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, swap: bool) -> tuple[dict[str, object], int]:
    """109 號房 x0 切出 z1、固定成考卷自編的裸構造（剛背，深 0.063 m）、上限 0.1 m，指原方案 before（六面整面原牆）。
    ``swap``：原方案第一次被讀完之後，before 換成跟現在逐位相同的那一份（模擬兩讀之間另一個分頁存回原方案）。
    回這一次預覽的回覆與原方案被讀了幾次。"""
    from aosr.gui.material_editor import user_library_path
    from aosr.materials import library
    from tests.engine._construction_cases import construction
    from tests.engine._surface_zone_cases import room109_document
    from tests.engine.test_gui_gradient_jobs import _jobs
    from tests.engine.test_gui_zone_limits import _ENTRY, _cut, _design, _scheme as zone_scheme, _zones
    from aosr.gui.gradient_plan import GradientRequest

    entry = construction("rigid")
    current = _cut(None)
    z1 = next(zone for zone in _zones(current)["x0"] if zone["id"] == "z1")
    z1["material"] = {"kind": "assembly", "backing": "rigid", "layers": entry["layers"]}
    design = _design(original_scheme_id="before", zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.1},
                                                                "auto1": {"mode": "search"}}})
    (tmp_path / "schemes").mkdir(parents=True)
    (tmp_path / "designs").mkdir()
    before = tmp_path / "schemes" / "before.json"
    before.write_text(zone_scheme(room109_document("before")).model_dump_json(), encoding="utf-8")
    (tmp_path / "schemes" / "room109.json").write_text(zone_scheme(current).model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    user_library_path(tmp_path).write_text(library.dump_user_library((_ENTRY.validate_python(entry),)), encoding="utf-8")
    same = zone_scheme(current | {"scheme_id": "before"}).model_dump_json()
    real = zone_construction.read_original
    reads: list[str] = []

    def counted(data_dir: Path, name: str, lock: AbstractContextManager[object],
                resolve: Callable[[Scheme], OriginalWalls | ImpedanceWalls]) -> object:
        reads.append(name)
        answer = real(data_dir, name, lock, resolve)
        if swap:
            before.write_text(same, encoding="utf-8")
        return answer

    monkeypatch.setattr(gradient_jobs, "read_original", counted)
    preview = _jobs(tmp_path, FakeLauncher()).preview("room109", GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    return preview, len(reads)


def test_one_preview_reads_the_original_scheme_once_and_answers_from_that_one_copy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1285-3：預覽建計畫、量固定區深度（``fixed_depths``）、畫房間圖（``zone_map``）各自讀一次原方案，兩讀之間原方案被
    存回別的內容，同一份回覆就前後矛盾（計畫照第一份判、深度明細照第二份講）。改成一次預覽只讀一份原方案、三處共用：
    兩讀之間換掉原方案，回覆要跟原方案一直沒換的那一次逐格相同。"""
    steady, steady_reads = _preview_with_original(tmp_path / "steady", monkeypatch, swap=False)
    swapped, swapped_reads = _preview_with_original(tmp_path / "swapped", monkeypatch, swap=True)
    assert (steady_reads, swapped_reads) == (1, 1)
    assert {key: value for key, value in swapped.items() if key != "surrogate"} == \
        {key: value for key, value in steady.items() if key != "surrogate"}


# 用途沒登記那一句（前牆命中）：預覽拒收與每一跑「注意」的「為什麼」都是這一句（#1468 結果頁線審查第 1 條）：白話列出
# 登記過的用途（給人看的名字，跟比較頁同一張表），不出現「品質登記簿」這類內部用語、不叫人手改方案檔。
_UNREGISTERED_PURPOSE = ("前牆有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造，但這份方案的「方案用途」沒有登記，"
                         "查不到「低頻頻響」那一類算到哪裡，判斷不了這一跑的分數能不能信。"
                         "登記過的用途只有：「專用兩聲道聆聽室」、「專業控制室（RFZ）」。")


def test_the_unregistered_purpose_sentence_shows_no_purpose_code() -> None:
    """用途沒登記那一句列出的每一個登記用途都印給人看的名字，不露英文代號（#1468 結果頁線審查第 1 條）：
    登記簿第一階段那幾段的用途逐一核過，新增用途沒補名字就紅。"""
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui import reference_only

    registered = [section.name for section in load_quality_targets(config_path("quality_targets.toml")).stage_one_sections]
    assert registered
    sentence = str(reference_only.PurposeNotRegistered(["前牆"], registered))
    assert not [name for name in registered if name in sentence], sentence
    assert "dedicated_two_channel_listening_room" not in sentence and "「專用兩聲道聆聽室」" in sentence


def _unregistered(*paths: Path) -> None:
    """把這幾份方案檔（方案本身、或某一跑的方案快照）的方案用途換成登記簿沒有的那一個。"""
    import json

    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        document["purpose"] = "unregistered_room_kind"
        path.write_text(json.dumps(document), encoding="utf-8")


def test_an_unregistered_purpose_gets_a_plain_refusal_in_the_preview_and_a_note_in_the_run(tmp_path: Path) -> None:
    """#1223-a：方案有「鋼板直接貼在棉上」的構造、用途卻不在品質登記簿（方案模型只要求非空）。修前預覽與每一跑的明細
    查登記簿第一階段那一段拋 KeyError（查無鍵），兩條路由都回 500。預覽要回看得懂的 400；明細照回進度與紀錄，
    「注意」那一格改講判斷不了，不默默拿掉。開跑現在也拒收（#1468 結果頁線審查第 2 條），所以明細那一半照「開跑之後
    用途才對不上」的跑：用登記過的用途開跑，再把方案與這一跑的方案快照換成沒登記的用途。"""
    import json

    from aosr.gui.gradient_follow import _answer as follow_answer
    from aosr.gui.gradient_plan import GradientRequest
    from starlette.responses import JSONResponse
    from tests.engine._bonded_backing_cases import BONDED_VPR
    from tests.engine.test_gui_gradient_follow import _follow
    from tests.engine.test_gui_gradient_jobs import NAME, _data, _jobs
    from tests.engine.test_gui_vpr_stage3 import _put

    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    job_id = str(jobs.start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _unregistered(data_dir / "schemes" / f"{NAME}.json", data_dir / gradient_jobs.JOBS_DIR / job_id / "scheme.json")
    refused = gradient_jobs._answer(lambda: jobs.preview(NAME, GradientRequest()))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert isinstance(refused, JSONResponse) and refused.status_code == 400
    message = json.loads(bytes(refused.body))["error"]
    assert message == _UNREGISTERED_PURPOSE, message
    detail = follow_answer(lambda: _follow(data_dir, launcher).detail(job_id))
    assert isinstance(detail, dict) and detail["job_id"] == job_id
    note = detail["reference_only"]
    assert isinstance(note, dict) and set(note) == {"sentence", "why_label", "why"}
    assert str(note["sentence"]).startswith("前牆有 VPR") and "判斷不了" in str(note["sentence"])
    assert "方案用途" in str(note["why"]) and "unregistered_room_kind" not in str(note["why"])
    assert note["why"] == _UNREGISTERED_PURPOSE


def test_start_refuses_an_unregistered_purpose_like_the_preview_and_launches_nothing(tmp_path: Path) -> None:
    """#1468 結果頁線審查第 2 條：用途沒登記的 VPR 方案，預覽回 400，開跑卻照收、開了一跑。開跑要套同一個檢查
    （``reference_only.scheme_stage_three_block``）：同樣的狀態碼與同一句，不開跑、不留下這一跑的資料夾。"""
    import json

    from aosr.gui.gradient_plan import GradientRequest
    from starlette.responses import JSONResponse
    from tests.engine._bonded_backing_cases import BONDED_VPR
    from tests.engine.test_gui_gradient_jobs import NAME, _data, _jobs
    from tests.engine.test_gui_vpr_stage3 import _put

    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    _unregistered(data_dir / "schemes" / f"{NAME}.json")
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    preview = gradient_jobs._answer(lambda: jobs.preview(NAME, GradientRequest()))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    started = gradient_jobs._answer(lambda: jobs.start(NAME, GradientRequest()))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert isinstance(preview, JSONResponse) and isinstance(started, JSONResponse), started
    assert (preview.status_code, started.status_code) == (400, 400)
    assert json.loads(bytes(started.body)) == json.loads(bytes(preview.body)) == {"error": _UNREGISTERED_PURPOSE}
    assert launcher.launched == []
    assert list((data_dir / gradient_jobs.JOBS_DIR).iterdir()) == []


# 改善表預期被標的五類（同 test_gui_vpr_stage3.MARKED_ROWS，類別代號 → 列上印的名字）。
_MARKED = ("timbre_balance", "listening_area_stability", "low_frequency_response", "reverberation", "channel_matching")


def _zero_weights(path: Path, categories: tuple[str, ...]) -> Path:
    """一份考卷自己的品質登記簿：照產品那一份，只把 ``ranking.category_weights``（類別權重）裡指名的幾類改成 0。"""
    lines = config_path("quality_targets.toml").read_text(encoding="utf-8").splitlines()
    inside, name, changed = False, None, 0
    for index, line in enumerate(lines):
        if line.startswith("key = "):
            inside = line == 'key = "ranking.category_weights"'
        elif line.startswith("name = "):
            name = line.removeprefix("name = ").strip('"')
        elif inside and line.startswith("value = ") and name in categories:
            lines[index], changed = "value = 0.0", changed + 1
    assert changed == len(categories) * purpose_count("\n".join(lines))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_total_is_not_marked_when_every_marked_category_weighs_zero(plain: SchemeResult, tmp_path: Path) -> None:
    """#1223-c：被標「含界線以下」的五類在登記簿裡權重全設 0（合法，總分裡它們的加權貢獻全是 0），只剩反射與回聲算進總分。
    修前「算進總分的類別」收了設計那一邊全部有代價的類別，沒看權重，總分那一列照標；權重 0 的類別不算進總分。"""
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui.zone_result import improvement
    from tests.engine._bonded_backing_cases import BONDED_VPR
    from tests.engine.test_gui_vpr_results import _saved, _zone
    from tests.engine.test_gui_vpr_stage3 import MARKED_ROWS, _renamed

    registry = load_quality_targets(_zero_weights(tmp_path / "quality_targets.toml", _MARKED))
    view = improvement(_saved(plain, {"xL": _zone(BONDED_VPR)}), _renamed(plain, "zone-base"), registry)
    assert view.total is not None
    reference = view.model_dump(mode="json")["reference_only"]
    assert reference["rows"] == MARKED_ROWS, reference["rows"]


def test_the_reverberation_band_edge_comes_from_the_scoring_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1523-r2：殘響逐帶目標那一格（中心頻率）換成八度帶下緣，要照評分那一支算八度帶的函式
    （``aosr.scoring.reverberation.octave_band_range``），不自己再寫一次「除以根號二」；評分改了帶寬，標記要跟著動。
    考卷把那一支換成另一種帶寬，看下緣有沒有跟著變。"""
    from aosr.config.quality_targets import SettingEntry, load_quality_targets
    from aosr.gui import reference_only
    from aosr.scoring import reverberation
    from tests.engine.test_gui_vpr_results import PURPOSE

    section = load_quality_targets(config_path("quality_targets.toml")).purpose(PURPOSE)
    key = "reverberation.target_band_centers_hz"
    entry = section.entry(key)
    assert isinstance(entry, SettingEntry) and isinstance(entry.value, tuple)
    lowest = float(entry.value[0])
    monkeypatch.setattr(reverberation, "octave_band_range", lambda center: (center / 4.0, center * 4.0))
    assert reference_only._lower_hz(section, key, "centers") == lowest / 4.0


def test_a_row_is_marked_only_when_the_side_with_the_construction_has_a_number(plain: SchemeResult) -> None:
    """#1223-b：設計那一邊有 VPR、殘響不可估；原牆基準沒有 VPR、殘響有分數。那一列兩邊比不了，唯一的數字來自沒有這類構造的
    那一邊，不受影響，不該標。修前「任一邊有數字就算」，把它標成受影響。另一邊（設計有 VPR、有分數）照標。"""
    from aosr.config.quality_targets import load_quality_targets
    from aosr.gui.zone_result import improvement
    from tests.engine._bonded_backing_cases import BONDED_VPR
    from tests.engine.test_gui_vpr_results import _saved, _zone
    from tests.engine.test_gui_vpr_stage3 import MARKED_ROWS, _renamed, _without

    registry = load_quality_targets(config_path("quality_targets.toml"))
    hit = _saved(plain, {"xL": _zone(BONDED_VPR)})
    baseline = _renamed(plain, "zone-base")
    unmarked = improvement(_without(hit, "reverberation"), baseline, registry).model_dump(mode="json")["reference_only"]
    assert unmarked["rows"] == [row for row in MARKED_ROWS if row != "殘響"], unmarked["rows"]
    marked = improvement(hit, _without(baseline, "reverberation"), registry).model_dump(mode="json")["reference_only"]
    assert marked["rows"] == MARKED_ROWS


def test_the_reference_marks_borrow_no_private_scoring_names() -> None:
    """#1523-r1：結果頁「含界線以下」的標記讀評分規格（平滑外擴的下緣、八度帶下緣），只准走評分模組的公開名；
    借底線開頭的私有函式（``timbre._setting_entry`` 之類），評分那邊改名或改算法時這裡會悄悄漂。考卷讀
    ``reference_only`` 的原始碼，列出它從 ``aosr.scoring`` 底下借的每一個底線名字，要一個都沒有。"""
    import ast
    import inspect

    from aosr.gui import reference_only

    tree = ast.parse(inspect.getsource(reference_only))
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module is not None
               and (node.module == "aosr.scoring" or node.module.startswith("aosr.scoring."))]
    modules = {alias.asname or alias.name for node in imports if node.module == "aosr.scoring" for alias in node.names}
    borrowed = sorted({f"{node.module}.{alias.name}" for node in imports for alias in node.names if alias.name.startswith("_")}
                      | {f"{node.value.id}.{node.attr}" for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                         and isinstance(node.value, ast.Name) and node.value.id in modules and node.attr.startswith("_")})
    assert modules, "考卷沒找到 reference_only 從 aosr.scoring 載入的模組，比對範圍是空的"
    assert borrowed == [], borrowed
