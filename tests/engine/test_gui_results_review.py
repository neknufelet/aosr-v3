"""#1468 結果頁與原牆基準那一線的審查留下（函式層考卷）：第三階段預覽、原方案比對、改善表的提醒標記。

資料全是考卷自己編的：方案用現有工作考卷那份小房間與 109 號房的示範方案，材料用考卷自己的構造；服務是替身、不開真搜尋。
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui import gradient_jobs, zone_construction
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.zone_construction import ImpedanceWalls
from aosr.reporting.result import SchemeResult
from tests.engine._registry_text import purpose_count
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _scheme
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
