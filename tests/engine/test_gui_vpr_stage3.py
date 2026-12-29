"""第三階段頁與「逐區表與改善多少」的提醒（#1208 第 3 支）函式層考卷：方案裡有「鋼板直接貼在棉上」的構造時，開跑前的
預覽、每一跑的細節、改善多少各多一格；沒有時回覆跟原來一樣、不讀界線。

資料全是考卷自己的：第三階段用現有工作考卷那份 2×2 分區小房間（不開真搜尋，服務是替身）；改善多少用分區結果頁考卷那一份
真算的小房間（``_zone_result_cases.real_design``，同一次 pytest 只算一次），各題只把存的方案換成帶這類構造的版本再排字。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from aosr.config.quality_targets import QualityTargets, SettingEntry, load_quality_targets
from aosr.gradient import material_gradient_ledger as ledger, template_ledger
from aosr.gradient.folder_files import LEDGER_FILE, PROJECT_FILE, TEMPLATES_FILE
from aosr.gui import reference_only
from aosr.gui.app import STATIC
from aosr.gui.gradient_follow import search_rulers
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_result import Improvement, improvement
from aosr.reporting.display import LABELS
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from tests.engine._bonded_backing_cases import BONDED_VPR, MELAMINE_50
from tests.engine.test_gui_gradient_follow import _done_job, _exported, _follow
from tests.engine.test_gui_gradient_jobs import NAME, SETTINGS, FakeLauncher, _data, _folder, _jobs, _scheme
from tests.engine.test_gui_vpr_results import (
    LOOSE, PLAIN_WALL, PURPOSE, TARGETS, WHY, _mounted, _registry, _saved, _zone, plain as plain)

Doc = dict[str, object]
FAMILY = SETTINGS.family[0].id
# 第三階段的合分是六類加起來的（src/aosr/scoring/six_category_jax.py::category_totals），30～250 只是低頻頻響那一類的範圍（#1235）。
STAGE_THREE = ("有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造：第三階段的合分是六類加起來的，"
               "其中「低頻頻響」那一類算 30～250 Hz，整段在 300 Hz 以下，所以這一跑的數字都只能參考。")
SHORT = "有 VPR：這一跑的分數只能參考"
RESULT = ("有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造：300 Hz 以下的數字只能參考；"
          "下表標了「含 300 Hz 以下」的幾列，計分範圍涵蓋這段低頻。")
# 改善表預期被標的五類（寫死成列上印的名字，不拿規則跟自己比）；低頻拖尾不計分、空間感尚未評估、反射與回聲下界剛好等於界線。
MARKED_ROWS = ["音色平衡", "聆聽區穩定性", "低頻頻響", "殘響", "聲道匹配"]
# 兩個回覆的每一個鍵（預覽多了房間圖與原方案那兩格，老闆 11-29）。
PREVIEW_KEYS = {"plan", "arguments", "labels", "wall_names", "fixed_depths", "baseline_warning", "surrogate", "defaults", "busy",
                "original_scheme_id", "zone_map", "input_version", "face_labels"}
DETAIL_KEYS = {"job_id", "state", "max_steps", "descent_steps", "notes", "failures", "baseline_warning", "template_tries",
               "template_names_note", "template_ruler", "adopted"}
# 每一跑照它自己那本帳認低頻那把尺（#2142 審查）：這一版 30～250、換尺之前 30～300；認不出就不寫頻段。
# 正在跑、帳本還沒寫出來的就是這一版；跑完卻沒有帳本的認不出。
RANGES = {"current": "算 30～250 Hz，整段在 300 Hz 以下", "old": "算 30～300 Hz，整段在 300 Hz 以下", None: "有一段在 300 Hz 以下"}


def _block(walls: str, ruler: str | None = "current") -> Doc:
    """畫面上只留結論一句（老闆 11-29「這麼多字要幹嘛」）；推理整段在「為什麼」裡、接在原因前面。"""
    return {"sentence": walls + SHORT, "why_label": "為什麼",
            "why": walls + STAGE_THREE.replace(RANGES["current"], RANGES[ruler]) + WHY}


# 左右差還沒平滑時（#2161 之前）這個用途的梯度目標設定指紋；帳本版本那時就是現在的 v7／v4。
UNSMOOTHED_OBJECTIVE = "e00c351a0948340853fa43b3040fc0dbe722514508e9007869f6c93398368774"


def scored_with(**changes: object) -> Doc:
    """搜尋命令列在 ``project.json`` 記的評分身分：預設就是現在開跑會記的那一份；程式與配方指紋是編的，跟 :func:`books_of` 成套。"""
    return {"purpose": PURPOSE, "objective_settings_fingerprint": gradient_objective_settings(
        load_quality_targets(TARGETS), PURPOSE).fingerprint, "program_fingerprint": "calc-v1:" + "1" * 64,
        "settings_fingerprint": "2" * 64, "template_settings_fingerprint": "3" * 64} | changes


def books_of(version: str, template_version: str) -> tuple[Doc, Doc]:
    """跟 :func:`scored_with` 同一場的兩本帳標頭，只寫網頁核對要用的欄位；產品寫的完整標頭在
    test_gradient_ledger_scattering_identity 考。"""
    shared = {"program_fingerprint": "calc-v1:" + "1" * 64, "objective_fingerprint": "4" * 64, "score_constants": {"soft": 1.0}}
    return ({"ledger_version": version, "settings_fingerprint": "2" * 64, **shared},
            {"ledger_version": template_version, "settings_fingerprint": "3" * 64, **shared})


@pytest.mark.parametrize("project", [
    pytest.param(scored_with(objective_settings_fingerprint=UNSMOOTHED_OBJECTIVE), id="unsmoothed"),
    pytest.param(scored_with(objective_settings_fingerprint=None), id="not-recorded"),
    pytest.param({}, id="no-identity"), pytest.param(scored_with(purpose="沒有這個用途"), id="unknown-purpose"),
    pytest.param(scored_with(purpose=["x"]), id="broken-purpose"), pytest.param([1], id="not-an-object"),
    pytest.param(None, id="no-file")])
def test_the_same_ledger_format_scored_another_way_is_not_the_present_ruler(tmp_path: Path, project: object) -> None:
    """#2161 審查：左右差改成先平滑，帳本版本沒變；只看版本就把舊分數印成「算法跟結果頁的總分一樣」。

    記的評分身分跟現在不同、沒記或讀不出來，都不准說同一把尺：表下講不能跟總分比，低頻範圍也不照現在的寫。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = _folder(data_dir, view, None)
    for name, header in zip((LEDGER_FILE, TEMPLATES_FILE), books_of(ledger.LEDGER_VERSION, template_ledger.TEMPLATE_LEDGER_VERSION)):
        (folder / name).write_text(json.dumps(header) + "\n", encoding="utf-8")
    (folder / PROJECT_FILE).write_text(json.dumps(scored_with()), encoding="utf-8")
    assert search_rulers(folder) == ("current", "current")  # 控制組：身分對得上才是現在的尺
    if project is None:
        (folder / PROJECT_FILE).unlink()
    else:
        (folder / PROJECT_FILE).write_text(json.dumps(project), encoding="utf-8")
    assert search_rulers(folder) == (None, "old")
    if project is not None and isinstance(project, dict) and project:
        detail = _follow(data_dir, launcher).detail(str(view["job_id"]))
        assert detail["template_ruler"] == "old" and detail["reference_only"] == _block("前牆", None)


@pytest.mark.parametrize(("version", "ruler"), [
    (ledger.LEDGER_VERSION, "current"), (ledger.OLD_RULER_LEDGER_VERSION, "old"), (ledger.LEGACY_LEDGER_VERSION, None), ("別的", None)])
def test_a_run_names_the_range_of_the_ruler_it_searched_with(tmp_path: Path, version: str, ruler: str | None) -> None:
    """#2142 審查：換尺之前搜的那一場算的是 30～300 Hz，卻被寫成現在的 30～250；認不出是哪把尺就不寫頻段。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _follow(data_dir, launcher).detail(str(view["job_id"]))["reference_only"] == _block("前牆")  # 剛開跑，還沒有帳本
    folder = _folder(data_dir, view, None)
    (folder / PROJECT_FILE).write_text(json.dumps(scored_with()), encoding="utf-8")
    (folder / LEDGER_FILE).write_text(json.dumps(books_of(version, "")[0]) + "\n", encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(str(view["job_id"]))
    assert detail["reference_only"] == _block("前牆", ruler) and detail["template_ruler"] is None
    templates_version = {"current": template_ledger.TEMPLATE_LEDGER_VERSION, "old": template_ledger.OLD_RULER_TEMPLATE_LEDGER_VERSION}
    for name, written in templates_version.items():  # 換樣板那張表照它自己那本帳認，跟主帳不成對就認不出
        (folder / TEMPLATES_FILE).write_text(json.dumps(books_of("", written)[1]) + "\n", encoding="utf-8")
        found = _follow(data_dir, launcher).detail(str(view["job_id"]))["template_ruler"]
        assert found == (name if name == ruler else None)


def _put(data_dir: Path, wall: str, zone_id: str, material: Doc, name: str = NAME) -> None:
    """存檔裡那份 2×2 分區方案的一區換材料（設計設定原樣：前牆 r0_c0、r1_c1 交給搜尋，天花 r0_c1 保留原牆，其餘固定）。"""
    path = data_dir / "schemes" / f"{name}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    zone = next(item for item in document["scene"]["surface_zones_by_wall"][wall] if item["id"] == zone_id)
    zone["material"] = material
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")


def _no_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("沒命中時不該讀品質登記簿")
    monkeypatch.setattr(reference_only, "load_quality_targets", refuse)
    monkeypatch.setattr(reference_only, "registry_band_hz", refuse)


# ---- 開跑前的預覽 ----

@pytest.mark.parametrize(("wall", "zone", "material", "mount", "walls"), [
    pytest.param("x0", "r0_c1", BONDED_VPR, "on_wall", "前牆", id="fixed_zone"),
    pytest.param("ceiling", "r0_c1", BONDED_VPR, "on_wall", "天花", id="kept_original_wall"),
    pytest.param("xL", "r1_c0", _mounted([MELAMINE_50], BONDED_VPR), "on_wall", "後牆", id="original_wall_under_plain_layers"),
    pytest.param("y0", "r0_c0", _mounted(cast("list[Doc]", BONDED_VPR["layers"]), PLAIN_WALL), "on_wall", "左牆", id="pasted_layers"),
    # 交給搜尋的區的原牆：貼在原牆上時搜尋貼的層背後接它；貼在硬底上時「不貼」那個候選保留的也是它——兩種裝法都算。
    pytest.param("x0", "r0_c0", BONDED_VPR, "on_wall", "前牆", id="searched_zone_on_wall"),
    pytest.param("x0", "r0_c0", BONDED_VPR, "rigid", "前牆", id="searched_zone_on_rigid"),
])
def test_the_preview_says_which_faces_keep_such_a_construction_before_the_run(
        tmp_path: Path, wall: str, zone: str, material: Doc, mount: str, walls: str) -> None:
    data_dir = _data(tmp_path)
    _put(data_dir, wall, zone, material)
    preview = _jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest.model_validate({"mount": mount}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert preview["reference_only"] == _block(walls) and set(preview) == PREVIEW_KEYS | {"reference_only"}


def _searched_vpr(tmp_path: Path, allowed: list[str] | None) -> Path:
    """前牆 r0_c0（交給搜尋）的原牆是這類構造；那一區的准用清單照 ``allowed``（None＝設計設定沒寫這一格）。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c0", BONDED_VPR)
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    zone: Doc = {"mode": "search"} if allowed is None else {"mode": "search", "allowed": allowed}
    write_design(data_dir, DesignSettings.model_validate({"scheme_id": NAME, "zones": {
        "x0": {"r0_c0": zone, "r1_c1": {"mode": "search"}}, "ceiling": {"r0_c1": {"mode": "keep_original"}}}}), scheme)
    return data_dir


# 交給搜尋的區的原牆不分裝法、不分准用清單都算：硬底又不准「不貼」時搜尋本身碰不到它，但終點那一步照樣用每一面的原牆
# 完整解一次當基準（src/aosr/gradient/endpoint_run.py::run_endpoint 的 ``_baseline_for``）。
SEARCHED = [
    pytest.param("rigid", [FAMILY], id="rigid_without_none"),
    pytest.param("rigid", [FAMILY, "none"], id="rigid_with_none"),
    pytest.param("rigid", None, id="rigid_list_not_written"),
    pytest.param("on_wall", [FAMILY], id="on_wall_without_none"),
]


@pytest.mark.parametrize(("mount", "allowed"), SEARCHED)
def test_the_original_wall_of_a_searched_zone_counts_in_the_preview(tmp_path: Path, mount: str, allowed: list[str] | None) -> None:
    preview = _jobs(_searched_vpr(tmp_path, allowed), FakeLauncher()).preview(NAME, GradientRequest.model_validate({"mount": mount}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert preview["reference_only"] == _block("前牆")
    arguments = cast("list[str]", preview["arguments"])
    assert arguments[arguments.index("--mount") + 1] == mount
    assert ("--allowed" in arguments) is (allowed is not None)


@pytest.mark.parametrize(("mount", "allowed"), SEARCHED)
def test_the_original_wall_of_a_searched_zone_counts_in_the_notes_of_the_run(
        tmp_path: Path, mount: str, allowed: list[str] | None) -> None:
    data_dir = _searched_vpr(tmp_path, allowed)
    launcher = FakeLauncher()
    job_id = str(_jobs(data_dir, launcher).start(NAME, GradientRequest.model_validate({"mount": mount}))["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _follow(data_dir, launcher).detail(job_id)["reference_only"] == _block("前牆")


def test_several_faces_are_named_once_each_in_face_order(tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    for wall, zone in (("ceiling", "r0_c0"), ("yL", "r0_c0"), ("yL", "r1_c1"), ("x0", "r0_c1")):
        _put(data_dir, wall, zone, BONDED_VPR)
    preview = _jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert preview["reference_only"] == _block("前牆、右牆、天花")


def test_without_such_a_construction_the_preview_is_the_ordinary_one_and_nothing_is_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """沒黏住的同一塊鋼板與棉不算：回覆沒有那一格（鍵跟主線一樣），而且不讀品質登記簿。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", LOOSE)
    _no_registry(monkeypatch)
    assert set(_jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest())) == PREVIEW_KEYS  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


# ---- 每一跑的「注意」 ----

def test_a_run_gets_the_line_from_the_scheme_it_started_with_not_from_the_saved_one(tmp_path: Path) -> None:
    """開跑時方案有這類構造：細節多那一格、紀錄行那一串原樣。開跑後存檔那份改掉了，照開跑時的快照判。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    job_id = str(_jobs(data_dir, launcher).start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    detail = _follow(data_dir, launcher).detail(job_id)
    assert detail["reference_only"] == _block("前牆") and set(detail) == DETAIL_KEYS | {"reference_only"}
    assert detail["notes"] == []
    _put(data_dir, "x0", "r0_c1", PLAIN_WALL)
    assert _follow(data_dir, launcher).detail(job_id)["reference_only"] == _block("前牆")


def test_a_run_started_without_one_stays_silent_when_the_saved_scheme_gets_one_later(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = str(_jobs(data_dir, launcher).start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    _no_registry(monkeypatch)
    assert set(_follow(data_dir, launcher).detail(job_id)) == DETAIL_KEYS


@pytest.mark.parametrize("hit", ["started", "adopted"])
def test_after_adopting_the_line_follows_the_adopted_scheme(tmp_path: Path, hit: str) -> None:
    """存成方案之後照存成的那一份：開跑時有、存成的沒有就不講；開跑時沒有、存成的有就講。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    exported = _exported()
    if hit == "started":
        _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    else:
        walls = cast("dict[str, list[Doc]]", cast(Doc, exported["scene"])["surface_zones_by_wall"])
        next(item for item in walls["yL"] if item["id"] == "r1_c1")["material"] = BONDED_VPR
    job_id = _done_job(data_dir, launcher, exported)
    follow = _follow(data_dir, launcher)
    assert follow.detail(job_id).get("reference_only") == (_block("前牆", None) if hit == "started" else None)
    follow.adopt(job_id)
    assert follow.detail(job_id).get("reference_only") == (None if hit == "started" else _block("右牆", None))


def test_a_run_whose_scheme_snapshot_cannot_be_read_has_no_line(tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    job_id = str(jobs.start(NAME, GradientRequest())["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    (jobs.root / job_id / "scheme.json").write_text("{", encoding="utf-8")
    assert set(_follow(data_dir, launcher).detail(job_id)) == DETAIL_KEYS


@pytest.mark.parametrize("adopted", [False, True])
def test_a_run_whose_scheme_file_is_gone_still_answers_and_has_no_line(tmp_path: Path, adopted: bool) -> None:
    """方案檔不在了（開跑時的快照被刪；或存成方案之後那份方案檔被刪）：明細照常回，只是沒有那一條。"""
    data_dir = _data(tmp_path)
    _put(data_dir, "x0", "r0_c1", BONDED_VPR)
    launcher = FakeLauncher()
    exported = _exported()
    walls = cast("dict[str, list[Doc]]", cast(Doc, exported["scene"])["surface_zones_by_wall"])
    next(item for item in walls["yL"] if item["id"] == "r1_c1")["material"] = BONDED_VPR
    job_id = _done_job(data_dir, launcher, exported)
    follow = _follow(data_dir, launcher)
    if adopted:
        name = str(cast(Doc, follow.adopt(job_id)["adopted"])["scheme_id"])
        assert follow.detail(job_id)["reference_only"] == _block("右牆", None)
        (data_dir / "schemes" / f"{name}.json").unlink()
    else:
        assert follow.detail(job_id)["reference_only"] == _block("前牆", None)
        (data_dir / "gradient" / job_id / "scheme.json").unlink()
    detail = follow.detail(job_id)
    assert set(detail) == DETAIL_KEYS and detail["job_id"] == job_id


# ---- 出句子的函式 ----

def _section_value(registry: QualityTargets, key: str) -> object:
    entry = registry.stage_one(PURPOSE).entry(key)
    assert isinstance(entry, SettingEntry)
    return entry.value


def test_the_sentence_changes_when_the_stage_three_range_reaches_above_the_band(tmp_path: Path) -> None:
    """現行 30～250（三軸頻段合起來）、界線 300：低頻頻響那一類整段在界線以下，上界剛好等於界線也算。上界改到界線以上時那一類只有一段在界線
    以下，但合分照樣含著它，結論一樣是整跑都只能參考，不放寬成「只有界線以下那部分」（#1235）。那一類整段不在界線以下
    （下界剛好等於界線也算不在，跟結果頁 ``marked_categories`` 同一條）時這一句的理由不成立：報錯，不印。"""
    registry = load_quality_targets(TARGETS)
    assert reference_only.stage_three_block(["前牆", "天花"], registry, PURPOSE) == _block("前牆、天花")
    # 類名跟結果頁那一列同一個字。
    assert f"「{LABELS['low_frequency_response']}」那一類" in STAGE_THREE
    head = "後牆有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造：第三階段的合分是六類加起來的，"
    wider = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[40.0, 300.5]", section="[[stage_one]]")
    assert reference_only.stage_three_block(["後牆"], wider, PURPOSE) == {
        "sentence": "後牆" + SHORT, "why_label": "為什麼",
        "why": head + "其中「低頻頻響」那一類算 40～300.5 Hz，有一段在 300 Hz 以下，所以這一跑的數字都只能參考。" + WHY}
    lower = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[40.0, 300.0]", section="[[stage_one]]")
    block = reference_only.stage_three_block(["後牆"], lower, PURPOSE)
    assert block is not None and block["why"] == (
        head + "其中「低頻頻響」那一類算 40～300 Hz，整段在 300 Hz 以下，所以這一跑的數字都只能參考。" + WHY)
    above = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[300.0, 400.0]", section="[[stage_one]]")
    with pytest.raises(ValueError, match="沒有一段在 300 Hz 以下"):
        reference_only.stage_three_block(["後牆"], above, PURPOSE)


def test_the_range_is_the_one_the_gradient_objective_reads_and_a_bad_one_is_an_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = load_quality_targets(TARGETS)
    measure = three_axis_settings(registry, PURPOSE).measure  # 搜尋與正式評分讀的同一把尺（#2142）
    assert [_section_value(registry, key) for key in reference_only.GRADIENT_RANGE_KEYS] == [
        measure.low_band_hz, measure.mid_band_hz, measure.seat_range_hz] == [(30.0, 100.0), (100.0, 250.0), (30.0, 250.0)]
    assert reference_only.stage_three_block([], registry, PURPOSE) is None
    three = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[30.0, 100.0, 300.0]", section="[[stage_one]]")
    with pytest.raises(TypeError, match="不是一段頻率範圍"):  # 三個數不是一段
        reference_only.stage_three_block(["前牆"], three, PURPOSE)
    # 同一段裡不是量法設定的（權重表）、值不是一組數的（溫度）：都報錯，不當成沒有。
    for key in ("stage_three_gradient.component_weights", "stage_three_gradient.big_peak_proxy_temperature_db"):
        monkeypatch.setattr(reference_only, "GRADIENT_RANGE_KEYS", (key,))
        with pytest.raises(TypeError, match="不是一段頻率範圍"):
            reference_only.stage_three_block(["前牆"], registry, PURPOSE)


def test_stage_three_keeps_frequency_precision_in_reason_and_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reference_only, "registry_band_hz", lambda _registry: 300.0001)
    within = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[30.0001, 300.0001]", "[[stage_one]]")
    block = reference_only.stage_three_block(["前牆"], within, PURPOSE)
    assert block is not None
    assert "30.0001～300.0001 Hz，整段在 300.0001 Hz 以下" in cast(str, block["why"])

    above = _registry(tmp_path, reference_only.GRADIENT_RANGE_KEYS, "[300.0001, 400.0001]", "[[stage_one]]")
    with pytest.raises(ValueError) as error:
        reference_only.stage_three_block(["前牆"], above, PURPOSE)
    assert "300.0001～400.0001 Hz 沒有一段在 300.0001 Hz 以下" in str(error.value)


def test_walls_of_several_schemes_are_joined_in_face_order_and_named_once() -> None:
    plain_scheme = _scheme()

    def with_hit(*places: tuple[str, str]) -> Scheme:
        document = plain_scheme.model_dump(mode="json")
        for wall, zone_id in places:
            next(item for item in document["scene"]["surface_zones_by_wall"][wall] if item["id"] == zone_id)["material"] = BONDED_VPR
        return Scheme.model_validate(document)

    assert reference_only.scheme_walls(plain_scheme) == [] and reference_only.scheme_walls(plain_scheme, plain_scheme) == []
    assert reference_only.scheme_walls(with_hit(("ceiling", "r0_c0")), plain_scheme, with_hit(("x0", "r1_c1"), ("ceiling", "r1_c0"))) == [
        "前牆", "天花"]
    assert reference_only.scheme_walls(_scheme("whole")) == []
    # 牆名照第一份：另一份喇叭搬到主位另一邊（定不出前後左右，牆名退回座標叫法），兩份的牆名不同。
    turned_document = with_hit(("x0", "r1_c1")).model_dump(mode="json")
    turned_document["speakers"] = {"left": {"x": 3.9, "y": 2.5, "z": 1.2}, "right": {"x": 3.9, "y": 1.3, "z": 1.2}}
    turned = Scheme.model_validate(turned_document)
    assert reference_only.scheme_walls(turned) == ["x 起點牆"]
    assert reference_only.scheme_walls(with_hit(("ceiling", "r0_c0")), turned) == ["前牆", "天花"]
    assert reference_only.scheme_walls(turned, with_hit(("ceiling", "r0_c0"))) == ["x 起點牆", "天花"]


# ---- 改善多少 ----

def _renamed(result: SchemeResult, name: str) -> SchemeResult:
    """同一份結果換一個方案代號（改善要兩份不同代號的結果；數字原樣）。"""
    return SchemeResult.model_validate_json(result.model_dump_json().replace(f'"{result.scheme.scheme_id}"', f'"{name}"'))


@pytest.fixture(scope="module")
def baseline(plain: SchemeResult) -> SchemeResult:
    return _renamed(plain, "zone-base")


def _improvement(design: SchemeResult, baseline: SchemeResult) -> Improvement:
    return improvement(design, baseline, load_quality_targets(TARGETS))


def _reference(view: Improvement) -> Doc | None:
    return cast("Doc | None", view.model_dump(mode="json").get("reference_only"))


@pytest.mark.parametrize(("design_walls", "baseline_walls", "walls"), [
    pytest.param({"xL": _zone(BONDED_VPR)}, {}, "後牆", id="design"),
    pytest.param({}, {"ceiling": _zone(_mounted([MELAMINE_50], BONDED_VPR))}, "天花", id="baseline_only"),
    pytest.param({"floor": _zone(BONDED_VPR), "xL": _zone(BONDED_VPR)}, {"xL": _zone(BONDED_VPR), "y0": _zone(BONDED_VPR)},
                 "後牆、左牆、地板", id="both"),
])
def test_either_side_with_such_a_construction_marks_five_rows_and_the_total(
        plain: SchemeResult, baseline: SchemeResult, design_walls: dict[str, list[Doc]], baseline_walls: dict[str, list[Doc]],
        walls: str) -> None:
    """設計命中、只有原牆基準命中、兩邊都命中（牆名取聯集、一面一次）：句子、為什麼、標籤同結果頁那一塊；被標的列寫死。"""
    view = _improvement(_saved(plain, design_walls), _saved(baseline, baseline_walls))
    assert view.total is not None
    assert _reference(view) == {"sentence": walls + RESULT, "why_label": "為什麼", "why": WHY, "tag": "含 300 Hz 以下",
                                "rows": [*MARKED_ROWS, "總分"]}
    ordinary = _improvement(plain, baseline).model_dump(mode="json")
    assert {key: value for key, value in view.model_dump(mode="json").items() if key != "reference_only"} == ordinary


def test_without_one_on_either_side_the_improvement_is_the_ordinary_one_and_nothing_is_read(
        plain: SchemeResult, baseline: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_registry(monkeypatch)
    view = _improvement(_saved(plain, {"xL": _zone(LOOSE)}), baseline)
    assert view.total is not None and view.reference_only is None
    assert set(view.model_dump(mode="json")) == {"rows", "total", "total_note", "total_text", "note"}


def _without(result: SchemeResult, category: str) -> SchemeResult:
    kept = tuple(item for item in result.candidate.evaluations if item.category.value != category)
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": kept})})


def test_a_row_with_a_number_on_one_side_is_marked_and_one_with_none_is_not(plain: SchemeResult, baseline: SchemeResult) -> None:
    """殘響只剩一邊有數字：同一邊既有這類構造又有數字才標（#1223-b）——只剩設計那一邊（有這類構造）有數字，那一列照標；
    只剩原牆基準那一邊（沒有這類構造）有數字，那個數字不受影響，那一列不標。兩邊都沒有：那一列不標，其餘照標。
    少一類就不可排名、沒有總分列，所以總分也不標。"""
    hit = _saved(plain, {"xL": _zone(BONDED_VPR)})
    one_side = _improvement(hit, _without(baseline, "reverberation"))
    assert next(row for row in one_side.rows if row.category == "殘響").baseline == "—" and one_side.total is None
    assert cast(Doc, _reference(one_side))["rows"] == MARKED_ROWS
    other_side = _improvement(_without(hit, "reverberation"), baseline)
    assert cast(Doc, _reference(other_side))["rows"] == [row for row in MARKED_ROWS if row != "殘響"]
    neither = _improvement(_without(hit, "timbre_balance"), _without(baseline, "timbre_balance"))
    assert neither.total is None and cast(Doc, _reference(neither))["rows"] == MARKED_ROWS[1:]


def _unavailable(result: SchemeResult, category: str) -> SchemeResult:
    """那一類的評估改成「不可估」（資料範圍不夠、沒有代價）：改善表照樣有那一列，兩格都是「—」。"""
    document = result.model_dump(mode="json")
    for item in cast("list[Doc]", cast(Doc, document["candidate"])["evaluations"]):
        if item["category"] == category:
            item.update(state="unavailable", payload=None, category_cost=None, raw_quantities=[], reason_codes=["insufficient_coverage"])
    return result.model_copy(update={"candidate": SchemeResult.model_validate(document).candidate})


def test_a_row_that_is_there_but_has_no_cost_on_either_side_is_not_marked(plain: SchemeResult, baseline: SchemeResult) -> None:
    """整張改善表：音色平衡兩邊都不可估——那一列在、兩格都是「—」、範圍也低於界線，但沒有算出代價，不標；其他四類照標。"""
    hit = _saved(_unavailable(plain, "timbre_balance"), {"xL": _zone(BONDED_VPR)})
    view = _improvement(hit, _unavailable(baseline, "timbre_balance"))
    row = next(row for row in view.rows if row.category == "音色平衡")
    assert (row.baseline, row.design) == ("—", "—")
    assert cast(Doc, _reference(view))["rows"] == MARKED_ROWS[1:]


def test_the_total_is_marked_only_when_a_marked_category_counts_into_it() -> None:
    registry = load_quality_targets(TARGETS)
    labels = {"timbre_balance": "音色平衡", "reflections_and_echo": "反射與回聲", "reverberation": "殘響"}
    costed = {"timbre_balance": True, "reflections_and_echo": True, "reverberation": False}

    def rows(in_total: dict[str, str]) -> object:
        block = reference_only.improvement_block(["前牆"], costed, in_total, registry, PURPOSE, labels)
        assert block is not None
        return block["rows"]

    assert rows({"timbre_balance": "總分", "reflections_and_echo": "總分"}) == ["音色平衡", "總分"]
    # 算進總分的只有沒被標的類別（反射下界等於界線、殘響沒算出代價）：總分不標。沒有總分列也不標。
    assert rows({"reflections_and_echo": "總分", "reverberation": "總分"}) == ["音色平衡"]
    assert rows({}) == ["音色平衡"]
    assert reference_only.improvement_block([], costed, {"timbre_balance": "總分"}, registry, PURPOSE, labels) is None


def test_the_pages_draw_from_the_reply_and_write_none_of_these_words_themselves() -> None:
    for name in ("gradient.js", "gradient.html", "zone_result.js"):
        text = (STATIC / name).read_text(encoding="utf-8")
        assert "鋼板直接貼在棉上" not in text.replace("方案裡有「鋼板直接貼在棉上」的構造（#1208 第 3 支）", "").replace(
            "設計或原牆基準有「鋼板直接貼在棉上」的構造（#1208 第 3 支）", ""), name
        for word in ("只能參考", "VPR", "Fraunhofer", "含 300", "為什麼"):
            assert word not in text, (name, word)
