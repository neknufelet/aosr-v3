"""目前最佳只讀已存結果；三圖獨立失敗、快照門檻與有界快取。"""
import hashlib
import json
import math
from pathlib import Path
from dataclasses import asdict
from typing import Literal, cast

import pytest

from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gui.search_best import BestCache, build_best_view
from aosr.gui.search_view import build_search_view
from aosr.reporting.display import level_db
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from tests.engine._gui_best_cases import best_result, best_store, search_origin
from tests.engine.test_gui_search_view import _snapshot


def test_approximate_channel_summary_explains_model_without_claiming_missing_coverage() -> None:
    from aosr.gui.search_best import _channel
    from tests.engine.test_furniture_reflections import furniture_records
    from tests.engine import test_reflections as fixtures
    result = fixtures._evaluate(furniture_records())
    assert isinstance(result.payload, ReflectionsAndEchoPayload)
    channel = next(item for item in result.payload.channels if item.is_primary)
    shown = _channel(channel, dict.fromkeys(("front", "lateral", "rear", "vertical"), -10.0), 15.0)
    summary = shown["summary_text"]
    assert isinstance(summary, str)
    assert "近似" in summary
    assert summary.endswith("家具模型：近似；家具僅一次反射、混合反射未納入。")
    assert "覆蓋或量測未完成" not in summary


def test_unprovable_channel_summary_reports_incomplete_coverage() -> None:
    from aosr.gui.search_best import _channel
    from tests.engine.test_furniture_reflections import furniture_records, _unprovable, _surrounding_records
    from tests.engine import test_reflections as fixtures
    from aosr.scoring.contract import MetricState
    records = furniture_records(_surrounding_records())
    result = fixtures._evaluate((*records[:2], _unprovable(records[2]), records[3]))
    assert isinstance(result.payload, ReflectionsAndEchoPayload)
    channel = next(item for item in result.payload.channels if (item.role, item.receiver_id) == ("left", "s1"))
    assert channel.coverage == "not_provable" and channel.state is MetricState.UNAVAILABLE
    shown = _channel(channel, dict.fromkeys(("front", "lateral", "rear", "vertical"), -10.0), 15.0)
    summary = shown["summary_text"]
    assert isinstance(summary, str)
    assert "家具模型為近似" not in summary
    assert "家具模型：近似" not in summary
    assert "覆蓋或量測未完成" in summary


def _best(path: Path, which: str = "search", cache: BestCache | None = None) -> dict[str, object]:
    return build_best_view(path, which=which, cache=cache or BestCache(),
                           directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def test_best_frequency_reflections_and_plan_match_saved_result(tmp_path: Path, best_result: SchemeResult) -> None:
    store = best_store(tmp_path, best_result)
    before = _snapshot(store.path)
    view = _best(store.path)
    frequency = view["frequency"]
    assert isinstance(frequency, dict) and not frequency["error"]
    expected = [pair for pair in best_result.pairs if pair.receiver_id == best_result.scheme.receiver_set.primary.receiver_id]
    assert frequency["curves"] == [{"role": pair.role, "label": f"{'左' if pair.role == 'left' else '右'}聲道 → 主位",
                                    "points": [[point.frequency_hz, level_db(point.total_energy)] for point in pair.report.points or ()]}
                                   for pair in expected]
    rfz = view["rfz"]
    assert isinstance(rfz, dict) and not rfz["error"]
    payload = next(item.payload for item in best_result.candidate.evaluations if item.category == QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    for shown, saved in zip(rfz["channels"], (item for item in payload.channels if item.is_primary), strict=True):
        assert [(p["delay_ms"], p["level_db"], p["zone"]) for p in shown["points"]] == [
            (p.relative_direct_delay_s * 1000, p.broadband_level_db, p.zone.value) for p in saved.reflections]
    plan = view["plan"]
    assert isinstance(plan, dict) and not plan["error"]
    assert plan["data"]["room"] == asdict(best_result.scheme.scene.room_m)
    assert {p["id"]: p["point"] for p in plan["data"]["speakers"]} == {
        key: asdict(point) for key, point in best_result.scheme.speakers.items()}
    assert {p["id"]: tuple(p["point"].values()) for p in plan["data"]["receivers"]} == {
        p.receiver_id: p.position_m for p in best_result.scheme.receiver_set.points}
    assert _snapshot(store.path) == before


def _rewrite_purpose(store_path: Path, ledger_path: Path, thresholds: dict[str, float], window: float | None) -> None:
    purpose = json.loads((store_path / "purpose.json").read_text())
    content = purpose["content"]
    for entry in [*content["target"], *content["setting"]]:
        if entry["key"].startswith("reflections_and_echo.zone_threshold_db."):
            entry["value"] = thresholds[entry["key"].rsplit(".", 1)[1]]
    for entry in content["setting"]:
        if window is not None and entry["key"] == "reflections_and_echo.window_upper_ms":
            entry["value"] = window
    purpose["fingerprint"] = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (store_path / "purpose.json").write_text(json.dumps(purpose))
    # 帳表頭也固定快照指紋；用途快照改過的樣本要同步表頭，才是同一場有效搜尋。
    lines = ledger_path.read_text().splitlines()
    header = json.loads(lines[0])
    header["purpose_fingerprint"] = purpose["fingerprint"]
    ledger_path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")


def test_thresholds_and_window_use_search_snapshot(tmp_path: Path, best_result: SchemeResult) -> None:
    store = best_store(tmp_path, best_result)
    payload = next(item.payload for item in best_result.candidate.evaluations if item.category == QualityCategory.REFLECTIONS_AND_ECHO)
    assert isinstance(payload, ReflectionsAndEchoPayload)
    # 門檻壓到最低，讓窗內有聲級的點全部超線、窗外的點不算。最低要比存下的每一條聲級都低：
    # 窗 20 ms（#1468）收進更高階、更弱的反射，原本寫死的 -99～-96 dB 不一定壓得過，改從資料取。
    levels = [path.broadband_level_db for item in payload.channels if item.is_primary
              for path in item.reflections if path.broadband_level_db is not None]
    floor = float(math.floor(min(levels))) - 10.0
    expected = {"front": floor - 3.0, "lateral": floor - 2.0, "rear": floor - 1.0, "vertical": floor}
    _rewrite_purpose(store.path, store.ledger_path, expected, None)
    rfz = _best(store.path)["rfz"]
    assert isinstance(rfz, dict) and not rfz["error"]
    assert rfz["thresholds"] == expected and rfz["window_ms"] == payload.window_upper_ms
    saved = [item for item in payload.channels if item.is_primary]
    for channel, stored in zip(rfz["channels"], saved, strict=True):
        assert [p["within_window"] for p in channel["points"]] == [p.within_window for p in stored.reflections]
        assert [p["over_limit"] for p in channel["points"]] == [
            p.within_window and p.broadband_level_db is not None for p in stored.reflections]
        assert channel["inside_count"] == sum(p.within_window for p in stored.reflections)
        assert channel["over_count"] == sum(p.within_window and p.broadband_level_db is not None for p in stored.reflections)
    assert any(not p.within_window and p.broadband_level_db is not None for item in saved for p in item.reflections)
    assert "門檻相同" not in rfz["window_text"]
    _rewrite_purpose(store.path, store.ledger_path, dict.fromkeys(expected, -20.0), None)
    shared = _best(store.path)["rfz"]
    assert isinstance(shared, dict) and "門檻相同的分區合畫成一條灰色虛線" in shared["window_text"]
    # 快照的時間窗跟存下的反射資料不同就照實寫，不挑一邊畫。
    _rewrite_purpose(store.path, store.ledger_path, expected, payload.window_upper_ms + 1.0)
    view = _best(store.path)
    rfz, frequency, plan = view["rfz"], view["frequency"], view["plan"]
    assert isinstance(rfz, dict) and isinstance(frequency, dict) and isinstance(plan, dict)
    assert "反射時間窗" in rfz["error"] and not frequency["error"] and not plan["error"]


@pytest.mark.parametrize("part", ["pairs", "candidate"])
def test_broken_chart_part_keeps_other_charts(tmp_path: Path, best_result: SchemeResult, part: str) -> None:
    store = best_store(tmp_path, best_result)
    document = best_result.model_dump(mode="json")
    document["origin"] = search_origin(store.search_id, 0).model_dump(mode="json")  # 樣本要是這場搜尋的候選（審查 4a 05）
    document[part] = [] if part == "pairs" else {}
    store.candidate_path(0).write_text(json.dumps(document))
    view = _best(store.path)
    broken = "frequency" if part == "pairs" else "rfz"
    for key in ("frequency", "rfz", "plan"):
        chart = view[key]
        assert isinstance(chart, dict)
        assert bool(chart["error"]) == (key == broken)


def test_plan_failure_does_not_hide_frequency_or_reflections(tmp_path: Path, best_result: SchemeResult,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    store = best_store(tmp_path, best_result)
    def broken(*args: object, **kwargs: object) -> dict[str, object]:
        raise ValueError("平面圖欄位無效")
    monkeypatch.setattr("aosr.gui.search_best.plan_for", broken)
    view = _best(store.path)
    plan, frequency, rfz = view["plan"], view["frequency"], view["rfz"]
    assert isinstance(plan, dict) and isinstance(frequency, dict) and isinstance(rfz, dict)
    assert plan["error"] == "讀不到：平面圖欄位無效"
    assert not frequency["error"] and not rfz["error"]


def test_cache_reads_once_invalidates_and_does_not_write_or_reevaluate(tmp_path: Path, best_result: SchemeResult,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.search_view import _document
    store = best_store(tmp_path, best_result)
    path = store.candidate_path(0)
    cache = BestCache()
    reads: list[Path] = []
    def tracked(target: Path) -> dict[str, object]:
        reads.append(target)
        return _document(target)
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("顯示不能寫檔、拿搜尋鎖或重評")
    before = _snapshot(store.path)
    monkeypatch.setattr("aosr.gui.search_best._document", tracked)
    with monkeypatch.context() as patch:
        for symbol in ("aosr.reporting.evaluation.reevaluate", "aosr.gui.app.load_result",
                       "aosr.gui.app.build_result_view", "fcntl.flock", "pathlib.Path.write_text", "pathlib.Path.write_bytes"):
            patch.setattr(symbol, forbidden)
        first = _best(store.path, cache=cache)
        assert _best(store.path, cache=cache) == first
    assert reads == [path]
    assert _snapshot(store.path) == before
    path.write_text("{")
    second = _best(store.path, cache=cache)
    assert second["version"] != first["version"]
    frequency = second["frequency"]
    assert isinstance(frequency, dict) and frequency["error"].startswith("讀不到：")
    assert reads == [path, path]
    assert _best(store.path, cache=cache) == second
    assert reads == [path, path]


def test_cache_is_bounded(tmp_path: Path, best_result: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.search_view import _document
    from aosr.reporting.result import save_result
    capacity = 2
    paths = [tmp_path / f"result-{i}.json" for i in range(capacity + 1)]
    for path in paths:
        save_result(best_result, path)
    reads: list[Path] = []
    def tracked(path: Path) -> dict[str, object]:
        reads.append(path)
        return _document(path)
    monkeypatch.setattr("aosr.gui.search_best._document", tracked)
    cache = BestCache(capacity)
    for path in paths:
        cache.read(path)
    cache.read(paths[0])
    assert reads == [*paths, paths[0]]


@pytest.mark.parametrize("winner", ["baseline", 7])
def test_default_prefers_refine_and_can_select_search(tmp_path: Path, best_result: SchemeResult, winner: Literal["baseline"] | int) -> None:
    store = best_store(tmp_path, best_result, winner)
    status = build_search_view(store.path, server_physics="測試", server_program="測試")
    assert status.best_default == "refine"
    assert status.best_versions["refine"].candidate == str(winner)
    assert status.best_versions["refine"].result_file == str(store.refine_result_path(None if winner == "baseline" else winner).relative_to(store.path))
    assert _best(store.path, "refine")["which"] == "refine"
    assert _best(store.path)["which"] == "search"
    store.candidate_path(0).write_text("{")
    refined = _best(store.path, "refine")
    for key in ("frequency", "rfz", "plan"):
        chart = refined[key]
        assert isinstance(chart, dict) and not chart["error"]


def test_search_default_tracks_new_winner_and_axis(tmp_path: Path, best_result: SchemeResult) -> None:
    from aosr.gui.labels import LOW_FREQUENCY_AXES
    from aosr.reporting.result import save_result
    from aosr.search import ledger
    from aosr.search.run import SearchStatus
    from aosr.search.store import candidate_name
    store = best_store(tmp_path, best_result)
    first = build_search_view(store.path, server_physics="測試", server_program="測試")
    assert first.best_default == "search"
    row = ledger.read_for(store).rows[0].model_copy(update={"trial_number": 3, "score": 0.1, "result_file": candidate_name(3)})
    ledger.Ledger.open(store.ledger_path).append(row)
    save_result(best_result.model_copy(update={"origin": search_origin(store.search_id, 3)}), store.candidate_path(3))
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=3, best_score=0.1).model_dump_json())
    second = build_search_view(store.path, server_physics="測試", server_program="測試")
    assert second.best_versions["search"].candidate == "3"
    assert second.best_versions["search"].version != first.best_versions["search"].version
    view = _best(store.path)
    assert "搜尋第一名／試算 3" in str(view["title"])
    assert LOW_FREQUENCY_AXES[best_result.pairs[0].report.top.low_frequency_axis.value] in str(view["title"])


@pytest.mark.parametrize(("trial", "score"), [(0, 0.4), (9, 0.5)])
def test_search_best_must_match_ledger_row(tmp_path: Path, best_result: SchemeResult, trial: int, score: float) -> None:
    from aosr.search.run import SearchStatus
    store = best_store(tmp_path, best_result)
    # 狀態檔說的第一名在搜尋帳裡找不到、或分數對不上（可能正在寫）：不畫任何一份結果冒充第一名。
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=trial, best_score=score).model_dump_json())
    version = build_search_view(store.path, server_physics="測試", server_program="測試").best_versions["search"]
    assert "不一致" in version.error and not version.result_file
    view = _best(store.path)
    for key in ("frequency", "rfz", "plan"):
        chart = view[key]
        assert isinstance(chart, dict) and "不一致" in chart["error"]


def test_refine_not_started_says_no_winner_yet(tmp_path: Path, best_result: SchemeResult) -> None:
    store = best_store(tmp_path, best_result)
    assert not store.refine_ledger_path.exists()
    version = build_search_view(store.path, server_physics="測試", server_program="測試").best_versions["refine"]
    assert version.error == "讀不到：尚無細算第一名"


@pytest.mark.parametrize("broken", ["missing", "json", "schema"])
def test_unreadable_result_clears_every_chart(tmp_path: Path, best_result: SchemeResult, broken: str) -> None:
    store = best_store(tmp_path, best_result)
    path = store.candidate_path(0)
    if broken == "missing":
        path.unlink()
    elif broken == "json":
        path.write_text("{")
    else:
        path.write_text(best_result.model_dump_json().replace("aosr.scheme_result.v4", "future"))
    before = _snapshot(store.path)
    view = _best(store.path)
    for key in ("frequency", "rfz", "plan"):
        chart = view[key]
        assert isinstance(chart, dict) and chart["error"].startswith("讀不到：")
        assert set(chart) == {"error"}
    assert _snapshot(store.path) == before


def test_search_48_best_view_has_axis_label(tmp_path: Path, best_result: SchemeResult) -> None:
    from aosr.config.frequency_axis import LowFrequencyAxis
    from aosr.gui.labels import LOW_FREQUENCY_AXES

    axis = LowFrequencyAxis.SEARCH_48
    project = best_result.scheme.model_copy(update={"scene": best_result.scheme.scene.model_copy(
        update={"low_frequency_axis": axis})})
    pairs = tuple(pair.model_copy(update={"report": pair.report.model_copy(update={
        "top": pair.report.top.model_copy(update={"low_frequency_axis": axis})})}) for pair in best_result.pairs)
    labelled = best_result.model_copy(update={"scheme": project, "pairs": pairs})
    store = best_store(tmp_path, labelled)
    view = _best(store.path)
    assert LOW_FREQUENCY_AXES[axis.value] in str(view["title"])
    frequency = view["frequency"]
    assert isinstance(frequency, dict) and not frequency["error"]
    assert frequency["axis_text"] == LOW_FREQUENCY_AXES[axis.value]


_CHARTS = ("frequency", "rfz", "plan")


def _errors(view: dict[str, object]) -> list[str]:
    charts = [view[key] for key in _CHARTS]
    assert all(isinstance(chart, dict) for chart in charts)
    return [str(cast(dict[str, object], chart)["error"]) for chart in charts]


@pytest.mark.parametrize(("other_search", "trial"), [(False, 8), (True, 0)])
def test_best_refuses_a_file_that_is_not_the_ledger_trial(tmp_path: Path, best_result: SchemeResult,
                                                          other_search: bool, trial: int) -> None:
    """審查 4a 05：搜尋帳選中試算 0，那個檔名底下放的卻是試算 8（或另一場搜尋的試算 0）的結果（還原時放錯）：
    三張圖都不畫，講帳本指的跟檔裡寫的各是哪一份；換回真的試算 0 就照畫。"""
    from aosr.reporting.result import ResultOrigin, save_result
    store = best_store(tmp_path, best_result)
    search_id = "f" * 32 if other_search else store.search_id
    wrong = best_result.model_copy(update={"origin": ResultOrigin(kind="search_candidate", search_id=search_id,
                                                                    trial_number=trial)})
    save_result(wrong, store.candidate_path(0))
    view = _best(store.path)
    errors = _errors(view)
    assert all(error.startswith("讀不到：") and "試算 0" in error for error in errors), errors
    assert all(("另一場搜尋" in error) if other_search else ("試算 8" in error) for error in errors), errors
    assert all(set(cast(dict[str, object], view[key])) == {"error"} for key in _CHARTS)
    right = best_result.model_copy(update={"origin": ResultOrigin(kind="search_candidate", search_id=store.search_id,
                                                                    trial_number=0)})
    save_result(right, store.candidate_path(0))
    assert _errors(_best(store.path)) == ["", "", ""]


def test_best_refuses_a_plain_run_result_in_the_ledger_trial(tmp_path: Path, best_result: SchemeResult) -> None:
    """審查 4a 05 補：帳本選中試算 0，那個檔名底下放的卻是另一個方案的一般計算結果（出處種類是一般執行 run）：
    它不是這場搜尋算出來的候選，三張圖都不畫、白話講清楚；換回這場搜尋的試算 0 就照畫。"""
    from aosr.reporting.result import ResultOrigin, save_result
    store = best_store(tmp_path, best_result)
    other = best_result.model_copy(update={"scheme": best_result.scheme.model_copy(update={"scheme_id": "other-room"}),
                                           "origin": ResultOrigin(kind="run")})
    save_result(other, store.candidate_path(0))
    view = _best(store.path)
    errors = _errors(view)
    assert all(error.startswith("讀不到：") and "不是這場搜尋的候選" in error for error in errors), errors
    assert all(set(cast(dict[str, object], view[key])) == {"error"} for key in _CHARTS)
    right = best_result.model_copy(update={"origin": ResultOrigin(kind="search_candidate", search_id=store.search_id,
                                                                  trial_number=0)})
    save_result(right, store.candidate_path(0))
    assert _errors(_best(store.path)) == ["", "", ""]


def test_temporary_read_error_is_not_kept_for_that_version(tmp_path: Path, best_result: SchemeResult,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 4a 08：檔案沒變、第一次讀剛好碰到暫時的讀檔錯誤：伺服器不把錯誤記成這一版的固定結果，回覆標明可以再問；
    下一次同一版就重讀、照畫。"""
    from aosr.gui.search_view import _document
    store = best_store(tmp_path, best_result)
    path = store.candidate_path(0)
    reads: list[Path] = []

    def flaky(target: Path) -> dict[str, object]:
        reads.append(target)
        if len(reads) == 1:
            raise OSError("temporary")
        return _document(target)

    monkeypatch.setattr("aosr.gui.search_best._document", flaky)
    cache = BestCache()
    first = _best(store.path, cache=cache)
    assert all("temporary" in error for error in _errors(first))
    assert first.get("retry") is True
    second = _best(store.path, cache=cache)
    assert second["version"] == first["version"]
    assert _errors(second) == ["", "", ""] and "retry" not in second
    assert reads == [path, path]


def test_same_size_same_mtime_replacement_is_read_again(tmp_path: Path, best_result: SchemeResult) -> None:
    """審查 4a 09：同一個檔名換成另一份同大小的檔、修改時間也照原樣還原（保留時間戳的還原）：
    伺服器快取要讀到新的那一份，給瀏覽器的版本也要變，瀏覽器才會重抓。"""
    import os
    import re
    store = best_store(tmp_path, best_result)
    path = store.candidate_path(0)
    cache = BestCache()
    before = build_search_view(store.path, server_physics="測試", server_program="測試").best_versions["search"].version
    first = cache.read(path)
    old = path.stat()
    engine = str(first["engine_commit"])
    flipped = ("x" if engine[0] != "x" else "y") + engine[1:]
    text = path.read_text(encoding="utf-8")
    swapped = re.sub(r'("engine_commit":\s*")[^"]*"', lambda match: f'{match.group(1)}{flipped}"', text, count=1)
    assert swapped != text and len(swapped.encode("utf-8")) == len(text.encode("utf-8"))
    replacement = path.with_name("replacement.json")
    replacement.write_text(swapped, encoding="utf-8")
    replacement.replace(path)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    now = path.stat()
    assert (now.st_mtime_ns, now.st_size) == (old.st_mtime_ns, old.st_size)
    assert cache.read(path)["engine_commit"] == flipped
    after = build_search_view(store.path, server_physics="測試", server_program="測試").best_versions["search"].version
    assert after != before
