"""02 擺位列多給的數字（#2009，placement_figures.py、placement_rows.py）：低頻三項拆項（超低頻 30–100 Hz、中低頻 100–250 Hz、
座位穩定度 30–250 Hz）、四區各自最強的早期反射、並排比另外三列原始量（殘響時間、音色平衡、左右聲道匹配；指揮 12-18 核准 C），
以及這一場是照哪一套用途、哪幾個門檻搜的。全是讀結果檔存下的量測，不重算、不改分數：總代價與排序照舊。

結果是控制組低頻方案（考卷共用一份），房間是考卷自編的，不是真的房間（#314）。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.placement_figures import candidate_of, measured_extras, three_axes, zone_strongest
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory
from tests.engine._placement_ui_cases import finished_search
from tests.engine.test_gui_search_jobs import _jobs
from tests.engine.test_low_frequency_response_reload import saved as saved
from tests.engine.test_low_frequency_response_three_axis import _v1

Record = dict[str, object]


def _document(result: SchemeResult) -> Record:
    return cast(Record, result.model_dump(mode="json"))


def test_three_axes_come_with_their_bands_and_add_up_to_the_total(saved: SchemeResult) -> None:
    axes = three_axes(candidate_of(_document(saved)), saved.scheme.purpose)
    assert axes["state"] == "scored", axes
    assert axes["bands_hz"] == {"low": [30.0, 100.0], "mid": [100.0, 250.0], "seat": [30.0, 250.0]}
    values = [cast(float, axes[key]) for key in ("low", "mid", "seat")]
    assert all(math.isfinite(value) for value in values)
    assert cast(float, axes["total"]) == pytest.approx(sum(values), rel=1e-12)


def test_a_result_without_a_low_frequency_category_says_so_instead_of_zero(saved: SchemeResult) -> None:
    document = _document(saved)
    candidate = cast(Record, document["candidate"])
    candidate["evaluations"] = [item for item in cast(list[Record], candidate["evaluations"])
                                if item["category"] != QualityCategory.LOW_FREQUENCY_RESPONSE.value]
    assert three_axes(candidate_of(document), saved.scheme.purpose) == {"state": "none", "reason": "這一組沒有算低頻"}


def test_each_zone_keeps_its_strongest_reflection_inside_the_window(saved: SchemeResult) -> None:
    found = zone_strongest(candidate_of(_document(saved)), {})
    assert found is not None
    assert set(cast(Record, found["zones"])) == {"front", "lateral", "rear", "vertical"}
    window = cast(float, found["window_ms"])
    for zone in cast(dict[str, Record | None], found["zones"]).values():
        if zone is None:
            continue
        assert 0 <= cast(float, zone["delay_ms"]) <= window
        assert cast(float, zone["level_db"]) <= 0
        assert cast(list[str], zone["walls"])


def test_measured_values_are_the_raw_quantities_and_a_missing_one_is_none(saved: SchemeResult) -> None:
    document = _document(saved)
    found = measured_extras(candidate_of(document))
    raw = {(item["category"], quantity["name"]): quantity["value"] for item in cast(list[Record], cast(Record, document["candidate"])["evaluations"])
           for quantity in cast(list[Record], item["raw_quantities"])}
    reverb = [raw.get((QualityCategory.REVERBERATION.value, name)) for name in ("500Hz.t20_s", "1000Hz.t20_s")]
    if all(isinstance(value, float) for value in reverb):
        assert found["reverb_s"] == pytest.approx(sum(cast(list[float], reverb)) / 2, rel=1e-12)
    else:
        assert found["reverb_s"] is None
    # 拿掉其中一個量：那一列整個變成沒有（畫面寫「未提供」），不拿剩下的一個湊。
    for item in cast(list[Record], cast(Record, document["candidate"])["evaluations"]):
        item["raw_quantities"] = [quantity for quantity in cast(list[Record], item["raw_quantities"])
                                  if quantity["name"] not in ("1000Hz.t20_s", "right.residual_rms_db")]
    missing = measured_extras(candidate_of(document))
    assert (missing["reverb_s"], missing["timbre_db"]) == (None, None)
    assert missing["channel_db"] == found["channel_db"]


def test_placement_rows_carry_axes_zones_measured_and_the_searched_purpose(tmp_path: Path, saved: SchemeResult) -> None:
    _, job_id, _ = finished_search(tmp_path, saved)
    jobs = _jobs(tmp_path)
    rows = jobs.placements(job_id)
    listed = cast(list[Record], rows["rows"])
    assert [row["total"] for row in listed] == [2.0, 2.1, 2.2, 2.3]
    for row in listed:
        assert cast(Record, row["axes"])["state"] == "scored"
        assert set(cast(Record, row["measured"])) == {"reverb_s", "timbre_db", "channel_db"}
        assert set(cast(Record, cast(Record, row["zones"])["zones"])) == {"front", "lateral", "rear", "vertical"}
    searched = cast(Record, rows["searched_purpose"])
    assert (searched["name"], searched["label"]) == ("dedicated_two_channel_listening_room", "家用聆聽室")
    assert set(cast(Record, searched["thresholds_db"])) == {"front", "lateral", "rear", "vertical"}
    assert rows["searched_openings"] == {"state": "done", "reason": "", "openings": []}


def test_rows_of_a_search_saved_with_the_old_low_frequency_ruler_still_list_every_group(tmp_path: Path, saved: SchemeResult) -> None:
    """舊結果檔（#1990 契約：改三項低頻尺之前存的那一類）：四組照樣列出、一組都不掉進讀不到，三項照講是舊尺，總代價照存的。"""
    _, job_id, _ = finished_search(tmp_path, _v1(saved))
    rows = _jobs(tmp_path).placements(job_id)
    assert rows["read_errors"] == []
    listed = cast(list[Record], rows["rows"])
    assert [row["total"] for row in listed] == [2.0, 2.1, 2.2, 2.3]
    for row in listed:
        assert row["axes"] == {"state": "old", "reason": "這一組是改用三項低頻尺之前存的，沒有三項拆項"}
        assert isinstance(row["zones"], dict) and set(cast(Record, row["measured"])) == {"reverb_s", "timbre_db", "channel_db"}
