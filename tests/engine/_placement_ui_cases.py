"""02 正式介面（#2009）考卷共用的自編房間與搜完的擺位：數字全是考卷自己編的，不是哪一間真的房間（#314）。

房間沿用 ``flow_project("stand")``（6 × 4 × 3 m、前牆 x0、書架腳架）；左牆（y0）開一扇內建雙層玻璃落地窗、右牆（yL）與後牆（xL）
各一扇內建實心木門，其餘照原本的整面牆。搜完的那一場照 ``test_gui_search_jobs`` 的命令列樣子建資料夾，細算 ``shifts`` 幾組，
每一組照同一份控制組結果、喇叭往後挪一點，結果檔都是真的結果格式（讀得回、帶三項低頻與早期反射）。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from aosr.geometry.shoebox import Point
from aosr.physics.zone_fill import Box as FillBox, fill_wall
from aosr.reporting.result import SchemeResult, save_result
from aosr.scoring.contract import QualityCategory
from aosr.scoring.contract_base import MetricState, ReasonCode
from aosr.search.ledger import LedgerRow, create_for
from aosr.search.refine import RefineLedger, RefineRow
from aosr.search.refine_run import header_for
from aosr.search.store import SearchStore, candidate_name, refine_result_name
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gui_best_cases import search_origin
from tests.engine._opening_cases import DOOR, WINDOW, surface
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_search_jobs import NAME, _body, _done_status, _finish, _folder, _jobs

Doc = dict[str, object]
# 牆 → （區代號, 沿牆, 離地, 材料）。左牆 y0 沿 x、右牆 yL 沿 x、後牆 xL 沿 y。
OPENINGS: dict[str, tuple[str, tuple[float, float], tuple[float, float], str]] = {
    "y0": ("w1", (2.0, 4.0), (0.0, 2.4), WINDOW), "yL": ("d1", (3.5, 4.4), (0.0, 2.1), DOOR),
    "xL": ("d2", (1.4, 2.3), (0.0, 2.1), DOOR)}


def _wall(walls: dict[str, float], wall: str) -> Doc:
    return {"kind": "constant_impedance", "impedance_pa_s_m": walls[wall]}


def opening_document() -> Doc:
    """``flow_project("stand")`` 加三扇門窗；其餘牆照固定阻抗。"""
    document = cast(Doc, flow_project("stand").model_dump(mode="json")) | {"scheme_id": NAME}
    scene = cast(Doc, document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    # 舊的一面一個阻抗換成分區清單（兩種只准給一種）：每一面照原本那個阻抗，門窗那一面切出門窗、其餘補滿。
    walls = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {wall: [{"area": "whole_wall", "material": _wall(walls, wall)}] for wall in walls}
    for wall, (key, u_m, v_m, code) in OPENINGS.items():
        width = room["Ly"] if wall[0] == "x" else room["Lx"]
        filled = fill_wall(wall, width, room["Lz"], [FillBox(id=key, u_m=u_m, v_m=v_m)], min_side_m=0.0)
        assert not filled.problems, filled.problems
        zones[wall] = [{"area": "rectangle", "id": zone.id, "u_m": list(zone.u_m), "v_m": list(zone.v_m),
                        "material": surface(code) if zone.id == key else _wall(walls, wall)} for zone in filled.zones]
    scene["surface_zones_by_wall"] = zones
    return document


def write_scheme(data_dir: Path, document: Doc | None = None) -> Path:
    path = data_dir / "schemes" / f"{NAME}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(opening_document() if document is None else document), encoding="utf-8")
    return path


_TEMPLATE_CACHE: dict[tuple[int, bool], tuple[SchemeResult, dict[str, object], str]] = {}


def _trim_for_board(document: Doc) -> None:
    """拿掉 02 畫面（placement_rows / placement_for_trial）完全不讀的大塊欄位（#2032），
    其餘每個數字、評分、曲線點、窗內反射、wall_pairs 與 raw_quantities 都原樣保留。"""
    for pair in cast(list[Doc], document["pairs"]):
        report = cast(Doc, pair["report"])
        report["path_table"] = None
    candidate = cast(Doc, document["candidate"])
    for item in cast(list[Doc], candidate["evaluations"]):
        if item["category"] == QualityCategory.CHANNEL_MATCHING.value and isinstance(item["payload"], dict):
            cast(Doc, item["payload"])["reflection_asymmetry"] = {
                "state": MetricState.UNAVAILABLE.value,
                "reason_codes": [ReasonCode.MISSING_POINTS.value],
                "reflections_evaluator_version": None,
                "reflections_settings_fingerprint": None,
                "source_flags": [],
                "frequency_range_hz": None,
                "window_upper_ms": None,
                "primary_receiver_id": None,
                "comparison_order": [],
                "points": [],
                "one_sided": [],
            }
        elif item["category"] == QualityCategory.REFLECTIONS_AND_ECHO.value and isinstance(item["payload"], dict):
            payload = cast(Doc, item["payload"])
            kept_channels: list[Doc] = []
            for channel in cast(list[Doc], payload["channels"]):
                if not channel.get("is_primary"):
                    continue
                kept_paths = [path for path in cast(list[Doc], channel["reflections"])
                              if path.get("within_window") and path.get("broadband_level_db") is not None]
                kept_channels.append(channel | {"reflections": kept_paths})
            payload["channels"] = kept_channels


def _cached_body_tail(result: SchemeResult, *, compact: bool) -> str:
    """同一份結果物件在同一個工人只 dump 一次 JSON；換喇叭座標與出處時只重編那一小段。"""
    key = (id(result), compact)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None and cached[0] is result:
        return cached[2]
    document = cast(Doc, result.model_dump(mode="json"))
    if compact:
        _trim_for_board(document)
    # 拿掉每一組會改的 scheme / origin，其餘欄位壓成只序列化一次的 JSON 尾段。
    tail_doc = {name: value for name, value in document.items() if name not in ("scheme", "origin")}
    tail = json.dumps(tail_doc, separators=(",", ":"), allow_nan=False)[1:]
    _TEMPLATE_CACHE[key] = (result, document, tail)
    return tail


def _write_shifted(target: Path, twin: Path, result: SchemeResult, shift: float,
                   origin: Doc, *, compact: bool) -> None:
    tail = _cached_body_tail(result, compact=compact)
    speakers = {key: Point(point.x + shift, point.y, point.z) for key, point in result.scheme.speakers.items()}
    scheme_doc = result.scheme.model_copy(update={"speakers": speakers}).model_dump(mode="json")
    head = json.dumps({"scheme": scheme_doc, "origin": origin}, separators=(",", ":"), allow_nan=False)[:-1]
    raw = (head + "," + tail).encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    twin.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    twin.write_bytes(raw)


def finished_search(data_dir: Path, result: SchemeResult, shifts: Sequence[float] = (0.0, 0.3, 0.6, 0.9),
                    body: Doc | None = None, launcher: FakeLauncher | None = None,
                    *, compact: bool = False) -> tuple[FakeLauncher, str, SearchStore]:
    """方案先照 ``opening_document`` 寫好，開一場（假的命令列）、建資料夾，細算 ``shifts`` 幾組：喇叭往後挪 ``shift``，
    總代價 2.0、2.1、…；回（假命令列、工作代號、搜尋資料夾）。"""
    launcher = launcher or FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    write_scheme(data_dir)
    job_id = cast(str, jobs.start(NAME, _body() | (body or {}))["job_id"])
    store = SearchStore.open(_folder(jobs, job_id, _done_status(best=0)))
    store.ensure_refine_dir()
    book = create_for(store)
    refine = RefineLedger.create(store.refine_ledger_path, header_for(store))
    for number, shift in enumerate(shifts):
        if compact:
            origin = cast(Doc, search_origin(store.search_id, number).model_dump(mode="json"))
            _write_shifted(store.refine_result_path(number), store.candidate_path(number),
                           result, shift, origin, compact=True)
        else:
            speakers = {key: Point(point.x + shift, point.y, point.z) for key, point in result.scheme.speakers.items()}
            moved = result.model_copy(update={"scheme": result.scheme.model_copy(update={"speakers": speakers}),
                                              "origin": search_origin(store.search_id, number)})
            save_result(moved, store.refine_result_path(number))
            save_result(moved, store.candidate_path(number))
        params = {"front_distance": 1.0 + shift, "spacing": 1.2, "listening_distance": 2.2}
        book.append(LedgerRow(batch_index=0, trial_number=number, params_m=params,
                              unit_params_hex={key: (0.5).hex() for key in params}, outcome="scored",
                              score=1.0 + number, reason=None, violation_m=None, seconds=1.0,
                              result_file=candidate_name(number)))
        refine.append(RefineRow(round=1, trial_number=number, result_file=refine_result_name(number),
                                outcome="scored", total_cost=2.0 + number / 10, seconds=1.0))
    _finish(jobs, job_id, 0, start=0, auto=0)
    launcher.active.clear()
    return launcher, job_id, store
