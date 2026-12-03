"""第三階段預覽之後別的分頁改了搜尋區，原分頁用同一份表單開跑（Astra 往前補審第十一批 #1108 r1-2，2026-12-02）。

開服務那一層換成假的（``test_gui_gradient_jobs`` 的 ``FakeLauncher``）：只看伺服器收不收這一跑、交出去的設計快照是哪一份。"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from aosr.gui.gradient_jobs import ActionRefused
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, read_design, write_design
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _data, _design, _jobs, _serve
from tests.engine.test_material_gradient_library import _optimizable


def test_start_refuses_when_the_search_zones_changed_after_the_preview(tmp_path: Path) -> None:
    """預覽時 x0 兩區都交給搜尋；另一分頁把其中一區改成保留原牆並存檔；原分頁表單沒動、直接按開始。修前照開，
    搜的是另一組區（使用者確認的是預覽那一份）。開跑帶回預覽的輸入版本，對不上就 409 不開跑；照新內容重新預覽之後再開就收。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    seen: list[httpx.Response] = []
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))

    async def scenario(client: httpx.AsyncClient) -> None:
        preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
        assert preview.status_code == 200, preview.text
        version = str(_record(preview.json()).get("input_version", "no-version"))
        write_design(data_dir, _design({"x0": {"r0_c0": "search", "r1_c1": "keep_original"},
                                        "ceiling": {"r0_c1": "keep_original"}}), scheme)
        seen.append(await client.post(f"/api/gradient/schemes/{NAME}/start?checked={version}", json={}))
        again = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
        seen.append(await client.post(
            f"/api/gradient/schemes/{NAME}/start?checked={_record(again.json()).get('input_version', 'no-version')}", json={}))

    _serve(data_dir, launcher, scenario)
    refused, started = seen
    assert refused.status_code == 409 and "預覽之後改過了" in refused.json()["error"], refused.text
    assert started.status_code == 200, started.text
    assert len(launcher.launched) == 1
    snapshot = DesignSettings.model_validate_json(
        (data_dir / "gradient" / str(started.json()["job_id"]) / "design.json").read_text(encoding="utf-8"))
    assert snapshot == read_design(data_dir, NAME) and snapshot.zones["x0"]["r1_c1"].mode == "keep_original"


def _record(value: object) -> Record:
    assert isinstance(value, dict)
    return value


def test_start_refuses_when_the_material_library_changed_after_the_preview(tmp_path: Path) -> None:
    """預覽時使用者材料的空腔可調 0～10 cm；另一分頁在材料頁把它收窄成 0～6 cm 並存檔；原分頁直接按開始。修前預覽的
    輸入版本只算方案與設計設定，材料庫改了還是同一版，開跑照新範圍跑、畫面仍是舊的（逐塊審主線第一步 #7，兩輪）。
    材料庫也算進版本：對不上就不開跑；照新內容重新預覽之後的版本才收（這一題只核拒收，收的那一半同上一題）。"""
    data_dir = _data(tmp_path)
    path = user_library_path(data_dir)
    path.write_text(library.dump_user_library((_optimizable(),)), encoding="utf-8")
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    version = str(jobs.preview(NAME, GradientRequest())["input_version"])
    narrowed = _optimizable(cavity={"adjustable": True, "range_m": [0.0, 0.06], "initial_m": 0.04})
    path.write_text(library.dump_user_library((narrowed,)), encoding="utf-8")
    assert str(jobs.preview(NAME, GradientRequest())["input_version"]) != version
    with pytest.raises(ActionRefused, match="預覽之後改過了"):
        jobs.start(NAME, GradientRequest(), checked=version)
    assert launcher.launched == []
