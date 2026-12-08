"""第三階段「拿去算結果頁」（採用）中斷後重按、或終點匯出檔被換掉（Astra 往前補審第十一批 #1108，2026-12-02）。

一般計算是真的 ``JobManager``（執行程式什麼都不做），第三階段的工作與終點檔用 ``test_gui_gradient_follow`` 的假開服務層。"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import cast

import pytest

import aosr.gui.gradient_follow as follow_module
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gui.gradient_follow import ADOPTED_FILE, GradientFollow, adopted_name
from aosr.gui.gradient_jobs import ActionRefused
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings, ZoneDesign, read_design, write_design
from aosr.gui.zone_result import derive_baseline
from aosr.materials.scattering import MaterialScattering
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_gradient_follow import _done_job, _exported, _follow
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _data, _place_surrogate


def _crash_before_record(monkeypatch: pytest.MonkeyPatch, follow: GradientFollow, job_id: str) -> None:
    """第一次按採用：方案、設計設定、一般計算都做了，``adopted.json`` 落盤前中斷。"""
    original = follow_module._write_atomic
    crashed: list[Path] = []

    def crash_once(path: Path, text: str) -> None:
        if path.name == ADOPTED_FILE and not crashed:
            crashed.append(path)
            raise OSError("模擬採用紀錄落盤前中斷")
        original(path, text)

    monkeypatch.setattr(follow_module, "_write_atomic", crash_once)
    with pytest.raises(OSError, match="落盤前中斷"):
        follow.adopt(job_id)


def _runs(data_dir: Path) -> set[str]:
    return {path.stem for path in (data_dir / "runs").glob("*.json")}


def test_a_retried_adopt_does_not_take_a_later_run_started_from_the_home_page(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """#1108 r1-1：重按採用只照方案名挑最晚開的一般計算。中斷之後使用者從首頁把同名方案改成別的數字算了一次
    （再改回來），重按就把那一筆（算的是另一份內容）永久記成這一跑的終點結果。要接回的只有採用自己開的那一筆。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
    _crash_before_record(monkeypatch, follow, job_id)
    (adopt_run,) = _runs(data_dir)
    name = adopted_name(NAME, job_id)
    path = data_dir / "schemes" / f"{name}.json"
    saved = path.read_text(encoding="utf-8")
    document = json.loads(saved)
    document["speakers"] = {key: {**point, "z": point["z"] + 0.1} for key, point in document["speakers"].items()}
    path.write_text(json.dumps(document), encoding="utf-8")
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    home_run = str(manager.start(path)["run_id"])
    path.write_text(saved, encoding="utf-8")
    detail = follow.adopt(job_id)
    assert cast(Record, detail["adopted"])["run_id"] == adopt_run != home_run


def test_a_retried_adopt_keeps_design_settings_saved_after_the_interruption(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """#1108 r1-3、r2-N1：重按採用把開跑那一刻的設計設定快照整份蓋回去，中斷之後（或別的分頁）替這份新方案存好的
    設計設定就不見了。設計設定只在這份方案還沒有時才帶過去。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
    _crash_before_record(monkeypatch, follow, job_id)
    name = adopted_name(NAME, job_id)
    carried = read_design(data_dir, name)
    original = read_design(data_dir, NAME)
    assert carried is not None and original is not None
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    # #1742 起採用會自動把原方案指回開跑那一份（original_scheme_id 已經是 NAME），改那一格就不是改動了；改深度上限。
    edited = carried.model_copy(update={"room_max_depth_m": 0.25})
    assert edited != carried
    write_design(data_dir, edited, scheme)
    follow.adopt(job_id)
    assert read_design(data_dir, name) == edited


def test_adopt_refuses_an_exported_scheme_that_is_not_the_one_the_endpoint_wrote(tmp_path: Path) -> None:
    """#1108 r2-N2：採用直接讀匯出檔，不核終點檔記的 SHA-256。匯出檔事後被換（手改、別的程式寫過），存成方案、
    開一般計算的就是另一份，結果頁卻掛在這一跑的終點底下。對不上就不收，什麼都不存、不開計算。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
    folder = Path(str(follow.gradient.get(job_id)["folder"]))
    exported = folder / folder_files.EXPORTED_SCHEME_FILE
    document = json.loads(exported.read_text(encoding="utf-8"))
    document["speakers"] = {key: {**point, "z": point["z"] + 0.1} for key, point in document["speakers"].items()}
    exported.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ActionRefused, match="SHA-256"):
        follow.adopt(job_id)
    assert not _runs(data_dir) and not (data_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").exists()
    assert hashlib.sha256(exported.read_bytes()).hexdigest() != json.loads(
        (folder / folder_files.ENDPOINT_FILE).read_text(encoding="utf-8"))["exported_scheme_sha256"]


def test_adopt_does_not_replace_a_scheme_another_tab_saved_under_the_same_name_meanwhile(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1108 r2-N1：採用先看新方案的路徑不在、再整份換上。別的分頁另存同名方案正好落在這兩步中間（一般存檔已經回了
    成功），採用就把它換成終點那一份，使用者存的內容不見了。這裡讓另存在採用寫暫存檔那一刻落地。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
    name = adopted_name(NAME, job_id)
    path = data_dir / "schemes" / f"{name}.json"
    other = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")) | {"scheme_id": name}
    other["speakers"] = {key: {**point, "z": point["z"] + 0.1} for key, point in other["speakers"].items()}
    original = tempfile.mkstemp

    def other_tab_saves_first(suffix: str, prefix: str, dir: Path) -> tuple[int, str]:
        if prefix.startswith(f".{name}.") and not path.exists():
            path.write_text(json.dumps(other), encoding="utf-8")
        return original(suffix=suffix, prefix=prefix, dir=dir)

    monkeypatch.setattr(tempfile, "mkstemp", other_tab_saves_first)
    with pytest.raises(ActionRefused, match="內容不同"):
        follow.adopt(job_id)
    assert json.loads(path.read_text(encoding="utf-8")) == other and not _runs(data_dir)


def test_adopt_refuses_a_run_whose_design_snapshot_is_missing(tmp_path: Path) -> None:
    """#1108 r2-N3：網頁開的每一跑都寫了設計快照（至少一區交給搜尋才開得了）。快照不見了採用照樣成功，結果頁不知道
    原方案指哪一份，拿終點的牆當原牆、判成沒東西可比。缺快照就不收，什麼都不存、不開計算。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    (data_dir / "gradient" / job_id / "design.json").unlink()
    with pytest.raises(ActionRefused, match="設計設定快照"):
        _follow(data_dir, launcher).adopt(job_id)
    assert not _runs(data_dir) and not (data_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").exists()


def test_adopt_keeps_the_zones_own_scattering_under_the_layer_the_search_put_on(tmp_path: Path) -> None:
    """Fable 留下的第三批 L4（照碼讀、拿不準）：搜尋區 x0 r0_c0 原本自己帶散射 0.42，終點在它上面貼一層、朝房間換成那一層
    的散射。採用時設計設定只照開跑那一刻的快照原樣帶過去，沒記原牆自己的散射；沒指原方案時結果頁拆掉貼層的原牆基準
    照 ``mounted_wall_scattering`` 放回，修前是空的，原牆基準掉回整面或預設值。數字考卷自填。"""
    data_dir = _data(tmp_path)
    own = {"value": 0.42, "source": "考卷自填"}
    source = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    source["scene"]["surface_zones_by_wall"]["x0"][0]["scattering"] = own
    scheme = Scheme.model_validate(source)
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": {"r0_c0": ZoneDesign(mode="search")}}), scheme)
    _place_surrogate(data_dir, scheme)
    exported = _exported()
    cell = cast(list[dict[str, object]], cast(dict[str, dict[str, object]], exported["scene"])["surface_zones_by_wall"]["x0"])[0]
    assert cell["id"] == "r0_c0"
    cell["material"] = {"kind": "mounted_on_wall", "wall": cell["material"], "layers": [
        {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05,
         "flow_resistivity_pa_s_m2": 16000.0}]}
    cell["scattering"] = {"value": 0.9, "source": "考卷自填"}
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, exported)
    _follow(data_dir, launcher).adopt(job_id)
    name = adopted_name(NAME, job_id)
    carried = read_design(data_dir, name)
    assert carried is not None
    assert carried.zones["x0"]["r0_c0"].mounted_wall_scattering == MaterialScattering.model_validate(own)
    adopted = Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    row = next(row for row in derive_baseline(adopted, settings=carried).zones if (row.wall, row.zone_id) == ("x0", "r0_c0"))
    assert row.baseline_scattering == MaterialScattering.model_validate(own)
