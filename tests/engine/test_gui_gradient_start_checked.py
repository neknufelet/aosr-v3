"""第三階段預覽之後別的分頁改了搜尋區，原分頁用同一份表單開跑（Astra 往前補審第十一批 #1108 r1-2，2026-12-02）。

開服務那一層換成假的（``test_gui_gradient_jobs`` 的 ``FakeLauncher``）：只看伺服器收不收這一跑、交出去的設計快照是哪一份。

搜尋設定檔在按下開始之後才改（#2102）：建替身途中、送出之前、送出之後到引擎讀檔之前，三段都不能用改過的數字跑。引擎那一段
照送出去的命令列真的叫引擎讀設定的那一支（與整支命令列一次）。
"""
from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import httpx
import pytest

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.config.paths import config_path
from aosr.gradient import cli
from aosr.gradient.fixed_surfaces import parse_allowed_targets
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare
from aosr.gui.gradient_records import GradientJob
from aosr.gui.material_editor import user_library_path
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.gui.zone_design import DesignSettings, read_design, write_design
from aosr.materials import library
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_gpu_recheck import _files
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _data, _design, _jobs, _place_surrogate, _serve
from tests.engine.test_gui_gradient_prepare import _finish_build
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
    version = str(jobs.preview(NAME, GradientRequest())["input_version"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    narrowed = _optimizable(cavity={"adjustable": True, "range_m": [0.0, 0.06], "initial_m": 0.04})
    path.write_text(library.dump_user_library((narrowed,)), encoding="utf-8")
    assert str(jobs.preview(NAME, GradientRequest())["input_version"]) != version  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(ActionRefused, match="預覽之後改過了"):
        jobs.start(NAME, GradientRequest(), checked=version)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched == []


# ---- 按下開始之後才改搜尋設定檔（#2102） ----

CAVITY = "cavity_range_m = [0.0, 0.250]"
REFUSED = "搜尋設定檔剛改過，這次沒有開跑；重新看過再按一次"


class SendingLauncher(FakeLauncher):
    """服務一送出去就發生 ``sent`` 這件事（引擎還沒讀設定檔）。"""

    def __init__(self) -> None:
        super().__init__()
        self.sent: Callable[[], object] = lambda: None

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        super().launch(unit, argv, env=env, cwd=cwd)
        self.sent()


def _own_settings(data_dir: Path, launcher: FakeLauncher) -> GradientJobs:
    """搜尋設定檔是自己一份（放在資料夾外面），考卷改得了。"""
    path = data_dir.with_name("settings.toml")
    path.write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), settings_path=path)


def _narrow_cavity(jobs: GradientJobs) -> None:
    """只改第一種材料的空腔上限 25 → 20 公分；材料的名稱與順序都不變。"""
    before, path = jobs.search_settings(), jobs.settings_path
    assert path is not None
    path.write_text(path.read_text(encoding="utf-8").replace(CAVITY, "cavity_range_m = [0.0, 0.200]", 1), encoding="utf-8")
    after = jobs.search_settings()
    assert after != before and [family.id for family in after.family] == [family.id for family in before.family]


def _command(launcher: FakeLauncher) -> list[str]:
    argv = launcher.launched[-1][1]
    return argv[argv.index("aosr.gradient.cli") + 1:]


def _engine_reads(launcher: FakeLauncher) -> MaterialGradientSettings:
    """照最後送出去的命令列，引擎真的拿去跑的那一份設定。"""
    args = cli._parser().parse_args(_command(launcher))
    return cli._start_materials(args, args.settings, parse_allowed_targets(args.allowed))[1]  # type: ignore[attr-defined, no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


@pytest.mark.parametrize("when", ["planning", "queued", "sending"])
def test_numbers_changed_before_sending_open_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """開跑送出之前改了空腔上限（組好計畫、排隊等開跑鎖、快照都寫好了三個時點）：抓照開。什麼都不留，再看過一次就開得了。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _own_settings(data_dir, launcher)
    version, before = str(jobs.preview(NAME, GradientRequest())["input_version"]), _files(data_dir)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    def change() -> None:
        _narrow_cavity(jobs)

    if when == "planning":
        real = jobs._surrogate  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

        def surrogate(scheme: Scheme) -> Path:
            monkeypatch.setattr(jobs, "_surrogate", real)
            change()
            return real(scheme)  # type: ignore[no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        monkeypatch.setattr(jobs, "_surrogate", surrogate)
    with pytest.raises(ActionRefused, match=REFUSED):
        jobs.start(NAME, GradientRequest(), checked=version, before_launch=change if when == "queued" else None,  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                   after_job_lock=change if when == "sending" else None)
    assert launcher.launched == [] and _files(data_dir) == before
    with pytest.raises(ActionRefused, match=REFUSED):  # 畫面還是舊的；只有設定檔改過，不怪到方案或材料庫
        jobs.start(NAME, GradientRequest(), checked=version)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    jobs.start(NAME, GradientRequest(), checked=str(jobs.preview(NAME, GradientRequest())["input_version"]))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _engine_reads(launcher) == jobs.search_settings()


def test_numbers_changed_while_the_surrogate_is_built_open_nothing(tmp_path: Path) -> None:
    """建替身的時候改了空腔上限：抓建好自己接著開。替身留著，請人看過再按；再按就開。"""
    data_dir, launcher = _bare_data(tmp_path, surrogate=False), FakeLauncher()
    jobs = _own_settings(data_dir, launcher)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=10.0)
    try:
        started = prepare.start(NAME, GradientRequest(), checked=str(prepare.preview(NAME, GradientRequest())["input_version"]))
        _narrow_cavity(jobs)
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, str(cast(Record, started["build"])["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        view = cast(Record, prepare.status()["prepare"])
        assert view["state"] == "stale" and view["message"] == REFUSED and len(launcher.launched) == 1
        prepare.start(NAME, GradientRequest(), checked=str(prepare.preview(NAME, GradientRequest())["input_version"]))
        assert len(launcher.launched) == 2 and _engine_reads(launcher) == jobs.search_settings()
    finally:
        prepare.close()


@pytest.mark.parametrize("told", [True, False], ids=["version", "no-version"])
def test_the_prepare_entry_opens_with_the_numbers_it_read_or_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told: bool) -> None:
    """準備入口自己先核一次、再交給開跑；兩次之間改了空腔上限：抓沒帶預覽版本時，開跑那一支拿改過的當成本來就這樣，照開。"""
    launcher = FakeLauncher()
    jobs = _own_settings(_data(tmp_path), launcher)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=10.0)
    version, real = str(prepare.preview(NAME, GradientRequest())["input_version"]), jobs.start  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    def changed_meanwhile(*args: object, **kwargs: object) -> object:
        _narrow_cavity(jobs)
        return cast(Callable[..., object], real)(*args, **kwargs)

    monkeypatch.setattr(jobs, "start", changed_meanwhile)
    try:
        with pytest.raises(ActionRefused, match=REFUSED):
            prepare.start(NAME, GradientRequest(), checked=version if told else None)
        assert launcher.launched == []
    finally:
        prepare.close()


def test_numbers_changed_after_sending_are_refused_where_the_engine_reads_them(tmp_path: Path) -> None:
    """服務送出去了、引擎還沒讀設定檔的那一段改了空腔上限：抓引擎照改過的數字跑。"""
    launcher = SendingLauncher()
    jobs = _own_settings(_data(tmp_path), launcher)
    launcher.sent = lambda: _narrow_cavity(jobs)
    jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(ValueError, match=REFUSED):
        _engine_reads(launcher)


def test_the_run_refused_by_the_engine_says_why(tmp_path: Path) -> None:
    """同上，整支命令列真的叫一次（連包一層的執行入口）：沒有開出搜尋資料夾，畫面讀得到那一句。"""
    launcher = SendingLauncher()
    jobs = _own_settings(_data(tmp_path), launcher)
    launcher.sent = lambda: _narrow_cavity(jobs)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    unit, argv, _env, cwd = launcher.launched[0]
    command = [word for word in argv if word != "--compute-check"]  # 雲端沒有顯卡；拒收走在用卡之前
    subprocess.run(command, env=forward_cpu_pins(child_process_env()) | {"CUDA_VISIBLE_DEVICES": ""}, cwd=cwd, timeout=300, check=False)
    launcher.active.discard(unit)
    ended = jobs.get(str(view["job_id"]))
    lines = cast(list[str], cast(list[Record], ended["steps"])[0]["log_tail"])
    assert ended["state"] == "failed" and ended["folder"] is None and lines[-1].endswith(f"失敗：ValueError：{REFUSED}"), lines


@pytest.mark.parametrize("change", ["nothing", "only-a-comment"])
def test_the_same_numbers_open_as_before(tmp_path: Path, change: str) -> None:
    """控制組：設定檔沒改、或只多一行註解，照開，引擎讀到的就是預覽那一份；以前的工作紀錄（命令列沒帶設定指紋）照樣讀得回。"""
    data_dir, launcher = _data(tmp_path), SendingLauncher()
    jobs = _own_settings(data_dir, launcher)
    previewed, path = jobs.search_settings(), jobs.settings_path
    assert path is not None

    def comment() -> None:
        if change == "only-a-comment":
            path.write_text(path.read_text(encoding="utf-8") + "# 只多一行註解\n", encoding="utf-8")

    launcher.sent = comment
    view = jobs.start(NAME, GradientRequest(), checked=str(jobs.preview(NAME, GradientRequest())["input_version"]), after_job_lock=comment)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert len(launcher.launched) == 1 and _engine_reads(launcher) == previewed
    saved = data_dir / "gradient" / str(view["job_id"]) / "job.json"
    job = GradientJob.model_validate_json(saved.read_text(encoding="utf-8"))
    argv = list(job.steps[0].argv)
    if (flag := "--settings-fingerprint") in argv:
        del argv[argv.index(flag):argv.index(flag) + 2]
    old = job.model_copy(update={"steps": (job.steps[0].model_copy(update={"argv": tuple(argv)}),)})
    saved.write_text(old.model_dump_json(), encoding="utf-8")
    assert jobs.get(old.job_id)["state"] == "checking" and jobs._job(old.job_id) == old
