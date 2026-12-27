"""#1106（#1082 段 1-6b）第三階段搜尋頁的伺服器補件：進度細節、終點方案存成新方案並開一般計算、頁面與靜態檔。

開服務那一層與一般計算都換成假的（假的開服務層記下被叫了什麼；一般計算的執行程式是「什麼都不做」的 Python）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from aosr.gui.zone_result import Baseline
    from aosr.gui.zone_result_routes import ZoneResultDeps, ZoneResultView

import httpx
import pytest

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import LaunchFailed
from aosr.config.paths import config_path
import aosr.gui.gradient_follow as follow_module
from aosr.gui.gradient_follow import ADOPTED_FILE, RIGID_BASELINE_WARNING, GradientFollow, adopted_name, descent_steps
from aosr.gui.jobs import JobManager
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.material_editor import USER_LIBRARY_NAME, user_library_path
from aosr.materials import library
from aosr.gui.zone_design import UNFINISHED_WORDS, read_design, write_design
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _data, _finish, _folder, _jobs, _scheme
from tests.engine.test_material_gradient_library import _ENTRY, FIXED, USER, _fixed, _optimizable

DESCENT = folder_files.LEDGER_FILE


def _ledger(folder: Path, descent_rows: int, *, extra: tuple[str, ...] = ()) -> None:
    """假帳本：標頭一列、descent 若干列（起點那一列也是 descent）、再接幾列別的階段。"""
    lines = [json.dumps({"ledger_version": "v6"})]
    lines.extend(json.dumps({"step": index, "phase": "descent"}) for index in range(descent_rows))
    lines.extend(json.dumps({"step": descent_rows + index, "phase": phase}) for index, phase in enumerate(extra))
    (folder / DESCENT).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_descent_steps_count_rows_after_the_starting_row(tmp_path: Path) -> None:
    """抓把起點那一列算成一步（60 步走滿會印 61／60）、把別的階段算進往下走、或讀不懂的列讓整頁壞掉。"""
    assert descent_steps(tmp_path) is None
    _ledger(tmp_path, 61, extra=("snap", "retune", "candidate_jump", "round_decision"))
    assert descent_steps(tmp_path) == 60
    with (tmp_path / DESCENT).open("a", encoding="utf-8") as stream:
        stream.write("不是 JSON\n")
    assert descent_steps(tmp_path) == 60
    _ledger(tmp_path, 1)
    assert descent_steps(tmp_path) == 0
    (tmp_path / DESCENT).write_text(json.dumps({"ledger_version": "v6"}) + "\n", encoding="utf-8")
    assert descent_steps(tmp_path) == 0


def _serve(data_dir: Path, launcher: FakeLauncher, scenario: Callable[[httpx.AsyncClient], Awaitable[None]]) -> None:
    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher,
                                     runner=(sys.executable, "-c", "pass")))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            await scenario(client)
    asyncio.run(go())


def _log(data_dir: Path, view: Record, index: int, text: str) -> None:
    path = data_dir / "gradient" / str(view["job_id"]) / "steps" / f"{index}.log"
    path.write_text(text, encoding="utf-8")


def test_detail_shows_steps_notes_and_the_full_failure_line(tmp_path: Path) -> None:
    """抓步數上限沒照開跑時指定的值、注意行（空腔不調）沒撈出來、失敗原因只給最後 8 行而把真正那一行截掉，
    或還在跑、做完的步驟也被當成失敗撈原因。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest(max_steps=45))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    seen: list[Record] = []

    async def scenario(client: httpx.AsyncClient) -> None:
        empty = (await client.get(f"/api/gradient/runs/{job_id}/detail")).json()
        assert empty["descent_steps"] is None and empty["max_steps"] == 45 and empty["failures"] == []
        folder = _folder(data_dir, view, None)
        _ledger(folder, 11)
        _log(data_dir, view, 0, "注意：材料 my_wool 的空腔不調（固定 0.05 m）\n開始搜尋\n")
        running = (await client.get(f"/api/gradient/runs/{job_id}/detail")).json()
        assert running["descent_steps"] == 10 and running["notes"] == ["注意：材料 my_wool 的空腔不調（固定 0.05 m）"]
        assert running["failures"] == []
        _finish(data_dir, launcher, view, EXIT_STOPPED)
        seen.append((await client.get(f"/api/gradient/runs/{job_id}/detail")).json())
        resumed = jobs.resume(job_id)
        failure = "梯度搜尋接續失敗：MaterialsRefused：使用者材料庫快照被改過（SHA-256 不同），拒收"
        _log(data_dir, resumed, 1, "\n".join([failure, *(f"收尾第 {index} 行" for index in range(20))]) + "\n")
        _finish(data_dir, launcher, resumed, 1)
        seen.append((await client.get(f"/api/gradient/runs/{job_id}/detail")).json())

    _serve(data_dir, launcher, scenario)
    stopped, failed = seen
    assert stopped["failures"] == [] and stopped["state"] == "stopped"
    assert failed["state"] == "failed" and failed["failures"] == [
        "梯度搜尋接續失敗：MaterialsRefused：使用者材料庫快照被改過（SHA-256 不同），拒收"]
    assert failed["notes"] == ["注意：材料 my_wool 的空腔不調（固定 0.05 m）"]


def _done_job(data_dir: Path, launcher: FakeLauncher, exported: Record) -> str:
    """一跑走到終點做完：資料夾、終點檔、匯出的方案都在。"""
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = _folder(data_dir, view, None)
    _finish(data_dir, launcher, view, 0)
    view = jobs.endpoint(str(view["job_id"]))
    _finish(data_dir, launcher, view, 0)
    text = json.dumps(exported)
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")
    assert jobs.get(str(view["job_id"]))["state"] == "done"
    return str(view["job_id"])


def _exported() -> Record:
    document = cast(Record, json.loads(_scheme().model_dump_json()))
    document["scheme_id"] = f"{NAME}-trial-gradient-0123abcd"
    return document


def test_adopt_saves_the_endpoint_scheme_with_its_design_and_starts_one_run(tmp_path: Path) -> None:
    """抓沒做完就讓人存、匯出方案沒過網頁檢查就存、設計設定沒跟過去（結果頁算改善要它）、按兩次開兩筆計算、
    或結果頁的網址指錯。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    early = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    early_id = str(early["job_id"])
    seen: list[Record] = []

    async def scenario(client: httpx.AsyncClient) -> None:
        refused = await client.post(f"/api/gradient/runs/{early_id}/adopt", json={})
        assert refused.status_code == 409 and "終點做完" in refused.json()["error"]
        _finish(data_dir, launcher, early, 1)
        job_id = _done_job(data_dir, launcher, _exported())
        first = await client.post(f"/api/gradient/runs/{job_id}/adopt", content=b"{}",
                                  headers={"content-type": "application/json"})
        assert first.status_code == 200, first.text
        again = await client.post(f"/api/gradient/runs/{job_id}/adopt", json={})
        assert again.status_code == 200
        seen.extend((first.json(), again.json(), {"job_id": job_id}))

    _serve(data_dir, launcher, scenario)
    first, again, ids = seen
    job_id = str(ids["job_id"])
    name = adopted_name(NAME, job_id)
    adopted = cast(Record, first["adopted"])
    assert adopted["scheme_id"] == name == f"{NAME}-search-{job_id[:8]}"
    assert adopted["result_url"] == f"/results/{adopted['run_id']}"
    assert cast(Record, again["adopted"])["run_id"] == adopted["run_id"]
    saved = Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    assert saved.scheme_id == name and saved.scene == _scheme().scene
    design = read_design(data_dir, name)
    original = read_design(data_dir, NAME)
    assert design is not None and original is not None
    assert design.scheme_id == name and design.zones == original.zones
    runs = sorted((data_dir / "runs").glob("*.json"))
    assert [path.stem for path in runs] == [adopted["run_id"]]
    record = json.loads((data_dir / "gradient" / job_id / ADOPTED_FILE).read_text(encoding="utf-8"))
    assert record["run_id"] == adopted["run_id"] and record["scheme_id"] == name


def test_adopt_is_refused_while_a_halfway_record_is_left_for_the_new_name(tmp_path: Path) -> None:
    """新乙複查高：採用要寫的新方案名還留著「換到一半」紀錄（還沒放回原本的）時不准寫。
    這條路直接呼叫 write_design、不看紀錄：修前用同一個檔名把留著的紀錄蓋成現在混版的位元組、寫成功再刪掉。
    網頁回的是白話一句（不是 500、不是英文）；被擋時紀錄檔位元組不變、做法檔不准長出來。"""
    import base64

    from aosr.gui.zone_design import UNFINISHED_WORDS, SAVING_DIR

    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    name = adopted_name(NAME, job_id)
    design_file = data_dir / "designs" / f"{name}.json"
    # 上一次存到一半、還沒放回原本的：紀錄裡有一格放不回原本的（那一格現在是一個資料夾，換不上去），重開網頁也留著。
    stuck = data_dir / "designs" / "keep.json"
    stuck.mkdir(parents=True)
    journal = data_dir / SAVING_DIR / f"{name}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    # 紀錄的鍵是相對於資料夾的路徑：從變數組出來（不是寫死的字串），值與原本一模一樣。
    journal.write_text(json.dumps({stuck.relative_to(data_dir).as_posix(): base64.b64encode(b"{}").decode("ascii"),
                                   f"designs/{name}.json": None}), encoding="utf-8")
    record = journal.read_bytes()

    async def scenario(client: httpx.AsyncClient) -> None:
        refused = await client.post(f"/api/gradient/runs/{job_id}/adopt", content=b"{}",
                                    headers={"content-type": "application/json"})
        assert refused.status_code == 400, refused.text
        assert UNFINISHED_WORDS in refused.json()["error"], refused.text

    _serve(data_dir, launcher, scenario)
    assert journal.read_bytes() == record, "留著的還原紀錄被蓋掉了"
    assert not design_file.exists(), "做法檔被寫了"


def _left_record_for(data_dir: Path, name: str, design: bytes | None) -> tuple[Path, bytes]:
    """同名方案的「換到一半」紀錄（designs/saving/<名字>.json），而且撐得過開站時的自動放回：
    紀錄裡的位置檔那一格現在是一個資料夾，放不回原本的，所以紀錄留著。回紀錄檔與它的位元組。"""
    import base64

    from aosr.gui.zone_design import SAVING_DIR

    places = data_dir / "designs" / "places" / f"{name}.json"
    places.mkdir(parents=True)
    journal = data_dir / SAVING_DIR / f"{name}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({
        f"designs/{name}.json": None if design is None else base64.b64encode(design).decode("ascii"),
        f"designs/places/{name}.json": base64.b64encode(b"{}").decode("ascii")}), encoding="utf-8")
    return journal, journal.read_bytes()


def test_adopt_is_refused_before_writing_the_scheme_while_a_halfway_record_is_left(tmp_path: Path) -> None:
    """新乙第四輪第 1 條：採用要寫的新名字還留著「換到一半」紀錄時，要在寫任何檔之前就拒絕。
    修前方案檔先建好才輪到做法那一支被擋：留下沒有做法的半套方案（訊息還說「這一份先不讀也不寫」）。
    被擋時：方案檔不准長出來、不准開算、不准記採用；紀錄位元組不變。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    name = adopted_name(NAME, job_id)
    journal, record = _left_record_for(data_dir, name, None)

    async def scenario(client: httpx.AsyncClient) -> None:
        refused = await client.post(f"/api/gradient/runs/{job_id}/adopt", content=b"{}",
                                    headers={"content-type": "application/json"})
        assert refused.status_code == 400, refused.text
        assert UNFINISHED_WORDS in refused.json()["error"], refused.text

    _serve(data_dir, launcher, scenario)
    assert not (data_dir / "schemes" / f"{name}.json").exists(), "被擋之前已經先寫了新方案檔"
    runs = sorted((data_dir / "runs").glob("*.json")) if (data_dir / "runs").is_dir() else []
    assert runs == [], f"開算了：{runs}"
    assert not (data_dir / "gradient" / job_id / ADOPTED_FILE).exists(), "記了採用"
    assert journal.read_bytes() == record, "留著的還原紀錄被蓋掉了"


def test_adopt_with_an_existing_design_is_refused_while_a_halfway_record_is_left(tmp_path: Path) -> None:
    """新乙第四輪第 1 條另一半：做法檔已經在的時候，採用整段不經 write_design，修前照樣開算、記採用。
    留著紀錄的方案不准開算（算的可能是混版；之後重開網頁檔還會被紀錄放回舊的，結果跟磁碟上的方案對不上）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    name = adopted_name(NAME, job_id)
    design_file = data_dir / "designs" / f"{name}.json"
    design_file.parent.mkdir(parents=True, exist_ok=True)
    design_file.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": name, "zones": {}}),
                           encoding="utf-8")
    journal, record = _left_record_for(data_dir, name, design_file.read_bytes())

    async def scenario(client: httpx.AsyncClient) -> None:
        refused = await client.post(f"/api/gradient/runs/{job_id}/adopt", content=b"{}",
                                    headers={"content-type": "application/json"})
        assert refused.status_code == 400, refused.text
        assert UNFINISHED_WORDS in refused.json()["error"], refused.text

    _serve(data_dir, launcher, scenario)
    runs = sorted((data_dir / "runs").glob("*.json")) if (data_dir / "runs").is_dir() else []
    assert runs == [], f"開算了：{runs}"
    assert not (data_dir / "gradient" / job_id / ADOPTED_FILE).exists(), "記了採用"
    assert journal.read_bytes() == record, "留著的還原紀錄被蓋掉了"


def test_adopt_refuses_a_bad_export_or_a_different_scheme_under_the_same_name(tmp_path: Path) -> None:
    """抓匯出的方案壞了照存、把別人同名的方案蓋掉、或亂給的代號拿去組路徑。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    bad = _exported()
    cast(Record, bad["scene"])["room_m"] = "不是房間"
    bad_job = _done_job(data_dir, launcher, bad)
    seen: list[httpx.Response] = []

    async def scenario(client: httpx.AsyncClient) -> None:
        seen.append(await client.post(f"/api/gradient/runs/{bad_job}/adopt", json={}))
        seen.append(await client.post(f"/api/gradient/runs/{'..'}/adopt", json={}))
        seen.append(await client.get(f"/api/gradient/runs/{'0' * 32}/detail"))

    _serve(data_dir, launcher, scenario)
    refused, traversal, missing = seen
    assert refused.status_code == 400 and "過不了網頁的方案檢查" in refused.json()["error"]
    assert not (data_dir / "schemes" / f"{adopted_name(NAME, bad_job)}.json").exists()
    assert traversal.status_code == 404 and missing.status_code == 404
    assert not (data_dir / ADOPTED_FILE).exists()

    other_dir = _data(tmp_path / "other")
    other = FakeLauncher()
    job_id = _done_job(other_dir, other, _exported())
    taken = cast(Record, json.loads(_scheme("single").model_dump_json())) | {"scheme_id": adopted_name(NAME, job_id)}
    (other_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").write_text(json.dumps(taken), encoding="utf-8")
    before = (other_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").read_bytes()
    seen.clear()

    async def taken_scenario(client: httpx.AsyncClient) -> None:
        seen.append(await client.post(f"/api/gradient/runs/{job_id}/adopt", json={}))

    _serve(other_dir, other, taken_scenario)
    assert seen[0].status_code == 409 and "內容不同" in seen[0].json()["error"]
    assert (other_dir / "schemes" / f"{adopted_name(NAME, job_id)}.json").read_bytes() == before


def test_page_and_static_files_are_served(tmp_path: Path) -> None:
    """抓頁面網址沒掛、靜態檔沒登記（瀏覽器拿到 404 整頁空白）、03 頁底「開始挑材料」沒有連過來（#1342 起首頁沒有直接的連結）。"""
    data_dir = _data(tmp_path)
    seen: list[httpx.Response] = []

    async def scenario(client: httpx.AsyncClient) -> None:
        for path in ("/gradient", *(f"/static/gradient.{kind}" for kind in ("js", "css")), *(f"/static/{name}" for name in ("zone_modes.js",))):
            seen.append(await client.get(path))

    _serve(data_dir, FakeLauncher(), scenario)
    page, script, style, home = seen
    assert page.status_code == 200 and "<title>最佳化材料</title>" in page.text and 'src="/static/gradient.' in page.text
    assert script.status_code == 200 and "/api/gradient/runs/" in script.text
    assert style.status_code == 200 and home.status_code == 200 and "`/gradient?scheme=" in home.text


def test_web_process_with_this_page_never_imports_jax(tmp_path: Path) -> None:
    """抓這一支為了數帳本把物理（JAX）拉進網頁行程。"""
    code = ("import sys; import aosr.gui.app, aosr.gui.gradient_follow; "
            "raise SystemExit(1 if 'jax' in sys.modules else 0)")
    env = forward_cpu_pins(child_process_env())
    env["TMPDIR"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_detail_of_a_launch_failure_shows_the_service_error(tmp_path: Path) -> None:
    """抓開服務那一層失敗（沒留輸出）時細節頁整個讀不出來。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    launcher.fail = "systemd-run 找不到"
    jobs = _jobs(data_dir, launcher)
    with pytest.raises(LaunchFailed, match="systemd-run 找不到"):
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = next(path.name for path in (data_dir / "gradient").iterdir())
    seen: list[Record] = []

    async def scenario(client: httpx.AsyncClient) -> None:
        seen.append((await client.get(f"/api/gradient/runs/{job_id}/detail")).json())
        seen.append((await client.get(f"/api/gradient/jobs/{job_id}")).json())

    _serve(data_dir, FakeLauncher(), scenario)
    detail, view = seen
    assert detail["state"] == "failed" and detail["failures"] == []
    assert cast(list[Record], view["steps"])[0]["error"] == "systemd-run 找不到"


def _follow(data_dir: Path, launcher: FakeLauncher) -> GradientFollow:
    jobs = _jobs(data_dir, launcher)
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    return GradientFollow(jobs, manager, lambda document: [])


def test_adopt_interrupted_before_its_record_reuses_the_started_run(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """抓「開了一般計算、``adopted.json`` 還沒落盤就中斷，重按又開第二筆」：一般計算是真的 ``JobManager``
    （執行程式什麼都不做），第一次寫採用紀錄時丟錯，重按要接回同一筆、計算狀態檔只有一份。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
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
    started = [path.stem for path in (data_dir / "runs").glob("*.json")]
    assert len(started) == 1 and not (data_dir / "gradient" / job_id / ADOPTED_FILE).exists()
    detail = follow.adopt(job_id)
    assert [path.stem for path in (data_dir / "runs").glob("*.json")] == started
    assert cast(Record, detail["adopted"])["run_id"] == started[0]


def test_job_ids_are_checked_before_any_path_is_built(tmp_path: Path) -> None:
    """抓代號沒先驗格式就拿去組路徑：「..」會讀到工作資料夾外面那一份 adopted.json。網址裡的「..」可能在送出前就被
    併掉，所以直接叫函式考。"""
    data_dir = _data(tmp_path)
    follow = _follow(data_dir, FakeLauncher())
    planted = {"job_id": "0" * 32, "scheme_id": "planted", "run_id": "1" * 32, "created_at": 0.0}
    for folder in (data_dir, data_dir / "gradient"):
        (folder / ADOPTED_FILE).write_text(json.dumps(planted), encoding="utf-8")
    for job_id in ("..", ".", "../gradient", "0" * 31):
        # 訊息是這一支格式檢查的那一句（後端深處也會丟 FileNotFoundError，但訊息只有代號）：證明是先擋下、沒去讀檔。
        with pytest.raises(FileNotFoundError, match="沒有這一跑"):
            follow.adopt(job_id)
        with pytest.raises(FileNotFoundError):
            follow.detail(job_id)


@pytest.mark.parametrize(("mount", "original", "warned"), [
    ("rigid", None, True), ("rigid", "room-original", False), ("on_wall", None, False)])
def test_rigid_mount_without_an_original_scheme_is_warned(tmp_path: Path, mount: str, original: str | None,
                                                          warned: bool) -> None:
    """抓選了「貼在硬底上」又沒指原方案時沒警告（結果頁會把搜尋的區當成沒動、改善算成零），或沒這個問題時亂警告。"""
    data_dir = _data(tmp_path)
    if original is not None:
        design = read_design(data_dir, NAME)
        assert design is not None
        write_design(data_dir, design.model_copy(update={"original_scheme_id": original}), _scheme())
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest.model_validate({"mount": mount}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    detail = _follow(data_dir, launcher).detail(str(view["job_id"]))
    assert (detail["baseline_warning"] == RIGID_BASELINE_WARNING) is warned
    assert (detail["baseline_warning"] is None) is not warned


# ---- #1188 第 4 條：舊那一場的材料名照開跑時的材料庫快照，不照現在的材料庫 ----

OLD_WOOL, OLD_PANEL = "60K 岩棉（自填）", "固定吸音板（自填）"
NEW_WOOL, NEW_PANEL = "60K 岩棉 100 mm（改過）", "固定吸音板 厚版（改過）"
BUILTIN_FIXED = "glass_wool_48k_50mm_gap50"


def _renamed() -> tuple[library.LibraryEntry, ...]:
    """同兩個代號，開跑之後改了名、固定那一筆連阻抗也改了（現在的使用者材料庫）。"""
    panel = _ENTRY.validate_python(_fixed().model_dump(mode="json") | {
        "label": NEW_PANEL, "material": {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}})
    return (_optimizable(label=NEW_WOOL), cast(library.FixedEntry, panel))


def _tried_job(data_dir: Path, launcher: FakeLauncher, targets: tuple[str, ...]) -> str:
    """一場搜尋（開跑時使用者材料庫是空的，替身閘門才過得了）加一輪換樣板帳本：x0@r0_c0 各試一次 ``targets``。"""
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = _folder(data_dir, view, None)
    rows: list[Record] = [{"ledger_version": "v3"}]
    rows.extend({"phase": "quick_score", "round": 0, "candidate": f"x0@r0_c0->{target}", "value": 3.0 + index}
                for index, target in enumerate(targets))
    rows.append({"phase": "template_decision", "round": 0, "value": 2.9, "stop_reason": "沒有超過改善門檻",
                 "decision": {"baseline_value": 2.9, "accepted": None}})
    (folder / folder_files.TEMPLATES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(view["job_id"])


def _tried_labels(detail: Record) -> list[str]:
    (only,) = cast(list[Record], detail["template_tries"])
    return [str(item["label"]) for item in cast(list[Record], only["tries"])]


def test_template_tries_name_materials_from_the_library_snapshot_of_that_run(tmp_path: Path) -> None:
    """抓 #1188 第 4 條：同一個材料代號開跑之後改了名，舊那一場「換樣板試過什麼」印成新名字（配的是舊分數）。
    工作資料夾裡的材料庫快照寫舊名、使用者材料庫同代號改新名：可調家族與固定候選兩條路都要給舊名，也不該多講那一句。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER, f"fixed:{FIXED}", f"fixed:{BUILTIN_FIXED}"))
    snapshot = data_dir / "gradient" / job_id / USER_LIBRARY_NAME
    snapshot.write_text(library.dump_user_library((_optimizable(), _fixed())), encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    detail = _follow(data_dir, launcher).detail(job_id)
    builtin = next(entry.label for entry in library.builtin_entries() if entry.id == BUILTIN_FIXED)
    assert _tried_labels(detail) == [f"{OLD_WOOL}（可調）", f"{OLD_PANEL}（固定，整塊選或不選）",
                                     f"{builtin}（固定，整塊選或不選）"]
    assert detail["template_names_note"] is None


@pytest.mark.parametrize(("snapshot_text", "reason"), [(None, "沒有存下來"), ("{壞掉的 JSON", "讀不進來")])
def test_template_tries_without_a_usable_snapshot_say_the_names_are_todays(tmp_path: Path, snapshot_text: str | None,
                                                                          reason: str) -> None:
    """抓「開跑時的材料庫沒存（或讀不進來）、帳本裡卻有內建查不到的代號」時默默印現在的名字：名字只能照現在的
    材料庫，要明講是哪幾筆、為什麼；現在的材料庫也查不到的照印代號、也點名。只有內建材料的那一場不該多講。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (USER, f"fixed:{FIXED}", "fixed:gone_panel", f"fixed:{BUILTIN_FIXED}", "none"))
    if snapshot_text is not None:
        (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).write_text(snapshot_text, encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    follow = _follow(data_dir, launcher)
    detail = follow.detail(job_id)
    assert _tried_labels(detail)[:3] == [f"{NEW_WOOL}（可調）", f"{NEW_PANEL}（固定，整塊選或不選）",
                                         "gone_panel（固定，整塊選或不選）"]
    note = cast(str, detail["template_names_note"])
    assert reason in note and f"「{NEW_WOOL}」「{NEW_PANEL}」的名字照現在的材料庫" in note
    assert "gone_panel" in note and "照印代號" in note
    # 對照：同一種情形但帳本裡只有內建材料與「不貼」——內建的名字不靠快照，不講那一句。
    user_library_path(data_dir).unlink()
    launcher.active.clear()
    plain = _tried_job(data_dir, launcher, (f"fixed:{BUILTIN_FIXED}", "none"))
    if snapshot_text is not None:
        (data_dir / "gradient" / plain / USER_LIBRARY_NAME).write_text(snapshot_text, encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    assert follow.detail(plain)["template_names_note"] is None


@pytest.mark.parametrize("broken", [False, True])
def test_baseline_warning_before_adoption_matches_the_library_snapshot_of_that_run(tmp_path: Path, broken: bool) -> None:
    """抓還沒存成方案時，「結果頁會把哪些區當成沒動」拿現在的材料庫去比那一場的方案快照：開跑之後同代號的固定材料
    改了阻抗改了名，逐位比不到，那一句就默默不見（那一區照樣會被當成沒動）。照那一場的材料庫快照比、印當時的名字。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_dir = data_dir / "gradient" / str(view["job_id"])
    document = json.loads((job_dir / "scheme.json").read_text(encoding="utf-8"))
    zone = next(item for item in document["scene"]["surface_zones_by_wall"]["x0"] if item["id"] == "r0_c1")
    zone["material"] = _fixed().surface_material().model_dump(mode="json")
    (job_dir / "scheme.json").write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    (job_dir / USER_LIBRARY_NAME).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    user_library_path(data_dir).write_text(library.dump_user_library(_renamed()), encoding="utf-8")
    if broken:
        # 快照讀不進來：退回現在的材料庫比（只比內建的話，使用者材料換上去的區就不點名了）；這裡現在那一份還沒改。
        (job_dir / USER_LIBRARY_NAME).write_text("{壞掉的 JSON", encoding="utf-8")
        user_library_path(data_dir).write_text(library.dump_user_library((_fixed(),)), encoding="utf-8")
    warning = _follow(data_dir, launcher).detail(str(view["job_id"]))["baseline_warning"]
    assert isinstance(warning, str) and f"「{OLD_PANEL}」" in warning and "r0_c1" in warning
    assert NEW_PANEL not in warning


def test_a_builtin_added_later_under_the_same_id_does_not_drop_the_run_snapshot(tmp_path: Path,
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 補審 #1201-1（12-01）：舊那一場的快照有使用者材料（代號 FIXED、舊名），之後內建新增了同代號的另一筆。
    修前拿今天的內建去核舊快照，代號撞到就整份丟掉，舊分數配上內建的新名字、還沒有那一句提醒。
    快照只核它自己的格式與內部重複，同代號照快照寫的那一筆。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _tried_job(data_dir, launcher, (f"fixed:{FIXED}",))
    (data_dir / "gradient" / job_id / USER_LIBRARY_NAME).write_text(library.dump_user_library((_fixed(),)),
                                                                     encoding="utf-8")
    today = library.builtin_entries()
    added = _ENTRY.validate_python(_fixed().model_dump(mode="json") | {"label": "後來內建的同代號"})
    monkeypatch.setattr(library, "builtin_entries", lambda: (*today, added))
    monkeypatch.setattr(follow_module, "builtin_entries", lambda: (*today, added))
    detail = _follow(data_dir, launcher).detail(job_id)
    assert _tried_labels(detail) == [f"{OLD_PANEL}（固定，整塊選或不選）"]
    assert detail["template_names_note"] is None


def test_adopt_retried_after_the_run_failed_to_start_keeps_the_design_saved_meanwhile(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 補審 #1471 r2-N1（12-02）：存成方案、一般計算開不起來；人在新方案上把深度上限改成 8 cm 存好，再按一次。
    修前重按又拿這一跑的設計快照整份寫回去，上限變回沒設；現在新方案已經有設計設定就不再覆寫。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    follow = _follow(data_dir, launcher)
    start = follow.jobs.start

    def refuse_once(*args: object, **kwargs: object) -> dict[str, object]:
        monkeypatch.setattr(follow.jobs, "start", start)
        raise RuntimeError("模擬一般計算開不起來")

    monkeypatch.setattr(follow.jobs, "start", refuse_once)
    with pytest.raises(RuntimeError, match="開不起來"):
        follow.adopt(job_id)
    name = adopted_name(NAME, job_id)
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    saved = read_design(data_dir, name)
    assert saved is not None and saved.room_max_depth_m is None
    write_design(data_dir, saved.model_copy(update={"room_max_depth_m": 0.08}), scheme)
    follow.adopt(job_id)
    design = read_design(data_dir, name)
    assert design is not None and design.room_max_depth_m == 0.08, "重按存成方案，把人剛存的深度上限蓋回快照"


def _done_rigid_job_with_changed_source(data_dir: Path, launcher: FakeLauncher) -> tuple[str, bytes]:
    """開一跑 rigid 搜尋至終點（把 x0@r0_c0 換成固定阻抗 1500），再開跑後把原方案的 x0@r0_c0 改成 9999。"""
    from aosr.materials.construction_models import ConstantImpedance

    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest.model_validate({"mount": "rigid"}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    folder = _folder(data_dir, view, None)
    _finish(data_dir, launcher, view, 0)
    view = jobs.endpoint(job_id)
    _finish(data_dir, launcher, view, 0)

    exported = _exported()
    x0_zones = cast(list[Record], cast(Record, cast(Record, exported["scene"])["surface_zones_by_wall"])["x0"])
    for zone in x0_zones:
        if zone["id"] == "r0_c0":
            zone["material"] = ConstantImpedance(impedance_pa_s_m=1500.0).model_dump(mode="json")
    text = json.dumps(exported)
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")

    source_path = data_dir / "schemes" / f"{NAME}.json"
    started_bytes = (data_dir / "gradient" / job_id / "scheme.json").read_bytes()
    tampered = json.loads(source_path.read_text(encoding="utf-8"))
    for zone in tampered["scene"]["surface_zones_by_wall"]["x0"]:
        if zone["id"] == "r0_c0":
            zone["material"] = ConstantImpedance(impedance_pa_s_m=9999.0).model_dump(mode="json")
    source_path.write_text(json.dumps(tampered), encoding="utf-8")
    return job_id, started_bytes


def test_adopt_auto_points_original_scheme_to_start_snapshot_even_if_source_changes_or_vanishes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1742 第 1 條：開跑設計快照沒有 original_scheme_id 時，採用自動指回開跑那一刻的房間快照；
    之後原方案被改動甚至刪掉，結果頁推出的原牆基準照樣是開跑那一刻的房間，也不出現沒指原方案提醒。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gui.zone_result import derive_baseline
    from aosr.gui.zone_result_routes import (
        DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT, BaselineDeps, _original, _settings, start_baseline_alongside, unwrap_notes,
    )

    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id, started_bytes = _done_rigid_job_with_changed_source(data_dir, launcher)
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    bdeps = BaselineDeps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)
    started_baselines: list[str] = []
    real_start_snapshot = manager.start_snapshot

    def record_snapshot(snapshot_text: str, label: str, *, job_fields: dict[str, object] | None = None) -> dict[str, object]:
        started_baselines.append(snapshot_text)
        return real_start_snapshot(snapshot_text, label, job_fields=job_fields)

    monkeypatch.setattr(manager, "start_snapshot", record_snapshot)
    follow = GradientFollow(_jobs(data_dir, launcher), manager, lambda document: [],
                            after_adopt=lambda scheme, run_id: start_baseline_alongside(bdeps, scheme, run_id))
    detail = follow.adopt(job_id)
    adopted = cast(Record, detail["adopted"])
    new_name, run_id = str(adopted["scheme_id"]), str(adopted["run_id"])

    saved_design = read_design(data_dir, new_name)
    assert saved_design is not None and saved_design.original_scheme_id == NAME
    assert detail["baseline_warning"] is None
    assert (data_dir / "runs" / run_id / DESIGN_SNAPSHOT).is_file()
    assert (data_dir / "runs" / run_id / ORIGINAL_SNAPSHOT).read_bytes() == started_bytes

    started_scheme = Scheme.model_validate_json(started_bytes)
    started_r0 = next(z for z in (started_scheme.scene.surface_zones_by_wall or {})["x0"] if getattr(z, "id", None) == "r0_c0")
    assert len(started_baselines) == 1
    alongside = Scheme.model_validate_json(started_baselines[0])
    assert next(z for z in (alongside.scene.surface_zones_by_wall or {})["x0"] if getattr(z, "id", None) == "r0_c0").material == started_r0.material

    # 就算原方案檔整個被刪掉，結果頁原牆照樣是開跑那一刻的房間，也不出現沒指原方案提醒
    (data_dir / "schemes" / f"{NAME}.json").unlink()
    adopted_scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{new_name}.json").read_text(encoding="utf-8"))
    settings = _settings(bdeps, adopted_scheme, run_id)
    original_walls = _original(bdeps, settings, adopted_scheme, run_id)
    assert original_walls is not None
    baseline = derive_baseline(adopted_scheme, original_walls, settings=settings)
    assert unwrap_notes(original_walls, adopted_scheme, settings, library.builtin_entries()) == []
    assert next(z for z in baseline.zones if z.wall == "x0" and z.zone_id == "r0_c0").baseline == started_r0.material

    # 審查考卷漏洞 4：透過 04 結果頁實際入口（ZoneResultHandlers._view 與 GET /api/results/{run_id}/zones）驗讀取接線
    _write_fake_result(data_dir, run_id, adopted_scheme, "phys-v1:" + "a" * 64)
    zdeps = _zone_result_deps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)
    view, route_baseline = _zone_handlers_view(zdeps, run_id)
    assert view.zoned is True and view.state != "refused"
    assert route_baseline is not None
    assert next(z for z in route_baseline.zones if z.wall == "x0" and z.zone_id == "r0_c0").baseline == started_r0.material
    assert not any("設計設定沒有指原方案" in note for note in view.notes), view.notes


def _write_fake_result(data_dir: Path, run_id: str, scheme: Scheme, physics_id: str) -> None:
    from datetime import date
    from aosr.scoring.contract import CONTRACT_SCHEMA_VERSION, CandidateEvaluation
    from aosr.reporting.result import PurposeSettings, RESULT_SCHEMA_VERSION, ResultOrigin, SchemeResult, Timings
    from aosr.reporting.scheme import expected_pairs
    from tests.engine.test_search_report import _pair

    empty_sha = hashlib.sha256(b"{}").hexdigest()
    omni = scheme.model_copy(update={"source_model": "omnidirectional"})
    result = SchemeResult(
        schema_version=RESULT_SCHEMA_VERSION, scheme=omni, engine_commit="a" * 40,
        program_fingerprint="calc-v1:" + "b" * 64, physics_identity=physics_id,
        purpose_settings=PurposeSettings(purpose=omni.purpose, fingerprint=empty_sha, content={}),
        origin=ResultOrigin(kind="run"),
        scope="stage_two_subset", run_date=date(2026, 12, 7), quality_targets_fingerprint="d" * 64,
        timings=Timings(solve_s=0.0, output_s=0.0, evaluate_s=0.0, total_s=1.0),
        pairs=tuple(_pair(omni, speaker, receiver, role) for speaker, receiver, role in expected_pairs(omni)),
        candidate=CandidateEvaluation(schema_version=CONTRACT_SCHEMA_VERSION,
                                      candidate_id=omni.scheme_id, scene_fingerprint="a" * 64, evaluations=()),
    )
    (data_dir / "results" / f"{run_id}.json").write_text(result.model_dump_json(), encoding="utf-8")


def _zone_result_deps(data_dir: Path, manager: JobManager, caps: object, directivity: object,
                      physics_id: str) -> ZoneResultDeps:
    from starlette.responses import JSONResponse
    from aosr.config.capabilities import CapabilityTable
    from aosr.config.directivity_defaults import DirectivityDefaults
    from aosr.gui.zone_result_routes import ZoneResultDeps
    from aosr.reporting.evaluation import LoadedResult

    def unused_load(design_path: Path, baseline_path: Path) -> LoadedResult:
        raise AssertionError("基準沒算過，不該拿來比")

    return ZoneResultDeps(
        data_dir, manager, cast(CapabilityTable, caps), cast(DirectivityDefaults, directivity),
        physics_id, server_stale=lambda: False, stale_response=lambda: JSONResponse({}), load_result=unused_load,
    )


def _zone_handlers_view(zdeps: ZoneResultDeps, run_id: str) -> tuple[ZoneResultView, Baseline | None]:
    from aosr.gui.zone_result_routes import ZoneResultHandlers

    return ZoneResultHandlers(zdeps)._view(run_id)


def test_adopt_freezes_start_snapshot_before_launching_normal_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查 A11：採用必須在一般計算啟動前就寫好開跑快照，啟動後立刻中斷也不會讓 04 退回現行原方案。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT

    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    job_id, started_bytes = _done_rigid_job_with_changed_source(data_dir, launcher)
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    real_start = manager.start
    captured_run_id: list[str] = []
    snapshot_existed_before_start: list[bool] = []

    def start_and_interrupt(scheme_path: Path, *, reference_scheme: str | None = None,
                            job_fields: dict[str, str] | None = None, run_id: str | None = None) -> dict[str, object]:
        if run_id is not None:
            snapshot_existed_before_start.append(
                (data_dir / "runs" / run_id / DESIGN_SNAPSHOT).is_file()
                and (data_dir / "runs" / run_id / ORIGINAL_SNAPSHOT).is_file()
            )
            started = real_start(scheme_path, reference_scheme=reference_scheme, job_fields=job_fields, run_id=run_id)
        else:
            snapshot_existed_before_start.append(False)
            started = real_start(scheme_path, reference_scheme=reference_scheme, job_fields=job_fields)
        captured_run_id.append(str(started["run_id"]))
        raise RuntimeError("模擬啟動一般計算後、寫快照前伺服器中斷")

    monkeypatch.setattr(manager, "start", start_and_interrupt)
    follow = GradientFollow(_jobs(data_dir, launcher), manager, lambda document: [])
    with pytest.raises(RuntimeError, match="中斷"):
        follow.adopt(job_id)

    assert len(captured_run_id) == 1
    assert snapshot_existed_before_start == [True]
    run_id = captured_run_id[0]
    assert (data_dir / "runs" / run_id / ORIGINAL_SNAPSHOT).read_bytes() == started_bytes

    # 刪掉現行原方案，直接從 04 入口讀這筆結果，仍用開跑快照而不拒收
    (data_dir / "schemes" / f"{NAME}.json").unlink()
    new_name = adopted_name(NAME, job_id)
    adopted_scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{new_name}.json").read_text(encoding="utf-8"))
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    _write_fake_result(data_dir, run_id, adopted_scheme, "phys-v1:" + "a" * 64)
    zdeps = _zone_result_deps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)
    view, route_baseline = _zone_handlers_view(zdeps, run_id)
    assert getattr(view, "state") != "refused" and route_baseline is not None


def test_adopt_unchanged_source_without_axis_does_not_trigger_original_moved_note(tmp_path: Path) -> None:
    """審查 A12：原方案原本沒寫低頻軸、開跑快照自動補上後，只要原方案沒被改動，04 不該誤報「開算之後改過」。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.materials.construction_models import ConstantImpedance

    data_dir = _data(tmp_path)
    source_path = data_dir / "schemes" / f"{NAME}.json"
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    raw["scene"]["low_frequency_axis"] = None
    source_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest.model_validate({"mount": "rigid"}))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    folder = _folder(data_dir, view, None)
    _finish(data_dir, launcher, view, 0)
    view = jobs.endpoint(job_id)
    _finish(data_dir, launcher, view, 0)
    exported = _exported()
    text = json.dumps(exported)
    (folder / folder_files.EXPORTED_SCHEME_FILE).write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")

    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    detail = GradientFollow(jobs, manager, lambda document: []).adopt(job_id)
    adopted = cast(Record, detail["adopted"])
    new_name, run_id = str(adopted["scheme_id"]), str(adopted["run_id"])
    adopted_scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{new_name}.json").read_text(encoding="utf-8"))
    _write_fake_result(data_dir, run_id, adopted_scheme, "phys-v1:" + "a" * 64)

    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    zdeps = _zone_result_deps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)
    zview, _ = _zone_handlers_view(zdeps, run_id)
    notes = cast(tuple[str, ...], getattr(zview, "notes"))
    assert not any("開算之後改過" in note for note in notes), notes

    # 真的改動原方案後，提醒就要出現
    raw["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = ConstantImpedance(impedance_pa_s_m=8888.0).model_dump(mode="json")
    source_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    zview_after, _ = _zone_handlers_view(zdeps, run_id)
    notes_after = cast(tuple[str, ...], getattr(zview_after, "notes"))
    assert any("開算之後改過" in note for note in notes_after), notes_after


def test_adopt_preserves_manually_specified_original_scheme_id(tmp_path: Path) -> None:
    """#1742 第 1 條：已手動指過 original_scheme_id 的舊方案照舊，不覆蓋。"""
    data_dir = _data(tmp_path)
    manual_id = "manual-room"
    (data_dir / "schemes" / f"{manual_id}.json").write_text(
        _scheme().model_copy(update={"scheme_id": manual_id}).model_dump_json(), encoding="utf-8")
    design = read_design(data_dir, NAME)
    assert design is not None
    write_design(data_dir, design.model_copy(update={"original_scheme_id": manual_id}), _scheme())
    launcher = FakeLauncher()
    job_id = _done_job(data_dir, launcher, _exported())
    detail = _follow(data_dir, launcher).adopt(job_id)
    new_name = str(cast(Record, detail["adopted"])["scheme_id"])
    saved = read_design(data_dir, new_name)
    assert saved is not None and saved.original_scheme_id == manual_id


def _broken_cut_original_snapshot(tmp_path: Path) -> tuple[Path, str, object, object]:
    """建一組有合法切角原牆快照、但現行原方案檔被外部改壞（喇叭移到切角外）的測試資料。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.reporting.stage_three_plan import pinned_corner_materials
    from tests.engine.test_zone_result_corner_baseline import _planned

    data_dir = _data(tmp_path)
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    base_doc = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    base_doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "whole_wall", "material": ConstantImpedance(impedance_pa_s_m=2100.0).model_dump(mode="json")},
    ]
    cut_original = _planned(NAME, None, base=Scheme.model_validate(base_doc))
    pinned_snapshot = pinned_corner_materials(cut_original, capabilities=caps, directivity=directivity)

    broken_doc = cut_original.model_dump(mode="json")
    first_speaker = next(iter(broken_doc["speakers"]))
    broken_doc["speakers"][first_speaker] = {"x": broken_doc["scene"]["room_m"]["Lx"] - 0.1, "y": 0.1, "z": 1.2}
    Scheme.model_validate(broken_doc)  # 確認現行檔解析得過，只在完整檢查才失敗
    (data_dir / "schemes" / f"{NAME}.json").write_text(json.dumps(broken_doc, indent=2), encoding="utf-8")

    run_id, adopted_name_id = "b" * 32, f"{NAME}-adopted"
    adopted_doc = pinned_snapshot.model_dump(mode="json") | {"scheme_id": adopted_name_id}
    adopted_doc["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = ConstantImpedance(
        impedance_pa_s_m=600.0,
    ).model_dump(mode="json")
    adopted_scheme = Scheme.model_validate(adopted_doc)
    design = read_design(data_dir, NAME)
    assert design is not None
    adopted_design = design.model_copy(update={"scheme_id": adopted_name_id, "original_scheme_id": NAME})
    (data_dir / "schemes" / f"{adopted_name_id}.json").write_text(adopted_scheme.model_dump_json(), encoding="utf-8")
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / DESIGN_SNAPSHOT).write_text(adopted_design.model_dump_json(), encoding="utf-8")
    (run_dir / ORIGINAL_SNAPSHOT).write_text(pinned_snapshot.model_dump_json(), encoding="utf-8")
    (data_dir / "results").mkdir(parents=True, exist_ok=True)
    _write_fake_result(data_dir, run_id, adopted_scheme, "phys-v1:" + "a" * 64)
    return data_dir, run_id, caps, directivity


def test_zone_table_returns_200_from_snapshot_when_current_original_fails_full_check(tmp_path: Path) -> None:
    """複查 N3：原牆快照沒問題、現行原方案檔被外部改壞過不了完整檢查時，04 分區附表照快照回 200，不整張 400。"""
    import asyncio
    import httpx
    from starlette.applications import Starlette
    from aosr.gui.zone_result_routes import zone_result_routes

    data_dir, run_id, caps, directivity = _broken_cut_original_snapshot(tmp_path)
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    zdeps = _zone_result_deps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)

    async def scenario() -> None:
        app = Starlette(routes=zone_result_routes(zdeps))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            reply = await client.get(f"/api/results/{run_id}/zones")
            assert reply.status_code == 200, reply.text
            body = reply.json()
            assert body["zoned"] is True and body["state"] != "refused" and body["rows"]

    asyncio.run(scenario())
