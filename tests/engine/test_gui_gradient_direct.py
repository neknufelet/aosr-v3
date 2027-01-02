"""#2208：最佳化材料頁的預覽與開跑，走正式網頁的真路由，只有「開服務」那一層是假的。

2026-12 直接求解取代舊替身。舊請求帶一堆替身欄位（``gpu_index``、``frequency_batch``、``seen``…），新入口一格都不收；
預覽過期、連按、回覆遺失重送都不准多開一份；讀的網址不准寫檔；收不下的方案當場講是哪一樣，不改走別的算法。
方案是自編的公開小房（:mod:`_direct_case`）。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, cast

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from aosr.config.paths import config_path
from aosr.gui import gradient_jobs
from aosr.gui.app import GuiSettings, create_app
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine._old_job_case import Record, nothing_written, snapshot, write_job, write_search

VIEW = {"X-AOSR-View": "1"}
PLAN, START, JOBS = f"/api/gradient/schemes/{ROOM}/plan", f"/api/gradient/schemes/{ROOM}/start", "/api/gradient/jobs"
OLD, OTHER = "1" * 32, "2" * 32
SURFACES = ("floor", "ceiling", "x0@b", "x0@a", "xL", "y0", "yL")


class Page(NamedTuple):
    app: Starlette
    client: TestClient
    launcher: FakeLauncher
    data_dir: Path

    def plan(self, **parameters: object) -> httpx.Response:
        return cast(httpx.Response, self.client.post(PLAN, json={"parameters": parameters}, headers=VIEW))

    def shown(self, **parameters: object) -> Record:
        answer = self.plan(**parameters)
        assert answer.status_code == 200, answer.text
        return cast(Record, answer.json())

    def start(self, shown: Record, pick: str | None = None, /, **changes: object) -> httpx.Response:
        """照畫面給的那一份送：預覽代號、那個動作與它的確認碼。給了兩個動作時 ``pick`` 要講按哪一個。"""
        action, = (one for one in cast(list[Record], shown["actions"]) if pick in (None, one["id"]))
        order = {"plan_id": shown["plan_id"], "action": action["id"], "parameters": {"carry_on": False}, "confirmation_id": action["confirmation_id"]}
        return cast(httpx.Response, self.client.post(f"{START}?checked={shown['input_version']}", json=order | changes, headers=VIEW))

    def opened(self) -> list[str]:
        """真的寫下工作紀錄的那幾個。"""
        return sorted(path.name for path in (self.data_dir / "gradient").iterdir() if (path / "job.json").is_file())

    def finish(self, job_id: str) -> None:
        """這一個搜尋做完了（假服務結束、離開碼 0、專案檔與結果都在）。"""
        from tests.engine._direct_page_case import write_project
        from tests.engine._gradient_gui_cases import _finish

        write_project(self.data_dir, job_id)
        _finish(self.data_dir, self.launcher, self.client.get(f"{JOBS}/{job_id}").json(), 0)


@contextmanager
def _served(data_dir: Path, launcher: FakeLauncher, settings: Path | None = None, cards: int | None = None) -> Iterator[Page]:
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher, gradient_settings=settings,
                                 gpu_cards=None if cards is None else lambda: cards))
    with TestClient(app, base_url="http://localhost") as client:
        yield Page(app, client, launcher, data_dir)


@pytest.fixture
def page(tmp_path: Path) -> Iterator[Page]:
    from tests.engine._direct_page_case import one_room

    with _served(one_room(tmp_path), FakeLauncher()) as found:
        yield found


@pytest.fixture
def stopped_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """工作檢視讀的鐘停在這一刻：「跑了幾秒」每次請求現算、取整秒，拿兩次請求比整筆的題目不停鐘就會跨秒偶發紅（#2219）。"""
    now = time.time()
    monkeypatch.setattr(gradient_jobs, "time", SimpleNamespace(time=lambda: now))


def _single(answer: httpx.Response) -> Record:
    """單筆回的就是清單那一筆，只多一格：開跑之後 03 改過沒有（不知道是 None）。"""
    found = cast(Record, answer.json())
    assert found.pop("edited_since") in (True, False, None)
    return found


def _items(page: Page) -> dict[str, Record]:
    return {str(item["job_id"]): item for item in page.client.get(JOBS, headers=VIEW).json()["jobs"]}


def _error(answer: httpx.Response, status: int, code: str) -> Record:
    assert answer.status_code == status, answer.text
    body = answer.json()
    assert body["version"] == 1 and set(body["error"]) == {"code", "message", "retryable", "next_step"} and body["error"]["code"] == code, body
    return cast(Record, body["error"])


# ---- 路由 ----

def test_each_address_is_served_once_and_the_old_ones_are_gone(page: Page) -> None:
    """三條一般路由只掛一次；六條建模、兩條準備的舊網址不再有人接。"""
    served = [(method, route.path) for route in page.app.routes if isinstance(route, Route) and route.path.startswith("/api/gradient")
              for method in route.methods or () if method != "HEAD"]
    assert sorted(served) == sorted(set(served))
    assert {("GET", JOBS), ("POST", "/api/gradient/schemes/{name}/plan"), ("POST", "/api/gradient/schemes/{name}/start")} <= set(served)
    gone = [("GET", "/api/gradient/prepare"), ("POST", "/api/gradient/prepare/stop"), ("GET", "/api/gradient/surrogates"),
            ("GET", f"/api/gradient/surrogates/{OLD}"), ("POST", f"/api/gradient/surrogates/{OLD}/stop"), ("POST", "/api/gradient/surrogate-reason"),
            ("POST", f"/api/gradient/schemes/{ROOM}/surrogate/plan"), ("POST", f"/api/gradient/schemes/{ROOM}/surrogate")]
    assert [page.client.request(method, url, json=None if method == "GET" else {}).status_code for method, url in gone] == [404] * len(gone)


# ---- 預覽 ----

def test_preview_stores_exactly_what_it_showed(page: Page) -> None:
    """回覆的預覽代號就是存下來那一份的雜湊；同樣內容再預覽還是同一份；沒有開任何工作。"""
    shown = page.shown()
    assert shown["version"] == 1 and shown["scheme_id"] == ROOM and shown["busy"] is False
    assert [action["id"] for action in cast(list[Record], shown["actions"])] == ["start"]
    assert [(start["surface"], start["start"]) for start in cast(list[Record], shown["starts"])] == [("x0@a", "48K 玻璃棉（可調厚度與空腔）")]
    stored, = (page.data_dir / "gradient-plans").iterdir()
    text = json.dumps(json.loads(stored.read_bytes()), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert stored.name == f"{shown['plan_id']}.json" and hashlib.sha256(text.encode()).hexdigest() == shown["plan_id"]
    assert page.shown() == shown and [path.name for path in (page.data_dir / "gradient-plans").iterdir()] == [stored.name]
    assert page.opened() == [] and page.launcher.launched == []


def test_preview_shows_no_internals(page: Page) -> None:
    """不送資料夾、命令列、裝置與舊流程的字。「用哪個算」那一格的代號是畫面要原樣送回來的，只准出現在那一格，旁邊都有給人看的名字。"""
    shown = page.shown()
    defaults = cast(Record, shown["defaults"])
    picked, offered = defaults.pop("execution"), cast(list[Record], defaults.pop("executions"))
    assert picked == offered[0]["id"] and [(item["id"], item["label"]) for item in offered] == [("gpu", "顯卡"), ("local", "處理器")]
    text = json.dumps(shown, ensure_ascii=False)
    for secret in (str(page.data_dir), "aosr-gradient-", "surrogate", "gpu", "cuda", "scheme.json"):
        assert secret not in text, secret


OLD_FIELDS = {"surrogate": "x.npz", "device": "cpu", "gpu_index": 0, "frequency_batch": 8, "max_full_solves": 3, "stop_residual": 1e-6,
              "auto_cards": True, "seen": [], "prepare": True, "repeat": "all"}


@pytest.mark.parametrize("field", sorted(OLD_FIELDS))
def test_old_fields_are_refused_by_name_and_leave_nothing(page: Page, field: str) -> None:
    """舊請求的每一格，放在裡層或外層、預覽或開跑，都是 400 並點名；零寫入、零開跑。"""
    shown, extra = page.shown(), {field: OLD_FIELDS[field]}
    with nothing_written(page.data_dir):
        answers = [page.plan(**extra), page.client.post(PLAN, json={"parameters": {}} | extra, headers=VIEW),
                   page.start(shown, **extra), page.start(shown, parameters={"carry_on": False} | extra)]
        said = [str(_error(answer, 400, "bad_request")["message"]) for answer in answers]
    assert all(field in text for text in said), said
    assert page.launcher.launched == []


@pytest.mark.parametrize("changes", ({"plan_id": "zz"}, {"plan_id": None}, {"action": "delete"}, {"confirmation_id": "yes"}, {"parameters": {"carry_on": "yes"}}))
def test_a_malformed_order_is_refused(page: Page, changes: Record) -> None:
    shown = page.shown()
    with nothing_written(page.data_dir):
        _error(page.start(shown, **changes), 400, "bad_request")
        assert page.client.post(START, json={"plan_id": shown["plan_id"], "action": "start"}, headers=VIEW).status_code == 400  # 沒帶 checked
        assert page.client.post(PLAN, content=b"{not json", headers=VIEW | {"content-type": "application/json"}).status_code == 400
    assert page.launcher.launched == []


# ---- 開跑 ----

def test_start_opens_one_service_with_the_shown_inputs(page: Page) -> None:
    """一個工作、一個服務；快照逐位等於現在的方案；命令列帶預覽那一版的輸入與設定指紋、每一片從哪裡開始、用哪個算與快取放哪，沒有舊參數。"""
    shown = page.shown(max_steps=3)
    body = page.start(shown).json()
    job_id = str(body["job_id"])
    assert body["version"] == 1 and body["scheme_id"] == ROOM and body["actions"]["stop"] is True and page.opened() == [job_id]
    (unit, argv, env, _), = page.launcher.launched
    directory = page.data_dir / "gradient" / job_id
    command = argv[argv.index("aosr.gradient.cli") + 1:]
    options = {name: command[index + 1] for index, name in enumerate(command[:-1]) if name.startswith("--")}
    assert command[0] == "start" and options["--scheme"] == str(directory / "scheme.json") and options["--input-version"] == shown["input_version"]
    assert options["--max-steps"] == "3" and len(options["--settings-fingerprint"]) == 64
    assert options["--presets"].split(",") == ["glass_wool_48k_50mm_gap50" if name == "x0@a" else "none" for name in SURFACES]
    assert (options["--mount"], options["--device"], options["--model-cache"]) == ("on_wall", "gpu", str(page.data_dir))
    assert sorted(command[index + 1] for index, name in enumerate(command) if name == "--fixed-surface") == sorted(
        f"{name}=scheme-material" for name in SURFACES if name != "x0@a")
    assert "--clean-model-cache" in command and not {"--surrogate", "--gpu-index", "--materials"} & set(command) and env and job_id in unit
    assert (directory / "scheme.json").read_bytes() == (page.data_dir / "schemes" / f"{ROOM}.json").read_bytes()
    record = json.loads((directory / "job.json").read_bytes())
    assert record["schema_version"] == "aosr.gui.gradient_job.v2" and record["input_version"] == shown["input_version"]
    assert not (directory / "carry.json").exists()


def test_carry_on_is_the_only_thing_that_arms_the_follow_up(page: Page) -> None:
    body = page.start(page.shown(), parameters={"carry_on": True}).json()
    assert (page.data_dir / "gradient" / str(body["job_id"]) / "carry.json").is_file()


def test_sending_twice_gives_the_same_job(page: Page) -> None:
    """連按、回覆遺失重送、換一個網頁行程再送，都是原來那一個。"""
    shown = page.shown()
    first = page.start(shown).json()["job_id"]
    again = create_app(GuiSettings(engine_commit="a" * 40, data_dir=page.data_dir, gradient_launcher=page.launcher))
    with TestClient(again, base_url="http://localhost") as other:
        assert page._replace(client=other).start(shown).json()["job_id"] == first
    assert page.start(shown).json()["job_id"] == first and page.opened() == [first] and len(page.launcher.launched) == 1


def test_the_same_search_from_another_preview_joins_the_running_one(page: Page) -> None:
    """「送出的是哪個工作」那張紀錄不見了（別份預覽、別的分頁）：同一個搜尋在跑就回它，不再開。"""
    shown = page.shown()
    first = page.start(shown).json()["job_id"]
    (page.data_dir / "gradient-plans" / f"{shown['plan_id']}.sent.json").unlink()
    assert page.start(shown).json()["job_id"] == first and len(page.launcher.launched) == 1


def _change_scheme(page: Page) -> None:
    from tests.engine._direct_case import scheme_document

    from aosr.reporting.scheme import Scheme

    document = scheme_document(scheme_id=ROOM, bare=True)
    cast(dict[str, dict[str, float]], document["scene"])["scattering_by_wall"]["floor"] = 0.4
    (page.data_dir / "schemes" / f"{ROOM}.json").write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")


def _change_design(page: Page) -> None:
    path = page.data_dir / "designs" / f"{ROOM}.json"
    path.write_text(json.dumps(json.loads(path.read_bytes()) | {"room_max_depth_m": 0.4}), encoding="utf-8")


@pytest.mark.parametrize("change", (_change_scheme, _change_design))
def test_an_expired_preview_opens_nothing_and_brings_a_new_one(page: Page, change: Callable[[Page], None]) -> None:
    """預覽之後方案或設計改過：409、零開跑，附照原本選的重新預覽那一份；照新的送就開得起來。"""
    shown = page.shown(max_steps=4)
    change(page)
    answer = page.start(shown)
    _error(answer, 409, "plan_changed")
    fresh = answer.json()["plan"]
    assert fresh["plan_id"] != shown["plan_id"] and fresh["input_version"] != shown["input_version"] and fresh["plan"]["max_steps"] == 4
    assert page.opened() == [] and page.launcher.launched == []
    assert page.start(fresh).status_code == 200 and len(page.launcher.launched) == 1


def test_a_wrong_version_or_a_damaged_preview_opens_nothing(page: Page) -> None:
    """網址帶的版本不是那一份、存檔被改過、存檔不見：都當成要重新預覽。"""
    shown = page.shown()
    stored = page.data_dir / "gradient-plans" / f"{shown['plan_id']}.json"
    _error(page.start(shown | {"input_version": "0" * 64}), 409, "plan_changed")
    kept = stored.read_text(encoding="utf-8")
    stored.write_text(kept.replace("glass_wool_48k", "glass_wool_24k", 1), encoding="utf-8")
    _error(page.start(shown), 409, "plan_changed")
    stored.unlink()
    _error(page.start(shown), 409, "plan_changed")
    assert page.opened() == [] and page.launcher.launched == []


def test_a_finished_search_needs_the_confirmation_it_showed(page: Page) -> None:
    """跑完的同一份：只給「照樣再跑一次」；沒帶、帶錯確認碼都不開；帶對只多開一份，重送還是那一份。"""
    first = str(page.start(page.shown()).json()["job_id"])
    page.finish(first)
    shown = page.shown()
    action, = cast(list[Record], shown["actions"])
    assert action["id"] == "rerun" and action["confirmation_id"] and action["confirm"]
    for changes in ({"action": "start", "confirmation_id": None}, {"confirmation_id": None}, {"confirmation_id": "0" * 64}):
        answer = page.start(shown, **changes)
        _error(answer, 409, "needs_confirmation")
        assert answer.json()["plan"]["plan_id"] == shown["plan_id"]
    assert page.opened() == [first]
    second = page.start(shown).json()["job_id"]
    assert second != first and page.start(shown).json()["job_id"] == second and page.opened() == sorted([first, str(second)])
    assert len(page.launcher.launched) == 2


@pytest.mark.parametrize("ended", ("開跑前就失敗", "搜到一半失敗", "按了停止", "服務不見了"))
def test_a_search_that_ended_early_can_be_started_afresh(page: Page, ended: str) -> None:
    """同樣的內容上次沒搜完就停了：舊的那份預覽重送還是舊的那一個；重新預覽是新的一份，按下去真的另開一個，不用確認。"""
    shown = page.shown()
    first = str(page.start(shown).json()["job_id"])
    assert page.shown()["plan_id"] == shown["plan_id"]  # 還在跑：同一份
    directory = page.data_dir / "gradient" / first
    if ended == "搜到一半失敗":
        from tests.engine._direct_page_case import write_project

        write_project(page.data_dir, first)
    (directory / "steps" / "0.log").write_text("命令列的輸出\n", encoding="utf-8")
    if ended != "服務不見了":
        code = 3 if ended == "按了停止" else 1
        (directory / "steps" / "0.exit.json").write_text(json.dumps({"exit_code": code, "finished_at": 1790000100}), encoding="utf-8")
    page.launcher.active.clear()
    fresh = page.shown()
    assert [action["id"] for action in cast(list[Record], fresh["actions"])] == ["start"] and fresh["plan_id"] != shown["plan_id"]
    assert page.start(shown).json()["job_id"] == first and len(page.launcher.launched) == 1
    answer = page.start(fresh)
    assert answer.status_code == 200, answer.text
    second = str(answer.json()["job_id"])
    assert second != first and len(page.launcher.launched) == 2 and page.opened() == sorted([first, second])
    assert page.start(fresh).json()["job_id"] == second and page.start(shown).json()["job_id"] == first and len(page.launcher.launched) == 2


def test_another_calculation_keeps_the_door_closed(page: Page) -> None:
    shown = page.shown()
    page.launcher.active.add("aosr-gradient-" + "9" * 32 + "-0")
    assert page.shown()["busy"] is True
    assert _error(page.start(shown), 409, "busy")["retryable"] is True
    assert page.opened() == [] and page.launcher.launched == []


def test_a_service_that_never_came_up_can_be_sent_again(page: Page) -> None:
    """服務沒起來：503、可以重試；再按一次才開，跑著的只有一份。"""
    shown = page.shown()
    page.launcher.fail = "服務管理不在"
    assert _error(page.start(shown), 503, "service_unavailable")["retryable"] is True
    page.launcher.fail = None
    again = page.start(shown)
    assert again.status_code == 200 and len(page.launcher.launched) == 1
    assert page.start(shown).json()["job_id"] == again.json()["job_id"] and len(page.launcher.active) == 1


# ---- 進階設定：換樣板最多幾小時、用哪個算 ----

def _command(page: Page) -> tuple[str, dict[str, str]]:
    """最近開的那個服務的名字，與命令列的每一格（沒帶值的是空字串）。"""
    unit, argv, _, _ = page.launcher.launched[-1]
    command = [*argv[argv.index("aosr.gradient.cli") + 2:], "--"]
    return unit, {name: "" if value.startswith("--") else value for name, value in zip(command, command[1:], strict=False) if name.startswith("--")}


def test_the_form_gets_its_defaults_from_the_settings_in_use(tmp_path: Path) -> None:
    """小時數照網頁現在用的那一份設定檔（產品那一份是 5 小時）；材料給短名稱；顯卡是預設，選處理器先講要很久。"""
    from tests.engine._direct_page_case import one_room, timed_settings

    with _served(one_room(tmp_path), FakeLauncher()) as page:
        assert cast(Record, page.shown()["defaults"])["template_hours"] == 5
    with _served(tmp_path / "data", FakeLauncher(), timed_settings(tmp_path, 7)) as page:
        defaults = cast(Record, page.shown()["defaults"])
        assert defaults["template_hours"] == 7 and defaults["max_steps"] == 60 and defaults["mount"] == "on_wall"
        assert defaults["family_names"] == {"glass_wool_48k": "48K 玻璃棉", "glass_wool_24k": "24K 玻璃棉", "glass_wool_96k": "96K 玻璃棉"}
        assert defaults["execution"] == "gpu" and defaults["executions"] == [
            {"id": "gpu", "label": "顯卡", "warning": None, "cards": []},
            {"id": "local", "label": "處理器", "warning": "用處理器算，可能要好幾天。", "cards": []}]
        page.start(page.shown(template_hours=7))
        assert _command(page)[1]["--settings"] == str(tmp_path / "timed.toml")  # 跟設定檔一樣就照原檔，不另抄


def test_hours_someone_changed_go_to_this_run_only(page: Page) -> None:
    """改了小時數：這一次讀自己那一份設定，只差那一個數字，指紋也是那一份的；網頁用的設定檔不動。"""
    from aosr.config.material_gradient import load_material_gradient_settings

    kept = config_path("material_gradient.toml").read_bytes()
    plain, shown = page.shown(), page.shown(template_hours=1.5)
    assert shown["plan_id"] != plain["plan_id"]
    job_id = page.start(shown).json()["job_id"]
    options = _command(page)[1]
    own = Path(options["--settings"])
    assert own.parent == page.data_dir / "gradient" / str(job_id)
    before, after = tomllib.loads(kept.decode("utf-8")), tomllib.loads(own.read_text(encoding="utf-8"))
    assert after["templates"].pop("max_seconds") == 5400 != before["templates"].pop("max_seconds") and after == before
    assert options["--settings-fingerprint"] == load_material_gradient_settings(own).full_fingerprint
    assert config_path("material_gradient.toml").read_bytes() == kept


@pytest.mark.parametrize(("field", "value", "said"), [
    *(("template_hours", value, "換樣板最多幾小時要填大於 0 的數字") for value in (0, -1, "5", True)),
    *(("max_steps", value, "最多幾步要填 1 以上的整數") for value in (0, 1.5, "9"))])
def test_a_wrong_number_is_refused_in_words(page: Page, field: str, value: object, said: str) -> None:
    with nothing_written(page.data_dir):
        assert _error(page.plan(**{field: value}), 400, "bad_request")["message"] == said


@pytest.mark.parametrize("hours", [8760.5, 1e10, 1e300, 1e308])
def test_hours_beyond_a_year_are_refused_in_words(page: Page, hours: float) -> None:
    """大到換成秒會溢位的（1e308）、換得出來但沒有意義的，都當場講是哪一格填太大，不是伺服器出錯。"""
    with nothing_written(page.data_dir):
        assert "換樣板最多幾小時填得太大" in str(_error(page.plan(template_hours=hours), 400, "refused_input")["message"])


def test_a_whole_year_is_still_accepted(page: Page) -> None:
    page.start(page.shown(template_hours=8760))
    assert "max_seconds = 31536000" in Path(_command(page)[1]["--settings"]).read_text(encoding="utf-8")


def test_the_card_can_be_picked_when_there_are_two(tmp_path: Path) -> None:
    """顯卡排第一、是預設，有兩張卡才給選哪一張；選的那一張真的送進命令列與服務名；選處理器就真的用處理器。"""
    from tests.engine._direct_page_case import one_room

    with _served(one_room(tmp_path), FakeLauncher(), cards=2) as page:
        defaults = cast(Record, page.shown()["defaults"])
        gpu, local = cast(list[Record], defaults["executions"])
        assert (defaults["execution"], gpu["id"], gpu["label"], gpu["warning"]) == ("gpu", "gpu", "顯卡", None)
        assert gpu["cards"] == [{"id": None, "label": "自動"}, {"id": 0, "label": "卡 1"}, {"id": 1, "label": "卡 2"}]
        assert (local["id"], local["cards"]) == ("local", [])
        assert "選卡" in str(_error(page.plan(execution="local", card=1), 400, "refused_input")["message"])
        assert page.plan(execution="gpu", card=2).status_code == 409  # 沒有第三張
        page.start(page.shown(execution="gpu", card=1))
        unit, options = _command(page)
        assert (options["--device"], options["--gpu-index"]) == ("gpu", "1") and unit.endswith("-gpu1")
        assert _error(page.start(page.shown(execution="gpu", card=1, max_steps=7)), 409, "busy")
        assert page.start(page.shown(execution="gpu", card=0)).status_code == 200  # 另一張卡空著
    with _served(tmp_path / "data", FakeLauncher()) as page:
        page.start(page.shown(execution="local", max_steps=9))
        assert _command(page)[1]["--device"] == "cpu" and "--gpu-index" not in _command(page)[1]


# ---- 檢查中、沒算成 ----

def test_the_check_says_how_far_only_when_it_was_told(page: Page) -> None:
    """計算行程寫了檢到第幾項才給；沒寫、寫壞都只說檢查中，不猜。"""
    from tests.engine._direct_page_case import write_check

    job_id = str(page.start(page.shown()).json()["job_id"])
    file = page.data_dir / "gradient" / job_id / "root" / "start-check.json"
    seen = _items(page)[job_id]
    assert (seen["state"], seen["state_text"], seen["progress"]) == ("checking", "檢查中", None)
    write_check(page.data_dir, job_id, 1)
    assert _items(page)[job_id]["progress"] == {"done": 1, "total": 6}
    write_check(page.data_dir, job_id, 7)
    assert _items(page)[job_id]["progress"] is None
    file.write_text("{", encoding="utf-8")
    assert _items(page)[job_id]["progress"] is None


DEEP, NOT_KNOWN = ("太厚，會碰到喇叭。", "回 03 改薄，再重新開始。"), ("計算途中出錯，沒算成。", "重新開始一次。")
MEMORY = ("記憶體不夠，沒算成。", "先停掉別的計算，再開一次。")


@pytest.mark.parametrize(("failures", "log", "reasons"), [
    ([("too_deep", ["x0@a"]), ("too_deep", ["x0@b", "x0@a"])], "", [(["x0@a", "x0@b"], *DEEP)]),
    ([("too_deep", ["x0@a"]), ("strange_code", [])], "",
     [(["x0@a"], *DEEP), ([], "開始前的檢查沒過。", "回 03 核對分區，再重新開始。")]),
    ([], "XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory allocating 12 bytes\n", [([], *MEMORY)]),
    ([], "Traceback (most recent call last):\nKeyError: 'floor.theta'\n", [([], *NOT_KNOWN)]),
    ([], "梯度搜尋開始失敗：GradientRefused：x0@a 的 theta 不是有限數\n", [([], *NOT_KNOWN)]),
    ([], "梯度搜尋開始失敗：GradientRefused：喇叭站在棉裡面\n", [([], "喇叭站在棉裡面。", "回 03 改好，再重新開始。")]),
])
def test_a_failure_is_two_sentences_a_person_can_act_on(page: Page, failures: list[tuple[str, Sequence[str]]], log: str,
                                                        reasons: list[tuple[list[str], str, str]]) -> None:
    """哪裡不對、怎麼做各一句；同一個原因的幾區併成一筆；程式代號、英文錯誤不進這兩句，原文留在每一步的紀錄。"""
    from tests.engine import _direct_page_case as case

    job_id = str(page.start(page.shown()).json()["job_id"])
    if failures:
        case.write_check(page.data_dir, job_id, 6, *failures)
    case.write_log(page.data_dir, job_id, log)
    case.ended(page.data_dir, page.launcher, job_id, 1)
    seen = _items(page)[job_id]
    said = [(item["surfaces"], item["said"], item["todo"]) for item in cast(list[Record], cast(Record, seen["error"])["reasons"])]
    assert seen["state"] == "failed" and said == reasons
    kept = page.client.get(f"{JOBS}/{job_id}").json()["steps"][0]["log_tail"]
    assert kept == log.splitlines()


# ---- 兩份比哪份好：只看 04 總分 ----

def _broken_judge(contenders: Sequence[object]) -> dict[str, object]:
    raise OSError("讀到一半檔案不見了")


def test_two_runs_are_compared_only_by_the_formal_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """搜尋分數比較低的那一份、04 總分比較高：較好的是另一份。兩份的總分、原牆的總分都送給畫面，舊的 passed 與基準說明都沒有了。
    真的判定那一支接上真的 04 報告在 ``test_gui_formal_judge``。"""
    from aosr.gui import gradient_carry
    from tests.engine import _direct_page_case as case

    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, (first, second) = case.both_recalculated(data_dir, launcher, (2.0, 3.0))
    with _served(data_dir, launcher) as page:
        # 04 的報告讀不進來就是沒算成；判定那一支自己出錯就是讀不到。兩種都不比，不拿搜尋分數頂。
        assert [item["comparison"] for item in _items(page).values()] == [{"state": "failed", "winner": None}] * 2
        monkeypatch.setattr(gradient_carry, "formal_judge", _broken_judge)
        assert [item["comparison"] for item in _items(page).values()] == [{"state": "unread", "winner": None}] * 2
        case.judge_by(monkeypatch, {first: 12.346, second: 11.504})
        items = _items(page)
        assert items[first]["scores"] == {"search": 2.0, "stage_four": 12.346, "original": 20.0}
        assert items[second]["scores"] == {"search": 3.0, "stage_four": 11.504, "original": 20.0}
        assert [item["comparison"] for item in items.values()] == [{"state": "decided", "winner": second}] * 2
        shared = page.client.get(JOBS).json()
        text = json.dumps(shared, ensure_ascii=False)
        assert '"better"' not in text and '"passed"' not in text and "baseline_note" not in text


@pytest.mark.parametrize("state", ("tied", "same_spec", "not_comparable", "unranked"))
def test_no_winner_is_named_when_the_verdict_names_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    from tests.engine import _direct_page_case as case

    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, ids = case.both_recalculated(data_dir, launcher, (2.0, 3.0))
    case.judge_by(monkeypatch, dict.fromkeys(ids, 12.0), state=state)
    with _served(data_dir, launcher) as page:
        assert [item["comparison"] for item in _items(page).values()] == [{"state": state, "winner": None}] * 2


def test_one_unfinished_run_means_no_comparison_yet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只有一份算完 04：它自己的總分照給，但不說哪份好。有一份停了、沒算成也一樣。"""
    from tests.engine import _direct_page_case as case

    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    jobs, (first, second) = case.both_recalculated(data_dir, launcher, (2.0, 3.0), only=(0,))
    case.judge_by(monkeypatch, {first: 12.0, second: 1.0})

    def compared(page: Page) -> object:
        items = _items(page)
        assert cast(Record, items[first]["scores"])["stage_four"] == 12.0 and cast(Record, items[second]["scores"])["stage_four"] is None
        assert items[first]["comparison"] == items[second]["comparison"]
        return items[first]["comparison"]
    with _served(data_dir, launcher) as page:
        assert compared(page) == {"state": "incomplete", "winner": None}
        jobs.endpoint(second)
        case.ended(data_dir, launcher, second, 1)
        assert compared(page) == {"state": "failed", "winner": None}


def test_both_are_recalculated_before_one_goes_into_04(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """自動接著做：兩份搜尋都結束才一份一份算 04，都算完才放 04 總分較低的那一份，搜尋分數較低的不算數。"""
    from tests.engine import _direct_page_case as case

    data_dir, chain = case.one_room(tmp_path), case.Chain(monkeypatch)
    _, (first, second) = case.pair(data_dir, chain, carry_on=True)
    case.judge_by(monkeypatch, {first: 12.0, second: 11.0})
    opened = [f"{first}-0", f"{second}-0"]
    for job_id, score in ((second, 3.0), (first, 2.0)):
        assert chain.opened() == opened  # 另一份還在跑：先等
        case.write_result(data_dir, job_id, score)
        chain.ends(job_id)
    assert chain.opened() == [*opened, f"{first}-1"]
    case.write_endpoint(data_dir, first)
    chain.ends(first)
    assert chain.opened() == [*opened, f"{first}-1", f"{second}-1"] and _placed(data_dir) == []
    case.write_endpoint(data_dir, second)
    chain.ends(second)
    assert _placed(data_dir) == [second] and len(chain.launched) == 4


@pytest.mark.parametrize("state", ("not_comparable", "unranked"))
def test_nothing_goes_into_04_when_no_one_can_say_which(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    """分不出哪一份好：不替人挑，兩份都留著，畫面講要自己挑。"""
    from tests.engine import _direct_page_case as case

    data_dir, chain = case.one_room(tmp_path), case.Chain(monkeypatch)
    jobs, ids = case.pair(data_dir, chain, carry_on=True)
    case.judge_by(monkeypatch, dict.fromkeys(ids, 12.0), state=state)
    for job_id in ids:
        case.write_result(data_dir, job_id, 2.0)
        chain.ends(job_id)
    for job_id in ids:
        case.write_endpoint(data_dir, job_id)
        chain.ends(job_id)
    assert _placed(data_dir) == []
    said = [cast(Record, jobs.get(job_id)["carry"]) for job_id in ids]
    assert all(carry["state"] == "held" and "自己挑一份" in str(carry["text"]) for carry in said)


def _placed(data_dir: Path) -> list[str]:
    """放進 04 的是哪幾份。"""
    return [path.name for path in (data_dir / "gradient").iterdir() if (path / "adopted.json").is_file()]


# ---- 讀的不寫、舊的不動 ----

def test_reading_never_writes(page: Page) -> None:
    job_id = page.start(page.shown()).json()["job_id"]
    with nothing_written(page.data_dir):
        for headers in ({}, VIEW):
            for url in (JOBS, f"{JOBS}/{job_id}", f"/api/gradient/runs/{job_id}/detail", f"{JOBS}/{'9' * 32}"):
                assert page.client.get(url, headers=headers).status_code in (200, 404)


def test_an_old_job_next_door_is_not_touched(page: Page) -> None:
    """旁邊放著舊流程的工作：預覽、開跑、重送、列表之後，它一個位元、一個時間都沒變。"""
    old = write_job(page.data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(old, exported=(page.data_dir / "schemes" / f"{ROOM}.json").read_bytes(), tail='{"step": 3, "phase": "desc')
    before = snapshot(old)
    shown = page.shown()
    assert page.start(shown).status_code == page.start(shown).status_code == 200
    page.client.get(JOBS, headers=VIEW)
    assert snapshot(old) == before


def _damage(directory: Path, kind: str) -> None:
    """把這一份的工作紀錄弄壞；版本那一格除了「截斷」都還認得出來。"""
    path = directory / "job.json"
    record = cast(Record, json.loads(path.read_bytes()))
    version = {"schema_version": record["schema_version"]}
    text = {"缺欄": json.dumps(version | {"broken": True}), "型別不對": json.dumps(record | {"created_at": "昨天"}),
            "多一格": json.dumps(record | {"extra": 1}), "分派對不上": json.dumps(record | {"dispatch": "0" * 64}),
            "代號是別人的": json.dumps(record | {"job_id": OTHER}),
            "截斷": path.read_text(encoding="utf-8")[:-40]}[kind]
    path.write_text(text, encoding="utf-8")


DAMAGED = [("舊", "缺欄"), ("舊", "型別不對"), ("舊", "多一格"), ("舊", "截斷"), ("舊", "代號是別人的"),
           ("直解", "缺欄"), ("直解", "分派對不上"), ("直解", "代號是別人的")]


def _damaged_job(page: Page, version: str, kind: str) -> Path:
    from tests.engine._old_job_case import write_direct_job

    if version == "舊":
        write_search(write_job(page.data_dir, OLD, ROOM))
    else:
        write_direct_job(page.data_dir, OLD, ROOM)
    directory = page.data_dir / "gradient" / OLD
    _damage(directory, kind)
    return directory


@pytest.mark.parametrize(("version", "kind"), DAMAGED, ids=[f"{version}-{kind}" for version, kind in DAMAGED])
def test_one_damaged_record_closes_only_itself(page: Page, version: str, kind: str) -> None:
    """有一份工作紀錄壞掉：清單、預覽、開跑照常；它自己在新頁列成看得到、動不了，共用頁不列；它的資料夾一個位元都沒變。"""
    from aosr.gradient.folder_files import LEGACY_TEXT, UNKNOWN_TEXT

    directory = _damaged_job(page, version, kind)
    with nothing_written(directory):
        listed, shared = page.client.get(JOBS, headers=VIEW), page.client.get(JOBS)
        assert (listed.status_code, shared.status_code) == (200, 200), (listed.text, shared.text)
        item, = listed.json()["jobs"]
        assert (item["job_id"], item["read_only"], item["state"], item["state_text"]) == (OLD, True, "unknown", UNKNOWN_TEXT)
        assert not any(item["actions"].values()) and item["scores"] is None and item["result_url"] is None
        assert shared.json()["jobs"] == [] and all(body["busy_problem"] is None for body in (listed.json(), shared.json()))
        one = page.client.get(f"{JOBS}/{OLD}", headers=VIEW)
        assert one.status_code == 200 and _single(one) == {"version": 1, **item}
        asked = [page.client.post(f"{JOBS}/{OLD}/{name}", json={}, headers=VIEW) for name in ("stop", "resume", "endpoint")]
        asked += [page.client.post(f"/api/gradient/runs/{OLD}/{name}", json={}, headers=VIEW) for name in ("adopt", "recompute")]
        asked += [page.client.get(f"{JOBS}/{OLD}"), page.client.get(f"/api/gradient/runs/{OLD}/detail")]
        assert [answer.status_code for answer in asked] == [409] * len(asked), [answer.text for answer in asked]
        assert all(answer.json()["error"] in (UNKNOWN_TEXT, LEGACY_TEXT) or answer.json()["error"]["message"] in (UNKNOWN_TEXT, LEGACY_TEXT)
                   for answer in asked)  # 只講白話，不帶格式檢查的原文
        shown = page.shown()
        opened = page.start(shown)
        assert opened.status_code == 200 and shown["busy"] is False, opened.text
        assert page.start(shown).json()["job_id"] == opened.json()["job_id"] and len(page.launcher.launched) == 1
        assert {found["job_id"] for found in page.client.get(JOBS, headers=VIEW).json()["jobs"]} == {OLD, opened.json()["job_id"]}


@pytest.mark.usefixtures("stopped_clock")
@pytest.mark.parametrize("broken", ("離開碼檔", "兩個搜尋資料夾"))
@pytest.mark.parametrize("version", ("舊", "直解"))
def test_a_broken_companion_closes_only_its_own_job(page: Page, version: str, broken: str) -> None:
    """紀錄本身讀得懂，旁邊的離開碼檔寫壞、或底下多出一個搜尋資料夾：一樣只影響它自己，清單、預覽、開跑照常，不動它一個位元。"""
    from tests.engine._old_job_case import write_direct_job

    if version == "舊":
        write_search(write_job(page.data_dir, OLD, ROOM))
    else:
        write_direct_job(page.data_dir, OLD, ROOM)
    directory = page.data_dir / "gradient" / OLD
    if broken == "離開碼檔":
        (directory / "steps" / "0.exit.json").write_bytes(b"{")
    else:
        shutil.copytree(directory / "root" / ("f" * 32), directory / "root" / ("e" * 32))
    with nothing_written(directory):
        listed, shared = page.client.get(JOBS, headers=VIEW), page.client.get(JOBS)
        assert (listed.status_code, shared.status_code) == (200, 200), (listed.text, shared.text)
        assert "Error" not in listed.text + shared.text  # 格式檢查的類別名不上畫面
        item, = listed.json()["jobs"]
        assert item["job_id"] == OLD and item["read_only"] is (version == "舊" or broken == "兩個搜尋資料夾")
        # 舊的那份結果檔與兩本帳自己核得出真的搜完，少一個離開碼不影響；直解那份什麼都還沒寫，照「沒成功」講。
        ended = "searched" if version == "舊" else "failed"
        assert item["state"] == (ended if broken == "離開碼檔" else "unknown") and item["result_url"] is None
        one = page.client.get(f"{JOBS}/{OLD}", headers=VIEW)
        assert one.status_code == 200 and _single(one) == {"version": 1, **item} and str(page.data_dir) not in one.text
        assert page.start(page.shown()).status_code == 200 and len(page.launcher.launched) == 1


def test_a_damaged_record_with_a_live_service_still_keeps_the_door_closed(page: Page) -> None:
    """紀錄讀不懂不等於沒在跑：它的服務還在，清單照樣說忙、照樣不准開新的。"""
    shown = page.shown()
    _damaged_job(page, "直解", "缺欄")
    page.launcher.active.add(f"aosr-gradient-{OLD}-0")
    assert page.client.get(JOBS, headers=VIEW).json()["busy"] is True and page.shown()["busy"] is True
    _error(page.start(shown), 409, "busy")
    assert page.launcher.launched == [] and page.opened() == [OLD]


@pytest.mark.usefixtures("stopped_clock")
@pytest.mark.parametrize("version", ("舊", "直解"))
def test_a_record_naming_another_job_never_speaks_for_it(page: Page, version: str) -> None:
    """紀錄裡寫的是另一份好好的工作的代號：它照自己資料夾的名字列成動不了的一筆，那一份不受影響、不重複、不多出權限。"""
    from tests.engine._old_job_case import write_direct_job

    healthy = str(page.start(page.shown()).json()["job_id"])
    before = _items(page)[healthy]
    if version == "舊":
        write_job(page.data_dir, OLD, ROOM, job={"job_id": healthy})
    else:
        write_direct_job(page.data_dir, OLD, ROOM)
        shutil.copyfile(page.data_dir / "gradient" / healthy / "job.json", page.data_dir / "gradient" / OLD / "job.json")
    with nothing_written(page.data_dir / "gradient" / OLD, page.data_dir / "gradient" / healthy):
        listed, shared = page.client.get(JOBS, headers=VIEW).json()["jobs"], page.client.get(JOBS).json()["jobs"]
        assert sorted(item["job_id"] for item in listed) == sorted((OLD, healthy)) and [item["job_id"] for item in shared] == [healthy]
        found = {str(item["job_id"]): item for item in listed}
        assert found[healthy] | {"spent_s": 0} == before | {"spent_s": 0} and before["read_only"] is False
        assert found[OLD]["read_only"] is True and not any(found[OLD]["actions"].values())
        assert page.client.post(f"{JOBS}/{OLD}/stop", json={}, headers=VIEW).status_code == 409
    assert page.launcher.active == {page.launcher.launched[0][0]}


@contextmanager
def _unreadable(path: Path, how: str) -> Iterator[None]:
    """這個檔讀不開：拿掉讀取權限，或被同名的資料夾佔走（用最高權限跑考卷時前一種擋不住，後一種照樣擋得住）。離開時照原樣還回去。"""
    kept, mode = path.with_name(path.name + ".kept"), path.stat().st_mode
    if how == "沒有權限":
        path.chmod(0)
    else:
        path.rename(kept)
        path.mkdir()
    try:
        yield
    finally:
        if how == "沒有權限":
            path.chmod(mode)
        else:
            path.rmdir()
            kept.rename(path)


@pytest.mark.usefixtures("stopped_clock")
@pytest.mark.parametrize("how", ("沒有權限", "被資料夾佔走"))
@pytest.mark.parametrize("version", ("舊", "直解"))
def test_an_unreadable_exit_record_stays_with_its_own_job(page: Page, version: str, how: str) -> None:
    """離開碼檔讀不開：兩份清單、預覽、開跑都照常，別的工作一格不變；它自己列得出來，不說英文、不漏路徑。"""
    from tests.engine._old_job_case import write_direct_job

    first = str(page.start(page.shown()).json()["job_id"])
    page.finish(first)
    before = _items(page)[first]
    if version == "舊":
        write_search(write_job(page.data_dir, OLD, ROOM))
    else:
        write_direct_job(page.data_dir, OLD, ROOM)
    with _unreadable(page.data_dir / "gradient" / OLD / "steps" / "0.exit.json", how):
        listed, shared, one = page.client.get(JOBS, headers=VIEW), page.client.get(JOBS), page.client.get(f"{JOBS}/{OLD}", headers=VIEW)
        assert (listed.status_code, shared.status_code, one.status_code) == (200, 200, 200), (listed.text, shared.text, one.text)
        found = {str(item["job_id"]): item for item in listed.json()["jobs"]}
        assert found[first] == before and found[OLD]["state"] == ("searched" if version == "舊" else "failed")
        assert listed.json()["busy"] is False and listed.json()["busy_problem"] is None
        for text in (listed.text, one.text):
            assert "Error" not in text and "Errno" not in text and str(page.data_dir) not in text
        shown = page.shown()
        assert page.start(shown).status_code == 200 and len(page.launcher.launched) == 2


def test_an_unreadable_exit_record_does_not_hide_a_live_service(page: Page) -> None:
    """離開碼檔讀不開、服務卻還在：是在跑，不是做完了；不准開新的，也停得掉。"""
    shown = page.shown()
    job_id = str(page.start(shown).json()["job_id"])
    record = page.data_dir / "gradient" / job_id / "steps" / "0.exit.json"
    record.write_text("{}", encoding="utf-8")
    with _unreadable(record, "被資料夾佔走"):
        body = page.client.get(JOBS, headers=VIEW).json()
        assert body["busy"] is True and body["jobs"][0]["state"] == "checking" and body["jobs"][0]["actions"]["stop"] is True
        _error(page.start(page.shown(max_steps=3)), 409, "busy")
        assert page.client.post(f"{JOBS}/{job_id}/stop", json={}, headers=VIEW).status_code == 200
    assert len(page.launcher.launched) == 1


def test_an_unreadable_exit_record_never_opens_a_second_service(page: Page) -> None:
    """送出過的那一份，離開碼檔在、只是讀不開：跑過就是跑過，回覆遺失重送還是它，不多開一份。"""
    shown = page.shown()
    job_id = str(page.start(shown).json()["job_id"])
    page.launcher.active.clear()
    record = page.data_dir / "gradient" / job_id / "steps" / "0.exit.json"
    record.write_text("{}", encoding="utf-8")
    for how in ("沒有權限", "被資料夾佔走"):
        with _unreadable(record, how):
            assert page.start(shown).json()["job_id"] == job_id and len(page.launcher.launched) == 1


@pytest.mark.usefixtures("stopped_clock")
@pytest.mark.parametrize("version", ("舊", "直解"))
def test_impossible_finish_times_leave_the_time_out(page: Page, version: str) -> None:
    """兩步的結束時間都大得離譜，各自是合法的數字、加起來就超出範圍：那一份的時間寫不知道，清單與預覽照常。"""
    from tests.engine._old_job_case import write_direct_job

    if version == "舊":
        write_job(page.data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0))
    else:
        write_direct_job(page.data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0))
    directory = page.data_dir / "gradient" / OLD
    for index in range(2):
        (directory / "steps" / f"{index}.exit.json").write_text('{"exit_code": 0, "finished_at": 1e308}', encoding="utf-8")
    with nothing_written(directory):
        listed, shared, one = page.client.get(JOBS, headers=VIEW), page.client.get(JOBS), page.client.get(f"{JOBS}/{OLD}", headers=VIEW)
        assert (listed.status_code, shared.status_code, one.status_code) == (200, 200, 200), (listed.text, shared.text, one.text)
        item, = listed.json()["jobs"]
        assert item["job_id"] == OLD and item["spent_s"] is None and _single(one) == {"version": 1, **item}
        assert page.start(page.shown()).status_code == 200


# ---- 收得下的、收不下的 ----

def _scheme(page: Page, change: Callable[[dict[str, list[Record]]], None], *searched: str) -> None:
    """改這一間的分區材料，``searched`` 那幾區（前牆的區名）交給搜尋。"""
    from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
    from aosr.reporting.scheme import Scheme
    from tests.engine._direct_case import scheme_document

    document = scheme_document(scheme_id=ROOM, bare=True)
    change(cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"]))
    scheme = Scheme.model_validate(document)
    (page.data_dir / "schemes" / f"{ROOM}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    zones = {"x0": {name: ZoneDesign(mode="search") for name in searched or ("a",)}}
    write_design(page.data_dir, DesignSettings(scheme_id=ROOM, zones=zones), scheme)


def _on_wall(zones: dict[str, list[Record]]) -> None:
    from tests.engine._direct_case import mounted

    zones["x0"][1]["material"] = mounted().model_dump(mode="json")


def test_a_zone_that_already_has_something_on_it_starts_from_the_wall_behind(page: Page) -> None:
    """要搜的那一區已經貼著材料（放進 04 過的方案，#2260）：預覽、開跑都收，搜尋參數、輸入版本與交給命令列的那一份方案都跟
    從沒貼過的相同，只多記「來源動過牆、拆的是哪一片」；存著的兩個檔一個位元組都沒動，也不會因此說「開跑之後改過」。
    拿沒貼時的那份預覽去開，要重新預覽；記的那幾格事後被拿掉，工作就只准看。"""
    _scheme(page, lambda zones: None)
    bare = page.shown()
    _scheme(page, _on_wall)
    stored = [page.data_dir / kind / f"{ROOM}.json" for kind in ("schemes", "designs")]
    before = [path.read_bytes() for path in stored]
    shown = page.shown()
    assert shown["input_version"] == bare["input_version"] and shown["plan"] == cast(Record, bare["plan"]) | {
        "source_was_peeled": True, "source_was_treated": True, "peeled_surfaces": cast(Record, shown["plan"])["peeled_surfaces"]}
    lined, = cast(list[str], cast(Record, shown["plan"])["peeled_surfaces"])
    assert lined.startswith("x0@") and "source_was_treated" not in cast(Record, bare["plan"])
    _error(page.start(bare), 409, "plan_changed")
    job_id = str(page.start(shown).json()["job_id"])
    snapshot_, on_disk = (json.loads(raw)["scene"]["surface_zones_by_wall"] for raw in (
        (page.data_dir / "gradient" / job_id / "scheme.json").read_bytes(), before[0]))
    assert on_disk["x0"][1]["material"]["kind"] == "mounted_on_wall"
    assert snapshot_["x0"][1]["material"] == on_disk["x0"][1]["material"]["wall"]
    assert {wall: zones for wall, zones in snapshot_.items() if wall != "x0"} == {wall: zones for wall, zones in on_disk.items() if wall != "x0"}
    assert [path.read_bytes() for path in stored] == before
    assert page.client.get(f"{JOBS}/{job_id}").json()["edited_since"] is False
    record = page.data_dir / "gradient" / job_id / "job.json"
    written = record.read_bytes()
    for key in ("source_was_peeled", "source_was_treated", "peeled_surfaces", "design_sha256"):
        document = json.loads(written)
        assert document["plan"].pop(key)
        record.write_text(json.dumps(document), encoding="utf-8")
        assert _items(page)[job_id]["read_only"] is True, key


def _fixed_slab(zones: dict[str, list[Record]]) -> None:
    from tests.engine._direct_case import mounted

    zones["y0"][0]["material"] = mounted().model_dump(mode="json")


def _other_wool(zones: dict[str, list[Record]]) -> None:
    from tests.engine._direct_case import control

    kept = control().model_dump(mode="json")
    kept["layers"][0]["flow_resistivity_pa_s_m2"] = 9999.0
    zones["x0"][0]["material"] = kept


def _wool_only(zones: dict[str, list[Record]]) -> None:
    from tests.engine._direct_case import mounted

    kept = mounted().model_dump(mode="json")
    del kept["layers"][1]
    zones["yL"][0]["material"] = kept


@pytest.mark.parametrize("change", (_fixed_slab, _other_wool, _wool_only))
def test_other_walls_may_hold_any_supported_material(page: Page, change: Callable[[dict[str, list[Record]]], None]) -> None:
    """不搜的面放什麼棉、有沒有空腔、別的面也貼著東西都收得下：照方案帶進去，計畫裡那一面是不動的。"""
    _scheme(page, change)
    shown = page.shown()
    assert [start["surface"] for start in cast(list[Record], shown["starts"])] == ["x0@a"]
    assert page.start(shown).status_code == 200 and len(page.launcher.launched) == 1


def _zone(page: Page, **settings: object) -> None:
    from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
    from aosr.reporting.scheme import Scheme

    scheme = Scheme.model_validate_json((page.data_dir / "schemes" / f"{ROOM}.json").read_bytes())
    zone = ZoneDesign.model_validate({"mode": "search", **settings})
    write_design(page.data_dir, DesignSettings(scheme_id=ROOM, zones={"x0": {"a": zone}}), scheme)


@pytest.mark.parametrize(("settings", "sent"), (
    ({"allowed": ("glass_wool_24k", "none")}, ("--allowed", "x0@a=glass_wool_24k,none")), ({"max_depth_m": 0.12}, ("--max-depth", "x0@a=0.12"))))
def test_zone_settings_reach_the_command_line(page: Page, settings: Record, sent: tuple[str, str]) -> None:
    """分區頁上設的准用清單與最多做多厚：照單進命令列，不默默丟掉；起跑的材料也照清單。"""
    _zone(page, **settings)
    shown = page.shown()
    page.start(shown)
    _, argv, _, _ = page.launcher.launched[0]
    assert sent in list(zip(argv, argv[1:], strict=False))
    start, = cast(list[Record], shown["starts"])
    assert str(start["start"]).startswith("24K 玻璃棉" if "allowed" in settings else "48K 玻璃棉")


def test_a_zone_too_thin_for_every_material_is_refused_not_dropped(page: Page) -> None:
    """最多做 3 公分：沒有一種放得下，一句講明哪一區、現在多少、至少要多少、去哪裡改，不默默放寬；照著改就開得了。"""
    _zone(page, max_depth_m=0.03)
    error = _error(page.plan(), 400, "refused_input")
    assert error["message"] == "前牆「a」深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料"
    assert error["next_step"] == "請回 03 放寬深度上限再重新預覽" and page.launcher.launched == []
    _zone(page, max_depth_m=0.05)
    assert page.start(page.shown()).status_code == 200


def test_every_zone_may_be_searched(page: Page) -> None:
    """兩區都交給搜尋：兩區都有自己的起點，兩區都在命令列裡。"""
    _scheme(page, _bare_front, "a", "b")
    shown = page.shown()
    assert sorted(str(start["surface"]) for start in cast(list[Record], shown["starts"])) == ["x0@a", "x0@b"]
    page.start(shown)
    presets = dict(zip(SURFACES, _command(page)[1]["--presets"].split(","), strict=True))
    assert {name for name, preset in presets.items() if preset != "none"} == {"x0@a", "x0@b"}


def _bare_front(zones: dict[str, list[Record]]) -> None:
    zones["x0"][0]["material"] = zones["x0"][1]["material"]


# ---- 連到別處的方案檔（#2216） ----

def _linked(page: Page, outside: Path, relative: str) -> Path:
    """把網頁資料夾裡的這一個搬到外面，原地換成連過去的連結；內容一個字都沒變。"""
    place = page.data_dir / relative
    place.rename(outside)
    place.symlink_to(outside, target_is_directory=outside.is_dir())
    return place


@pytest.mark.parametrize("relative", (f"schemes/{ROOM}.json", f"designs/{ROOM}.json", "schemes", "designs"))
def test_a_linked_scheme_is_never_read(page: Page, tmp_path: Path, relative: str) -> None:
    """方案檔、設計設定或它們的資料夾是連到別處的連結：預覽講白話、不洩漏連到哪裡，也不留任何檔；預覽之後才換成連結的不開跑，
    叫人重新預覽（那時就講原因）。換回真的檔就照常。"""
    shown, outside = page.shown(), tmp_path / "別處"
    place = _linked(page, outside, relative)
    with nothing_written(page.data_dir):
        said = str(_error(page.plan(), 400, "bad_request")["message"])
        late = page.start(shown)
    assert f"「{Path(relative).name}」是連結" in said and str(tmp_path) not in said
    _error(late, 409, "plan_changed")
    assert late.json()["plan"] is None and page.launcher.launched == [] and page.opened() == []
    place.unlink()
    outside.rename(place)
    assert page.start(page.shown()).status_code == 200


def test_a_link_to_nowhere_is_called_a_link(page: Page, tmp_path: Path) -> None:
    """連到不存在的地方：講的是連結，不是「沒有這個方案」。"""
    _linked(page, tmp_path / "別處", f"schemes/{ROOM}.json")
    (tmp_path / "別處").unlink()
    assert "是連結" in str(_error(page.plan(), 400, "bad_request")["message"])


# ---- 重試終點不蓋掉改過的匯出方案（#2216） ----

def test_an_edited_export_stops_the_retry_and_the_page_says_why(page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    """終點沒做完、匯出的方案被改過，再按一次終點：計算行程停下、檔不動；畫面講得出原因與怎麼做，每一步的紀錄裡有檔名。"""
    import jax

    from aosr import runtime
    from aosr.gradient import direct_finish, worker
    from tests.engine import _direct_page_case as case
    from tests.engine._direct_search_case import one_plan, searched
    from tests.engine._formal_case import StageFour, one_version

    job_id = str(page.start(page.shown()).json()["job_id"])
    page.finish(job_id)
    root = page.data_dir / "gradient" / job_id / "root"
    monkeypatch.setattr(runtime, "jax_settings", lambda: ("cpu", True))
    with jax.enable_x64(), one_plan(), one_version():
        shutil.rmtree(next(path for path in root.iterdir() if path.is_dir()))  # 換成真的跑完的一場
        folder = searched(root / "search", 16000.0)
        for index, code in ((1, 1), (2, 0)):
            assert page.client.post(f"{JOBS}/{job_id}/endpoint", json={}, headers=VIEW).status_code == 200
            stage_four = StageFour(code=code)
            monkeypatch.setattr(direct_finish, "run_stage_four", lambda arguments, run=stage_four, **options: run(arguments))
            assert worker.run_endpoint_worker(folder) == worker.EXIT_FAILED
            case.write_log(page.data_dir, job_id, capsys.readouterr().err, index)
            case.ended(page.data_dir, page.launcher, job_id, 1)
            if index == 1:
                (folder / "scheme-endpoint.json").write_text('{"user": "keep my edits"}', encoding="utf-8")
    assert (folder / "scheme-endpoint.json").read_text(encoding="utf-8") == '{"user": "keep my edits"}' and stage_four.asked == []
    seen = _items(page)[job_id]
    reason, = cast(list[Record], cast(Record, seen["error"])["reasons"])
    assert seen["state"] == "endpoint_failed" and "改名保留" in str(reason["said"]) and "重試" in str(reason["said"])
    log = "\n".join(page.client.get(f"{JOBS}/{job_id}").json()["steps"][-1]["log_tail"])
    assert "改名保留" in log and "scheme-endpoint.json" in log
