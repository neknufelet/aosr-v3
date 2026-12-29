"""「最佳化材料」那一頁跟 03 同一個固定骨架，加上最佳化過的紀錄（#2110，整體版面重整第 6 棒）。

考看得到的行為：從 03 按過來一個像素都不跳、直接是展開圖、斜牆也在，圖例一字不差；頁底永遠只有一顆主要按鈕，左邊 300 像素內沒有別的，
停止跟在狀態句後面；開始前「會開哪幾份」不藏在摺疊裡，自動照列出來的那兩份送出去、並排看；另開一次先問、預設留著這次；
紀錄照狀態分組，只有沒算成是紅的。怎麼分組是純邏輯，用 node 算，不開瀏覽器。
房間全是考卷自己編的，開服務那一層與卡數是假的，不碰顯卡。整支共用一台伺服器、一個分頁。"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui import gradient_same
from aosr.gui.app import STATIC
from aosr.gui.gradient_follow import ADOPTED_FILE, Adoption
from aosr.gui.gradient_jobs import GradientJob, GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_result_routes import ZoneResultView, with_verdict
from aosr.materials import library
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_tally_room import KEEP, Case, eight_faces, shoebox
from tests.engine.test_gui_browser import Watched, _open, browser as browser
from tests.engine.test_gui_gradient_card_reminders_browser import _jobs
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve
from tests.engine.test_gui_gradient_jobs import STATUS, _finish, _place_surrogate
from tests.engine.test_gui_gradient_two_starts import DIGEST
from tests.engine.test_gui_zone_frame_browser import _BOOTED, _BOXES, _ORANGE, _OVERFLOW, ORANGE, SIZES

Record = dict[str, object]
NEW, WAIT, STOPPED, FAILED, NEXT04, IN04, EDITED = "opt-new", "opt-wait", "opt-stopped", "opt-failed", "opt-next", "opt-in04", "opt-edited"
CARRY = "opt-carry"  # 做完自動接著做（#2114）那一題自己的一間
PAIR = "opt-pair"  # 真的按開始、會留下紀錄的那一題自己一間：別題查的「還沒開始過」不受先後影響
RED = "rgb(232, 143, 134)"
OF_03 = {"head": "#zone-head", "keys": "#zone-keys", "nav": "#zone-mini-plan", "foot": "#zone-result", "go": "#zone-page-search"}
HERE = {"head": "#plan-head", "keys": "#plan-keys", "nav": "#plan-nav", "foot": "#plan-foot", "go": "#plan-foot .finish-go"}
# 這一頁讀完了：頁底說得出話、右上小圖與房間圖都畫好了。
_READY = """() => { const foot = document.getElementById('plan-foot'); return foot && foot.childElementCount && !foot.innerText.includes('讀取中')
    && document.getElementById('plan-nav').childElementCount && document.querySelector('#plan-table svg') !== null; }"""
_ZONES = "() => [...document.querySelectorAll('#plan-table [data-zone]')].map(node => node.dataset.zone).sort()"
_ZONES_03 = "() => [...document.querySelectorAll('#zone-map .zv-zone')].map(node => `${node.dataset.wall}/${node.dataset.zone}`).sort()"
# 主要按鈕左邊 300 像素內、跟它同一條上的按鈕、連結、選單與輸入格。
_NEAR = """() => { const go = document.querySelector('#plan-foot .finish-go').getBoundingClientRect();
    return [...document.querySelectorAll('body :is(button, a, select, input, summary)')].filter(node => {
        const box = node.getBoundingClientRect();
        const top = box.width && document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);  // 收在摺疊裡、被蓋住的不算
        return top && node.contains(top) && !node.classList.contains('finish-go') && box.bottom > go.top && box.top < go.bottom && box.right > go.left - 300;
    }).map(node => node.id || node.textContent); }"""
# 摺疊裡的也算：老闆 2026-12-22 定的用語，這一頁哪裡都不出現舊字。
_WORDS = "() => document.getElementById('zone-page').textContent"
OLD_WORDS = ("挑材料", "程式挑", "終點", "替身", "看這一跑")
_FOLDED = "node => node.closest('details') !== null"
_GROUPS = """() => [...document.querySelectorAll('#job-list table')].map(table => [table.caption.textContent,
    [...table.tBodies[0].rows].map(row => [...row.cells].slice(1).map(cell => cell.innerText))])"""
_KNOWN = "() => document.querySelector('#job-list tr') && !document.querySelector('#job-list').innerText.includes('讀取中')"
_RED_GROUPS = """red => [...document.querySelectorAll('#job-list tr')].filter(row => [...row.querySelectorAll('*')].some(node =>
    getComputedStyle(node).color === red)).map(row => row.closest('table').caption.textContent)"""


@dataclass
class Site:
    folder: Path
    launcher: FakeLauncher = field(default_factory=FakeLauncher)
    jobs: dict[str, str] = field(default_factory=dict)
    base: str = ""
    watched: Watched | None = None

    @property
    def page(self) -> Page:
        assert self.watched is not None
        return self.watched.page

    def work(self, view: Record, **status: object) -> Path:
        """那一次的工作資料夾：進度照考卷說的寫。"""
        root = self.folder / "gradient" / str(view["job_id"]) / "root" / ("f" * 32)
        root.mkdir(parents=True, exist_ok=True)
        (root / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
        (root / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | status), encoding="utf-8")
        return root

    def scored(self, view: Record, value: float) -> None:
        root = self.work(view, state="finished", last_value=value)
        (root / folder_files.RESULT_FILE).write_text(json.dumps({"value": value}), encoding="utf-8")
        _finish(self.folder, self.launcher, view, 0)


def _put_room(site: Site, name: str, case: Case) -> None:
    deepcopy(case).named(name).write(site.folder)
    scheme = Scheme.model_validate_json((site.folder / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    manifest_path(_place_surrogate(site.folder, scheme)).write_text(json.dumps({"manifest_sha256": DIGEST}), encoding="utf-8")


def _put_records(site: Site) -> None:
    """每一種狀態一間；WAIT 那一間三筆，只看這一間時才有東西可以分組。"""
    jobs = _jobs(site.folder, site.launcher)

    def run(name: str, code: int, **status: object) -> Record:
        view = jobs.start(name, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        site.work(view, **status)
        _finish(site.folder, site.launcher, view, code)
        site.jobs[name] = str(view["job_id"])
        return view  # type: ignore[no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    def recalculate(view: Record, name: str) -> None:
        step = jobs.endpoint(str(view["job_id"]))
        root = site.work(step)
        document = json.loads((site.folder / "schemes" / f"{name}.json").read_text(encoding="utf-8")) | {"scheme_id": f"{name}-gradient-0123abcd"}
        (root / folder_files.EXPORTED_SCHEME_FILE).write_text(json.dumps(document), encoding="utf-8")
        sha = hashlib.sha256((root / folder_files.EXPORTED_SCHEME_FILE).read_bytes()).hexdigest()
        (root / folder_files.ENDPOINT_FILE).write_text(json.dumps({"exported_scheme_sha256": sha}), encoding="utf-8")
        _finish(site.folder, site.launcher, step, 0)

    run(WAIT, 1, state="failed", message="考卷說的原因")
    run(WAIT, EXIT_STOPPED)
    run(WAIT, 0)
    run(STOPPED, EXIT_STOPPED)
    run(FAILED, 1, state="failed", message="考卷說的原因")
    recalculate(run(NEXT04, 0), NEXT04)
    recalculate(run(IN04, 0), IN04)
    run_id = "ad" * 16
    (site.folder / "gradient" / site.jobs[IN04] / ADOPTED_FILE).write_text(
        Adoption(job_id=site.jobs[IN04], scheme_id=f"{IN04}-search", run_id=run_id, created_at=1.0).model_dump_json(), encoding="utf-8")
    (site.folder / "runs").mkdir(exist_ok=True)
    (site.folder / "runs" / f"{run_id}.json").write_text(json.dumps(
        {"run_id": run_id, "status": "done", "started_at": 1.0, "finished_at": 2.0, "exit_code": 0,
         "stderr_path": str(site.folder / "runs" / f"{run_id}.stderr")}), encoding="utf-8")
    run(EDITED, 0)
    # 03 後來改了：天花不再最佳化。
    later = shoebox().named(EDITED)
    later.zones["ceiling"] = {zone: KEEP for zone in later.zones["ceiling"]}
    later.write(site.folder)


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory, browser: Browser) -> Iterator[Site]:
    site = Site(tmp_path_factory.mktemp("opt"))
    with pytest.MonkeyPatch.context() as patch:
        # 開跑前核對計算資料那一步跟這裡要考的無關、又要算好幾秒；資料是假的，直接當成準備好了。
        patch.setattr(GradientJobs, "_surrogate", lambda jobs, wanted: surrogate_path(jobs.data_dir, wanted))
        # 內建型錄材料與程式指紋只看程式自己的檔，跑的期間不會變，卻佔每次開頁與開跑一大半時間：各真算一次，整支共用（同 _gui_cache 的做法）。
        catalog = library.catalog_entries()
        patch.setattr(library, "catalog_entries", lambda: catalog)
        patch.setattr(gradient_same, "calculation_fingerprint", functools.cache(calculation_fingerprint))
        # 每一筆紀錄的牆名看它自己那份方案快照，存下就不會變；清單每更新一次卻整份重讀，佔伺服器一半時間：每一筆真算一次。
        names, kept = GradientJobs._wall_names, dict[str, dict[str, str]]()

        def wall_names(jobs: GradientJobs, job: GradientJob) -> dict[str, str]:
            if job.job_id not in kept:
                kept[job.job_id] = names(jobs, job)
            return dict(kept[job.job_id])

        patch.setattr(GradientJobs, "_wall_names", wall_names)
        eight, box = eight_faces(), shoebox()
        for name in (NEW, PAIR, WAIT, STOPPED, FAILED, NEXT04, IN04, EDITED, CARRY):
            _put_room(site, name, eight if name in (NEW, PAIR) else box)
        _put_records(site)
        with _serve(site.folder, site.launcher, 2) as site.base, _open(browser, "about:blank") as site.watched:
            site.page.set_viewport_size({"width": SIZES[0][0], "height": SIZES[0][1]})
            # 放進 04 的那一筆只有狀態、沒有結果檔：這一頁會去問它跟原牆比得怎樣（#2166），回沒有分區、沒有那一句。
            site.page.route(f"**/api/results/{'ad' * 16}/zones", lambda route: route.fulfill(json={"zoned": False}))
            yield site


def _go(site: Site, name: str) -> Page:
    page = site.page
    page.goto(f"{site.base}/gradient?scheme={name}")
    # 先便宜地核新骨架在不在：舊程式在這裡就紅，不等到逾時。
    assert page.evaluate("Boolean(document.querySelector('#plan-foot') && document.querySelector('#plan-nav'))"), "這一頁還沒有固定骨架"
    page.wait_for_function(_READY)
    return page


def _quiet(site: Site) -> None:
    assert site.watched is not None
    assert site.watched.page_errors == [] and site.watched.console_errors == []


def _boxes(page: Page, parts: dict[str, str]) -> dict[str, list[float]]:
    return cast(dict[str, list[float]], page.evaluate(_BOXES, parts))


def _legend(page: Page, keys: str) -> list[str]:
    return [*page.locator(f"{keys} .zf-key .zf-word").all_inner_texts(), page.locator(f"{keys} .zf-sum").inner_text()]


# 每一間停在哪 → 頁底那一句、三步、右下角那一顆、句子紅不紅。
FOOTS: dict[str, tuple[str, list[str], str, bool]] = {
    NEW: ("14 區還沒最佳化過", ["還沒", "還沒", "還沒"], "開始最佳化材料", False),
    WAIT: ("最佳化好了，還差 2 步", ["好了", "等你按", "還沒"], "下一步：計算完整數據", False),
    STOPPED: ("最佳化到一半停了", ["停在半路", "還沒", "還沒"], "接著跑", False),
    FAILED: ("沒算成", ["停在半路", "還沒", "還沒"], "接著跑", True),
    NEXT04: ("完整數據算好了，還差 1 步", ["好了", "好了", "等你按"], "下一步：放進 04 結果", False),
    IN04: ("12 區要最佳化材料", ["還沒", "還沒", "還沒"], "開始最佳化材料", False),  # 上一次已經做完：進來就是新的一次
    EDITED: ("最佳化好了，還差 2 步", ["好了", "等你按", "還沒"], "下一步：計算完整數據", False),
}


def _foot_is_right(page: Page, name: str) -> None:
    head, steps, button, bad = FOOTS[name]
    say = page.locator("#plan-foot .finish-say b")
    expect(say).to_have_text(head)  # 放進 04 了沒、03 改過沒有要多問伺服器一次，等它回來
    assert page.locator("#plan-foot .finish-steps > div > span").all_inner_texts() == steps, name
    go = page.locator("#plan-foot .finish-go")
    expect(go).to_have_text(button)
    expect(go).to_be_enabled()
    assert page.evaluate(_NEAR) == [], name
    assert not [word for word in OLD_WORDS if word in page.evaluate(_WORDS)], name
    assert len(cast(list[str], page.evaluate(_ORANGE, ORANGE))) == 1, name
    assert (say.evaluate("node => getComputedStyle(node).color") == RED) is bad, name
    expect(page.locator("#again-line")).to_be_visible(visible=name not in (NEW, IN04))


def test_coming_from_03_nothing_jumps_and_it_opens_on_the_flat_drawing(site: Site) -> None:
    """從 03 的 3D 按過去：展開圖、34 區連斜牆都在、圖例一字不差、三種大小都不差一個像素；回 03 還是原來的 3D。"""
    page = site.page
    page.goto(f"{site.base}/?step=03&scheme={NEW}")
    page.wait_for_function(_BOOTED)
    page.locator("#zone-tab-flat").click()
    expect(page.locator("#zone-keys-total")).to_have_text("共 34 區")
    expect(page.locator("#zone-page-search")).to_have_text("前往最佳化材料")
    before: dict[tuple[int, int], dict[str, list[float]]] = {}
    for size in SIZES[::-1]:  # 最小的最後量：底下接著用那個大小
        page.set_viewport_size({"width": size[0], "height": size[1]})
        before[size] = _boxes(page, OF_03)
    legend, flat = _legend(page, "#zone-keys"), page.evaluate(_ZONES_03)
    page.locator("#zone-3d-perspective").click()
    expect(page.locator("#zone-3d")).to_be_visible()
    page.locator("#zone-page-search").click()
    page.wait_for_url("**/gradient?**")
    assert page.locator("#plan-foot").count() == 1, "這一頁還沒有固定骨架"
    page.wait_for_function(_READY)

    expect(page.locator("#plan-view-flat")).to_have_attribute("aria-pressed", "true")
    zones = page.evaluate(_ZONES)
    assert zones == flat and len(zones) == 34 and sum(name.startswith(("front_left/", "front_right/")) for name in zones) == 2
    assert _legend(page, "#plan-keys") == legend == ["最佳化材料 14", "指定 1", "初始材質 17", "門窗 2", "共 34 區"]
    for size in SIZES[::-1]:
        page.set_viewport_size({"width": size[0], "height": size[1]})
        for view in ("#plan-view-3d", "#plan-view-face", "#plan-view-flat"):
            page.locator(view).click()
            expect(page.locator(view)).to_have_attribute("aria-pressed", "true")
            assert _boxes(page, HERE) == before[size], (size, view)
            assert page.evaluate(_OVERFLOW) == [0, 0], (size, view)
    _foot_is_right(page, NEW)
    # 右上小圖按哪一面就看哪一面，名字跟 03 一樣。
    page.locator("#plan-tab-front_right").click()
    expect(page.locator("#zone-head-title")).to_have_text("B 右前斜牆")
    assert page.evaluate(_ZONES) == [name for name in flat if name.startswith("front_right/")]
    page.locator("#back-to-input").click()
    page.wait_for_function(_BOOTED)
    expect(page.locator("#zone-3d")).to_be_visible()
    expect(page.locator("#zone-3d-perspective")).to_have_attribute("aria-pressed", "true")
    _quiet(site)


SLANT = "B 右前斜牆"
# 03 這一刻的看法：標題、單面圖在不在、按著的是哪一種、記的那一筆還在不在。一次讀完，不等、不重試。
_SEEN_03 = """() => ({title: document.getElementById('zone-head-title').textContent, face: document.getElementById('zone-face-map') !== null,
    view: document.querySelector('#zone-head .zf-seg [aria-pressed=true]').textContent, kept: sessionStorage.getItem('aosr.zoneLeftFace')})"""
ONE_FACE = {"title": SLANT, "face": True, "view": "單面", "kept": None}
WHOLE_FLAT = {"title": "全部", "face": False, "view": "展開圖", "kept": None}


def _enter_03(page: Page) -> None:
    """03 開好、面名也回來了：斜牆的面跟著限制判決才有，要不要回到那一面到這時才定案。"""
    page.wait_for_function(_BOOTED)
    expect(page.locator("#zone-page")).to_be_visible()
    page.wait_for_function("() => zoneFacesReady()")


def _reopened(page: Page, name: str, left: tuple[str, str] | None = None) -> None:
    """在同一頁重開一份方案，走的是整頁載入也走的那一支（openScheme），省掉一趟換頁。left：先放好離開時記的那一筆（哪一間、哪一面）。"""
    if left:
        page.evaluate("([scheme, wall]) => sessionStorage.setItem('aosr.zoneLeftFace', JSON.stringify({scheme, wall}))", list(left))
    assert page.evaluate("name => openScheme(name)", name) is True


def test_going_back_to_03_returns_to_the_same_face_once(site: Site) -> None:
    """#2116：03 單面看切角斜牆，前往最佳化材料再回來，還是那一面。真的換頁只走這一趟（要考的就是跨頁記得住），
    其餘在回來的那一頁重開方案核：用過就丟、從整間房離開不留舊的、換了房間、那一面不在了、等面名時自己換了看法，都是預設的看法、不報錯。"""
    page, held, holding = site.page, list[Route](), [False]
    page.goto(f"{site.base}/?step=03&scheme={NEW}")
    _enter_03(page)
    page.locator("#zone-tab-flat").click()
    page.locator("#zone-tab-front_right").click()
    expect(page.locator("#zone-head-title")).to_have_text(SLANT)
    page.locator("#zone-page-search").click()
    page.wait_for_url("**/gradient?**")
    page.wait_for_function(_READY)
    page.locator("#back-to-input").click()
    page.wait_for_url("**/?scheme=**")
    _enter_03(page)
    assert page.evaluate(_SEEN_03) == ONE_FACE

    page.locator("#zone-tab-all").click()  # 用過就丟：再開同一間是整間房（「全部」換成 3D，記在這台瀏覽器）
    _reopened(page, NEW)
    _enter_03(page)
    assert page.evaluate(_SEEN_03) == WHOLE_FLAT | {"view": "3D"}
    page.locator("#zone-tab-flat").click()
    page.evaluate("name => { sessionStorage.setItem('aosr.zoneLeftFace', JSON.stringify({scheme: name, wall: 'x0'})); zoneLeaveFace(name); }", NEW)
    assert page.evaluate(_SEEN_03) == WHOLE_FLAT  # 看展開圖時離開：上一趟留下的也清掉

    for left in ((NEW, "x0"), (STOPPED, "front_right")):  # 換了房間（兩間都有前牆，不是靠找不到那一面）；同一間、斜角被拿掉了
        _reopened(page, STOPPED, left)
        _enter_03(page)
        expect(page.locator("#save-id")).to_have_value(STOPPED)
        assert (page.locator("#zone-tab-x0").count(), page.locator("#zone-tab-front_right").count()) == (1, 0)
        assert page.evaluate(_SEEN_03) == WHOLE_FLAT, left

    page.route("**/api/zone-limits", lambda route: held.append(route) if holding[0] else route.continue_())
    holding[0] = True
    with page.expect_request("**/api/zone-limits"):
        _reopened(page, NEW, (NEW, "front_right"))
    assert page.evaluate("zoneFacesReady()") is False and page.evaluate(_SEEN_03) == WHOLE_FLAT
    page.locator("#zone-tab-flat").click()  # 面名還在路上時自己按了展開圖：面名回來也不把人拉去那一面
    holding[0] = False
    for route in held:
        route.continue_()
    _enter_03(page)
    assert page.locator("#zone-tab-front_right").count() == 1 and page.evaluate(_SEEN_03) == WHOLE_FLAT
    _quiet(site)


def test_the_footer_has_one_main_button_in_every_state(site: Site) -> None:
    for name in (WAIT, STOPPED, FAILED, NEXT04, IN04, EDITED):  # 還沒開始的那一間在上一題，不再開一次
        page = _go(site, name)
        _foot_is_right(page, name)
        if name == EDITED:
            expect(page.locator("#plan-foot small")).to_contain_text("03 後來改過，這次照當時的貼法收尾")
        if name == FAILED:
            expect(page.locator("#plan-foot small")).to_contain_text("考卷說的原因")
            page.locator("#plan-foot .finish-log").click()
            expect(page.locator("#job-block details[open]").first).to_be_visible()
    _quiet(site)


def _wall(state: str, **extra: object) -> dict[str, object]:
    """放進 04 那一筆的附表，結論由正式的 ``with_verdict`` 補。"""
    view = ZoneResultView.model_validate({"zoned": True, "state": state, "baseline_run_id": "be" * 16} | extra)
    return with_verdict(view, "run").model_dump(mode="json")


@pytest.mark.parametrize("case", ["一開始就沒算成", "在算、後來沒算成", "在算、後來那一筆不見了", "在算、後來讀不到"])
def test_a_wall_that_is_not_being_computed_is_never_said_to_be(site: Site, browser: Browser, case: str) -> None:
    """只開這一頁不會替原牆開算：原牆沒算成（04 還能自動重開）時不掛「還在算」，也不一直重問；真的在算時照講，
    之後沒算成、或附表讀不到，那一句就收掉；讀得到了再照講比較的結論（#2166 審查）。"""
    failed = _wall("failed", auto_start=True, can_start=True, attempts=1)
    loses = _wall("done", verdict={"text": "總分比原牆差 0.63，推薦維持原牆", "recommend": "original"})
    running = _wall("running", running=True)
    unread: dict[str, object] = {"error": "考卷故意的"}
    plans: dict[str, list[tuple[int, dict[str, object]]]] = {
        "一開始就沒算成": [(200, failed)], "在算、後來沒算成": [(200, running), (200, failed)],
        "在算、後來那一筆不見了": [(200, running), (200, failed)], "在算、後來讀不到": [(200, running), (503, unread), (200, loses)]}
    replies = plans[case]
    asked, ended = list[int](), [False]

    def zones(route: Route) -> None:
        status, body = replies[min(len(asked), len(replies) - 1)]
        asked.append(status)
        route.fulfill(status=status, json=body)

    with _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/api/results/{'ad' * 16}/zones", zones)
        gone = 404 if case == "在算、後來那一筆不見了" else 200
        page.route(f"**/api/runs/{'be' * 16}", lambda route: route.fulfill(
            status=gone if ended[0] else 200, json={"status": "failed" if ended[0] else "running"} if gone == 200 or not ended[0] else unread))
        verdict, foot = page.locator("#job-verdict"), page.locator("#plan-foot small")

        def later(seconds: int) -> None:
            page.clock.run_for(seconds * 1000)
            page.wait_for_function("() => !polling && ![...wallSaid.values()].some(item => item.asking)")

        with page.expect_response(f"**/api/results/{'ad' * 16}/zones"):
            page.goto(f"{site.base}/gradient?scheme={IN04}&job={site.jobs[IN04]}")
        if len(replies) > 1:
            expect(verdict).to_have_text("原牆還在算，先不推薦。")
            expect(foot).to_contain_text("原牆還在算，先不推薦。")
            later(32)
            assert asked == [200]  # 在算時只輪詢原牆那一筆，不重讀附表
            ended[0] = True
            with page.expect_response(f"**/api/results/{'ad' * 16}/zones"):
                page.clock.run_for(5000)
        expect(verdict).to_be_hidden()
        expect(foot).not_to_contain_text("原牆還在算")
        for _ in range(2):
            later(32)
        if case == "在算、後來讀不到":
            expect(verdict).to_have_text("總分比原牆差 0.63，推薦維持原牆。")
        else:
            expect(verdict).to_be_hidden()
            expect(foot).not_to_contain_text("原牆還在算")
        assert asked == [status for status, _ in replies]  # 沒有別的可等就不再問
        assert watched.page_errors == []


def test_auto_lists_both_runs_before_start_sends_exactly_those_and_the_old_one_survives_another(site: Site) -> None:
    page = _go(site, PAIR)
    pick, both, one = page.locator("#gpu-index"), page.locator("#two-runs-line"), page.locator("#one-run-line")
    expect(both).to_contain_text("卡 1 從")
    expect(both).to_contain_text("卡 2 從")
    assert pick.locator("option").all_inner_texts() == ["自動", "卡 1", "卡 2"]
    for node in (pick, both):  # 選卡與會開哪幾份都直接看得到，不在摺疊裡；其餘參數收著
        assert node.is_visible() and not node.evaluate(_FOLDED)
    assert not page.locator("#run-options").evaluate("node => node.open") and page.locator("#run-options #family").count() == 1
    pick.select_option("1")
    expect(one).to_contain_text("卡 2")
    expect(both).to_be_hidden()
    pick.select_option("auto")
    expect(both).to_contain_text("卡 1 從")
    with page.expect_request(lambda request: request.method == "POST" and f"/schemes/{PAIR}/start" in request.url) as sent:
        page.locator("#start").click()
    body = cast(Record, sent.value.post_data_json)
    seen = cast(list[Record], body["seen"])
    assert body["auto_cards"] is True and [run["card"] for run in seen] == [0, 1], body
    assert seen[0]["start"] != seen[1]["start"]
    cards = page.locator("#pair-cards .pair-card")
    expect(cards).to_have_count(2)
    assert [argv[argv.index("--gpu-index") + 1] for _, argv, _, _ in site.launcher.launched[-2:]] == ["0", "1"]
    left, right = (cast(dict[str, float], card.bounding_box()) for card in cards.all())
    assert left["y"] == right["y"] and left["x"] + left["width"] <= right["x"]
    # 正在跑：停止是狀態句後面的小字連結，右下角那一顆先不能按，旁邊也沒有別的。
    expect(page.locator("#plan-foot .finish-say b")).to_have_text("正在最佳化材料")
    stop = page.locator("#plan-foot .finish-say small .finish-stop")
    expect(stop).to_be_visible()
    assert stop.evaluate("node => node.parentElement.lastElementChild === node")
    expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
    assert page.evaluate(_NEAR) == [] and page.locator("#plan-foot button:not(.finish-stop, .finish-go)").count() == 0

    page = _go(site, PAIR)  # 正在跑時重新整理：選房間那一格會寫誰正在跑，用語也要是新的
    expect(page.locator("#scheme-pick option", has_text=PAIR)).to_contain_text("正在最佳化材料")
    assert not [word for word in OLD_WORDS if word in page.evaluate(_WORDS)]

    views = [job for job in cast(list[Record], _jobs(site.folder, site.launcher).listing()["jobs"]) if job["scheme_id"] == PAIR]
    views.sort(key=lambda view: str(cast(list[Record], view["steps"])[0]["unit"])[-1])
    site.scored(views[0], 3.4)
    site.scored(views[1], 3.1)
    page = _go(site, PAIR)
    expect(cards.nth(1)).to_contain_text("較好")
    expect(page.locator("#plan-foot small")).to_contain_text("卡 2（較好的那份）")
    _open_another(site, page)
    # 舊的那一次還在紀錄裡，點它照樣並排看、照樣收尾。
    page.locator("#plan-runs").click()
    page.locator("#job-list tr").click()
    expect(cards).to_have_count(2)
    expect(page.locator("#plan-foot .finish-go")).to_have_text("下一步：計算完整數據")
    expect(page.locator("#plan-foot .finish-go")).to_be_enabled()
    _quiet(site)


def _open_another(site: Site, page: Page) -> None:
    """另開一次：焦點在「不要，留著這次」，Esc 沒反應；確認了也只是回到開始前，沒有替他開跑。"""
    opened, posts = len(site.launcher.launched), list[str]()

    def note(request: Request) -> None:
        if request.method == "POST" and not request.url.endswith("/plan"):
            posts.append(request.url)

    page.on("request", note)
    ask = page.locator("#again-ask")
    page.locator("#again").click()
    expect(page.locator("#again-no")).to_be_focused()
    expect(page.locator("#again-no")).to_have_text("不要，留著這次")
    for _ in range(3):
        page.keyboard.press("Escape")
    expect(ask).to_be_visible()
    page.keyboard.press("Enter")
    expect(ask).to_be_hidden()
    expect(page.locator("#plan-foot .finish-say b")).to_have_text("最佳化好了，還差 2 步")
    page.locator("#again").click()
    page.locator("#again-yes").click()
    expect(page.locator("#start")).to_have_text("開始最佳化材料")
    expect(page.locator("#start-block")).to_be_visible()
    page.remove_listener("request", note)
    assert posts == [] and len(site.launcher.launched) == opened


def test_records_start_with_this_room_and_group_by_what_is_left_to_do(site: Site) -> None:
    page = _go(site, WAIT)
    page.locator("#plan-runs").click()
    here, everyone = page.locator("#runs-filter button").all()
    expect(here).to_have_attribute("aria-pressed", "true")
    page.wait_for_function(_KNOWN)
    found = cast(list[tuple[str, list[list[str]]]], page.evaluate(_GROUPS))
    assert [(title, [row[0] for row in rows]) for title, rows in found] == [  # 沒有的組不列
        ("等你收尾", ["最佳化好了，還差 2 步"]), ("停在半路", ["最佳化到一半停了，能接著跑"]), ("沒算成", ["沒算成"])]
    assert all(row[2] == "不到 1 分" and ":" in row[1] for _, rows in found for row in rows), found
    everyone.click()
    expect(page.locator("#job-list caption", has_text="已進 04")).to_be_visible()
    page.wait_for_function(_KNOWN)
    assert [title for title, _ in cast(list[tuple[str, list[list[str]]]], page.evaluate(_GROUPS))] == ["等你收尾", "停在半路", "已進 04", "沒算成"]
    page.mouse.move(5, 5)
    red = cast(list[str], page.evaluate(_RED_GROUPS, RED))
    assert red and set(red) == {"沒算成"}, red
    # 點哪一筆，右欄與頁底就換成那一筆；沒算成的看得到出錯紀錄。
    for name, button in ((STOPPED, "接著跑"), (NEXT04, "下一步：放進 04 結果"), (WAIT, "下一步：計算完整數據"), (FAILED, "接著跑")):
        page.locator(f'#job-list tr[data-job="{site.jobs[name]}"]').click()
        expect(page.locator("#job-facts")).to_contain_text(name)
        expect(page.locator("#plan-foot .finish-go")).to_have_text(button)
        expect(page.locator("#job-failures")).to_be_visible(visible=name == FAILED)
        assert page.evaluate(_NEAR) == [] and page.evaluate(_OVERFLOW) == [0, 0], name
        assert not [word for word in OLD_WORDS if word in page.evaluate(_WORDS)], name
    assert page.locator("#job-failures summary").inner_text() == "看出錯紀錄"
    assert page.locator("#zone-page").get_by_text("刪掉").count() == 0
    page.locator("#plan-view-flat").click()
    expect(page.locator("#plan-table svg").first).to_be_visible()
    _quiet(site)


def _start_on_card_1(site: Site, page: Page) -> tuple[Record, Record]:
    """只開卡 1 那一份：回（送出去的內容、那一次）。"""
    page.locator("#gpu-index").select_option("0")
    expect(page.locator("#one-run-line")).to_contain_text("卡 1")
    with page.expect_response(lambda reply: f"/schemes/{CARRY}/start" in reply.url) as answered:
        page.locator("#start").click()
    return cast(Record, answered.value.request.post_data_json), cast(Record, answered.value.json())


def test_going_on_by_itself_is_on_by_default_and_the_page_says_doing(site: Site) -> None:
    """進階設定裡那一格預設勾著、送得出去；兩步之間三步寫「正在做」、右下角還是只有那一顆、紀錄在「正在跑」；取消勾選就不送。"""
    page = _go(site, CARRY)
    switch, head, small = page.locator("#carry-on"), page.locator("#plan-foot .finish-say b"), page.locator("#plan-foot small")
    page.locator("#run-options > summary").click()
    assert switch.is_visible() and switch.is_checked()
    assert switch.evaluate("node => node.closest('label').textContent.trim()") == "做完自動接著計算完整數據、放進 04 結果"
    sent, view = _start_on_card_1(site, page)
    unit, argv = site.launcher.launched[-1][:2]
    assert sent["carry_on"] is True and "--then" in argv
    expect(head).to_have_text("正在最佳化材料")
    expect(small).to_contain_text("關掉網頁也會自己做完")

    site.scored(view, 3.0)
    site.launcher.active.add(unit)  # 這一步做完、服務還在：正在開下一步
    page = _go(site, CARRY)
    expect(head).to_have_text("正在計算完整數據")
    assert page.locator("#plan-foot .finish-steps > div > span").all_inner_texts() == ["好了", "正在做", "還沒"]
    expect(page.locator("#plan-foot .finish-go")).to_have_text("下一步：放進 04 結果")
    expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
    expect(page.locator("#plan-foot .finish-stop")).to_be_visible()
    assert page.evaluate(_NEAR) == []
    page.locator("#plan-runs").click()
    assert [title for title, _ in cast(list[list[object]], page.evaluate(_GROUPS))] == ["正在跑"]

    site.launcher.active.discard(unit)  # 機器在兩步中間重開
    page = _go(site, CARRY)
    expect(head).to_have_text("最佳化好了，還差 2 步")
    expect(small).to_contain_text("沒有自動接下去：接續的服務中斷了")
    expect(page.locator("#plan-foot .finish-go")).to_be_enabled()
    page.locator("#again").click()
    page.locator("#again-yes").click()
    page.locator("#run-options > summary").click()
    switch.uncheck()
    sent, view = _start_on_card_1(site, page)
    assert "carry_on" not in sent and "--then" not in site.launcher.launched[-1][1]
    site.scored(view, 3.0)
    _quiet(site)


# ---- 紀錄怎麼分組：純邏輯 ----

_ARRANGE = r"""
const fs = require("node:fs"), vm = require("node:vm");
globalThis.window = globalThis;
window.durationWords = seconds => `${Math.round(seconds / 60)} 分`;
globalThis.dayWords = value => `第 ${value} 秒`;
globalThis.document = {getElementById: () => null, addEventListener() {}, body: null};
vm.runInThisContext(fs.readFileSync(process.argv[1], "utf8"));
globalThis.cases = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(vm.runInThisContext(`cases.map(found => arrangeRecords(found).map(({title, rows}) =>
  [title, rows.map(row => [row.words.map(({text, bad}) => [text, bad]), row.spent])]))`)));
"""


def _one(at: int, kind: str, head: str, card: int = 0, seconds: float = 120, **more: object) -> tuple[Record, Record]:
    job: Record = {"job_id": f"{at:032x}", "created_at": at, "plan": {"request": {"gpu_index": card}},
                   "steps": [{"launched_at": 0, "finished_at": seconds}]}
    return job | more, {"kind": kind, "head": head}


def _found(*members: tuple[Record, Record]) -> Record:
    return {"members": [job for job, _ in members], "seen": [seen for _, seen in members]}


def test_records_arrange_by_state_newest_first_and_a_pair_is_one_line() -> None:
    wait, bad, running = _one(5, "wait", "還差 2 步"), _one(9, "bad", "沒算成", seconds=20), _one(7, "running", "正在跑")
    pair = _found(_one(8, "bad", "沒算成", 1), _one(8, "wait", "還差 2 步", 0, 600))  # 一份好了、一份沒算成：還有事要做，排在等你收尾
    lone = _found(_one(6, "wait", "還差 2 步", 0, not_opened={"card": 1, "start_from": {}, "detail": "考卷說的"}))
    done = subprocess.run(["node", "-e", _ARRANGE, str(STATIC / "gradient_pair.js")],
                          input=json.dumps([[_found(wait), _found(bad), _found(running), pair, lone], []]),
                          capture_output=True, text=True, encoding="utf-8", env=forward_cpu_pins(child_process_env()), check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert json.loads(done.stdout) == [[
        ["等你收尾", [[[["卡 1：還差 2 步", False], ["卡 2：沒算成", True]], "10 分"],
                      [[["卡 1：還差 2 步", False], ["卡 2：沒開起來", True]], "2 分"],
                      [[["還差 2 步", False]], "2 分"]]],
        ["正在跑", [[[["正在跑", False]], "2 分"]]],
        ["沒算成", [[[["沒算成", True]], "不到 1 分"]]]], []]
