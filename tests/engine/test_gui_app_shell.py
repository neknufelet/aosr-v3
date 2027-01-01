"""全站新外框（#1342）：共用樣式與頂列／左功能列。

一頁換新外框＝連 app.css、載 app_shell.js、body 有 class="app"；功能列只列伺服器真的有的頁。
"""
from __future__ import annotations

import re
from pathlib import Path

from starlette.testclient import TestClient

from aosr.gui.app import STATIC, GuiSettings, create_app
from tests.engine._gui_best_cases import run_in_page

# 方案輸入頁（#1360）的腳本檔名不共用一個前綴（而且 app*.js 會掃到外框自己的 app_shell.js），照 index.html 列整份。
INPUT_PAGE_SCRIPTS = ("plan.js", "measured.js", "walls.js", "zone_names.js", "elevation.js", "zone_modes.js", "zone_limits.js",
                      "check_state.js", "zone_rules.js", "material-kind.js", "material-preferences.js", "zone_3d.js",
                      "zone-material-picker.js", "zone_overview.js", "wall_section.js",
                      "room3d.js", "room_range.js", "room_facts.js", "home.js", "app.js", "room_search.js", "initial_materials.js", "setup_tabs.js", "custom_mode.js", "seat_rear.js", "speaker_sketch.js", "furniture_edit.js", "opening_elevation.js", "input_steps.js",
                      "room_model.js", "room_model_high.js", "room_shape.js", "plan_shape.js", "finish_steps.js")
ADOPTED: dict[str, str | tuple[str, ...]] = {  # 已換新外框的頁 → 它的腳本前綴（或整份腳本檔名）
    "/": INPUT_PAGE_SCRIPTS,
    "/room-model": "room_model",
    "/gradient": "gradient",
    "/search-start": "search_start",
    "/materials": "materials",
    "/materials/designer": "material-designer",
    "/results/" + "b" * 32: ("results.js", "zone_result.js", "result_summary.js"),
    "/compare/a/b": "compare",
    "/searches": "searches",
    "/params": "params",
}


def _app(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost")


def _nav() -> list[str]:
    return re.findall(r'\["(/[^"]*)", "[^"]+", "[^"]+"\]', (STATIC / "app_shell.js").read_text(encoding="utf-8"))


def test_every_nav_entry_is_a_real_page(tmp_path: Path) -> None:
    pages = _nav()
    assert len(pages) >= 5 and pages[0] == "/"
    with _app(tmp_path) as client:
        for path in pages:
            response = client.get(path)
            assert response.status_code == 200 and "text/html" in response.headers["content-type"], path


def test_shared_files_are_served(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        for name in ("app.css", "app_shell.js"):
            assert client.get(f"/static/{name}").status_code == 200


def test_adopted_pages_use_the_new_frame_and_keep_every_script_id(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        for path, prefix in ADOPTED.items():
            html = client.get(path).text
            links = re.findall(r'<link rel="stylesheet" href="/static/([^"]+)"', html)
            assert links[0] == "app.css" and "style.css" not in links
            scripts = re.findall(r'<script src="/static/([^"]+)"', html)
            # body 上可以還有別的屬性（方案輸入頁的 data-input-start 是開頁那道門），class 要是 app。
            assert "app_shell.js" in scripts and re.search(r'<body class="app"[ >]', html), path
            ids = set(re.findall(r'id="([^"]+)"', html))
            files = [STATIC / name for name in prefix] if isinstance(prefix, tuple) else sorted(STATIC.glob(f"{prefix}*.js"))
            # 列整份的頁：一支腳本取的節點可能是同一頁另一支腳本生的，「是不是腳本自己生的」照整頁的腳本一起判。
            page_code = "\n".join(script.read_text(encoding="utf-8") for script in files)
            for script in files:
                code = script.read_text(encoding="utf-8")
                wanted = set(re.findall(r'(?:\$|\bbyId)\("([\w-]+)"\)', code))
                code = page_code if isinstance(prefix, tuple) else code
                wanted -= set(re.findall(r'if \((?:\$|byId)\("([\w-]+)"\)\)', code))  # 先問在不在的是腳本自己生的節點
                # 字串在取元素以外的地方也出現（例如 toggle("x", …)、.id = "x"）：那是腳本自己生的節點
                wanted = {name for name in wanted
                          if code.count(f'"{name}"') == len(re.findall(rf'(?:\$|\bbyId)\("{re.escape(name)}"\)', code))}
                assert wanted <= ids, (script.name, wanted - ids)


def _top_bar(page: str, then: str, given: object = None) -> object:
    """某一頁的頂列排出來的樣子（node 裡的節點樹，不開瀏覽器）：``build()`` 之後跑 ``then``。"""
    return run_in_page(("app_shell.js",), f'document.body.className = "app"; build(); {then}', given, page=page)


def test_a_page_under_a_step_is_written_after_the_way_back_to_that_step() -> None:
    """最佳化材料、結果、比較三種子頁：那一步寫成「‹ 03 材料」「‹ 04 結果」，右邊接現在這一頁的名字；只有右半是「目前這一頁」。
    結果頁的右半照方案名字分階段。回上一步全頁只有頂列那一處：頁面裡不再各放一顆。"""
    steps = '''return [...document.querySelector(".app-steps").children].map(node => node.textContent + (node.getAttribute("aria-current") ? "*" : ""));'''
    plain = ["01房間", "02喇叭和座位", "03材料", "04結果"]
    assert _top_bar("/?step=03", steps) == ["01房間", "02喇叭和座位", "03材料*", "04結果"]
    assert _top_bar("/gradient?scheme=demo", steps) == [*plain[:2], "‹ 03 材料", "最佳化材料*", plain[3]]
    assert _top_bar("/compare/a/b?scheme=demo", steps) == [*plain[:3], "‹ 04 結果", "兩份方案比較*"]
    for name, stage in {"demo": "單次計算", "demo-search-0123abcd": "最佳化後", "demo-search-0123abcd-3": "最佳化後・第 3 版",
                        "demo-orig-0123abcd": "原牆"}.items():
        assert _top_bar(f"/results/{'a' * 32}", f"drawUnder(given); {steps}", name) == [*plain[:3], "‹ 04 結果", f"{stage}*"]
    for page in ("gradient.html", "results.html", "compare.html"):
        html = (STATIC / page).read_text(encoding="utf-8")
        assert not re.findall(r"<a[^>]*>[^<]*(?:‹|回 0[34])[^<]*</a>", html), page


def test_the_way_back_to_04_carries_the_two_picked_results() -> None:
    """比較頁頂列「‹ 04 結果」帶著這一間與原本勾的 A、B；勾的每一間各記一份，別間拿不到。"""
    assert _top_bar("/compare/aa/bb?scheme=demo", '''window.aosrPicks.keep("demo", "aa", "bb"); pointToRoom("demo", ["aa", "bb"]);
        return [document.querySelector(".app-steps .app-back").href, window.aosrPicks.get("demo"), window.aosrPicks.get("other")];''') == [
        "/?scheme=demo&step=04&a=aa&b=bb", {"a": "aa", "b": "bb"}, None]


def test_a_running_calculation_has_one_clock_and_one_stop_in_the_top_bar() -> None:
    """單次計算的計時與停止只有頂列那一格：看的就是這一間時不重複寫房名，別間的才寫；再畫一次還是同一格、同一顆停止。
    程式自己接著算的（原牆基準、放進 04 後的整理）不列。03 頁底算的時候只寫「計算中…」、按不下去，沒有秒數也沒有停止。"""
    run: dict[str, object] = {"run_id": "a" * 32, "scheme_id": "demo", "status": "running", "elapsed_s": 12.4, "reference_s": 40,
                              "reference_label": "上一次算這份方案量到的"}
    draw = '''calcSeen = {runs: given, at: Date.now()}; drawCalc(); const stop = document.querySelector("#top-calc button"); drawCalc();
        const boxes = [...document.querySelectorAll("#top-calc")];
        return [boxes.map(box => [...box.firstChild.children].filter(node => !node.hidden).map(node => node.textContent)),
          boxes.every(box => box.querySelector("button") === stop), document.querySelectorAll("button").filter(node => node.textContent.includes("停止")).length];'''
    assert _top_bar("/gradient?scheme=demo", draw, [run]) == [[["單次計算中", "12 秒", "上次約 40 秒"]], True, 1]
    assert _top_bar("/gradient?scheme=other", draw, [run]) == [[["單次計算中", "demo", "12 秒", "上次約 40 秒"]], True, 1]
    assert _top_bar("/gradient?scheme=demo", draw, [run | {"zone_baseline_for": "b" * 32}, run | {"adopted_from_gradient_job": "c"}]) == [[], True, 0]
    foot = run_in_page(("zone_frame.js",), '''const state = footState({calc: "running", count: 3}); return [state.head, state.note, state.left, WORDS];''', None, page="/?step=03")
    assert isinstance(foot, list)
    assert foot[0] == "3 區可調" and not re.search(r"秒|停止", f"{foot[0]}{foot[1]}{foot[2]['text']}")
    assert foot[2]["text"] == "計算中…" and foot[2]["disabled"] is True
    assert [foot[3][key] for key in ("calc", "calcPending", "go", "goPending")] == ["照現況算一次", "套用並照現況算一次", "最佳化材料 ›", "套用並最佳化材料 ›"]


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def test_text_colors_are_readable_on_every_background() -> None:
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    token = dict(re.findall(r"--([a-z-]+):(#[0-9a-f]{6})", css))
    for text in ("ink", "soft", "acc", "good", "warn", "bad"):
        for ground in ("bg", "panel", "sunk"):
            light, dark = sorted((_luminance(token[text]), _luminance(token[ground])), reverse=True)
            assert (light + 0.05) / (dark + 0.05) >= 4.5, (text, ground)


def test_no_page_prints_the_design_layer_tags() -> None:
    """「第二層」「第三層」是設計稿的註記，不是給使用者看的字（老闆 12-01 看到 02、03 畫面上印著）：頁面與腳本的字串裡不准有。"""
    tags = re.compile(r'>\s*第[二三]層\s*<|["\']第[二三]層["\']')
    shown = [path.name for path in sorted(STATIC.iterdir()) if path.suffix in (".html", ".js")
             and tags.search(path.read_text(encoding="utf-8"))]
    assert shown == []
