"""輸入頁的選單、自動存檔與「從範本開一份新的」那一塊，結果抽屜，第 1 段的摺疊、「改…」與看哪一張圖，第 2 段某一面的牆面表單。鎖頁考題另由頁面程式發點擊。"""
import json
import re
from pathlib import Path
from typing import cast
from urllib.parse import quote, urlsplit

from playwright.sync_api import Locator, Page, Route, expect

from tests.engine._input_step import in_step, leave_zone_page, show_step
from tests.engine._zone_material_steps import CANDIDATES_SHOWN


# 重新打開開著的這一份：#2093 起「切換別間」不列開著的這一間（老闆 12-22 預覽後），畫面上沒有這一列可以按了（使用者是重新整理）。
# 考的是「再讀一次同一份」那條路（存檔、鎖頁、請求先後）的題，由考卷在同一個地方放一顆鈕，叫頁面程式打開別間時走的同一支。
REOPEN = """name => {
    document.getElementById('test-reopen')?.remove();
    const button = Object.assign(document.createElement('button'), {id: 'test-reopen', type: 'button', textContent: name});
    button.onclick = () => action(() => openFromMenu(name));
    document.getElementById('other-schemes').append(button);
}"""


def reopen_button(page: Page, name: str) -> Locator:
    page.evaluate(REOPEN, name)
    return page.locator("#test-reopen")


def scheme_open_button(page: Page, name: str) -> Locator:
    # 先等方案清單讀到這一份：存檔、另存之後清單是解鎖後才重讀的，選單若在清單回來前就打開，
    # 已經展開的選單不會補畫新的那一列（#1265 單元 5b 第二趟審查 6A，整套 -n 8 時逾時；11-27 雲端另存後馬上重開也逾時）。
    # 也等開頁先開的那一份開好：要按的就是它的話，清單裡沒有它（見 REOPEN）。
    page.wait_for_function("name => schemeNames.includes(name) && (openedId !== null || document.body.dataset.inputReady === 'true')", arg=name)
    close_results(page)
    leave_zone_page(page)
    open_other_schemes(page)
    if page.evaluate("openedId") == name:
        return reopen_button(page, name)
    row = page.locator(f'[data-scheme="{name}"] .home-open')
    if row.is_hidden() and page.locator("#all-schemes").is_visible():
        page.locator("#all-schemes").click()
    return row


def open_other_schemes(page: Page) -> None:
    """頂條房間名字那顆選單（#1264 IA01c 第二刀）打開、再按「切換別間 ▸」（#2089 起的字），方案清單才看得到。"""
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    if page.locator("#other-schemes").is_hidden():
        page.locator("#open-other").click()
    expect(page.locator("#other-schemes")).to_be_visible()


def open_scheme(page: Page, name: str) -> None:
    scheme_open_button(page, name).click()
    if page.locator("#leave-edits").is_visible():
        page.get_by_role("button", name="不存走", exact=True).click()


# 頁面靜下來了：整頁沒鎖、忙碌旗落下、分區頁沒有一批改動在路上，而且最新那一次平面圖檢查與限制檢查都回來、畫上去了
# （頂條那一句不是「檢查中…」）。打開方案時忙碌旗落下那一刻，兩個檢查才剛送出去（app.js 的 openScheme 解鎖後才 refreshPlan）；
# 限制檢查晚一點回來會把立面圖與分區頁整頁重畫（zone_limits.js 的 showZoneLimits → renderElevation → renderZoneOverview），
# 在那之前量的元素會被換掉：量位置回 None、點到被換掉的鈕逾時（11-27 雲端底列、立面圖兩支）。
# 只在沒有攔著 /api/plan 或 /api/zone-limits 的時候用：攔著時檢查回不來，會一直等。
# 分區頁面板裡「最佳化材料」那份清單的判決也要回來畫好（_zone_material_steps.CANDIDATES_SHOWN）。
SETTLED = """() => { const zone = document.getElementById('zone-page');
    return !document.querySelector('main').inert && !zone.inert && !inputBusy && !(Number(zone.dataset.changing) > 0)
        && zoneLimitsFresh() && zoneLimitsShown === zoneLimitsGeneration
        && document.getElementById('check-state').dataset.kind !== 'pending' && """ + CANDIDATES_SHOWN + "; }"


def wait_settled(page: Page) -> None:
    page.wait_for_function(SETTLED)




def open_zone_page(page: Page) -> None:
    """按頂列「03 貼什麼」打開「這間房貼什麼」（03 的第一層），等到平面圖看得到、頁面靜下來（見 SETTLED）才回來。"""
    show_step(page, "03", zones=True)
    expect(page.locator("#zone-map")).to_be_visible()
    wait_settled(page)


# 開頁先開的那一份存好的範例預設叫這個名字（open_example_scheme）。
EXAMPLE = "example"


def open_example_scheme(page: Page, base_url: str, data_dir: Path, name: str = EXAMPLE, *,
                        template: str | None = None, new_room: bool = False) -> dict[str, object]:
    """開頁先開一份存好的範例（#1265 單元 5a）：向這一台伺服器要 /api/example（範本，``template`` 指定哪一份，
    沒給是開頁預設那份）的方案，只把方案代號換成 ``name``、原樣存成 ``data_dir/schemes/<name>.json``，
    用 ``<base_url>/?scheme=<name>`` 打開；等到表單是那一份、``main`` 沒鎖、``inputBusy``（頁面忙碌旗）為假才回來。
    單元 5 起開頁不再把沒存的範本放進表單，只需要「開著一份方案」的考題都走這一步，起點跟舊開法一樣
    （test_gui_input_open_example_browser 守）。回傳存下去的那一份。"""
    # new_room：照「開一間新的」那一份要（參考房六面一般硬牆面，12-01）。
    query = ("" if template is None else f"?template={quote(template)}") + (("&" if template else "?") + "new=1" if new_room else "")
    reply = page.request.get(f"{base_url}/api/example{query}")
    assert reply.ok, reply.text()
    scheme = cast(dict[str, object], reply.json()["scheme"]) | {"scheme_id": name}
    path = data_dir / "schemes" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scheme, ensure_ascii=False), encoding="utf-8")
    page.goto(f"{base_url}/?scheme={quote(name)}", wait_until="networkidle")
    page.wait_for_function("document.body.dataset.inputReady === 'true'")
    # 等 openedId（真正打開的方案代號）不等 save-id：名字撞上開頁範本時開檔失敗，save-id 也會剛好相等（5a 審查第 5 點）。
    page.wait_for_function("name => openedId === name && document.getElementById('save-id').value === name", arg=name)
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
    return scheme


def page_origin(page: Page) -> str:
    """這一頁的伺服器位址（``http://127.0.0.1:<埠>``）：頁面網址可能帶 ``?scheme=`` 之類的查詢，不能直接接 /api/…。"""
    parts = urlsplit(page.url)
    return f"{parts.scheme}://{parts.netloc}"


def archive_scheme(page: Page, name: str) -> None:
    """頂條選單「刪掉這一間」（#1264 IA01c 第二刀，以前每一列的「封存」）：只刪得了開著的那一份，不是開著的先打開它。
    確認那一句呼叫的人自己答；刪的是開著的那一份，頁面接著打開剩下最近存的那一份（或回空畫面）。"""
    if page.evaluate("openedId") != name:
        open_scheme(page, name)
        page.wait_for_function("name => openedId === name && !inputBusy && !document.querySelector('main').inert", arg=name)
    close_results(page)
    leave_zone_page(page)
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    page.locator("#delete-scheme").click()


def scripted_open_scheme(page: Page, name: str) -> None:
    """分區頁或鎖頁中，模擬頁面程式換方案，不等滑鼠可以點。換之前先等自動存檔把沒存的存一次（非同步），
    存不進去才跳出詢問：跳出來就按「不存走」；等到沒在存、也沒跳詢問就算這一下做完了。"""
    row = reopen_button(page, name) if page.evaluate("openedId") == name else page.locator(f'[data-scheme="{name}"] .home-open')
    row.evaluate("""async node => {
        node.click();
        for (let tick = 0; tick < 200; tick += 1) {
            await new Promise(done => setTimeout(done, 50));
            const discard = document.querySelector('#leave-edits[open] [value="discard"]');
            if (discard) { discard.click(); return; }
            if (tick >= 20 && !autosaving) return;  // 詢問要等離開前那一次存檔做完才跳：慢的機器上給一秒
        }
    }""")


def autosave(page: Page) -> None:
    """取代原本按「儲存」（老闆 11-30 點頭拿掉那顆鈕）：不等自動存檔那一秒，叫同一支（app.js 的 flushAutosave）馬上存，
    等到頁底那一格不是「存檔中…」也不是「還沒存」。存不進去（圖面檢查沒過）的考題自己看訊息列，不叫這一支。"""
    page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
    page.evaluate("window.flushAutosave()")
    expect(page.locator("#save-state")).not_to_have_attribute("data-kind", re.compile("^(dirty|stuck)$"))


def no_autosave(page: Page) -> None:
    """這一題考的不是自動存檔（鎖頁、請求先後那幾題）：把這一頁的自動存檔換成什麼都不做（頁面程式的 runAutosave 是全域函式，
    每秒那一下與離開前那一次都叫它），背景那一秒的存檔不夾進攔請求的先後。換頁、重新整理後要再叫一次。
    換掉之前已經出發的那一次也等它做完才回來：它存好之後還會重讀方案與結果清單（/api/results），呼叫的人接著攔的請求
    會先攔到它的，拿鎖的動作又等它做完，整頁卡著（#1491 雲端 test_gui_zone_modes_browser 等 /api/results 30 秒）。"""
    page.evaluate("runAutosave = async () => null")
    page.wait_for_function("!autosaving")


def press_save(page: Page) -> None:
    """拿鎖存一次、不等它（原本按「儲存」那一下；那顆鈕 11-30 拿掉了）。鎖頁、存檔途中換方案那幾題（#1187）考的是
    storeScheme 拿鎖那一段，那一段現在由「計算」「開始挑材料」走；考卷用頁面程式直接叫同一段，不經自動存檔的那一秒。"""
    page.evaluate("""() => { action(async () => {
        const cut = window.pendingMirrorCut();
        if (cut) await cut;
        const stored = await holdInput(() => storeScheme());
        if (stored) await refreshAfterSave(stored.message);
    }); }""")


def press_save_as(page: Page, name: str) -> None:
    """拿鎖存成新名字、不等它（原本「另存新名字」框按「確定」那一下）：同 press_save，叫的是 storeSchemeAs。"""
    page.evaluate("""name => { action(async () => {
        if (await holdInput(() => storeSchemeAs(name))) { await loadSchemeList(); refreshHome(); }
    }); }""", name)


def wait_autosaved(page: Page) -> None:
    """改了之後等自動存檔（每秒那一下）真的存好：沒有沒存的改動、也沒在存，「改的還沒存進檔案」那一句不在。"""
    page.wait_for_function("!formHasEdits() && !autosaving")
    expect(page.locator("#zone-page-unsaved")).to_have_count(0)


def save_copy(page: Page, name: str) -> None:
    """存成另一個名字並換成開著那一份（取代原本的「另存新名字」框）。第二刀的「複製這一間」上線前，
    考卷用頁面程式直接叫存新名字那一支（app.js 的 storeSchemeAs，自動存檔算過的方案也走它）。"""
    page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
    page.evaluate("async name => { await holdInput(() => storeSchemeAs(name)); await loadSchemeList(); }", name)
    page.wait_for_function("name => openedId === name && schemeNames.includes(name)", arg=name)


def open_new_scheme_box(page: Page) -> None:
    """「從範本開一份新的」那一塊（#1265 單元 5b）：空畫面上它就在卡片裡，不用開；平常按頂列「開新房間」打開。"""
    if page.evaluate("document.body.dataset.inputStart === 'empty'"):
        return
    close_results(page)
    leave_zone_page(page)
    if page.locator("#template-box").is_hidden():
        page.locator("#choose-template").click()
    expect(page.locator("#new-scheme")).to_be_visible()


def fill_new_scheme(page: Page, name: str, template: str = "reference") -> None:
    """打開那一塊、選範本、填名字，還沒按「開一份新的」。"""
    open_new_scheme_box(page)
    page.locator(f"#new-template-{template}").check()
    page.locator("#new-scheme-id").fill(name)


def new_from_template(page: Page, name: str, template: str = "reference") -> None:
    """從範本開一份新的（#1265 單元 5b，取代「載入範本」）：選範本、取名字、按「開一份新的」；等到那一份存好、打開、
    頁面解鎖、``inputReady``（頁面載完的旗子）設好才回來。開著那一份有沒存的改動時會先問，呼叫的人自己答。"""
    fill_new_scheme(page, name, template)
    page.locator("#new-scheme-go").click()
    if page.locator("#leave-edits").is_visible():
        page.get_by_role("button", name="不存走", exact=True).click()
    # 等最後一步：打開之後還有一趟圖面檢查，檢查完才收那一塊、清名字格、在「打開」旁邊寫這一句。
    page.wait_for_function("name => openedId === name && document.getElementById('save-id').value === name"
                           " && document.body.dataset.inputReady === 'true'"
                           " && document.getElementById('open-note').textContent.includes(`「${name}」，存好了`)", arg=name)
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def turn_down_saves(page: Page, name: str) -> None:
    """之後存 ``name`` 都在瀏覽器這一端被擋下、回 409（跟同名方案已經算過時同一句）：考的只是頁面怎麼講被擋的原因。
    存檔請求到不了伺服器，所以考不到「伺服器拒收時有沒有寫檔」（那是伺服器考卷的事），用它的考卷不比磁碟。
    以前用「封存開著那一份、磁碟上再放回同名檔」做出這個狀況；第二刀起刪掉開著的那一份會改開別間，表單不再留著它。"""
    text = f"已經有叫「{name}」的方案，而且它算過了，不能再改；考卷擋下的這一次存檔"

    def refuse(route: Route) -> None:
        if route.request.method == "PUT":
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": text}, ensure_ascii=False))
        else:
            route.continue_()
    page.route(f"**/api/schemes/{quote(name, safe='')}", refuse)


def open_results(page: Page) -> None:
    """按頂列「04 結果」換到算過的結果與比較（#1265 單元 4 的抽屜；#1264 IA01c 第三刀起是輸入頁的第 04 步）；
    已經在那一步就不動，叫完一定看得見，裡面的否定斷言才不會因為整塊藏著而假綠。"""
    if page.locator("#results-panel").is_hidden():
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        show_step(page, "04")
    expect(page.locator("#results-panel")).to_be_visible()
    show_all_rooms(page)


def show_all_rooms(page: Page) -> None:
    """04 結果 #2089 起只列現在開著的這一間；考的是清單本身（勾選、刪掉、救回、狀態）、結果又掛在別的名字下的考題先換成
    「全部房間」。用頁面程式換、不按那一顆：鎖頁中也要換得成，游標也不跟著跑。「只列這一間」由 test_gui_results_page_browser 考。"""
    page.evaluate("() => { if (resultScope !== 'all') { resultScope = 'all'; drawResultsPage(); } }")


def close_results(page: Page) -> None:
    """從 04 結果換回 01 房間；本來就不在 04 不動。"""
    if page.locator("#results-panel").is_visible():
        show_step(page, "01")
        expect(page.locator("#results-panel")).to_be_hidden()


def result_row(page: Page, run_id: str) -> Locator:
    """結果抽屜裡那一筆結果（一列＝一次計算，照計算代號找）；先打開抽屜。"""
    open_results(page)
    return page.locator(f'#results-list tr[data-run-id="{run_id}"]')


def check_result(page: Page, run_id: str) -> None:
    """勾那一筆來比較（舊的「選為 A／B」：先勾的是 A、第二筆是 B）。"""
    box = result_row(page, run_id).get_by_role("checkbox")
    box.check()
    expect(box).to_be_checked()


def delete_button(row: Locator) -> Locator:
    """04 清單那一列的「刪掉」：收在最右邊「···」裡，收著就先打開。"""
    more = row.locator(".res-more")
    if more.get_attribute("aria-expanded") == "false":
        more.click()
    return row.get_by_role("menuitem", name="刪掉")


def open_past(page: Page) -> None:
    """展開 04 最底的「紀錄與復原」（擺位紀錄、救回刪掉的結果收在裡面）；已經開著不動。"""
    open_results(page)
    past = page.locator("#results-past")
    if not past.evaluate("node => node.open"):
        past.locator("> summary").click()


def open_archived(page: Page) -> None:
    """打開抽屜並展開「看已封存的結果」；同一頁第二次以後它可能還開著，再點會收起來，所以只在收著時點。"""
    open_past(page)
    expect(page.locator("#archived")).to_be_visible()
    if not page.locator("#archived").evaluate("node => node.open"):
        page.locator("#archived summary").click()


def _unlocked(page: Page) -> None:
    # 開檔、存檔時整頁鎖著（main.inert）：這時點標題或按鈕不會有反應，等解鎖再點。
    page.wait_for_function("!document.querySelector('main').inert")


def open_fold(page: Page, fold: str) -> None:
    """第 1 段右卡的摺疊（#1265：座標輸入 coordinates-fold、進階 advanced-fold）：收著就點標題展開，開著不動。"""
    details = in_step(page, f"#{fold}")
    if not details.evaluate("node => node.open"):
        _unlocked(page)
        details.locator("> summary").click()
        expect(details).to_have_attribute("open", "")


def open_fact_editor(page: Page, button: str) -> None:
    """第 1 段右卡「改…」打開那件事唯一的編輯處（#1265：edit-speakers、edit-furniture、edit-original）。
    再按一次會收起，所以先看開了沒。"""
    toggle = in_step(page, f"#{button}")
    if toggle.get_attribute("aria-expanded") != "true":
        _unlocked(page)
        toggle.click()
        expect(toggle).to_have_attribute("aria-expanded", "true")


def show_view(page: Page, view: str) -> None:
    """平面圖上方「看哪一張圖」切到那一張（#1265：plan-xy、plan-xz、zoom-xy、zoom-xz）；四張疊在同一格，一次露一張。"""
    _unlocked(page)
    in_step(page, f"#view-{view}").click()
    expect(in_step(page, f"#view-{view}")).to_have_attribute("aria-pressed", "true")


def show_wall_form(page: Page, wall: str) -> None:
    """第 2 段某一面原本的牆（#1265 單元 3：牆面表單只露選中那一面，住在牆那一行「換原本的牆」打開的那一塊）：
    先點那一面的牆名鈕，再打開那一塊；已經選中、已經打開就不動。"""
    tab = in_step(page, f"#elevation-wall-{wall}")
    if tab.get_attribute("aria-pressed") != "true":
        _unlocked(page)
        tab.click()
        expect(tab).to_have_attribute("aria-pressed", "true")
    open_fact_editor(page, "edit-wall-original")


def picked_wall(page: Page) -> str | None:
    """第 2 段牆名那一排現在選中哪一面（``x0``、``floor``…）；一面都沒選回 None。"""
    return cast(str | None, page.evaluate(
        "document.querySelector('#elevation-walls button[aria-pressed=true]')?.id.replace('elevation-wall-', '') ?? null"))


def back_to_wall(page: Page, wall: str | None) -> None:
    """打開一份方案時第 2 段會換到那一份的前牆（#1265 單元 5c）：存檔重開之後要接著改原本那一面的考題，
    照使用者會做的點回那一面（``wall`` 是重開前 ``picked_wall`` 記下的；None 不動）。"""
    if wall is None:
        return
    tab = page.locator(f"#elevation-wall-{wall}")
    if tab.get_attribute("aria-pressed") != "true":  # 已經是那一面就不動，也不換到 03（#1342）
        _unlocked(page)
        in_step(page, f"#elevation-wall-{wall}").click()
        expect(tab).to_have_attribute("aria-pressed", "true")


# 這一格住在哪一塊收起來的地方：第 2 段某一面的牆面表單、摺疊、「改…」打開的那一塊、或沒露出來的那一張圖；都不是回 null。
_HOLDER_JS = """node => {
  if (!node.isConnected) return ['detached', ''];
  const wall = node.closest('#walls .wall-editor');
  if (wall) return ['wall', wall.id.slice('wall-editor-'.length)];
  const fold = node.closest('details.fold');
  if (fold) return ['fold', fold.id];
  const piece = node.closest('.furniture-fields');
  if (piece) return ['furniture', piece.id.replace(/^furniture-|-fields$/g, '')];
  const area = node.closest('.fact-editor:not(#furniture-editor)');
  if (area) return ['editor', document.querySelector(`[aria-controls="${area.id}"]`).id];
  const drawing = node.closest('#plan-drawings .drawing');
  return drawing ? ['view', drawing.dataset.view] : null;
}"""


def reveal(page: Page, selector: str) -> Locator:
    """收起來的格子（#1265 起第 1 段的座標、進階、家具、喇叭擺法、總厚度上限、原方案與另外三張圖，單元 3 起第 2 段
    每一面的牆面表單，都要先打開才點得到）：先打開它住的那一塊，回傳那一格；本來就露著的不動。"""
    target = in_step(page, selector)
    # 剛好碰上重畫（例如打開方案時座標格整排換新，app.js :: rows 的 replaceChildren）：抓到的是剛被換掉、已經不在頁面上的
    # 舊格子，往上找不到它住的那一塊，會誤當成本來就露著而不展開；等新的那一格出來再找（5c 第二趟整套時好時壞）。
    holder = cast(list[str] | None, target.first.evaluate(_HOLDER_JS))
    for _ in range(100):
        if holder is None or holder[0] != "detached":
            break
        page.wait_for_timeout(50)
        holder = cast(list[str] | None, target.first.evaluate(_HOLDER_JS))
    assert holder is None or holder[0] != "detached", f"{selector} 一直是已經換掉的舊格子"
    if holder is not None:
        kind, name = holder
        {"wall": show_wall_form, "fold": open_fold, "editor": open_fact_editor, "view": show_view,
         "furniture": pick_furniture}[kind](page, name)
    return target


def pick_furniture(page: Page, furniture_id: str) -> None:
    """01 家具在平面圖上點那一件（老闆 12-01：圖上直接擺）：換到平面圖、點它的框，右欄只露它自己的數字。
    點框的左上角，不點中間：主位那一點常常就在沙發正中間，點中間會拖到主位。"""
    if page.evaluate("window.furniturePicked?.() ?? null") == furniture_id:
        return
    _unlocked(page)
    show_view(page, "plan-xy")
    page.locator(f'#plan-xy g[data-furniture="{furniture_id}"] polygon').click(position={"x": 4, "y": 4})
    page.wait_for_function("id => window.furniturePicked() === id", arg=furniture_id)


def press_add_furniture(page: Page, kind: str) -> None:
    """只按「＋ 家具」選那一種，不等（考預覽失敗、鎖頁那幾題自己等）。"""
    _unlocked(page)
    in_step(page, "#add-furniture").click()
    page.locator(f'#add-furniture-menu button[data-kind="{kind}"]').click()


def has_furniture(page: Page, furniture_id: str) -> bool:
    """表單現在那一份方案有沒有這一件（以前看「沙發」勾選、「前方桌面」選單；12-01 起沒有勾選了）。"""
    return cast(bool, page.evaluate("id => (scheme.furniture || []).some(item => item.furniture_id === id)", furniture_id))


def add_furniture(page: Page, kind: str) -> None:
    """01「＋ 家具」放一件（沙發、茶几、書桌、天雲）：等交接完、那一件被選中（換到平面圖、右欄露它的數字）。"""
    with page.expect_response(lambda response: response.url.endswith("/api/input-edit")) as response:
        press_add_furniture(page, kind)
    assert response.value.ok, response.value.text()
    page.wait_for_function("kind => !inputBusy && window.furniturePicked() === inputDefaults.furniture[kind].item.furniture_id",
                           arg=kind)


def remove_furniture(page: Page, furniture_id: str) -> None:
    """選中那一件、按「移除」：等交接完。"""
    pick_furniture(page, furniture_id)
    with page.expect_response(lambda response: response.url.endswith("/api/input-edit")) as response:
        page.locator("#furniture-remove").click()
    assert response.value.ok, response.value.text()
    page.wait_for_function("id => !inputBusy && !(scheme.furniture || []).some(item => item.furniture_id === id)", arg=furniture_id)


def set_room(page: Page, key: str, value: str, *, leave: bool = True) -> None:
    """把房間的一邊改成 ``value``：#1264 IA01c 第四刀起 01 的長寬高兩格都只是搜房型的範圍、房間本身那一格藏著，
    兩格都填 ``value``（一樣＝固定，房間就是它）；``leave`` 再離開那一格（瀏覽器發 change，算改定）。
    房間那一格改定才跟著動：``leave=False`` 只是打了字，房間、預覽、自動檢查都還沒動，等之後離開或按了別的按鈕。"""
    for kind in ("min", "max"):
        in_step(page, f"#room-{kind}-{key}").fill(value)
    if leave:
        page.locator(f"#room-max-{key}").blur()


def put_room_directly(page: Page, key: str, value: str, *, leave: bool = False) -> None:
    """直接改藏著的房間那一格（#1264 IA01c 第四刀起畫面上只有範圍兩格，填空、填錯都不改房間）：只給考「房間尺寸不完整時」
    那幾道防線用（存回來的方案、別處寫進來的尺寸），照一格一格改的路發 input；``leave`` 再發 change（算改定）。"""
    in_step(page, f"#room-min-{key}")  # 先換到房間那一步
    page.evaluate("""([key, value, leave]) => { const box = document.getElementById(`room-${key}`); box.value = value;
        box.dispatchEvent(new Event('input', {bubbles: true}));
        if (leave) box.dispatchEvent(new Event('change', {bubbles: true})); }""", [key, value, leave])


def recheck(page: Page, field: str = "#room-Lx") -> None:
    """#1265 單元 6 起沒有「檢查」鈕：改定一格（瀏覽器發 change）就自動重問平面圖與限制。以前按「檢查」重問的考卷改成對那一格
    發一次 change——跟離開一格時瀏覽器發的是同一個事件；沒改東西、只要重問一次的（例如連線恢復後重試），值不變。"""
    page.locator(field).dispatch_event("change")


def limits_all_clear(page: Page) -> None:
    """限制都沒超過：#1265 單元 6 起第 2 段右欄不再寫「限制都沒超過」，改看底列那一行檢查（平面圖與最新那次限制判決都回來、
    都沒問題時 data-kind 是 ok；#1264 IA01c 第三刀起通過不寫字），右欄那一句不在。"""
    expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
    expect(page.locator("#zone-limits-summary")).to_have_count(0)


LIMITS_RED_WORDS = "標紅的區超過限制，改好才能開始最佳化材料"


def limits_summary(page: Page) -> list[str]:
    """右欄上方那一行之下、收在「看是哪幾處」點開裡的每一句（KKT 12-01 起：一行結論，哪幾處收起來；那一面寫在各區底下的
    不列）。先核那一行的結論字。"""
    summary = page.locator("#zone-limits-summary")
    expect(summary.locator(":scope > p")).to_have_text(LIMITS_RED_WORDS)
    return cast(list[str], summary.locator("li").evaluate_all("items => items.map(item => item.textContent)"))


def commit_and_settle(page: Page, selector: str) -> None:
    """離開剛改的那一格（瀏覽器發 change，#1265 單元 6 起就自動檢查），等那一次檢查回來（頂條那一句不再是「檢查中…」）。
    考「按一顆鈕之後怎樣」的考卷先這樣做：不然按鈕那一下才離開那一格，自動檢查跟按鈕自己的檢查擠在同一刻。"""
    page.locator(selector).blur()
    page.wait_for_function("document.getElementById('check-state').dataset.kind !== 'pending'")
