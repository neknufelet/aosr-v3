"""分區頁材料列的操作，先打開對應列的小選單。"""
from typing import cast

from playwright.sync_api import Page, expect

# 「最佳化材料」的清單先照勾選畫一版暫定列，伺服器逐區判決（/api/zone-candidates）回來再整塊重畫一次：重畫換掉面板裡
# 每一列，展開的小選單收起、量到的舊節點拆掉變成全 0 的方框。慢機器上判決晚到，考卷在暫定那一版上點開或量尺寸，判決一到
# 就落空（#1231：#1365 雲端紅的名稱格方框全 0、小選單裡的鈕等 30 秒）。
# 看的是頁面手上那一次判決（zone_overview.js 的 candidatePreview）回來了沒，不看表單上的標記：面板正顯示「正在核對候選」時
# 還沒有那張表單；判決回來時正在切區或分區頁收著，表單不重畫、標記留在 pending；改「最深」就地送出的新判決不改標記
# （#1231 審查 1–3）。判決回來那一刻（同一輪微任務）就重畫，等到它就等到了重畫。沒有在問（不是這種清單）就不用等。
# 那個變數包在 zone_overview.js 的函式裡，頁面外讀不到（直接讀 typeof 永遠是 undefined、等於沒在等，#1436），
# 由頁面交出來的 zoneCandidatesSettled() 判。沒載入分區頁程式的頁面（沒有這一支）不用等。
CANDIDATES_SHOWN = "(typeof zoneCandidatesSettled !== 'function' || zoneCandidatesSettled())"
# 限制檢查（/api/zone-limits）晚到也會整頁重畫分區頁（zone_limits.js 的 showZoneLimits），換掉同一個面板（#1231 審查 4）。
# 圖上沒被調暗的區（展開圖、單面、3D 同一種問法）。
LIT = """() => [...document.querySelectorAll('#zone-page :is(#zone-map .zv-zone, #zone-face-map .zv-zone, #zone-3d .zv3-zone)')]
    .filter(zone => Number(getComputedStyle(zone).opacity) > 0.9).map(zone => `${zone.dataset.wall}/${zone.dataset.zone}`).sort()"""
LIMITS_SHOWN = "(typeof zoneLimitsShown === 'undefined' || zoneLimitsShown === zoneLimitsGeneration)"


def wait_candidates_shown(page: Page) -> None:
    """等清單畫的是伺服器判決後那一版、最新的限制檢查也畫上去了，再點列上的東西或量尺寸。"""
    page.wait_for_function(f"() => {CANDIDATES_SHOWN} && {LIMITS_SHOWN}")


def row_options(page: Page, choice: str) -> None:
    wait_candidates_shown(page)
    menu = page.locator(f"#zone-panel-options-{choice}")
    if choice != "none" and not menu.locator(":scope > summary").is_visible():
        page.locator("#zone-panel-picker-search").fill(choice)
    if menu.get_attribute("open") is None:
        menu.locator("xpath=..").hover()
        menu.locator(":scope > summary").click()


def pick_fixed_row(page: Page, choice: str) -> None:
    page.locator("#zone-panel-mode-fixed").check()
    row = page.locator(f"#zone-panel-material-{choice}")
    if not row.is_visible():
        page.locator("#zone-panel-picker-search").fill(choice)
    row.click()


def check_door_leaf_counts_as_fixed_everywhere(page: Page) -> None:
    """後牆一塊牆（y0/auto2）指定了一扇門的材料之後（#2099 R1 第 2 項）：圖例寫門窗 2，按「門窗」三種看法亮的、右欄清單列的就是原本那
    一門一窗；那一塊算在「指定」，按「指定」才亮。"""
    doors, picked = ["xL/door", "xL/window"], "y0/auto2"
    opening, fixed = page.locator("#zone-result-opening"), page.locator("#zone-result-fixed")
    expect(opening.locator(".zf-word")).to_have_text("門窗 2")
    assert sorted(cast(str, opening.get_attribute("data-zones")).split()) == doors
    page.locator("#zone-tab-flat").click()
    opening.click()
    expect(opening).to_have_attribute("aria-pressed", "true")
    seen = {"展開圖": page.evaluate(LIT), "清單": sorted(cast(list[str], page.locator("#zone-opening-list .zv-opening-row").evaluate_all(
        "rows => rows.map(row => row.id.replace('zone-opening-row-', '').replace('-', '/'))")))}
    page.locator("#zone-tab-y0").click()
    seen["單面"] = page.evaluate(LIT)
    page.locator("#zone-tab-all").click()
    page.locator("#zone-3d-perspective").click()
    seen["3D 多亮的"] = sorted(set(page.evaluate(LIT)) - set(doors))
    assert seen == {"展開圖": doors, "清單": doors, "單面": [], "3D 多亮的": []}, seen
    page.locator("#zone-tab-flat").click()
    fixed.click()
    expect(fixed).to_have_attribute("aria-pressed", "true")
    lit = cast(list[str], page.evaluate(LIT))
    assert picked in lit and lit == sorted(cast(str, fixed.get_attribute("data-zones")).split())


def show_fixed_rows(page: Page) -> None:
    """展開固定不動，清掉預帶的構造篩選，再顯示完整清單。"""
    page.locator("#zone-panel-picker-search").fill("")
    group = page.locator("#zone-material-fixed")
    if group.get_attribute("open") is None:
        group.locator(":scope > summary").click()
    pressed = group.locator(".mp-chips button[aria-pressed=true]")
    while pressed.count():
        pressed.first.click()
    more = group.get_by_role("button", name="再顯示")
    if more.count():
        more.click()


def show_all_picker_matches(page: Page) -> None:
    """展開搜尋結果的首批上限，讓考卷能驗每一筆。"""
    groups = page.locator("#zone-panel-picker > details[open]")
    for group in groups.all():
        more = group.get_by_role("button", name="再顯示")
        if more.count():
            more.click()


def open_groups(page: Page) -> None:
    """「現在貼的」清單換到「照貼法」（#2103 起取代收合的「依做法與候選分組」）。"""
    page.locator("#zone-list-by-method").click()


# 「其他牆面」沒有自己的下拉了（#2103）：做法一樣、區數最多的那一組牆區，圖上不畫虛線框；要一次改它們，就在「照貼法」點那一列整組選起。
_OTHER_WALLS = """() => [...document.querySelectorAll('#zone-map .zv-zone')].filter(zone => zone.dataset.apart === 'false'
    && zone.dataset.shown !== 'opening' && ['x0', 'xL', 'y0', 'yL'].includes(zone.dataset.wall))"""
_PICKED = "() => (document.getElementById('zone-panel')?.dataset.zones ?? '').split(' ').filter(Boolean)"
# 圖上畫虛線框的區（另外指定）：全部，以及照「照貼法」一列一組。
APART = """() => [...document.querySelectorAll('#zone-map .zv-zone')].filter(zone => zone.querySelector('.zv-apart'))
    .map(zone => `${zone.dataset.wall}/${zone.dataset.zone}`).sort()"""
APART_GROUPS = """() => { const apart = new Set([...document.querySelectorAll('#zone-map .zv-zone[data-apart=true]')]
        .map(zone => `${zone.dataset.wall}/${zone.dataset.zone}`));
    return [...document.querySelectorAll('#zone-slot .zv-method-row')].map(row => ({
        zones: row.dataset.zones.split(' ').filter(id => apart.has(id)), what: row.querySelector('.zv-group-choices').textContent,
    })).filter(group => group.zones.length); }"""


def pick_group(page: Page, zone: str) -> list[str]:
    """「照貼法」點 ``zone`` 在的那一列整組選起；一起選起來的天花、地板再從圖上點掉，回選著哪幾區（只有牆）。"""
    open_groups(page)
    page.locator(f"#zone-slot .zv-method-row[data-zones~='{zone}']").click()
    expect(page.locator("#zone-panel")).to_be_visible()
    while flat := [name for name in cast(list[str], page.evaluate(_PICKED)) if name.split("/")[0] in ("ceiling", "floor")]:
        wall, key = flat[0].split("/")
        page.locator(f"#zone-map [data-wall='{wall}'][data-zone='{key}'] .zv-fill").click()
        page.wait_for_function(f"gone => !({_PICKED})().includes(gone)", arg=flat[0])
    return cast(list[str], page.evaluate(_PICKED))


def other_walls(page: Page) -> list[str]:
    return cast(list[str], page.evaluate(f"() => ({_OTHER_WALLS})().map(zone => `${{zone.dataset.wall}}/${{zone.dataset.zone}}`)"))


def set_other_walls(page: Page, mode: str, material: str = "") -> list[str]:
    """把沒畫虛線框的那一組牆區整組選起、改做法、按套用（不等它做完）；回改的是哪幾區。"""
    rest = other_walls(page)
    picked = pick_group(page, rest[0])
    assert sorted(picked) == sorted(rest), (picked, rest)
    if mode == "fixed":
        pick_fixed_row(page, material)
    else:
        page.locator(f"#zone-panel-mode-{mode}").check()
        wait_candidates_shown(page)
    page.locator("#zone-panel-apply").click()
    return picked


def expect_other_walls(page: Page, shown: str, apart: int | None = None) -> None:
    """等沒畫虛線框的牆區都是這一種（search／fixed／still）；``apart`` 有給就連另外指定的有幾區一起等。"""
    page.wait_for_function(f"""([shown, apart]) => {{ const rest = ({_OTHER_WALLS})();
        return rest.length > 0 && rest.every(zone => zone.dataset.shown === shown)
            && (apart === null || document.querySelectorAll('#zone-map .zv-apart').length === apart); }}""", arg=[shown, apart], timeout=10_000)
