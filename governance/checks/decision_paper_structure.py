#!/usr/bin/env python3
"""決策紙一題一檔：格式齊、狀態只認三個值、取代關係雙向、鏈不成環、同題只一份生效。

決策紙 docs/decisions/docs-classes-decision-papers-and-entry-files.md 的機器版。掃描面是活的與封存的決策紙那兩層的 md
（哪兩層寫在卡上）加上所有規矩卡（必填欄位與段落名住在卡上，這支檢查要打開每一張卡去找
自己那一張）。名單全部只寫在卡的 ``[settings]``，讀不到就回 2（工具自壞），不回 0。

八條：

1. **frontmatter 八格必填**——``title``／``date_created``／``date_modified``／``status``／
   ``kind``／``supersedes``／``superseded_by``／``summary``。取代那兩格准填空字串（沒有取代
   關係就是空的），其餘空的等於沒填。整份沒有 frontmatter 區塊也算這一條。
2. **正文段落**——問題、選項、決定、為什麼、代價，加上拍板。標題正規化後**逐字相等**，
   不認前綴：寫成「問題與背景」不算有「問題」那一段，不然一個大標題可以蓋掉五段。
3. **status 只認三個值**——``accepted``／``superseded``／``proposed``。自創或打錯字的狀態
   等於沒有狀態，第 7 條那一關就會漏掉它。
4. **標了 superseded 就要說被誰取代**——``superseded_by`` 非空，而且指到的檔真的在。
5. **取代關係雙向對稱**——``supersedes`` 是清單（一張新紙可以取代好幾張舊紙，同一行用逗號
   隔開；票 #412），列到的每一張的 ``superseded_by`` 都要指回來；反過來，``superseded_by``
   只准一個檔名，指到的那一張要把這一張列在清單裡。清單有空項或重複也紅。新紙一生效，列到的
   每一張就必須標 superseded（不然「新紙生效、舊紙還掛著待拍」第 4、7、8 條都不咬）。
   逗號是清單的分隔字元，決策紙的檔名不准含它。單向的鏈是 v2 那份索引三條並列的形狀：看得出有人重決過一次，
   卻看不出現在算數的是哪一份。
6. **鏈不成環**——沿 ``superseded_by`` 一路走，不准繞回走過的檔。成環就永遠走不到鏈尾，
   「現在算數的是哪一份」問不出答案。
7. **同一題只准一份 accepted**——「同題」用機器判得出來的鍵認：取代關係把檔連成一群
   （``supersedes`` 與 ``superseded_by`` 都算一條邊），同一群裡算同一題。**刻意不靠標題
   或關鍵字判同題**——那不可機器判定（找碴席第二輪的原話），靠檔名判也不行（換個檔名
   就繞過去）。
8. **死的不准留在活的目錄**（票 #313）——標了 superseded 的紙必須住封存區 ``archive_prefix``，
   封存區裡只准有標了 superseded 的紙，兩層同一個檔名即紅。開新紙取代舊紙的那支合併請求就得
   把舊紙搬走；份數上限（標頭卡）數的是活的那一層。

封存區命中卡上 ``archive_history_glob`` 的檔案是歷史摘要容器，不是鏈上的紙：只驗
標頭必填、封存狀態與日期，免正文段落與接手者。其 ``## <檔名>.md`` 節以節首清單
作為標頭，與獨立紙共用名字空間、套用全部取代規則；``## 舊段落：<檔名>.md`` 只指向
真的存在的活紙，不入鏈。每節必須有格式正確的全文提交來源行，不連 git。

取代關係的值寫成那份決策紙的**檔名**（不帶目錄；活的與封存的共用一個檔名空間）。刻意不寫成路徑：路徑形狀的
token 另有規矩卡 refs-and-links-resolve 在管，同一件事不要兩張卡各判一次。

日期只比 frontmatter 那兩格的先後（``date_modified`` 不准早於 ``date_created``），
刻意不比 git 的提交日——squash merge 之下作者寫檔當天不可能預知合併日。

血債：沒有。兩筆相關事故為什麼不算血債，寫在卡的 ``related_lessons_why``；這張卡刻意
沒管的事在那張卡的檔尾。

**沒掃到東西就回 2**

讀不到卡的 ``[settings]``、``[settings]`` 形狀壞掉、掃描面上一份決策紙都沒有、某份 md
讀不開，一律 raise :class:`ToolBroken`。這一跑沒量到東西，「沒問題」這句話就不算數。
"""
from __future__ import annotations

import re
import sys
import tomllib
from datetime import date
from fnmatch import fnmatchcase
from pathlib import Path

from governance.exit_codes import ToolBroken, note, run
from governance.loader import RULES_DIR, setting_strings, setting_text

# 這支檢查在卡裡的名字。名單只從「宣告了這支檢查」的那張卡讀。
CHECK_REL = "governance/checks/decision_paper_structure.py"

MARKDOWN_SUFFIX = ".md"
TOML_SUFFIX = ".toml"
FRONTMATTER_FENCE = "---"
FRONTMATTER_END = ("---", "...")
SECTION_MARK = "##"
# 段落標題正規化：兩頭削掉這些字元再比。
HEADING_STRIP = " \t#*_`：:（）()[]【】「」、，。.,！!？?/\\-—"

# 卡上必須有的名單。打錯字的名單等於沒有名單，所以多一個鍵、少一個鍵、型別不對一律回 2。
LIST_KEYS = ("required_fields", "may_be_empty", "required_sections", "status_values")
TEXT_KEYS = ("decisions_prefix", "archive_prefix", "status_accepted", "status_superseded")
# 舊樣本的卡未宣告摘要樣式時，只認獨立紙；有宣告才啟用摘要。
HISTORY_GLOB_KEY = "archive_history_glob"
SETTINGS_KEYS = (*LIST_KEYS, *TEXT_KEYS, HISTORY_GLOB_KEY)
EXCERPT_PREFIX = "舊段落："
HISTORY_HEADING = re.compile(r"^ {0,3}##(?=[ \t]|$)([^\n]*)$", re.MULTILINE)
HISTORY_FIELD = re.compile(r"^- ([A-Za-z_][A-Za-z_0-9]*):\s*(.*)$")
HISTORY_SOURCE = re.compile(r"- 全文：[0-9a-fA-F]{40} 版的 ([^/\\\s]+\.md)")

FIELD_SUPERSEDES = "supersedes"
# supersedes 那一格列好幾個檔名時的分隔字元（檔名一律 ASCII、不含逗號）。
NAME_SEPARATOR = ","
FIELD_SUPERSEDED_BY = "superseded_by"
FIELD_STATUS = "status"
FIELD_CREATED = "date_created"
FIELD_MODIFIED = "date_modified"


def _card_files(scan_root: Path, files: list[Path]) -> list[Path]:
    """掃描面的一組：所有規矩卡（名單只寫在卡上，這支檢查要打開每一張去找自己那一張）。"""
    rules_dir = scan_root / RULES_DIR
    return sorted(f for f in files if f.parent == rules_dir and f.suffix == TOML_SUFFIX)


def _card_settings(scan_root: Path, files: list[Path]) -> dict[str, object]:
    """從掃描根自己的 ``governance/rules/`` 讀這支檢查的名單。

    找不到、找到多張、或名單的形狀不對，一律 raise ToolBroken——沒有名單就不出結論。
    """
    mine: list[tuple[Path, dict[str, object]]] = []
    for path in _card_files(scan_root, files):
        try:
            data = tomllib.loads(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ToolBroken(f"讀不開 {path.relative_to(scan_root)}：{exc}") from exc
        if data.get("check") == CHECK_REL:
            mine.append((path, data))
    if len(mine) != 1:
        raise ToolBroken(
            f"{scan_root}/{RULES_DIR} 底下宣告 check={CHECK_REL} 的卡有 {len(mine)} 張，要剛好 1 張"
            "——名單只寫在卡上，讀不到名單這一跑就不算數"
        )
    path, data = mine[0]
    rel = path.relative_to(scan_root)
    settings = data.get("settings")
    if not isinstance(settings, dict):
        raise ToolBroken(f"{rel} 沒有 [settings] 表（必填欄位與段落名都寫在那裡）")
    _assert_settings(settings, str(rel))
    return settings


def _assert_settings(settings: dict[str, object], rel: str) -> None:
    """驗名單的形狀。壞掉就 raise ToolBroken——打錯字的名單等於沒有名單。"""
    bad: list[str] = []
    extra = [k for k in settings if k not in SETTINGS_KEYS]
    if extra:
        bad.append(f"多了不認識的鍵 {sorted(extra)}，只認 {list(SETTINGS_KEYS)}（打錯字的名單等於沒名單）")
    for key in LIST_KEYS:
        value = settings.get(key)
        if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
            bad.append(f"{key} 必須是字串 list，實際是 {value!r}")
        elif key != "may_be_empty" and not value:
            bad.append(f"{key} 不准是空 list——空的名單等於這一條沒在管")
    for key in TEXT_KEYS:
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip():
            bad.append(f"{key} 必須是非空字串，實際是 {value!r}")
    if HISTORY_GLOB_KEY in settings:
        pattern = settings[HISTORY_GLOB_KEY]
        if not isinstance(pattern, str) or not pattern.strip() or "/" in pattern or "\\" in pattern:
            bad.append(f"{HISTORY_GLOB_KEY} 必須是非空的檔名樣式，不帶目錄，實際是 {pattern!r}")
    if not bad and setting_text(settings, "decisions_prefix").rstrip("/") == setting_text(settings, "archive_prefix").rstrip("/"):
        bad.append("decisions_prefix 與 archive_prefix 一樣——活的與封存的住同一層，第 8 條就沒有東西可分")
    if not bad:
        values = setting_strings(settings, "status_values")
        for key in ("status_accepted", "status_superseded"):
            if setting_text(settings, key) not in values:
                bad.append(f"{key}={setting_text(settings, key)!r} 不在 status_values {values} 裡")
        unknown = [f for f in setting_strings(settings, "may_be_empty")
                   if f not in setting_strings(settings, "required_fields")]
        if unknown:
            bad.append(f"may_be_empty 裡的 {unknown} 不在 required_fields 裡——放寬了一個不存在的欄位")
    if bad:
        raise ToolBroken(f"{rel} 的 [settings] 形狀不對：" + "；".join(bad))


def _frontmatter(text: str, *, keep_quotes: bool = False) -> dict[str, str] | None:
    """md 開頭的 ``---`` 區塊攤成 {鍵: 值}。整份沒有那個區塊就回 None。

    刻意只認一層 ``鍵: 值``，不引 yaml 依賴（理由與代價寫在卡面）。
    需要分辨引號內的文字和 YAML 語法時，可保留值的引號。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != FRONTMATTER_FENCE:
        return None
    out: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() in FRONTMATTER_END:
            return out
        if ":" not in line or line.startswith((" ", "\t", "-", "#")):
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        out[key.strip().casefold()] = value if keep_quotes else value.strip("\"'").strip()
    return None  # 有開頭沒有結尾的區塊當成沒有 frontmatter


def _sections(text: str) -> set[str]:
    """正文裡的段落標題（正規化後）。"""
    found: set[str] = set()
    for line in text.splitlines():
        if line.startswith(SECTION_MARK):
            norm = line.strip(HEADING_STRIP).strip()
            if norm:
                found.add(norm)
    return found


def _read_text(path: Path, rel: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolBroken(f"讀不到 {rel}：{exc}") from exc


def markdown_papers(scan_root: Path, files: list[Path], prefix: str) -> list[Path]:
    """卡上登記的那一層底下的決策紙（那一層，不含子目錄，只認小寫 .md）。

    比檔名結尾而不是 ``Path.suffix``：卡上 scope 的 ``*.md`` 也比結尾（``*`` 可以是零個字元），
    只有「.md」當檔名時 ``Path.suffix`` 是空字串，兩邊會對不上。
    """
    base = scan_root / prefix.rstrip("/")
    return sorted(
        {f for f in files if f.parent == base and f.name.endswith(MARKDOWN_SUFFIX)}
    )


def _history_front(body: str, label: str) -> dict[str, str]:
    """節開頭的清單是標頭；全文行之後的節錄不當成欄位。讀不懂語法就回 2。"""
    front: dict[str, str] = {}
    for line in body.strip().splitlines():
        if not line.strip() or line.startswith("- 全文"):
            break
        matched = HISTORY_FIELD.fullmatch(line)
        if matched is None:
            raise ToolBroken(f"{label} 的節欄位格式讀不懂：{line!r}（應為 - key: value）")
        key, value = matched.groups()
        key = key.casefold()
        if key in front:
            raise ToolBroken(f"{label} 的節欄位 {key!r} 重複，無法判定哪一個值算數")
        front[key] = value.strip().strip("\"'").strip()
    if not front:
        raise ToolBroken(f"{label} 的節讀不出任何欄位（應為 - key: value）")
    return front


def _history_source_problems(label: str, name: str, body: str) -> list[str]:
    """只驗全文來源行的形狀；不連 git，也不猜主線提交。"""
    sources = [line for line in body.splitlines() if line.startswith("- 全文")]
    if len(sources) == 1:
        matched = HISTORY_SOURCE.fullmatch(sources[0])
        if matched is not None and matched.group(1) == name:
            return []
    return [f"{label} 缺少或寫壞全文來源行：應為 - 全文：<四十位十六進位提交> 版的 {name}（單一空白、檔名不帶目錄）"]


def _history_papers(
    text: str, label: str, live_names: set[str],
) -> tuple[list[tuple[str, dict[str, str]]], list[str]]:
    """摘要容器不入鏈，舊紙節入鏈，舊段落只驗活紙與全文來源。"""
    # 每個二級標題都先成為節邊界，不能靠副檔名過濾掉寫壞的節。
    headings = list(HISTORY_HEADING.finditer(text))
    preamble = text[:headings[0].start()] if headings else text
    bad = [f"{label}:{number} 首節之前不准有欄位行：{line!r}（可能是寫壞的節）"
           for number, line in enumerate(preamble.splitlines(), start=1)
           if HISTORY_FIELD.fullmatch(line)]
    if not headings:
        if bad:
            return [], bad
        raise ToolBroken(f"{label} 讀不到摘要節（應為 ## <檔名>.md 或 ## {EXCERPT_PREFIX}<檔名>.md）")
    papers: list[tuple[str, dict[str, str]]] = []
    for index, heading in enumerate(headings):
        raw_title = heading.group(1)
        title = raw_title[1:] if raw_title.startswith(" ") else raw_title
        excerpt = title.startswith(EXCERPT_PREFIX)
        name = title.removeprefix(EXCERPT_PREFIX) if excerpt else title
        if (not heading.group(0).startswith("## ") or title.startswith("舊段落:")
                or not re.fullmatch(r"[^/\\\s]+\.md", name)):
            number = text.count("\n", 0, heading.start()) + 1
            bad.append(
                f"{label}:{number} 二級標題 {title!r} 寫壞："
                f"只准 ## <檔名>.md 或 ## {EXCERPT_PREFIX}<檔名>.md（不帶斜線、前後空白，副檔名小寫）"
            )
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[heading.end():end]
        section_label = f"{label} 節 {title}"
        bad += _history_source_problems(section_label, name, body)
        if excerpt:
            if name not in live_names:
                bad.append(f"{section_label} 的舊段落指到不存在的活紙 {name!r}——必須真的住在活的決策紙目錄")
        else:
            papers.append((name, _history_front(body, section_label)))
    return papers, bad


def targets(scan_root: Path, files: list[Path]) -> list[Path]:
    """這支檢查真的會讀／會判的檔：活的與封存的決策紙那兩層的 md ＋ 所有規矩卡。"""
    settings = _card_settings(scan_root, files)
    live = markdown_papers(scan_root, files, setting_text(settings, "decisions_prefix"))
    archived = markdown_papers(scan_root, files, setting_text(settings, "archive_prefix"))
    return sorted({*live, *archived, *_card_files(scan_root, files)})


def _home_problems(label: str, front: dict[str, str], home: str, settings: dict[str, object]) -> list[str]:
    """第 8 條：死的不准留在活的目錄，活的不准躺在封存區。

    標了已被取代的紙必須住 ``archive_prefix``；``archive_prefix`` 裡只准有已被取代的紙。
    開新紙取代舊紙的那支合併請求就得把舊紙搬走——搬不搬不靠人記得，這裡咬。
    """
    live = setting_text(settings, "decisions_prefix")
    archive = setting_text(settings, "archive_prefix")
    superseded = setting_text(settings, "status_superseded")
    status = front.get(FIELD_STATUS, "").strip()
    if home == live and status == superseded:
        return [
            f"{label} 標了 status={superseded!r} 卻還住在活的目錄——被取代的紙要搬到 {archive}，"
            "活的目錄只放還在生效或待拍的決定；上限數的是活的，死的留著就是佔名額又混視線"
        ]
    if home == archive and status != superseded:
        return [
            f"{label} 的 status={status!r}，不是 {superseded!r}——封存區只收已被取代的紙，"
            "還在生效或待拍的決定躺在封存區，讀的人會以為它不算數"
        ]
    return []


def _field_problems(name: str, front: dict[str, str] | None, settings: dict[str, object]) -> list[str]:
    """第 1 條：frontmatter 必填欄位。整份沒有那個區塊也算這一條。"""
    if front is None:
        return [
            f"{name} 沒有 frontmatter 區塊（開頭那一段 {FRONTMATTER_FENCE} 夾起來的鍵值）"
            f"——必填的 {setting_strings(settings, 'required_fields')} 一格都讀不到"
        ]
    bad: list[str] = []
    may_be_empty = setting_strings(settings, "may_be_empty")
    for field in setting_strings(settings, "required_fields"):
        if field not in front:
            bad.append(f"{name} 的 frontmatter 缺 {field} 那一格（必填欄位登記在卡上）")
        elif not front[field].strip() and field not in may_be_empty:
            bad.append(
                f"{name} 的 frontmatter 裡 {field} 是空的——只有 {may_be_empty} 准留空"
                "（那兩格空的意思是「沒有取代關係」）"
            )
    return bad


def _section_problems(name: str, text: str, settings: dict[str, object]) -> list[str]:
    """第 2 條：正文段落。標題正規化後逐字相等，不認前綴。"""
    found = _sections(text)
    missing = [s for s in setting_strings(settings, "required_sections") if s not in found]
    if not missing:
        return []
    return [
        f"{name} 的正文缺段落 {missing}（標題寫成 `{SECTION_MARK} X`，正規化後要逐字相等）"
        f"——實際有的是 {sorted(found)}"
    ]


def _status_problems(name: str, front: dict[str, str], settings: dict[str, object]) -> list[str]:
    """第 3、4 條：status 只認三個值；標了已被取代就要說被誰取代。"""
    bad: list[str] = []
    values = setting_strings(settings, "status_values")
    status = front.get(FIELD_STATUS, "").strip()
    if status and status not in values:
        bad.append(
            f"{name} 的 status={status!r} 不在卡上登記的 {values} 裡"
            "——自創或打錯字的狀態等於沒有狀態，「同題只准一份生效」那一關會漏掉它"
        )
    if status == setting_text(settings, "status_superseded") and not front.get(FIELD_SUPERSEDED_BY, "").strip():
        bad.append(
            f"{name} 標了 status={status!r} 卻沒填 {FIELD_SUPERSEDED_BY}"
            "——讀的人只知道「這份不算了」，找不到現在算數的是哪一份"
        )
    return bad


def _supersedes_names(front: dict[str, str]) -> list[str]:
    """``supersedes`` 那一格拆成檔名清單：一張新紙可以取代好幾張舊紙，同一行用逗號隔開。

    空的那一格回空清單。拆出來的空項（多打一個逗號）原樣留著，交給第 5 條去紅。
    """
    raw = front.get(FIELD_SUPERSEDES, "").strip()
    if not raw:
        return []
    return [part.strip().strip("\"'").strip() for part in raw.split(NAME_SEPARATOR)]


def _missing_paper(name: str, field: str, target: str) -> str:
    return (
        f"{name} 的 {field} 裡的 {target!r} 指到的決策紙不在——活的那一層與封存區都沒有這個檔名"
        "（值寫成檔名，不帶目錄；活的與封存的紙同用一個檔名空間）"
    )


def _link_problems(name: str, front: dict[str, str], fronts: dict[str, dict[str, str]]) -> list[str]:
    """第 5 條：取代關係雙向對稱，而且指到的檔要真的在。

    ``supersedes`` 是清單（一張取代多張），``superseded_by`` 只准一個檔名（一張舊紙只被一張接手）。
    """
    bad: list[str] = []
    targets_ = _supersedes_names(front)
    if any(not t for t in targets_):
        bad.append(
            f"{name} 的 {FIELD_SUPERSEDES} 拆出空的一項（多打了一個 {NAME_SEPARATOR!r}）"
            "——清單裡每一項都要是一個檔名"
        )
    repeated = sorted({t for t in targets_ if t and targets_.count(t) > 1})
    if repeated:
        bad.append(f"{name} 的 {FIELD_SUPERSEDES} 裡 {repeated} 寫了不只一次——同一張舊紙只列一次")
    for target in dict.fromkeys(t for t in targets_ if t):
        if target not in fronts:
            bad.append(_missing_paper(name, FIELD_SUPERSEDES, target))
            continue
        pointed = fronts[target].get(FIELD_SUPERSEDED_BY, "").strip()
        if pointed != name:
            bad.append(
                f"{name} 的 {FIELD_SUPERSEDES} 列了 {target!r}，但 {target} 的 {FIELD_SUPERSEDED_BY} 是 {pointed!r}，沒指回來"
                "——取代關係要雙向都標，單向的鏈看得出有人重決過，看不出現在算數的是哪一份"
            )
    return bad


def _taken_over_problems(name: str, front: dict[str, str], fronts: dict[str, dict[str, str]], settings: dict[str, object]) -> list[str]:
    """第 5 條的後半：生效的新紙列到的每一張舊紙都必須標已被取代（住處再由第 8 條咬）。

    不然「新紙生效、舊紙還掛著待拍」三條都不咬：第 4 條只看已標的、第 7 條只數生效的、第 8 條照狀態判住處。
    接手的紙還沒生效時不咬——舊的仍算數（卡面刻意沒管的第 8 點）。
    """
    if front.get(FIELD_STATUS, "").strip() != setting_text(settings, "status_accepted"):
        return []
    superseded = setting_text(settings, "status_superseded")
    bad: list[str] = []
    for target in dict.fromkeys(t for t in _supersedes_names(front) if t in fronts):
        status = fronts[target].get(FIELD_STATUS, "").strip()
        if status != superseded:
            bad.append(
                f"{name} 已經生效、{FIELD_SUPERSEDES} 列了 {target!r}，但 {target} 的 status 是 {status!r}，不是 {superseded!r}"
                "——新紙生效的那一刻舊紙就不算數了，要標已被取代並搬去封存區"
            )
    return bad


def _successor_problems(name: str, front: dict[str, str], fronts: dict[str, dict[str, str]]) -> list[str]:
    """第 5 條反方向：被誰取代那一格指到的紙要在，而且要把這一張列在它的清單裡。"""
    bad: list[str] = []
    successor = front.get(FIELD_SUPERSEDED_BY, "").strip()
    if successor:
        if successor not in fronts:
            bad.append(_missing_paper(name, FIELD_SUPERSEDED_BY, successor))
        elif name not in _supersedes_names(fronts[successor]):
            bad.append(
                f"{name} 的 {FIELD_SUPERSEDED_BY}={successor!r}，但 {successor} 的 {FIELD_SUPERSEDES} 是 "
                f"{_supersedes_names(fronts[successor])}，沒把這一張列進去"
                "——取代關係要雙向都標，單向的鏈看得出有人重決過，看不出現在算數的是哪一份"
            )
    return bad


def _date_problems(name: str, front: dict[str, str]) -> list[str]:
    """第 3 條旁邊那一格：改檔日不准早於建檔日。刻意不比 git 的提交日。"""
    bad: list[str] = []
    parsed: dict[str, date] = {}
    for field in (FIELD_CREATED, FIELD_MODIFIED):
        raw = front.get(field, "").strip()
        if not raw:
            continue
        try:
            parsed[field] = date.fromisoformat(raw)
        except ValueError:
            bad.append(f"{name} 的 {field}={raw!r} 看不懂——日期寫成四位數年-兩位數月-兩位數日")
    if FIELD_CREATED in parsed and FIELD_MODIFIED in parsed and parsed[FIELD_MODIFIED] < parsed[FIELD_CREATED]:
        bad.append(
            f"{name} 的 {FIELD_MODIFIED}（{front[FIELD_MODIFIED]}）早於 "
            f"{FIELD_CREATED}（{front[FIELD_CREATED]}）"
            "——改的那天不可能早於建的那天，這兩格之後要拿來排哪份新哪份舊"
        )
    return bad


def _edges(fronts: dict[str, dict[str, str]]) -> list[tuple[str, str]]:
    """取代關係連成的邊（兩個欄位都算一條邊，指到不存在的檔不算）。"""
    out: list[tuple[str, str]] = []
    for name, front in fronts.items():
        for target in (*_supersedes_names(front), front.get(FIELD_SUPERSEDED_BY, "").strip()):
            if target in fronts:
                out.append((name, target))
    return out


def _cycle_problems(fronts: dict[str, dict[str, str]]) -> list[str]:
    """第 6 條：沿 superseded_by 一路走不准繞回走過的檔。"""
    seen: set[frozenset[str]] = set()
    bad: list[str] = []
    for start in sorted(fronts):
        walked: list[str] = []
        node = start
        while node in fronts and node not in walked:
            walked.append(node)
            node = fronts[node].get(FIELD_SUPERSEDED_BY, "").strip()
        if node not in walked:
            continue
        ring = walked[walked.index(node):]
        key = frozenset(ring)
        if key in seen:
            continue
        seen.add(key)
        bad.append(
            f"取代鏈成環：{' → '.join([*ring, node])}"
            f"——沿 {FIELD_SUPERSEDED_BY} 走永遠走不到鏈尾，「現在算數的是哪一份」問不出答案"
        )
    return bad


def _components(fronts: dict[str, dict[str, str]]) -> list[list[str]]:
    """把取代關係連在一起的檔分成一群一群（一群就是機器判得出來的「同一題」）。"""
    group: dict[str, str] = {name: name for name in fronts}

    def root(name: str) -> str:
        while group[name] != name:
            group[name] = group[group[name]]
            name = group[name]
        return name

    for left, right in _edges(fronts):
        group[root(left)] = root(right)
    buckets: dict[str, list[str]] = {}
    for name in sorted(fronts):
        buckets.setdefault(root(name), []).append(name)
    return [buckets[key] for key in sorted(buckets)]


def _one_in_force_problems(fronts: dict[str, dict[str, str]], settings: dict[str, object]) -> list[str]:
    """第 7 條：同一題（同一條取代鏈上的檔）只准一份 accepted。"""
    accepted = setting_text(settings, "status_accepted")
    bad: list[str] = []
    for group in _components(fronts):
        live = [n for n in group if fronts[n].get(FIELD_STATUS, "").strip() == accepted]
        if len(live) > 1:
            bad.append(
                f"同一題有 {len(live)} 份還在生效（status={accepted!r}）：{live}"
                f"——這一群檔靠取代關係連在一起（{group}），機器判得出來是同一題；"
                "同題有兩份以上還在生效，之後引哪一份都說得通，那就是 v2 決策索引三條並列的下場"
            )
    return bad


_PaperRecord = tuple[str, dict[str, str] | None, str, str]


def _read_papers(
    live_papers: list[Path], archived_papers: list[Path], settings: dict[str, object],
) -> tuple[list[_PaperRecord], list[str], int]:
    """讀獨立紙與摘要容器，回傳真正入鏈的紙、讀到的違規與摘要檔數。"""
    prefix = setting_text(settings, "decisions_prefix")
    archive = setting_text(settings, "archive_prefix")
    bad: list[str] = []
    records: list[_PaperRecord] = []
    live_names = {path.name for path in live_papers}
    history_count = 0
    for home, group in ((prefix, live_papers), (archive, archived_papers)):
        for path in group:
            name = path.name
            label = f"{home}{name}"
            text = _read_text(path, label)
            front = _frontmatter(text)
            pattern = settings.get(HISTORY_GLOB_KEY)
            if home == archive and isinstance(pattern, str) and fnmatchcase(name, pattern):
                history_count += 1
                bad += _field_problems(label, front, settings)
                bad += _home_problems(label, front or {}, home, settings)
                bad += _date_problems(label, front or {})
                papers, problems = _history_papers(text, label, live_names)
                bad += problems
                records += [(n, f, home, f"{label} 節 {n}") for n, f in papers]
                continue
            bad += _section_problems(name, text, settings)
            records.append((name, front, home, label))

    return records, bad, history_count


def check(scan_root: Path, files: list[Path]) -> list[str]:
    settings = _card_settings(scan_root, files)
    prefix = setting_text(settings, "decisions_prefix")
    archive = setting_text(settings, "archive_prefix")
    live_papers = markdown_papers(scan_root, files, prefix)
    if not live_papers:
        raise ToolBroken(
            f"{scan_root}/{prefix} 底下一份決策紙都沒有——這一跑沒有量到任何對象，"
            "「格式都對」這句話不算數"
        )
    archived_papers = markdown_papers(scan_root, files, archive)

    records, bad, history_count = _read_papers(live_papers, archived_papers, settings)
    fronts: dict[str, dict[str, str]] = {}
    homes: dict[str, str] = {}
    locations: dict[str, str] = {}

    # 容器占用檔名，但不放進 fronts，避免它變成取代鏈的目標。
    pattern = settings.get(HISTORY_GLOB_KEY)
    for home, group in ((prefix, live_papers), (archive, archived_papers)):
        for path in group:
            label = f"{home}{path.name}"
            if path.name in locations:
                if home == archive and isinstance(pattern, str) and fnmatchcase(path.name, pattern):
                    bad.append(f"{path.name} 同名：同時住在 {locations[path.name]} 與 {label}——容器也共用檔名空間")
            else:
                locations[path.name] = label

    for name, front, home, label in records:
        bad += _field_problems(label, front, settings)
        if NAME_SEPARATOR in name:
            bad.append(
                f"{label} 的檔名裡有 {NAME_SEPARATOR!r}——那是取代清單的分隔字元，"
                "這個檔名寫進清單會被拆成兩項，決策紙的檔名不准含它"
            )
        if name in homes or (name in locations and locations[name] != label):
            bad.append(
                f"{name} 同名：同時住在 {locations[name]} 與 {label}——活紙、封存紙與摘要節同用一個檔名空間"
            )
            continue
        fronts[name] = front if front is not None else {}
        homes[name] = home
        locations[name] = label

    for name, front in fronts.items():
        bad += _status_problems(name, front, settings)
        bad += _home_problems(locations[name], front, homes[name], settings)
        bad += _link_problems(name, front, fronts)
        bad += _successor_problems(name, front, fronts)
        bad += _taken_over_problems(name, front, fronts, settings)
        bad += _date_problems(name, front)
    bad += _cycle_problems(fronts)
    bad += _one_in_force_problems(fronts, settings)

    note(
        f"決策紙 活 {len(live_papers)} 份（{prefix}）、封存 {len(archived_papers)} 份（{archive}），"
        f"其中歷史摘要 {history_count} 檔，紙與摘要節共 {len(fronts)} 份，"
        f"取代鏈連成 {len(_components(fronts))} 群"
    )
    return bad


if __name__ == "__main__":
    sys.exit(
        run(
            check,
            description="決策紙一題一檔：格式齊、取代關係雙向、鏈不成環、同題只一份生效、死的不留在活目錄",
            targets=targets,
        )
    )
