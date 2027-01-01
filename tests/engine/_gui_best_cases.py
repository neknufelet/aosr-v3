"""目前最佳圖的搜尋樣本：只有控制組結果，全部寫在考卷暫存目錄。"""
import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Literal

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.app import STATIC
from aosr.reporting.evaluation import reevaluate
from aosr.reporting.result import ResultOrigin, SchemeResult, save_result
from aosr.reporting.scheme_cli import _origin as _origin
from aosr.runtime import child_process_env
from aosr.search import ledger
from aosr.search.refine import RefineLedger, RefineRow
from aosr.search.refine_run import header_for
from aosr.search.run import RefineStatus, SearchStatus
from aosr.search.store import SearchStore, candidate_name, refine_result_name
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._directivity import DIRECTIVITY
from tests.engine._search_run_cases import make_store
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def best_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def search_origin(search_id: str, candidate: int | Literal["baseline"]) -> ResultOrigin:
    """這場搜尋算出來的那一份的出處：原方案是 search_baseline，編號是 search_candidate。

    審查 4a 05：出處是一般執行（run）的檔不是這場搜尋的候選，目前最佳不畫；樣本存檔要帶正確的搜尋出處。
    種類怎麼分不自己刻，交給產品寫結果時用的那一支（scheme_cli._origin，搜尋端就是這樣帶的）。
    """
    number = None if candidate == "baseline" else int(candidate)
    return _origin(argparse.Namespace(search_id=search_id, trial_number=number, placement_shift=None))


def best_store(tmp_path: Path, result: SchemeResult, refined: int | Literal["baseline"] | None = None) -> SearchStore:
    store, _ = make_store(tmp_path)
    book = ledger.create_for(store)
    params = {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0}
    book.append(ledger.LedgerRow(batch_index=0, trial_number=0,
                               unit_params_hex={key: (0.5).hex() for key in params}, params_m=params,
                               outcome="scored", score=0.5, reason=None, violation_m=None,
                               seconds=1.0, result_file=candidate_name(0)))
    save_result(result.model_copy(update={"origin": search_origin(store.search_id, 0)}), store.candidate_path(0))
    refine = RefineStatus()
    if refined is not None:
        trial = None if refined == "baseline" else int(refined)
        store.ensure_refine_dir()
        save_result(result.model_copy(update={"origin": search_origin(store.search_id, refined)}),
                    store.refine_result_path(trial))
        RefineLedger.create(store.refine_ledger_path, header_for(store)).append(
            RefineRow(round=1, trial_number=trial, result_file=refine_result_name(trial),
                      outcome="scored", total_cost=0.25, seconds=1.0))
        refine = RefineStatus(state="running", best=refined, best_total_cost=0.25)
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=0,
                                             best_score=0.5, refine=refine).model_dump_json())
    return store


def reevaluated(result: SchemeResult, *, mismatch_db: float = 0.0, missing_reverberation: tuple[float, ...] = (),
                missing_flutter: tuple[int, ...] | None = (), third_octave_t20_s: float = 10.0,
                reflections_usable: bool = True) -> SchemeResult:
    """#1843 樣本：改報表裡的量、走產品的 reevaluate 重評（不直接改淘汰狀態或摘要的字）。

    沒給參數是乾淨方案：兩聲道一樣大、頻響平、各帶殘響 0.45 秒、顫動每帶可測又遠低於房間 T20。
    ``mismatch_db``：右聲道大幾 dB；``missing_*``：那幾帶的 T20 量不到（顫動給 None 是每一帶）；``third_octave_t20_s`` 給很小就有顫動警報；``reflections_usable`` 給 False 是存下的反射篩查跟報表對不起來，那一類整類不可估、沒有內容。
    """
    pairs = []
    for pair in result.pairs:
        assert pair.report.points is not None and pair.third_octave_decay is not None
        energy = 10.0 ** (mismatch_db / 10.0) if pair.role == "right" else 1.0
        points = tuple(point.model_copy(update={"total_energy": energy}) for point in pair.report.points)
        bands = tuple(band.model_copy(update={"t20_s": None, "t20_unavailable_reason": "insufficient_decay_range"}
                                      if band.center_frequency_hz in missing_reverberation else
                                      {"t20_s": 0.45, "t20_unavailable_reason": None}) for band in pair.report.bands)
        rows = tuple(row.model_copy(update={"t20_s": None, "t20_unavailable_reason": "衰減深度不足",
                                            "t20_unavailable_cause": "octave_band"}
                                    if missing_flutter is None or row.band.nominal_center_hz in missing_flutter else
                                    {"t20_s": third_octave_t20_s, "t20_unavailable_reason": None,
                                     "t20_unavailable_cause": None}) for row in pair.third_octave_decay.rows)
        pairs.append(pair.model_copy(update={
            "report": pair.report.model_copy(update={"points": points, "bands": bands}),
            "third_octave_decay": pair.third_octave_decay.model_copy(update={"rows": rows}),
            "screen": pair.screen if reflections_usable else pair.screen.model_copy(update={"scene_fingerprint": "0" * 64})}))
    changed = result.model_copy(update={"pairs": tuple(pairs)})
    return changed.model_copy(update={"candidate": reevaluate(
        changed, quality_targets_path=config_path("quality_targets.toml"),
        capabilities=load_capabilities(config_path("capabilities.toml")), directivity=DIRECTIVITY)})


def renamed(result: SchemeResult, scheme_id: str) -> SchemeResult:
    """同一份結果換一個代號：方案、候選與每一類評估記的都要一起換，不然讀回核對會擋。"""
    return SchemeResult.model_validate_json(result.model_dump_json().replace(f'"{result.scheme.scheme_id}"', f'"{scheme_id}"'))


# 不開瀏覽器跑頁面程式裡的一段：照順序載入幾支，最後一支收尾前（沒有包一層的就接在檔尾）插一句回傳值。頁面元素是什麼都接的假貨，只記得住寫進去的字。
_PAGE = r"""
const fs = require("node:fs"), vm = require("node:vm");
const fake = () => {
  const own = {textContent: "", dataset: {}};
  return new Proxy(function () {}, {
    get: (_, key) => key in own ? own[key] : key === Symbol.iterator ? function* () {} : key === Symbol.toPrimitive ? () => "" : fake(),
    set: (_, key, value) => { own[key] = value; return true; },
    apply: () => fake(),
  });
};
const boxes = {};
globalThis.document = {getElementById: (id) => boxes[id] ??= fake(), createElement: fake, createElementNS: fake,
  querySelector: fake, querySelectorAll: () => [], documentElement: fake(), body: fake()};
globalThis.window = {addEventListener() {}};
globalThis.location = {pathname: "/results/given"};
globalThis.getComputedStyle = fake;
globalThis.requestAnimationFrame = () => 0;
globalThis.given = JSON.parse(fs.readFileSync(0, "utf8"));
const files = process.argv.slice(2), last = files.pop();
for (const file of files) vm.runInThisContext(fs.readFileSync(file, "utf8"));
const source = fs.readFileSync(last, "utf8"), wrapped = source.trimEnd().endsWith("})();");
vm.runInThisContext(`${wrapped ? source.trimEnd().slice(0, -5) : source}\nglobalThis.answer = (() => { ${process.argv[1]} })();\n${wrapped ? "})();" : ""}`);
process.stdout.write(JSON.stringify(globalThis.answer));
"""


# 要看頁面程式排出來的東西（誰裝在誰裡面、寫什麼字）時用的小頁面：真的節點樹，認得「標籤#代號.類別[屬性=值]」與空白分開的祖孫選法。
# 沒有排版、沒有事件傳遞；計時器不跑、對外的請求一律當作還沒回。
_TREE = r"""
class Node {
  constructor(tag) { Object.assign(this, {tagName: String(tag).toUpperCase(), childNodes: [], parentNode: null, attrs: {}, dataset: {}, style: {}, listeners: {}}); }
  get id() { return this.attrs.id ?? ""; } set id(v) { this.attrs.id = v; }
  get className() { return this.attrs.class ?? ""; } set className(v) { this.attrs.class = v; }
  get href() { return this.attrs.href ?? ""; } set href(v) { this.attrs.href = String(v); }
  get classList() {
    const all = () => this.className.split(/\s+/).filter(Boolean), put = list => { this.className = list.join(" "); };
    return {contains: n => all().includes(n), add: (...n) => put([...new Set([...all(), ...n])]), remove: (...n) => put(all().filter(x => !n.includes(x))),
      toggle: (n, on = !all().includes(n)) => { put(on ? [...new Set([...all(), n])] : all().filter(x => x !== n)); return on; }};
  }
  setAttribute(k, v) { if (k.startsWith("data-")) this.dataset[k.slice(5).replace(/-(.)/g, (_, c) => c.toUpperCase())] = String(v); else this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; } removeAttribute(k) { delete this.attrs[k]; } hasAttribute(k) { return k in this.attrs; }
  get content() { const inside = new Node("fragment"); inside.append(new Node("div")); return inside; }  // 範本裡面：只有一個空的外框
  cloneNode() { const copy = new Node(this.tagName); Object.assign(copy.attrs, this.attrs); Object.assign(copy.dataset, this.dataset); return copy; }
  get children() { return this.childNodes.filter(n => n instanceof Node); }
  get firstChild() { return this.childNodes[0] ?? null; } get firstElementChild() { return this.children[0] ?? null; } get lastElementChild() { return this.children.at(-1) ?? null; }
  get nextElementSibling() { const all = this.parentNode?.children ?? []; return all[all.indexOf(this) + 1] ?? null; }
  get previousElementSibling() { const all = this.parentNode?.children ?? []; return all[all.indexOf(this) - 1] ?? null; }
  get textContent() { return this.childNodes.map(n => n instanceof Node ? n.textContent : n.data).join(""); }
  set textContent(v) { this.replaceChildren(...(v === "" ? [] : [String(v)])); }
  put(at, nodes) { for (const n of nodes) { const one = typeof n === "object" && n ? n : {data: String(n)}; one.remove?.(); one.parentNode = this; this.childNodes.splice(at, 0, one); at = this.childNodes.indexOf(one) + 1; } }
  append(...n) { this.put(this.childNodes.length, n); } prepend(...n) { this.put(0, n); } appendChild(n) { this.append(n); return n; }
  replaceChildren(...n) { for (const old of this.childNodes) old.parentNode = null; this.childNodes = []; this.append(...n); }
  after(...n) { this.parentNode.put(this.parentNode.childNodes.indexOf(this) + 1, n); } before(...n) { this.parentNode.put(this.parentNode.childNodes.indexOf(this), n); }
  insertBefore(n, ref) { if (ref) ref.before(n); else this.append(n); return n; }
  remove() { const p = this.parentNode; if (p) { p.childNodes.splice(p.childNodes.indexOf(this), 1); this.parentNode = null; } }
  addEventListener(name, work) { (this.listeners[name] ??= []).push(work); } focus() {} scrollIntoView() {} click() { this.onclick?.({target: this, currentTarget: this}); }
  matches(one) {
    const [, tag, rest] = one.match(/^([\w-]*)(.*)$/);
    return (!tag || this.tagName === tag.toUpperCase()) && [...rest.matchAll(/#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="?([^\]"]*)"?)?\]/g)].every(([, id, name, key, value]) => {
      if (id) return this.id === id; if (name) return this.classList.contains(name);
      const has = key.startsWith("data-") ? this.dataset[key.slice(5).replace(/-(.)/g, (_, c) => c.toUpperCase())] : this.attrs[key];
      return has !== undefined && (value === undefined || String(has) === value); });
  }
  closest(one) { for (let n = this; n; n = n.parentNode) if (n.matches(one)) return n; return null; }
  contains(other) { for (let n = other; n; n = n.parentNode) if (n === this) return true; return false; }
  querySelectorAll(list) {
    const all = [], walk = n => { for (const c of n.children) { all.push(c); walk(c); } }; walk(this);
    return all.filter(n => list.split(",").some(text => { const chain = text.trim().split(/\s+/); if (!n.matches(chain.pop())) return false;
      let at = n.parentNode; while (chain.length) { while (at && !at.matches(chain.at(-1))) at = at.parentNode; if (!at) return false; chain.pop(); at = at.parentNode; } return true; }));
  }
  querySelector(list) { return this.querySelectorAll(list)[0] ?? null; }
}
const root = new Node("html"), head = new Node("head"), body = new Node("body"), stored = () => { const kept = {}; return {getItem: k => kept[k] ?? null, setItem: (k, v) => { kept[k] = String(v); }}; };
root.append(head, body);
globalThis.window = globalThis;
globalThis.document = {head, body, documentElement: root, title: "", readyState: "loading", activeElement: null, addEventListener() {},
  createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag), createTextNode: data => ({data: String(data)}),
  getElementById: id => root.querySelector(`#${id}`), querySelector: list => root.querySelector(list), querySelectorAll: list => root.querySelectorAll(list)};
Object.assign(globalThis, {addEventListener() {}, getComputedStyle: () => ({getPropertyValue: () => ""}), localStorage: stored(), sessionStorage: stored(), setInterval: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}), history: {state: null, pushState() {}, replaceState() {}}, MutationObserver: class { observe() {} }});
globalThis.location = new URL(process.env.AOSR_TEST_PAGE);
for (const [, tag, id] of process.env.AOSR_TEST_IDS.matchAll(/(\S+)#(\S+)/g)) { const one = new Node(tag); one.id = id; body.append(one); }
"""


def run_in_page(scripts: tuple[str, ...], body: str, given: object, *, page: str | None = None, html: str = "") -> object:
    """在最後一支頁面程式裡面跑 ``body``（要 return），``given`` 是傳進去的資料。給了 ``page``（網址路徑）就換成真的節點樹；
    ``html`` 是那一頁的檔名，裡面有代號的元素先平鋪在樹上（只有標籤與代號，不含巢狀與字）。"""
    source = _PAGE if page is None else re.sub(r"(?s)const fake = .*?globalThis\.getComputedStyle = fake;\n", lambda _: _TREE, _PAGE)
    ids = " ".join(f"{tag}#{name}" for tag, name in re.findall(r'<(\w+)[^>]*\sid="([^"]+)"', (STATIC / html).read_text(encoding="utf-8"))) if html else ""
    done = subprocess.run(["node", "-e", source, body, *(str(STATIC / name) for name in scripts)], input=json.dumps(given),
                          env=forward_cpu_pins(child_process_env()) | {
                              "AOSR_TEST_PAGE": f"http://localhost{page or '/'}", "AOSR_TEST_IDS": ids}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    answer: object = json.loads(done.stdout)
    return answer
