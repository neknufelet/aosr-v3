"""目前最佳圖的搜尋樣本：只有控制組結果，全部寫在考卷暫存目錄。"""
import argparse
import json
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


def run_in_page(scripts: tuple[str, ...], body: str, given: object) -> object:
    """在最後一支頁面程式裡面跑 ``body``（要 return），``given`` 是傳進去的資料。"""
    done = subprocess.run(["node", "-e", _PAGE, body, *(str(STATIC / name) for name in scripts)], input=json.dumps(given),
                          env=forward_cpu_pins(child_process_env()), capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    answer: object = json.loads(done.stdout)
    return answer
