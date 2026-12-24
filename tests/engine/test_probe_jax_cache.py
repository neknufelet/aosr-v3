"""驗證冷探針共用暫存 JAX 編譯快取工具（#2036）：路徑隔離、多行程併發寫入、逐位一致與不吃過期鍵。"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from aosr import runtime
from governance.status.slow_tests import discover_slow_files
from tests.engine import _probe_jax_cache
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._probe_jax_cache import CACHE_DIR_NAME, probe_jax_cache_dir

pytest_plugins = ("pytester",)
REPO_ROOT = Path(__file__).resolve().parents[2]

CACHE_VARS = {runtime.COMPILATION_CACHE_DIR_VAR, runtime.PERSISTENT_CACHE_MIN_COMPILE_TIME_VAR,
              runtime.PERSISTENT_CACHE_MIN_ENTRY_SIZE_VAR}
# 不匯入 slow_jax_cache 的慢考卷，各一句為什麼；新的一支不在這裡、也沒匯入就紅。
OWN_CACHE = {
    "tests/engine/slow_fresnel_edge_boundaries.py": "整套在考卷行程裡算，不開子行程",
    "tests/engine/slow_gui_gradient_jobs.py": "照產品走網頁的預設快取，conftest.py 已把它指到本輪暫存",
    "tests/engine/slow_six_category_search.py": "只讀 test_six_category_gpu.py 的 measured 夾具，那裡已經接好",
}

CONCURRENT_PROBE = """
import json
import logging
import sys

import jax
import jax.numpy as jnp

logging.basicConfig(level=logging.DEBUG)
logging.getLogger("jax._src.compiler").setLevel(logging.DEBUG)

factor = float(sys.argv[1])

@jax.jit
def kernel(x):
    return jnp.sum(jnp.sin(x * factor) + jnp.cos(x * x))

xs = jnp.linspace(0.25, 4.75, 128, dtype=jnp.float64)
val = kernel(xs).block_until_ready()
assert val.dtype == jnp.float64
print(json.dumps({"hex": float(val).hex(), "value": float(val)}))
"""


def test_probe_cache_dir_follows_xdist_root_and_stays_isolated(
    tmp_path_factory: pytest.TempPathFactory, worker_id: str,
) -> None:
    cache_dir = probe_jax_cache_dir(tmp_path_factory, worker_id)
    expected_base = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    assert cache_dir == expected_base / CACHE_DIR_NAME
    assert cache_dir.is_dir()
    assert cache_dir.is_relative_to(expected_base)
    assert not cache_dir.is_relative_to(REPO_ROOT)
    # 傳入子行程的快取環境三格指向這個暫存目錄，不依賴真實家目錄設定。
    child_env = forward_cpu_pins(runtime.child_process_env(threads=1, jax_cache_dir=cache_dir))
    assert Path(child_env[runtime.COMPILATION_CACHE_DIR_VAR]) == cache_dir
    # 不碰 conftest.py 的 isolated_jax_cache：預設快取目錄仍留在工人暫存目錄下（test_gui_repairs.py 的契約）。
    assert runtime.default_jax_cache_dir().is_relative_to(tmp_path_factory.getbasetemp())


def test_probe_cache_dir_handles_concurrent_xdist_worker_layout(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    master_base = tmp_path / "run-master"
    worker_base = tmp_path / "run-xdist" / "gw0"
    worker_base.mkdir(parents=True)
    monkeypatch.setattr(tmp_path_factory, "getbasetemp", lambda: master_base)
    master_dir = probe_jax_cache_dir(tmp_path_factory, "master")
    monkeypatch.setattr(tmp_path_factory, "getbasetemp", lambda: worker_base)
    worker_dir = probe_jax_cache_dir(tmp_path_factory, "gw0")
    assert master_dir == master_base / CACHE_DIR_NAME
    assert worker_dir == worker_base.parent / CACHE_DIR_NAME
    assert master_dir.is_dir() and worker_dir.is_dir()


# 下面每一支小考卷都用這個夾具，把三個共用小工具當下組出來的環境原樣記下來；不開子行程、不編譯。
SEEN_CONFTEST = """
import json
import pytest
from tests.engine import slow_material_gradient_library_cli, test_material_gradient_cli
from tests.engine._gradient_probe_env import endpoint_probe_env

@pytest.fixture
def seen(request, worker_id):
    folder = request.config.rootpath / "seen" / worker_id
    folder.mkdir(parents=True, exist_ok=True)
    helpers = (test_material_gradient_cli._env, slow_material_gradient_library_cli._web_env, endpoint_probe_env)
    (folder / f"{request.path.stem}.json").write_text(json.dumps([helper(folder) for helper in helpers]))
"""
PLAIN_IMPORT = "from tests.engine._probe_jax_cache import slow_jax_cache"
CLOSED_EXAM = "def test_it(seen): pass"
# 照檔名順序跑：沒匯入 → 匯入 → 沒匯入 → 匯入但考卷丟例外 → 沒匯入 → 匯入但夾具丟例外 → 沒匯入。
MIXED_EXAMS = {
    "test_a_closed": CLOSED_EXAM,
    "test_b_opened": f"{PLAIN_IMPORT} as slow_jax_cache\n{CLOSED_EXAM}",
    "test_c_closed": CLOSED_EXAM,
    "test_d_opened_raises": f"{PLAIN_IMPORT}\ndef test_it(seen): raise RuntimeError('故意')",
    "test_e_closed": CLOSED_EXAM,
    "test_f_opened_setup_raises": f"{PLAIN_IMPORT} as cache\nimport pytest\n@pytest.fixture\n"
                                  "def broken(): raise RuntimeError('故意')\ndef test_it(seen, broken): pass",
    "test_g_closed": CLOSED_EXAM,
}


@pytest.mark.parametrize("workers", [0, 2])
def test_slow_exam_helpers_carry_the_run_cache_only_while_opened(pytester: pytest.Pytester, workers: int) -> None:
    """真的用 pytest 混著跑：匯入夾具的那支才帶同輪共用目錄，其餘環境一格不變；跑完或丟例外都關回去（#2151）。

    單行程那一跑跟這支考卷同一個行程，夾具被停用（``autouse`` 拿掉、沒寫進開關）在這裡就會紅。
    兩個工人那一跑每人各跑整套，要指到同一個目錄。"""
    pytester.makeini("[pytest]")
    pytester.makeconftest(SEEN_CONFTEST)
    pytester.makepyfile(**MIXED_EXAMS)
    pytester.syspathinsert(REPO_ROOT)
    base = pytester.path / "base"
    ran = pytester.runpytest_inprocess("-n", str(workers), "--dist", "each" if workers else "no", "--basetemp", str(base))
    times = max(workers, 1)
    ran.assert_outcomes(passed=5 * times, failed=times, errors=times)
    for worker in [f"gw{number}" for number in range(workers)] or ["master"]:
        seen = {name: json.loads((pytester.path / "seen" / worker / f"{name}.json").read_text(encoding="utf-8")) for name in MIXED_EXAMS}
        closed = seen["test_a_closed"]
        assert len(closed) == 3 and all(not CACHE_VARS & env.keys() for env in closed)
        for name, envs in seen.items():
            opened = "opened" in name
            expected = str(base / CACHE_DIR_NAME) if opened else None
            assert [env.get(runtime.COMPILATION_CACHE_DIR_VAR) for env in envs] == [expected] * 3, name
            assert [{key: value for key, value in env.items() if key not in CACHE_VARS} for env in envs] == closed, name
            assert all((CACHE_VARS <= env.keys()) is opened for env in envs), name
    assert (base / CACHE_DIR_NAME).is_dir()


def _bound(node: ast.AST, *, inside: bool = False) -> Iterator[str]:
    """這一句在模組層綁過（或刪掉）的名字，含 ``if``／``try``／迴圈裡面的。

    函式、類別、推導式裡面的區域名字不算（``inside``）；只有推導式裡的海象賦值會留到外面。"""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            yield node.name
            return
        case ast.Lambda():
            return
        case ast.AnnAssign(value=None):  # 只寫型別，沒有綁
            return
        case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
            inside = True
        case ast.NamedExpr():
            yield node.target.id
        case ast.Name(ctx=ast.Store() | ast.Del()) if not inside:
            yield node.id
        case ast.alias():
            yield node.asname or node.name.split(".")[0]
        case ast.ExceptHandler(name=str(name)) | ast.MatchAs(name=str(name)) | ast.MatchStar(name=str(name)) \
                | ast.MatchMapping(rest=str(name)):
            yield name
    for child in ast.iter_child_nodes(node):
        yield from _bound(child, inside=inside)


def _opens_run_cache(source: str) -> bool:
    """檔頭最外層真的匯入了 ``slow_jax_cache``，而且後面沒被蓋掉；叫什麼名字都行，pytest 認的是夾具本身。

    照執行順序套，同名後面的蓋前面的。``if``／``try`` 裡的匯入不算打開、裡面的重綁算蓋掉：看不準就紅。"""
    live: set[str] = set()
    for node in ast.parse(source).body:
        if not (isinstance(node, ast.ImportFrom) and node.module == "tests.engine._probe_jax_cache" and not node.level):
            live -= set(_bound(node))
            continue
        for item in node.names:
            live.discard(item.asname or item.name)
            if item.name == "slow_jax_cache":
                live.add(item.asname or item.name)
    return bool(live)


@pytest.mark.parametrize(("source", "opens"), [
    (PLAIN_IMPORT, True), (f"{PLAIN_IMPORT} as slow_jax_cache", True), (f"{PLAIN_IMPORT} as cache", True),
    ("from tests.engine._probe_jax_cache import opened_jax_cache_dir, slow_jax_cache as slow_jax_cache", True),
    (f"# {PLAIN_IMPORT} as slow_jax_cache", False), (f'"""{PLAIN_IMPORT} as slow_jax_cache"""', False),
    (f"def late():\n    {PLAIN_IMPORT} as slow_jax_cache", False), (f"if False:\n    {PLAIN_IMPORT} as slow_jax_cache", False),
    ("from tests.engine._probe_jax_cache import opened_jax_cache_dir as slow_jax_cache", False),
    ("from tests.engine._scheme_cache import slow_jax_cache as slow_jax_cache", False),
    (f"{PLAIN_IMPORT}\nslow_jax_cache = None", False), (f"{PLAIN_IMPORT}\ndel slow_jax_cache", False),
    (f"{PLAIN_IMPORT}\ndef slow_jax_cache(): pass", False), ("import tests.engine._probe_jax_cache as slow_jax_cache", False),
    (f"{PLAIN_IMPORT} as cache, opened_jax_cache_dir as cache", False),
    ("from tests.engine._probe_jax_cache import opened_jax_cache_dir as cache, slow_jax_cache as cache", True),
    (f"{PLAIN_IMPORT} as cache\nif True:\n    def cache(): pass", False),
    (f"{PLAIN_IMPORT} as cache\nif True:\n    class cache: pass", False),
    (f"{PLAIN_IMPORT} as cache\nfor cache in range(2): pass", False), (f"{PLAIN_IMPORT} as cache\nwhile (cache := None): pass", False),
    (f"{PLAIN_IMPORT} as cache\nwith open('/dev/null') as cache: pass", False),
    (f"{PLAIN_IMPORT} as cache\ntry:\n    1 / 0\nexcept ZeroDivisionError as cache: pass", False),
    (f"{PLAIN_IMPORT} as cache\nmatch 1:\n    case cache: pass", False),
    (f"{PLAIN_IMPORT} as cache\nif True:\n    import json as cache", False),
    (f"{PLAIN_IMPORT} as cache\n[cache := item for item in range(2)]", False),
    (f"{PLAIN_IMPORT} as cache\nitems = [cache for cache in range(2)]", True),
    (f"{PLAIN_IMPORT} as cache\nitems = {{cache: 1 for cache in range(2)}}, (lambda cache: cache)", True),
    (f"{PLAIN_IMPORT} as cache\ndef other():\n    cache = None\nclass Other:\n    cache = None", True),
    (f"{PLAIN_IMPORT} as cache\ncache: object", True),
])
def test_slow_exam_import_counts_only_when_it_really_binds_the_fixture(source: str, opens: bool) -> None:
    """判斷要跟 Python 真的執行完的模組一致：還有沒有哪個名字指著那個夾具。"""
    module: dict[str, object] = {}
    if "_scheme_cache" not in source:  # 那支沒有這個名字，執行就是匯入失敗
        exec(source, module)
        assert (_probe_jax_cache.slow_jax_cache in module.values()) is opens
    assert _opens_run_cache(source) is opens


def test_every_cpu_slow_exam_opens_the_run_cache_or_says_why_not() -> None:
    """慢考卷漏匯入不會紅、只會每支子行程重編一次；所以每一支都要表態。清單跟合併前真的會跑的那一份同一個來源。"""
    slow = discover_slow_files(REPO_ROOT, timeout=60)
    opened = {path for path in slow if _opens_run_cache((REPO_ROOT / path).read_text(encoding="utf-8"))}
    assert opened and set(slow) - opened == OWN_CACHE.keys()


def _run_concurrent_probe(cache_dir: Path, factor: float) -> tuple[str, str]:
    env = forward_cpu_pins(runtime.child_process_env(threads=1, jax_cache_dir=cache_dir))
    runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    done = subprocess.run(
        [sys.executable, "-c", CONCURRENT_PROBE, repr(factor)],
        env=env, capture_output=True, text=True, timeout=120, check=True,
    )
    return done.stdout.strip(), done.stderr


def test_concurrent_cold_writes_and_warm_hits_stay_bitwise_equal(tmp_path: Path) -> None:
    cache_dir = tmp_path / CACHE_DIR_NAME
    cache_dir.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        cold_runs = list(pool.map(lambda _: _run_concurrent_probe(cache_dir, 1.5), range(4)))
    cold_hexes = [json.loads(out)["hex"] for out, _ in cold_runs]
    assert len(set(cold_hexes)) == 1
    assert list(cache_dir.glob("jit_kernel-*-cache"))

    # 暖快取再併發 4 支：必須命中且 float.hex() 逐位一致。
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        warm_runs = list(pool.map(lambda _: _run_concurrent_probe(cache_dir, 1.5), range(4)))
    assert [json.loads(out)["hex"] for out, _ in warm_runs] == cold_hexes
    assert all("Persistent compilation cache hit for 'jit_kernel'" in err for _, err in warm_runs)

    # 參數改變（模擬探針輸入／係數變動）：即使快取是熱的也不可回傳舊答案。
    perturbed_out, _ = _run_concurrent_probe(cache_dir, 1.75)
    assert json.loads(perturbed_out)["hex"] != cold_hexes[0]
