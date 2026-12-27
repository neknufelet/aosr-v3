"""引擎考卷共用夾具：隔離編譯快取、固定計算環境、凍住搜尋牆鐘、記憶物理與模態身分、舊替身流程的考卷換到舊程式樹。

牆鐘：時間照樣走真的累加流程，但每段都是零秒，逐位狀態斷言不受實際時間影響。
時間的實際數值由 test_search_timings.py 的可控假時鐘驗證；這裡不關掉累加，免得上千題考卷都沒走到時間那條路。
只換時間模組自己的入口，不碰全域單調時鐘（子行程逾時還要靠它）。
"""

import os
import sys
from collections.abc import Generator, Iterator, Mapping
from functools import partial
from types import ModuleType

import pytest

from aosr import runtime
from aosr.search import timings
from tests.engine._old_base import OLD_TESTS, old_module, old_world


@pytest.fixture(autouse=True, scope="session")
def isolated_jax_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """會啟動計算的考卷把 XDG_CACHE_HOME 指到本輪 pytest 暫存目錄，不寫進真的家目錄快取（#1759）。"""
    with pytest.MonkeyPatch.context() as patch:
        if sys.platform.startswith("linux") and not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
            # Linux 的 Playwright 也讀 XDG_CACHE_HOME，保留已安裝瀏覽器的位置。
            original_cache = runtime.default_jax_cache_dir().parent.parent
            patch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(original_cache / "ms-playwright"))
        patch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("xdg-cache")))
        yield


@pytest.fixture(autouse=True, scope='session')
def calculation_environment() -> Iterator[None]:
    """同程式考卷將正式入口的環境寫入普通字典，量身分時的 JAX 設定也讀那份字典；真子行程仍走原本 runtime。

    同程式的父行程（網頁、搜尋）要跟它開的正式子行程量到同一個身分，所以不管 pytest 怎麼啟動，同程式量到的都是正式設定。
    整輪生效：共用結果多半在整輪或整支檔只算一次的夾具裡算，比每題的夾具早；每題的夾具會讓同一次 pytest 兩份結果身分不同。
    代價：同程式載入 JAX 的考卷實際算在 JAX 預設（雙精度關），跟身分記的不同；固定阻抗不走 JAX，材料走 JAX 後要用冷子行程驗（#309）。
    """
    with pytest.MonkeyPatch.context() as patch:
        _use_calculation_environment(runtime, patch)
        yield


def _use_calculation_environment(target: ModuleType, patch: pytest.MonkeyPatch) -> None:
    entry_env: dict[str, str] = {}
    target.configure_calculation_jax(env=entry_env)
    original = target.jax_settings
    # 已載入 JAX 時 jax_settings 先讀 JAX 本身；這裡要的是字典那份冷讀值，暫時藏起 JAX 只量這一次。
    with pytest.MonkeyPatch.context() as cold:
        cold.delitem(sys.modules, 'jax', raising=False)
        configured = original(env=entry_env)

    def settings(*, env: Mapping[str, str] | None = None) -> tuple[str | None, bool]:
        found: tuple[str | None, bool] = configured if env is None else original(env=env)
        return found

    patch.setattr(target, 'configure_calculation_jax', partial(target.configure_calculation_jax, env=entry_env))
    patch.setattr(target, 'jax_settings', settings)


@pytest.fixture(autouse=True)
def frozen_search_wall_clock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.path.name.startswith("test_search_") and request.path.name != "test_search_timings.py":
        monkeypatch.setattr(timings, "_now", lambda: 0.0)


@pytest.fixture(autouse=True)
def identity_memo(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一個工人、同一組完整參數的物理身分與模態身分只真算一次（#586）；題內補丁晚於夾具，照舊蓋過記憶。

    每個工人第一次照舊真算，每一跑是新行程，產品突變照樣重新量；身分算法本身由考身分的三支真算守（名單在 _identity_memo）。
    """
    old_module("tests.engine._identity_memo").apply_identity_memo(request, monkeypatch)


def _prepare_old_world() -> None:
    """舊樹剛載入（整輪只載一次，不還原）：整輪的計算環境也套到它那一份 runtime，同輪共用檔另用字首分開。"""
    patch = pytest.MonkeyPatch()
    _use_calculation_environment(old_module("aosr.runtime"), patch)
    patch.setattr(old_module("tests.engine._scheme_cache"), "share_prefix", "old-")


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    """具名的舊替身流程考卷在舊程式樹裡匯入（名單與理由在 _old_base）；其餘考卷不碰。"""
    if isinstance(collector, pytest.Module) and collector.path.name in OLD_TESTS:
        with old_world(_prepare_old_world):
            return (yield)
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """同一支檔的準備、本體、收尾也在舊程式樹裡跑。"""
    if item.path.name in OLD_TESTS:
        with old_world(_prepare_old_world):
            return (yield)
    return (yield)
