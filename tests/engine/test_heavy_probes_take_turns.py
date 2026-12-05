"""吃好幾 GB 的探針一次只跑一支（#1680 雲端整台被關機）：開這幾支探針的每一處都要排隊，排隊真的一次只放一支。"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from tests.engine._heavy_probe import HEAVY_PROBES, RUN_ID_VAR, heavy_probe_slot, slot_path

REPO = Path(__file__).resolve().parents[2]
# 排隊那一題：每支子行程佔著位子多久（秒），以及總共幾支。
HOLD_S = 0.4
HOLDERS = 3


def _names(module: str) -> tuple[str, str]:
    """一支探針會被寫出來的兩種名字：模組名，與檔名（用路徑開的那種）。"""
    return module, module.rsplit('.', 1)[1] + '.py'


def _launches_outside_slot(source: str) -> list[int]:
    """登記的探針名字（模組名或檔名，字串常數）出現在 ``with heavy_probe_slot():`` 外面的那幾行。
    不只看開子行程那一呼叫：名字先存進變數、常數再拿去開，一樣算——所以名字要直接寫在排隊區塊裡。說明文字不算。"""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if isinstance(parents.get(node), ast.Expr):
            continue
        if not any(node.value in (module, file) or node.value.endswith('/' + file)
                   for module, file in map(_names, HEAVY_PROBES)):
            continue
        up: ast.AST | None = node
        while up is not None and not (isinstance(up, ast.With) and any(
                isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == heavy_probe_slot.__name__ for item in up.items)):
            up = parents.get(up)
        if up is None:
            found.append(node.lineno)
    return found


def test_every_heavy_probe_launch_waits_for_its_turn() -> None:
    paths = [path for path in (REPO / 'tests').rglob('*.py') if path.name != '_heavy_probe.py']
    bare = {f'{path.relative_to(REPO)}:{line}' for path in paths
            for line in _launches_outside_slot(path.read_text(encoding='utf-8'))}
    assert not bare, f'這幾處開了吃好幾 GB 的探針卻沒排隊（包進 heavy_probe_slot）：{sorted(bare)}'


def test_the_scan_sees_a_bare_launch_and_a_wrapped_one() -> None:
    probe = sorted(HEAVY_PROBES)[0]
    bare = f"import subprocess, sys\nsubprocess.run([sys.executable, '-m', {probe!r}])\n"
    wrapped = ("import subprocess, sys\nwith heavy_probe_slot():\n"
               f"    subprocess.run([sys.executable, '-m', {probe!r}])\n")
    assert _launches_outside_slot(bare) == [2]
    assert _launches_outside_slot(wrapped) == []
    stored = f"import subprocess, sys\ncommand = [sys.executable, '-m', {probe!r}]\nwith heavy_probe_slot():\n    subprocess.run(command)\n"
    assert _launches_outside_slot(stored) == [2]
    by_path = f"from pathlib import Path\nscript = Path(__file__).with_name({_names(probe)[1]!r})\n"
    assert _launches_outside_slot(by_path) == [2]
    assert _launches_outside_slot(f'"""說明裡提到 {probe}"""\n{probe!r}\n') == []


def test_every_registered_probe_exists() -> None:
    """改名或刪掉的探針不准留在名單上（不然掃描默默少看一支）。"""
    missing = [module for module in HEAVY_PROBES if not (REPO / (module.replace('.', '/') + '.py')).is_file()]
    assert not missing, missing


def test_xdist_workers_carry_the_run_id() -> None:
    """排隊靠 pytest-xdist 給每個工人的同一個識別碼；平行工人身上沒有它，排隊就默默失效。"""
    if 'PYTEST_XDIST_WORKER' in os.environ:
        assert os.environ.get(RUN_ID_VAR)


def test_nesting_is_an_error_not_a_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_ID_VAR, raising=False)  # 不去排這一次 pytest 真的那個位子（那裡可能正跑著大探針）
    with heavy_probe_slot(), pytest.raises(RuntimeError, match='巢狀'), heavy_probe_slot():
        pass


def test_holders_of_one_run_never_overlap(tmp_path: Path) -> None:
    """同一次 pytest 的幾支行程同時要位子：一次只放一支（各自記下進出時刻，兩兩不重疊）。"""
    run_id = f'test-{uuid.uuid4().hex}'
    env = {**os.environ, RUN_ID_VAR: run_id, 'PYTHONPATH': str(REPO)}
    code = ('import sys, time\nfrom tests.engine._heavy_probe import heavy_probe_slot\n'
            'with heavy_probe_slot():\n'
            '    start = time.monotonic()\n'
            f'    time.sleep({HOLD_S})\n'
            '    print(start, time.monotonic())\n')
    holders: list[subprocess.Popen[str]] = []
    try:
        holders = [subprocess.Popen([sys.executable, '-c', code], env=env, stdout=subprocess.PIPE, text=True)
                   for _ in range(HOLDERS)]
        spans = sorted(tuple(map(float, holder.communicate(timeout=60)[0].split())) for holder in holders)
    finally:
        for holder in holders:
            holder.kill()
            holder.wait()
        slot_path(run_id).unlink(missing_ok=True)
    assert all(holder.returncode == 0 for holder in holders)
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:])), spans


def test_without_parallel_workers_nothing_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_ID_VAR, raising=False)
    clock = time.monotonic()
    with heavy_probe_slot():
        pass
    assert time.monotonic() - clock < 1
