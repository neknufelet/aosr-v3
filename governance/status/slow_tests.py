"""湊批後在 GCP 雲端機跑不用顯卡的慢速考卷（slow_），輸出逐題 JUnit 與摘要。

跑法（環境一律交給 uv 管）：

    uv run python -m governance.status.slow_tests --ref origin/main --worktree <乾淨工作樹> --results-dir <收據資料夾>

只跑、只記結果，不自動開票、不留言（紅了由湊批的人判斷是這批造成的還是主線原本就紅）。

分兩段跑：``SOLO_FIRST_FILES`` 明列的檔先在同一段 ``-n 1`` 依序跑完，其餘再用 ``-n``（預設 4）一起跑。
每段只收「離開碼 0 配零紅」或「離開碼 1 配有紅」，而且每支預定的檔在收據裡都要有題；其餘一律回 2（中考沒跑完不算紅）。
開跑前記下一分鐘負載與機上別的 pytest 行程數；有別的 pytest 在跑就警告（不擋），收據註明這次的耗時與逾時不準。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION, ToolBroken, note
from governance.repo_residue import injected_env

VCS = "git"
UV = "uv"
TAIPEI = timezone(timedelta(hours=8))
# `:(glob)` 讓 `**/` 也配零層目錄，tests/ 根下的 slow_*.py 一樣收進來。
SLOW_GLOB = ":(glob)tests/**/slow_*.py"
PROC = Path("/proc")
PYTEST_NAMES = frozenset({"pytest", "py.test"})
# 外層帶進來會改變收題或讓 pytest 只清點不執行的變數，跑考卷前一律拿掉（同 governance/pin_tests.py）。
DROPPED_PYTEST_ENV = ("PYTEST_ADDOPTS",)
RESULTS_DIR_ENV = "AOSR_SLOW_TESTS_DIR"

# 明確排除的慢考卷；未來檔名含 `_gpu_` 或結尾 `_gpu.py` 的也一併排除。
GPU_EXCLUDED_FILES: frozenset[str] = frozenset({
    "slow_fem_gpu_fenics.py",
    "slow_gradient_two_cards.py",  # 要真顯卡，檔名看不出來；不排的話在沒顯卡的機器上整支跳過
    # 這一支其實不用顯卡：它只讀 test_six_category_gpu.py 的 measured 夾具，那支探針跑在處理器（platforms="cpu"）。
    # 照檔名規則一樣會被排掉；同一份夾具由 slow_six_category_search.py 在這裡跑到。
    "slow_material_gradient_gpu.py",
})

# 要先單獨 -n 1 跑完的慢考卷（路徑 → 原因）。檔名改了或刪了，tests/test_slow_tests.py 會紅，逼人回來改這裡。
SOLO_FIRST_FILES: dict[str, str] = {
    "tests/engine/slow_material_gradient_endpoint_cli.py": (
        "全檔共用一份 full_runs 夾具（shared_json 檔案鎖，一個工人算、其他等），夾具裡的雙精度探針在 16 核 CPU 雲端機上"
        "幾乎單跑就要約 18 分鐘，逼近探針 1200 秒（WAIT_S * 2）上限；跟別的慢考卷同時跑就逾時成假紅"
        "（#1927：-n 8 時 10 題全逾時，-n 4 時仍 4 題逾時）。單獨 -n 1 跑讓夾具只算一次、不跟別的考卷搶核。"
    ),
}
SOLO_WORKERS = 1

type PytestRunner = Callable[..., int]


@dataclass(frozen=True)
class TestFailure:
    """一題失敗或錯誤的摘要。"""

    nodeid: str
    file_path: str
    kind: str
    summary: str
    seconds: float


@dataclass(frozen=True)
class FileStat:
    """單一慢考卷檔的統計。"""

    total: int
    passed: int
    failed: int
    skipped: int
    seconds: float


@dataclass(frozen=True)
class ParsedJUnit:
    """由 JUnit XML 解析出的逐題與逐檔結果。"""

    total: int
    passed: int
    skipped: int
    failures: tuple[TestFailure, ...]
    file_stats: dict[str, FileStat]


@dataclass(frozen=True)
class MachineLoad:
    """開跑前的機器負載：一分鐘平均負載與機上別的 pytest 主行程數。"""

    load_1min: float
    other_pytest: int


@dataclass(frozen=True)
class Phase:
    """一段 pytest：收哪些檔、幾個工人、收據與結果。"""

    files: tuple[str, ...]
    workers: int
    junit_path: Path
    log_path: Path
    exit_code: int
    elapsed_seconds: float


def _is_pytest_argv(argv: Sequence[str]) -> bool:
    """這組命令列是不是 pytest 主行程：直接執行 pytest，或 Python 解譯器跳過選項後執行 pytest 腳本或 ``-m pytest``。"""
    if not argv:
        return False
    name = PurePosixPath(argv[0]).name
    if name in PYTEST_NAMES:
        return True
    if not re.fullmatch(r"python[0-9.]*", name):
        return False
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "-m":
            return index + 1 < len(argv) and argv[index + 1] == "pytest"
        if arg == "-c":
            return False
        if arg in {"-W", "-X"}:
            index += 2
            continue
        if arg.startswith("-"):
            index += 1
            continue
        return PurePosixPath(arg).name in PYTEST_NAMES
    return False


def count_other_pytest(processes: Iterable[tuple[int, Sequence[str]]], *, exclude: set[int]) -> int:
    """數機上別人的 pytest 主行程；exclude 放自己與祖先的行程號。"""
    return sum(1 for pid, argv in processes if pid not in exclude and _is_pytest_argv(argv))


def _read_processes(proc: Path = PROC) -> list[tuple[int, tuple[str, ...]]]:
    """從 /proc 讀每個行程的命令列（NUL 分隔）；讀不到的（已結束、沒權限）跳過。"""
    found: list[tuple[int, tuple[str, ...]]] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = tuple(part.decode("utf-8", "replace") for part in raw.split(b"\0") if part)
        if argv:
            found.append((int(entry.name), argv))
    return found


def _self_and_ancestors(pid: int | None = None, proc: Path = PROC) -> set[int]:
    """自己與一路往上的祖先行程號（含 PID 1）；stat 的行程名可能帶括號與空白，從最後一個右括號後面切。"""
    pids: set[int] = set()
    current = os.getpid() if pid is None else pid
    while current > 0 and current not in pids:
        pids.add(current)
        try:
            stat = (proc / str(current) / "stat").read_text(encoding="utf-8")
            current = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


def probe_machine() -> MachineLoad:
    """量開跑前的一分鐘負載與別的 pytest 行程數。"""
    return MachineLoad(
        load_1min=round(os.getloadavg()[0], 2),
        other_pytest=count_other_pytest(_read_processes(), exclude=_self_and_ancestors()),
    )


def is_gpu_slow_file(path: str) -> bool:
    """判斷一支慢考卷是否需要顯卡。"""
    name = PurePosixPath(path).name
    return name in GPU_EXCLUDED_FILES or "_gpu_" in name or name.endswith("_gpu.py")


def select_cpu_slow_files(paths: Sequence[str]) -> tuple[str, ...]:
    """從 git ls-files 結果過濾掉顯卡考卷並排序；空清單一律 ToolBroken。"""
    chosen = tuple(sorted({item.strip() for item in paths if item.strip() and not is_gpu_slow_file(item.strip())}))
    if not chosen:
        raise ToolBroken("找不到任何不需要顯卡的慢速考卷（slow_）——空清單不算通過")
    return chosen


def _run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path,
    what: str,
    timeout: int,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """執行外部指令；找不到、逾時或非零退出一律 ToolBroken。"""
    try:
        proc = subprocess.run(
            [*argv],
            cwd=cwd,
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ToolBroken(f"{argv[0]} 不在 PATH 上（{what}）") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolBroken(f"{argv[0]} 超過 {timeout} 秒沒回應（{what}）") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip()[:400]
        raise ToolBroken(f"{argv[0]} 回 {proc.returncode}（{what}）：{tail}")
    return proc


def _uv_env(worktree: Path, base_env: Mapping[str, str], *, for_pytest: bool) -> dict[str, str]:
    """組裝子行程環境：清除外層 VIRTUAL_ENV、指到目標樹的 pkg-config，並鎖定 CPU 參數。"""
    env = dict(base_env)
    env.pop("VIRTUAL_ENV", None)
    for name in DROPPED_PYTEST_ENV:
        env.pop(name, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pkgconfig = str(worktree / ".venv" / "lib" / "pkgconfig")
    existing = env.get("PKG_CONFIG_PATH", "").strip()
    env["PKG_CONFIG_PATH"] = f"{pkgconfig}{os.pathsep}{existing}" if existing else pkgconfig
    if for_pytest:
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return env


def _has_commit(worktree: Path, rev: str, *, timeout: int) -> bool:
    """查提交在不在：0 在、1 不在；git 自己壞（其他離開碼）、找不到 git 或逾時一律 ToolBroken。"""
    try:
        probe = subprocess.run(
            [VCS, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
            cwd=worktree,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ToolBroken(f"{VCS} 不在 PATH 上（查提交 {rev}）") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolBroken(f"{VCS} 超過 {timeout} 秒沒回應（查提交 {rev}）") from exc
    if probe.returncode not in {0, 1}:
        raise ToolBroken(f"{VCS} 回 {probe.returncode}（查提交 {rev}）：{(probe.stderr or '').strip()[:300]}")
    return probe.returncode == 0


def _branch_refspec(branch: str) -> str:
    """明寫遠端來源與本機追蹤目的，單分支複製也抓得到 origin/<branch>。"""
    return f"+refs/heads/{branch}:refs/remotes/origin/{branch}"


def _fetch_target(worktree: Path, ref: str, *, timeout: int) -> None:
    """抓要考的參考，並一併抓 origin/status（pytest 開場鉤子會鏡像它）。

    ``origin/<分支>`` 抓遠端分支；其他寫法當成本機已有的參考或提交號，本機沒有才整包抓 origin。"""
    if ref.startswith("origin/"):
        branch = ref.removeprefix("origin/")
        specs = [_branch_refspec(branch)] + ([] if branch == "status" else [_branch_refspec("status")])
        _run_cmd([VCS, "fetch", "origin", *specs], cwd=worktree, what=f"抓取 {ref}", timeout=timeout)
        return
    if not _has_commit(worktree, ref, timeout=timeout):
        _run_cmd([VCS, "fetch", "origin"], cwd=worktree, what="抓取遠端提交", timeout=timeout)
    if not _has_commit(worktree, "origin/status", timeout=timeout):
        _run_cmd([VCS, "fetch", "origin", _branch_refspec("status")], cwd=worktree, what="抓取 origin/status",
                 timeout=timeout)


def checkout_ref(
    *,
    worktree: Path,
    ref: str,
    fetch: bool,
    timeout: int,
) -> str:
    """確認工作樹乾淨後，更新並以 detached HEAD 切到指定提交或分支，回傳完整提交號。"""
    if not worktree.is_dir():
        raise ToolBroken(f"工作樹目錄不存在：{worktree}")
    top = _run_cmd([VCS, "rev-parse", "--show-toplevel"], cwd=worktree, what="確認工作樹頂層", timeout=timeout)
    if not top.stdout.strip() or Path(top.stdout.strip()).resolve() != worktree.resolve():
        raise ToolBroken(f"指定目錄不是 git 工作樹的頂層（{worktree}；頂層是 {top.stdout.strip() or '讀不到'}），拒絕切換")
    dirty = _run_cmd([VCS, "status", "--porcelain"], cwd=worktree, what="檢查工作樹乾淨", timeout=timeout)
    if dirty.stdout.strip():
        raise ToolBroken(f"工作樹不乾淨，拒絕自動 checkout（{worktree}）：\n{dirty.stdout.strip()[:300]}")
    if fetch:
        _fetch_target(worktree, ref, timeout=timeout)
    _run_cmd([VCS, "checkout", "--detach", ref], cwd=worktree, what=f"切到 {ref}", timeout=timeout)
    head = _run_cmd([VCS, "rev-parse", "HEAD"], cwd=worktree, what="讀取提交號", timeout=timeout).stdout.strip()
    if not head:
        raise ToolBroken("讀不到目標提交號")
    return head


def discover_slow_files(worktree: Path, *, timeout: int) -> tuple[str, ...]:
    """在目標工作樹內用 git ls-files 列出所有不用顯卡的 slow_ 考卷。"""
    listed = _run_cmd(
        [VCS, "ls-files", "--", SLOW_GLOB],
        cwd=worktree,
        what="列舉慢速考卷",
        timeout=timeout,
    )
    return select_cpu_slow_files(listed.stdout.splitlines())


def _module_prefix_map(files: Sequence[str]) -> list[tuple[str, str]]:
    """把考卷相對路徑轉成 (dotted_module, posix_path)，長前綴優先。"""
    pairs: list[tuple[str, str]] = []
    for raw in files:
        posix = PurePosixPath(raw).as_posix()
        module = posix.removesuffix(".py").replace("/", ".")
        pairs.append((module, posix))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _resolve_nodeid(classname: str, name: str, prefixes: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """將 JUnit 的 (classname, name) 還原為 pytest nodeid 與所屬檔案路徑。"""
    for module, file_path in prefixes:
        if classname == module:
            return f"{file_path}::{name}", file_path
        if classname.startswith(f"{module}."):
            nested = classname.removeprefix(f"{module}.").replace(".", "::")
            return f"{file_path}::{nested}::{name}", file_path
    if classname:
        return f"{classname}::{name}", classname
    return name, "<unknown>"


def _extract_error_text(element: ET.Element) -> str:
    """擷取失敗／錯誤節點的簡短摘要（最多 5 行、400 字元）。"""
    message = (element.get("message") or "").strip()
    body = (element.text or "").strip()
    lines = [line.strip() for line in (message or body).splitlines() if line.strip()]
    snippet = " | ".join(lines[:5]) if lines else element.tag
    return snippet[:400]


def _case_seconds(case: ET.Element) -> float:
    raw = (case.get("time") or "").strip()
    try:
        return max(float(raw), 0.0) if raw else 0.0
    except ValueError:
        return 0.0


def parse_junit(xml_bytes: bytes, *, files: Sequence[str] = ()) -> ParsedJUnit:
    """解析 JUnit XML，同題多筆（如本體失敗加清理錯誤）只計一次失敗。"""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ToolBroken(f"JUnit XML 解不開：{exc}") from exc
    cases = list(root.iter("testcase"))
    if not cases:
        raise ToolBroken("JUnit XML 裡一題 testcase 都沒有——不算跑過")
    prefixes = _module_prefix_map(files)
    outcomes: dict[str, tuple[str, str, str, float]] = {}
    file_seconds: dict[str, float] = {PurePosixPath(f).as_posix(): 0.0 for f in files}
    for case in cases:
        nodeid, file_path = _resolve_nodeid(case.get("classname", ""), case.get("name", ""), prefixes)
        secs = _case_seconds(case)
        file_seconds[file_path] = file_seconds.get(file_path, 0.0) + secs
        bad_child = next((child for child in case if child.tag in {"failure", "error"}), None)
        if bad_child is not None:
            prev = outcomes.get(nodeid)
            if prev is None or prev[1] not in {"failure", "error"}:
                outcomes[nodeid] = (file_path, bad_child.tag, _extract_error_text(bad_child), secs)
            else:
                outcomes[nodeid] = (prev[0], prev[1], prev[2], prev[3] + secs)
            continue
        status = "skipped" if case.find("skipped") is not None else "passed"
        if nodeid not in outcomes:
            outcomes[nodeid] = (file_path, status, "", secs)
        else:
            prev = outcomes[nodeid]
            outcomes[nodeid] = (prev[0], prev[1], prev[2], prev[3] + secs)
    return _aggregate_outcomes(outcomes, file_seconds)


def _aggregate_outcomes(
    outcomes: Mapping[str, tuple[str, str, str, float]],
    file_seconds: Mapping[str, float],
) -> ParsedJUnit:
    """彙總各題狀態成逐檔統計與失敗清單。"""
    passed = skipped = 0
    failures: list[TestFailure] = []
    counts: dict[str, list[int]] = {path: [0, 0, 0, 0] for path in file_seconds}
    for nodeid, (file_path, status, summary, secs) in sorted(outcomes.items()):
        bucket = counts.setdefault(file_path, [0, 0, 0, 0])
        bucket[0] += 1
        if status == "passed":
            passed += 1
            bucket[1] += 1
        elif status == "skipped":
            skipped += 1
            bucket[3] += 1
        else:
            bucket[2] += 1
            failures.append(TestFailure(nodeid, file_path, status, summary, secs))
    stats = {
        path: FileStat(total=vals[0], passed=vals[1], failed=vals[2], skipped=vals[3], seconds=file_seconds.get(path, 0.0))
        for path, vals in sorted(counts.items())
    }
    return ParsedJUnit(
        total=len(outcomes),
        passed=passed,
        skipped=skipped,
        failures=tuple(failures),
        file_stats=stats,
    )


def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    minutes, rem = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} 時 {minutes} 分 {rem} 秒"
    if minutes:
        return f"{minutes} 分 {rem} 秒"
    return f"{seconds:.1f} 秒"


def render_summary(
    *,
    parsed: ParsedJUnit,
    commit: str,
    ref: str,
    workers: int,
    solo_files: Sequence[str],
    machine: MachineLoad,
    elapsed_seconds: float,
    run_time: datetime,
    junit_paths: Sequence[Path],
) -> str:
    """產生人看的簡短摘要文字。"""
    solo = f"先單獨跑 {len(solo_files)} 支（-n {SOLO_WORKERS}），其餘 -n {workers}" if solo_files else f"-n {workers}"
    lines = [
        "慢速考卷摘要（GCP CPU 中考）",
        f"提交：{commit}（參考：{ref}）",
        f"時間：{run_time.astimezone(TAIPEI).strftime('%Y-%m-%d %H:%M')} +08:00",
        f"平行工人：{solo}",
        f"開跑前：一分鐘負載 {machine.load_1min}；機上別的 pytest 行程 {machine.other_pytest} 個",
    ]
    if machine.other_pytest:
        lines.append("警告：開跑時機上有別的 pytest 在跑，耗時與逾時這次不準")
    lines += [
        f"結果：共 {parsed.total} 題｜過 {parsed.passed} 題｜紅 {len(parsed.failures)} 題｜跳過 {parsed.skipped} 題",
        f"總用時：{_format_duration(elapsed_seconds)}（{elapsed_seconds:.1f} 秒）",
        f"收據：{'、'.join(str(path) for path in junit_paths)}",
        "",
        "各檔結果（秒數為逐題累計工時）：",
    ]
    for path, stat in parsed.file_stats.items():
        lines.append(
            f"- {path}: {stat.total} 題（過 {stat.passed}、紅 {stat.failed}、跳過 {stat.skipped}），累計 {stat.seconds:.1f} 秒"
        )
    lines.append("")
    if parsed.failures:
        lines.append(f"紅題（{len(parsed.failures)} 題）：")
        for item in parsed.failures:
            lines.append(f"- {item.nodeid} [{item.kind}] {item.summary}")
    else:
        lines.append("紅題：無（全綠）")
    return "\n".join(lines) + "\n"


def _allocate_run_dir(results_dir: Path, run_time: datetime, commit: str) -> Path:
    """建立帶日期、時間與短提交號的收據資料夾，不覆寫舊收據。"""
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = run_time.astimezone(TAIPEI).strftime("%Y-%m-%d_%H%M")
    base = f"{stamp}_{commit[:12]}"
    candidate = results_dir / base
    suffix = 2
    while candidate.exists():
        candidate = results_dir / f"{base}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=False, exist_ok=False)
    return candidate


def _default_pytest_runner(argv: Sequence[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
    """即時轉印並把 pytest 輸出存檔。"""
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            with subprocess.Popen(
                [*argv],
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_file.write(line)
                    sys.stderr.write(line)
                return proc.wait()
    except FileNotFoundError as exc:
        raise ToolBroken(f"{argv[0]} 不在 PATH 上（執行 pytest）") from exc


def merge_parsed(parts: Sequence[ParsedJUnit]) -> ParsedJUnit:
    """把各段的結果合成一份；各段收的檔不重疊。"""
    stats: dict[str, FileStat] = {}
    for part in parts:
        stats.update(part.file_stats)
    return ParsedJUnit(
        total=sum(part.total for part in parts),
        passed=sum(part.passed for part in parts),
        skipped=sum(part.skipped for part in parts),
        failures=tuple(item for part in parts for item in part.failures),
        file_stats=dict(sorted(stats.items())),
    )


def _write_outputs(
    *,
    run_dir: Path,
    phases: Sequence[Phase],
    parsed: ParsedJUnit,
    commit: str,
    ref: str,
    workers: int,
    solo_files: Sequence[str],
    machine: MachineLoad,
    elapsed: float,
    slow_files: Sequence[str],
    run_time: datetime,
) -> str:
    """把摘要文字與 JSON 寫進收據資料夾，回傳摘要文字。"""
    summary_text = render_summary(
        parsed=parsed,
        commit=commit,
        ref=ref,
        workers=workers,
        solo_files=solo_files,
        machine=machine,
        elapsed_seconds=elapsed,
        run_time=run_time,
        junit_paths=[phase.junit_path for phase in phases],
    )
    (run_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    payload = {
        "commit": commit,
        "ref": ref,
        "run_time": run_time.astimezone(TAIPEI).isoformat(),
        "workers": workers,
        "solo_files": list(solo_files),
        "machine": asdict(machine),
        "reliable": machine.other_pytest == 0,
        "elapsed_seconds": round(elapsed, 3),
        "phases": [
            {
                "files": list(phase.files),
                "workers": phase.workers,
                "junit": phase.junit_path.name,
                "log": phase.log_path.name,
                "pytest_exit_code": phase.exit_code,
                "elapsed_seconds": round(phase.elapsed_seconds, 3),
            }
            for phase in phases
        ],
        "files": list(slow_files),
        "total": parsed.total,
        "passed": parsed.passed,
        "failed": len(parsed.failures),
        "skipped": parsed.skipped,
        "file_stats": {path: asdict(stat) for path, stat in parsed.file_stats.items()},
        "failures": [asdict(item) for item in parsed.failures],
    }
    (run_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary_text


def split_solo_files(slow_files: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """分出要單獨先跑的檔與其餘；考舊提交時明列的檔還不存在就略過（清單是否過期由快考卷守）。"""
    solo = tuple(path for path in slow_files if path in SOLO_FIRST_FILES)
    rest = tuple(path for path in slow_files if path not in SOLO_FIRST_FILES)
    return solo, rest


def _run_phase(
    *,
    files: Sequence[str],
    workers: int,
    junit_path: Path,
    log_path: Path,
    tree: Path,
    env: dict[str, str],
    pytest_runner: PytestRunner,
) -> tuple[Phase, ParsedJUnit]:
    """跑一段 pytest 並解析收據；離開碼與失敗數對不上一律 ToolBroken。"""
    argv = [UV, "run", "--locked", "pytest", "-n", str(workers), f"--junitxml={junit_path}", *files]
    note(f"開始跑 {len(files)} 支慢速考卷（-n {workers}）：{'、'.join(files)}")
    started = time.monotonic()
    exit_code = pytest_runner(argv, cwd=tree, env=env, log_path=log_path)
    phase = Phase(tuple(files), workers, junit_path, log_path, exit_code, time.monotonic() - started)
    if not junit_path.is_file():
        raise ToolBroken(f"pytest 離開碼 {exit_code}，且沒有產生 JUnit 收據：{junit_path}")
    parsed = parse_junit(junit_path.read_bytes(), files=files)
    consistent = (exit_code == 0 and not parsed.failures) or (exit_code == 1 and bool(parsed.failures))
    if not consistent:
        raise ToolBroken(
            f"pytest 離開碼 {exit_code} 配 JUnit 失敗數 {len(parsed.failures)}：中考沒跑完或收據不對，不算紅也不算綠"
            f"（原始收據與日誌留在 {junit_path.parent}）"
        )
    unseen = [path for path in files if parsed.file_stats.get(path) is None or parsed.file_stats[path].total == 0]
    if unseen:
        raise ToolBroken(f"收據裡這些預定的檔一題都沒有（被篩掉或沒跑到），不能報綠：{'、'.join(unseen)}")
    return phase, parsed


def _note_machine(machine: MachineLoad) -> MachineLoad:
    """印出開跑前的負載；有別的 pytest 在跑就警告（不擋）。"""
    note(f"開跑前：一分鐘負載 {machine.load_1min}；機上別的 pytest 行程 {machine.other_pytest} 個")
    if machine.other_pytest:
        note("警告：機上有別的 pytest 在跑，照跑不擋，但這次的耗時與逾時不準（收據會註明）")
    return machine


def _run_phases(
    *,
    solo_files: Sequence[str],
    rest_files: Sequence[str],
    workers: int,
    run_dir: Path,
    tree: Path,
    env: dict[str, str],
    pytest_runner: PytestRunner,
) -> tuple[list[Phase], list[ParsedJUnit]]:
    """先單獨跑明列的檔（-n 1），再跑其餘；沒有檔的那段略過。"""
    plan = [
        (solo_files, SOLO_WORKERS, "junit-solo.xml", "pytest-solo.log"),
        (rest_files, workers, "junit.xml", "pytest.log"),
    ]
    phases: list[Phase] = []
    parts: list[ParsedJUnit] = []
    for files, phase_workers, junit_name, log_name in plan:
        if not files:
            continue
        phase, parsed = _run_phase(
            files=files,
            workers=phase_workers,
            junit_path=run_dir / junit_name,
            log_path=run_dir / log_name,
            tree=tree,
            env=env,
            pytest_runner=pytest_runner,
        )
        phases.append(phase)
        parts.append(parsed)
    return phases, parts


def run_exam(
    *,
    worktree: Path,
    ref: str,
    results_dir: Path,
    workers: int,
    fetch: bool,
    timeout: int,
    base_env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    machine_probe: Callable[[], MachineLoad] = probe_machine,
    pytest_runner: PytestRunner = _default_pytest_runner,
) -> int:
    """在乾淨工作樹切到指定提交、鎖定同步，先單獨跑明列的檔、再跑其餘 CPU 慢考卷，寫出 JUnit 與摘要。"""
    if workers < 1:
        raise ToolBroken(f"--workers 必須是正整數，實際 {workers}")
    env_source = os.environ if base_env is None else base_env
    injected = injected_env(env_source)
    if injected:
        raise ToolBroken(f"環境裡有改寫 git 目標的變數 {'、'.join(injected)}，可能切到別棵樹，拒跑")
    tree = worktree.resolve()
    out_base = results_dir.resolve()
    run_time = datetime.now(TAIPEI) if now is None else now

    commit = checkout_ref(worktree=tree, ref=ref, fetch=fetch, timeout=timeout)
    _run_cmd(
        [UV, "sync", "--locked"],
        cwd=tree,
        what="同步鎖定依賴（不帶 gpu）",
        timeout=max(timeout, 600),
        env=_uv_env(tree, env_source, for_pytest=False),
    )
    slow_files = discover_slow_files(tree, timeout=timeout)
    solo_files, rest_files = split_solo_files(slow_files)
    run_dir = _allocate_run_dir(out_base, run_time, commit)

    machine = _note_machine(machine_probe())
    started = time.monotonic()
    phases, parts = _run_phases(
        solo_files=solo_files,
        rest_files=rest_files,
        workers=workers,
        run_dir=run_dir,
        tree=tree,
        env=_uv_env(tree, env_source, for_pytest=True),
        pytest_runner=pytest_runner,
    )
    elapsed = time.monotonic() - started

    parsed = merge_parsed(parts)
    summary_text = _write_outputs(
        run_dir=run_dir,
        phases=phases,
        parsed=parsed,
        commit=commit,
        ref=ref,
        workers=workers,
        solo_files=solo_files,
        machine=machine,
        elapsed=elapsed,
        slow_files=slow_files,
        run_time=run_time,
    )
    note(summary_text.rstrip("\n"))
    return VIOLATION if parsed.failures else CLEAN


def _default_results_dir(worktree: Path) -> Path:
    from_env = os.environ.get(RESULTS_DIR_ENV, "").strip()
    if from_env:
        return Path(from_env)
    return worktree / "governance" / "receipts" / "slow-tests"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 GCP 雲端機跑不用顯卡的慢速考卷並產出 JUnit 與摘要")
    parser.add_argument("--ref", default="origin/main", help="要考的參考（預設 origin/main）；遠端分支寫 origin/<分支>，其他寫法當本機參考或提交號")
    parser.add_argument("--worktree", type=Path, default=Path.cwd(), help="乾淨工作樹路徑（預設目前目錄）")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=f"收據與摘要存放資料夾（預設讀 {RESULTS_DIR_ENV} 或工作樹內被忽略的收據目錄）",
    )
    # 16 核雲端機跑 -n 8 會讓 slow_material_gradient_endpoint_cli.py 的終點探針撞 1200 秒逾時（假紅，#1927）。
    parser.add_argument("-n", "--workers", type=int, default=4, help="pytest 平行工人數（預設 4）")
    parser.add_argument("--no-fetch", action="store_true", help="跳過 git fetch，直接 checkout 本機已有參考")
    parser.add_argument("--timeout", type=int, default=120, help="git 指令逾時秒數（預設 120）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.results_dir if args.results_dir is not None else _default_results_dir(args.worktree)
    try:
        return run_exam(
            worktree=args.worktree,
            ref=args.ref,
            results_dir=results_dir,
            workers=args.workers,
            fetch=not args.no_fetch,
            timeout=args.timeout,
        )
    except (OSError, ToolBroken) as exc:
        note(f"慢速考卷執行失敗（離開碼 2）：{exc}")
        return TOOL_BROKEN


if __name__ == "__main__":
    sys.exit(main())
