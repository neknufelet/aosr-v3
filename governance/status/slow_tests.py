"""湊批後在 GCP 雲端機跑不用顯卡的慢速考卷（slow_），輸出逐題 JUnit 與摘要。

跑法（環境一律交給 uv 管）：

    uv run python -m governance.status.slow_tests --ref origin/main --worktree <乾淨工作樹> --results-dir <收據資料夾>

只跑、只記結果，不自動開票、不留言（紅了由湊批的人判斷是這批造成的還是主線原本就紅）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION, ToolBroken, note

VCS = "git"
UV = "uv"
TAIPEI = timezone(timedelta(hours=8))
SLOW_GLOB = "tests/**/slow_*.py"
RESULTS_DIR_ENV = "AOSR_SLOW_TESTS_DIR"

# 明確排除需要顯卡的慢考卷；未來檔名含 `_gpu_` 或結尾 `_gpu.py` 的也一併排除。
GPU_EXCLUDED_FILES: frozenset[str] = frozenset({
    "slow_fem_gpu_fenics.py",
    "slow_material_gradient_gpu.py",
})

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
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pkgconfig = str(worktree / ".venv" / "lib" / "pkgconfig")
    existing = env.get("PKG_CONFIG_PATH", "").strip()
    env["PKG_CONFIG_PATH"] = f"{pkgconfig}{os.pathsep}{existing}" if existing else pkgconfig
    if for_pytest:
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return env


def _has_commit(worktree: Path, rev: str, *, timeout: int) -> bool:
    probe = subprocess.run(
        [VCS, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
        cwd=worktree,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return probe.returncode == 0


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
    inside = _run_cmd([VCS, "rev-parse", "--is-inside-work-tree"], cwd=worktree, what="確認工作樹", timeout=timeout)
    if inside.stdout.strip() != "true":
        raise ToolBroken(f"指定目錄不是 git 工作樹：{worktree}")
    dirty = _run_cmd([VCS, "status", "--porcelain"], cwd=worktree, what="檢查工作樹乾淨", timeout=timeout)
    if dirty.stdout.strip():
        raise ToolBroken(f"工作樹不乾淨，拒絕自動 checkout（{worktree}）：\n{dirty.stdout.strip()[:300]}")
    if fetch:
        if ref.startswith("origin/"):
            branch = ref.removeprefix("origin/")
            # pytest 開場鉤子會鏡像 origin/status，順手一起抓齊，避免全新 clone 起跑就撞缺 ref。
            targets = [branch] if branch == "status" else [branch, "status"]
            _run_cmd([VCS, "fetch", "origin", *targets], cwd=worktree, what=f"抓取 origin/{branch}", timeout=timeout)
        elif not _has_commit(worktree, ref, timeout=timeout):
            _run_cmd([VCS, "fetch", "origin"], cwd=worktree, what="抓取遠端提交", timeout=timeout)
        elif not _has_commit(worktree, "origin/status", timeout=timeout):
            _run_cmd([VCS, "fetch", "origin", "status"], cwd=worktree, what="抓取 origin/status", timeout=timeout)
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
    elapsed_seconds: float,
    run_time: datetime,
    junit_path: Path,
) -> str:
    """產生人看的簡短摘要文字。"""
    lines = [
        "慢速考卷摘要（GCP CPU 中考）",
        f"提交：{commit}（參考：{ref}）",
        f"時間：{run_time.astimezone(TAIPEI).strftime('%Y-%m-%d %H:%M')} +08:00",
        f"平行工人：-n {workers}",
        f"結果：共 {parsed.total} 題｜過 {parsed.passed} 題｜紅 {len(parsed.failures)} 題｜跳過 {parsed.skipped} 題",
        f"總用時：{_format_duration(elapsed_seconds)}（{elapsed_seconds:.1f} 秒）",
        f"收據：{junit_path}",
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


def _write_outputs(
    *,
    run_dir: Path,
    junit_path: Path,
    parsed: ParsedJUnit,
    commit: str,
    ref: str,
    workers: int,
    elapsed: float,
    exit_code: int,
    slow_files: Sequence[str],
    run_time: datetime,
) -> str:
    """把摘要文字與 JSON 寫進收據資料夾，回傳摘要文字。"""
    summary_text = render_summary(
        parsed=parsed,
        commit=commit,
        ref=ref,
        workers=workers,
        elapsed_seconds=elapsed,
        run_time=run_time,
        junit_path=junit_path,
    )
    (run_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    payload = {
        "commit": commit,
        "ref": ref,
        "run_time": run_time.astimezone(TAIPEI).isoformat(),
        "workers": workers,
        "elapsed_seconds": round(elapsed, 3),
        "pytest_exit_code": exit_code,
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
    pytest_runner: PytestRunner = _default_pytest_runner,
) -> int:
    """在乾淨工作樹切到指定提交、鎖定同步、跑 CPU 慢考卷，寫出 JUnit 與摘要。"""
    if workers < 1:
        raise ToolBroken(f"--workers 必須是正整數，實際 {workers}")
    tree = worktree.resolve()
    out_base = results_dir.resolve()
    env_source = os.environ if base_env is None else base_env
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
    run_dir = _allocate_run_dir(out_base, run_time, commit)
    junit_path = run_dir / "junit.xml"
    log_path = run_dir / "pytest.log"

    pytest_argv = [UV, "run", "--locked", "pytest", "-n", str(workers), f"--junitxml={junit_path}", *slow_files]
    note(f"開始跑 {len(slow_files)} 支慢速考卷（提交 {commit[:12]}，-n {workers}）")
    started = time.monotonic()
    exit_code = pytest_runner(pytest_argv, cwd=tree, env=_uv_env(tree, env_source, for_pytest=True), log_path=log_path)
    elapsed = time.monotonic() - started

    if not junit_path.is_file():
        raise ToolBroken(f"pytest 離開碼 {exit_code}，且沒有產生 JUnit 收據：{junit_path}")
    parsed = parse_junit(junit_path.read_bytes(), files=slow_files)
    summary_text = _write_outputs(
        run_dir=run_dir,
        junit_path=junit_path,
        parsed=parsed,
        commit=commit,
        ref=ref,
        workers=workers,
        elapsed=elapsed,
        exit_code=exit_code,
        slow_files=slow_files,
        run_time=run_time,
    )
    note(summary_text.rstrip("\n"))

    if exit_code == 0 and not parsed.failures:
        return CLEAN
    if exit_code in {1, 2} and parsed.failures:
        return VIOLATION
    raise ToolBroken(f"pytest 離開碼 {exit_code} 與 JUnit 失敗數 {len(parsed.failures)} 不一致（見 {log_path}）")


def _default_results_dir(worktree: Path) -> Path:
    from_env = os.environ.get(RESULTS_DIR_ENV, "").strip()
    if from_env:
        return Path(from_env)
    return worktree / "governance" / "receipts" / "slow-tests"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 GCP 雲端機跑不用顯卡的慢速考卷並產出 JUnit 與摘要")
    parser.add_argument("--ref", default="origin/main", help="要考的提交號或分支（預設 origin/main）")
    parser.add_argument("--worktree", type=Path, default=Path.cwd(), help="乾淨工作樹路徑（預設目前目錄）")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=f"收據與摘要存放資料夾（預設讀 {RESULTS_DIR_ENV} 或工作樹內被忽略的收據目錄）",
    )
    parser.add_argument("-n", "--workers", type=int, default=8, help="pytest 平行工人數（預設 8）")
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
