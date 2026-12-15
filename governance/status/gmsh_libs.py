"""#1112：gmsh 載入要的系統圖形函式庫只補映像缺的那幾支；補到的安裝包存雲端快取，命中就核雜湊後用 dpkg 裝、不連套件站。

gmsh（網格產生器）的 PyPI 套件帶著圖形介面，它的 libgmsh.so 載入時就要 :data:`PACKAGES` 這串系統函式庫；
ubuntu 映像沒有 libGLU，`import gmsh` 直接 OSError（#264 第一跑）。清單是本機 `ldd libgmsh.so` 列出、
非 glibc 那幾支對應的 apt 套件。

為什麼只補缺的：清單裡大多已在映像上。原本整串交給 `apt-get install`，已裝的只要套件站有新版就會跟著升級；
2026-12-14 起 gcc-14 出了安全更新，清單裡的 libgomp1 連帶升 28 支、每片多抓 81.5 MB，套件站慢時撞 5 分上限
（同一版映像 12-08、12-11 只抓 185 kB）。只補缺的，已裝的停在映像那一版。

三條路分開（#1950 審查第 1 輪）：
* 用快取：快取裡每一支都認得出檔名、是本機架構或不分架構、跟本機 apt 索引核過 SHA256、蓋得住缺的，
  才用 dpkg 一次裝；裝完清單每一支都在才算命中。不跑 `apt-get update`、不連套件站。
* 回退：快取有任何一條不對（缺檔、檔名認不得、架構不對、雜湊不符、dpkg 失敗或只裝一半、裝完仍缺），
  整批丟掉快取，改走一般的 `apt-get update` 加 `apt-get install` 那幾支；回退也失敗才紅。
  快取一支都不缺就裝齊時不連套件站；dpkg 裝到一半留下破損相依時，先不帶套件名模擬 `--fix-broken --no-remove`，
  只接受新裝與設定才修，再重算缺哪幾支。
* 封存：只在這一跑本來就沒有快取時做（有快取的那一跑，存快取那一步本來就不跑）。存不齊，或複製、改名失敗，
  就整個不存（刪掉快取目錄與暫存目錄，官方存快取那一步只會印警告；清不掉就印原因），不讓一份不完整的快取
  留給下一跑；封存不影響這一步紅綠（#1956）。
版本：快取裝的是存快取那一跑套件站給的版本；之後套件站若出新版，命中的跑仍裝快取那一版（不另承諾一致），
裝了哪一版逐支印在 PACKAGE 行。鑰匙帶映像版本，映像一換就重存。
.deb 的安裝腳本能跑任意命令，所以這一步不是水管、由抄寫員包住（規矩卡 ci-jobs-cannot-die-quietly 第⑤條）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from governance.exit_codes import CLEAN, VIOLATION, note
from governance.status.apt_archives import ARCHIVES_DIR, _deb_fields, _index_sha256, _installed, _required

PACKAGES = (
    'libglu1-mesa', 'libgl1', 'libxrender1', 'libxcursor1', 'libxfixes3', 'libxext6',
    'libxft2', 'libfontconfig1', 'libxinerama1', 'libx11-6', 'libgomp1',
)
CACHE_SUBDIR = 'gmsh-apt-archives'
MANIFEST_FILENAME = 'manifest.json'
INSTALLED = 'install ok installed'

Installed = dict[tuple[str, str], tuple[str, str]]
RunCommand = Callable[[Sequence[str]], str]
StreamCommand = Callable[[Sequence[str]], None]


def _run_command(argv: Sequence[str]) -> str:
    """查詢用：收下輸出交給呼叫者解析。考卷注入替身，不執行 sudo 或套件查詢。"""
    return subprocess.run(list(argv), check=True, capture_output=True, text=True).stdout


def _stream_command(argv: Sequence[str]) -> None:
    """安裝用：輸出直接進雲端紀錄，卡住時看得到停在哪一支。考卷注入替身。"""
    subprocess.run(list(argv), check=True)


def cache_key(environ: Mapping[str, str], architecture: Callable[[], str]) -> str:
    """映像、架構與套件清單精確分家，任一格缺席就失敗；尾巴的 end 讓兩把鑰匙不會一把是另一把的開頭。"""
    packages = hashlib.sha256('\n'.join(PACKAGES).encode('utf-8')).hexdigest()[:16]
    values = [
        _required(environ.get('ImageOS', ''), 'ImageOS'),
        _required(environ.get('ImageVersion', ''), 'ImageVersion'),
        _required(architecture(), 'CPU 架構'),
        packages,
    ]
    return 'gmsh-apt-v1/' + '/'.join(quote(value, safe='') for value in values) + '/end'


def _absent(installed: Installed, native: str) -> list[str]:
    """清單裡沒有以本機架構或不分架構裝好的那幾支，照清單順序。"""
    present = {package for (package, architecture), (_, status) in installed.items()
               if status == INSTALLED and architecture in (native, 'all')}
    return [package for package in PACKAGES if package not in present]


def _archive_name(package: str, version: str, architecture: str) -> str:
    """apt 存檔名「套件_版本_架構.deb」，版本裡的 : 寫成 %3a（_deb_fields 解回來的那一種）。"""
    return f'{package}_{version.replace(":", "%3a")}_{architecture}.deb'


def _unusable(path: Path, native: str, run_command: RunCommand) -> tuple[str, int]:
    """這一支快取包不能用的原因（能用回空字串）與讀到的位元組數；讀檔只在這裡讀一次。"""
    try:
        package, _, architecture = _deb_fields(path)
    except ValueError:
        return '檔名認不出套件、版本、架構', 0
    if architecture not in (native, 'all'):
        return f'架構 {architecture} 不是本機的 {native}', 0
    try:
        data = path.read_bytes()
    except OSError as exc:
        return f'讀不到（{exc.strerror or exc}）', 0
    try:
        expected = _index_sha256(path, run_command)
    except subprocess.CalledProcessError as exc:
        return f'索引裡查不到 {package}（apt-cache 回 {exc.returncode}：{str(exc.stderr).strip()}）', 0
    if not expected:
        return '索引裡沒有這一版', 0
    if hashlib.sha256(data).hexdigest() not in expected:
        return '雜湊跟索引不同', 0
    return '', len(data)


def _from_cache(cache: Path, missing: Sequence[str], native: str,
                run_command: RunCommand, stream_command: StreamCommand) -> bool:
    """用快取：每一條都成立才算命中；任何一條不成立就印原因、回 False 交給回退。"""
    debs = sorted(cache.glob('*.deb'))
    if not debs:
        note('MISS\t快取裡沒有安裝包')
        return False
    checked = {path.name: _unusable(path, native, run_command) for path in debs}
    reasons = {name: reason for name, (reason, _) in checked.items() if reason}
    for name, reason in reasons.items():
        note(f'SKIPPED\t{name}\t{reason}')
    if reasons:
        note(f'MISS\t快取 {len(debs)} 支裡有 {len(reasons)} 支不能用')
        return False
    uncovered = sorted(set(missing) - {_deb_fields(path)[0] for path in debs})
    if uncovered:
        note(f'MISS\t快取裡沒有 {"、".join(uncovered)}')
        return False
    try:
        stream_command(['sudo', 'dpkg', '-i', '--', *(str(path) for path in debs)])
    except subprocess.CalledProcessError as exc:
        note(f'MISS\tdpkg 裝快取的包失敗（回 {exc.returncode}），可能只裝了一半')
        return False
    absent = _absent(_installed(run_command), native)
    if absent:
        note(f'MISS\tdpkg 裝完快取的包仍缺 {"、".join(absent)}')
        return False
    for name, (_, size) in checked.items():
        note(f'RESTORED\t{name}\t{size}')
    note(f'HIT\t命中快取：dpkg 裝了 {len(debs)} 支、{sum(size for _, size in checked.values())} 位元組，沒連套件站')
    return True


def _repair(run_command: RunCommand, stream_command: StreamCommand) -> None:
    """dpkg 裝快取裝到一半時先修相依：主套件已解開、缺清單外的相依時，點名主套件的 install 會回 100
    （apt 要求不帶套件名先跑 --fix-broken；#1950 複審第 2 輪以 apt 2.8.4 實測）。先不帶套件名模擬，
    只接受新裝與設定；要升級或移除已裝的套件就不修、讓這一步紅。"""
    plan = run_command(['apt-get', '-s', '-q', '--fix-broken', '--no-remove', '--no-install-recommends', 'install'])
    actions = [line for line in plan.splitlines() if line.startswith(('Inst ', 'Conf ', 'Remv ', 'Purg '))]
    if not actions:
        note('REPAIR\t相依沒有破損，不用修')
        return
    # 模擬輸出裡升級寫成「Inst 套件 [舊版] (新版 …)」，新裝沒有中括號那一格。
    refused = [line for line in actions if line.startswith(('Remv ', 'Purg '))
               or (line.startswith('Inst ') and line.split()[2:3] and line.split()[2].startswith('['))]
    if refused:
        raise ValueError(f'修相依會升級或移除已裝的套件，不修：{"；".join(refused)}')
    for line in actions:
        note(f'REPAIR\t{line}')
    stream_command(['sudo', 'apt-get', 'install', '-y', '-q', '--fix-broken', '--no-remove', '--no-install-recommends'])


def _from_mirror(native: str, run_command: RunCommand, stream_command: StreamCommand, *, repair: bool) -> None:
    """一般的套件站安裝：更新索引、需要時先修相依，再重算缺的那幾支只交它們；apt 失敗就丟出去讓這一步紅。"""
    stream_command(['sudo', 'apt-get', 'update', '-q'])
    if repair:
        _repair(run_command, stream_command)
    still = _absent(_installed(run_command), native)
    if still:
        stream_command(['sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', *still])


def _clear(path: Path) -> None:
    """清掉這個路徑：目錄整個刪，普通檔或連結（含斷掉的）只刪它自己；本來就沒有不算錯，清不掉丟 OSError。"""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _not_stashed(why: str, *leftovers: Path) -> None:
    """這一跑不存快取：清掉沒發佈的與舊的目錄、印原因；清不掉也只印原因，不影響這一步紅綠。"""
    stuck = []
    for path in leftovers:
        try:
            _clear(path)
        except OSError as exc:
            stuck.append(f'{path.name} 清不掉：{exc}')
    state = '；'.join(stuck) if stuck else '快取目錄已刪，存快取那一步只會印警告'
    note(f'NOT-STASHED\t{why}；這一跑不存快取（{state}）')


def _publish(cache: Path, staging: Path, sources: Sequence[Path], missing: list[str]) -> dict[str, int]:
    """先寫同層暫存目錄，整批複製完才改名成正式目錄，半途失敗不留半套；哪一步失敗都丟 OSError。回各支的位元組數。"""
    _clear(staging)
    staging.mkdir(parents=True)
    sizes = {}
    for path in sources:
        shutil.copyfile(path, staging / path.name)
        sizes[path.name] = (staging / path.name).stat().st_size
    _write_manifest(staging, missing, list(sizes))
    _clear(cache)
    staging.rename(cache)
    return sizes


def _stash(cache: Path, archives: Path, missing: list[str], before: Installed, after: Installed) -> None:
    """把這一跑新裝或換了版本的每一支安裝包放進快取目錄；缺一支或封存失敗就整個不存，只印原因。"""
    changed = sorted(key for key, (version, status) in after.items()
                     if status == INSTALLED and before.get(key) != (version, status))
    sources = [archives / _archive_name(package, after[(package, architecture)][0], architecture)
               for package, architecture in changed]
    staging = cache.with_name(cache.name + '.staging')
    try:
        lacking = [path.name for path in sources if not path.is_file()]
        if not changed or lacking:
            _not_stashed('dpkg 資料庫沒有新裝或換版本的' if not changed else f'archives 沒有 {"、".join(lacking)}',
                         staging, cache)
            return
        sizes = _publish(cache, staging, sources, missing)
    except OSError as exc:
        _not_stashed(f'複製安裝包失敗或換不成正式目錄（{exc}）', staging, cache)
        return
    for name, size in sizes.items():
        note(f'DEB\t{name}\t{size}')
    for package, architecture in changed:
        if (package, architecture) in before:
            note(f'UPGRADED\t{package}:{architecture}\t{before[(package, architecture)][0]} → '
                 f'{after[(package, architecture)][0]}')
    note(f'STASHED\t{len(sources)} 支放進快取目錄，等存快取那一步存起來')


def _write_manifest(cache: Path, missing: list[str], debs: list[str]) -> None:
    """快取目錄永遠帶一份清單：映像什麼都不缺時快取也不是空目錄，內容看得出那一跑補了什麼。"""
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {'packages': list(PACKAGES), 'missing': missing, 'debs': sorted(debs)}
    (cache / MANIFEST_FILENAME).write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')


def install(runner_temp: Path, archives: Path, run_command: RunCommand, stream_command: StreamCommand) -> None:
    """只補映像缺的；先試快取、不行就回退到套件站；最後核清單每一支都裝好，這一步的紅綠只看這一條。"""
    native = run_command(['dpkg', '--print-architecture']).strip()
    if not native:
        raise ValueError('dpkg 沒有傳回本機架構，判斷不了哪一支裝好了；什麼都沒動')
    before = _installed(run_command)
    missing = _absent(before, native)
    cache = runner_temp / CACHE_SUBDIR
    if not missing:
        note(f'映像上 {len(PACKAGES)} 支都在，不裝、不連套件站')
        _write_manifest(cache, [], [])
    else:
        note(f'映像缺 {len(missing)} 支：{"、".join(missing)}；已裝的不升級')
        had_cache = any(cache.glob('*.deb'))
        if not had_cache:
            note('MISS\t沒有快取，走套件站')
            _from_mirror(native, run_command, stream_command, repair=False)
            _stash(cache, archives, missing, before, _installed(run_command))
        elif not _from_cache(cache, missing, native, run_command, stream_command):
            shutil.rmtree(cache)
            still = _absent(_installed(run_command), native)
            note(f'FALLBACK\t丟掉快取，走套件站補 {"、".join(still) or "（快取已裝齊，只核對）"}')
            if still:
                _from_mirror(native, run_command, stream_command, repair=True)
    final = _installed(run_command)
    absent = _absent(final, native)
    if absent:
        raise ValueError(f'裝完仍缺：{"、".join(absent)}')
    for package in PACKAGES:
        version, status = next(found for (name, architecture), found in final.items()
                               if name == package and architecture in (native, 'all') and found[1] == INSTALLED)
        note(f'PACKAGE\t{package}\t{version}\t{status}')


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None,
         architecture: Callable[[], str] = platform.machine,
         archives: Path = ARCHIVES_DIR,
         run_command: RunCommand = _run_command,
         stream_command: StreamCommand = _stream_command) -> int:
    """兩條命令共用明確失敗出口；錯誤交給抄寫員記錄，不重試。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('key', 'install'))
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ
    try:
        if args.command == 'key':
            key = cache_key(env, architecture)
            output = Path(_required(env.get('GITHUB_OUTPUT', ''), 'GITHUB_OUTPUT'))
            with output.open('a', encoding='utf-8') as stream:
                stream.write(f'key={key}\n')
            note(f'快取鑰匙：{key}')
        else:
            runner_temp = Path(_required(env.get('RUNNER_TEMP', ''), 'RUNNER_TEMP'))
            install(runner_temp, archives, run_command, stream_command)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = f'；{exc.stderr}' if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else ''
        note(f'gmsh 系統函式庫 {args.command} 失敗：{exc}{detail}')
        return VIOLATION
    return CLEAN


if __name__ == '__main__':
    raise SystemExit(main())
