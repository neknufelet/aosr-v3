"""#1112：gmsh 載入要的系統圖形函式庫只補映像缺的那幾支；補到的安裝包存雲端快取，命中就核雜湊後用 dpkg 裝、不連套件站。

gmsh（網格產生器）的 PyPI 套件帶著圖形介面，它的 libgmsh.so 載入時就要 :data:`PACKAGES` 這串系統函式庫；
ubuntu 映像沒有 libGLU，`import gmsh` 直接 OSError（#264 第一跑）。清單是本機 `ldd libgmsh.so` 列出、
非 glibc 那幾支對應的 apt 套件。

為什麼只補缺的：清單裡大多已在映像上。原本整串交給 `apt-get install`，已裝的只要套件站有新版就會跟著升級；
2026-12-14 起 gcc-14 出了安全更新，清單裡的 libgomp1 連帶升 28 支、每片多抓 81.5 MB，套件站慢時撞 5 分上限
（同一版映像 12-08、12-11 只抓 185 kB）。只補缺的，已裝的停在映像那一版，命中與未命中兩條路裝出來的一樣。

命中快取時不跑 `apt-get update`、不連套件站：逐支跟本機 apt 索引核 SHA256（索引的簽章在映像建置或上一次
update 時就核過），全部對上才用 dpkg 裝；查不到、對不上或 dpkg 失敗就逐支印原因、改走套件站。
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


def _present(installed: Installed, native: str) -> set[str]:
    return {package for (package, architecture), (_, status) in installed.items()
            if status == INSTALLED and architecture in (native, 'all')}


def _archive_name(package: str, version: str, architecture: str) -> str:
    """apt 存檔名「套件_版本_架構.deb」，版本裡的 : 寫成 %3a（_deb_fields 解回來的那一種）。"""
    return f'{package}_{version.replace(":", "%3a")}_{architecture}.deb'


def _from_cache(cache: Path, missing: Sequence[str], run_command: RunCommand,
                stream_command: StreamCommand) -> bool:
    """快取裡每一支都核過雜湊、而且蓋得住缺的那幾支，才用 dpkg 一次裝；任一條不成立就回 False 走套件站。"""
    debs = sorted(cache.glob('*.deb'))
    if not debs:
        note('MISS\t沒有快取，走套件站')
        return False
    trusted = True
    for path in debs:
        try:
            expected = _index_sha256(path, run_command)
        except subprocess.CalledProcessError as exc:
            note(f'SKIPPED\t{path.name}\t索引裡查不到（apt-cache 回 {exc.returncode}：{str(exc.stderr).strip()}）')
            trusted = False
            continue
        if not expected:
            note(f'SKIPPED\t{path.name}\t索引裡沒有這一版')
            trusted = False
        elif hashlib.sha256(path.read_bytes()).hexdigest() not in expected:
            note(f'SKIPPED\t{path.name}\t雜湊跟索引不同')
            trusted = False
    if not trusted:
        note(f'MISS\t快取 {len(debs)} 支有不可信的，整批不用，走套件站')
        return False
    uncovered = sorted(set(missing) - {_deb_fields(path)[0] for path in debs})
    if uncovered:
        note(f'MISS\t快取裡沒有 {"、".join(uncovered)}，走套件站')
        return False
    try:
        stream_command(['sudo', 'dpkg', '-i', '--', *(str(path) for path in debs)])
    except subprocess.CalledProcessError as exc:
        note(f'MISS\tdpkg 裝快取的包失敗（回 {exc.returncode}），走套件站')
        return False
    for path in debs:
        note(f'RESTORED\t{path.name}\t{path.stat().st_size}')
    note(f'HIT\t命中快取：dpkg 裝了 {len(debs)} 支、{sum(path.stat().st_size for path in debs)} 位元組，沒連套件站')
    return True


def _from_mirror(cache: Path, archives: Path, missing: Sequence[str], before: Installed,
                 run_command: RunCommand, stream_command: StreamCommand) -> None:
    """套件站只補缺的那幾支；裝完把這一跑新裝或換了版本的每一支安裝包存進快取目錄。"""
    stream_command(['sudo', 'apt-get', 'update', '-q'])
    stream_command(['sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', *missing])
    after = _installed(run_command)
    changed = sorted(key for key, (version, status) in after.items()
                     if status == INSTALLED and before.get(key) != (version, status))
    if not changed:
        raise ValueError('apt 說裝完了，dpkg 資料庫卻沒有任何一支新裝或換版本')
    cache.mkdir(parents=True, exist_ok=True)
    for stale in cache.glob('*.deb'):
        stale.unlink()
    for package, architecture in changed:
        version = after[(package, architecture)][0]
        source = archives / _archive_name(package, version, architecture)
        if not source.is_file():
            raise ValueError(f'{package}:{architecture}={version} 裝上了，archives 卻沒有它的安裝包，快取存不了')
        shutil.copyfile(source, cache / source.name)
        note(f'DEB\t{source.name}\t{source.stat().st_size}')
        if (package, architecture) in before:
            note(f'UPGRADED\t{package}:{architecture}\t{before[(package, architecture)][0]} → {version}')
    note(f'MISS\t走套件站補了 {len(changed)} 支，已放進快取目錄等未命中那一步存起來')


def install(runner_temp: Path, archives: Path, run_command: RunCommand, stream_command: StreamCommand) -> None:
    """只補映像缺的；命中走 dpkg、未命中走套件站並留安裝包；最後核清單每一支都裝好。"""
    native = run_command(['dpkg', '--print-architecture']).strip()
    if not native:
        raise ValueError('dpkg 沒有傳回本機架構')
    before = _installed(run_command)
    missing = [package for package in PACKAGES if package not in _present(before, native)]
    cache = runner_temp / CACHE_SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    if not missing:
        note(f'映像上 {len(PACKAGES)} 支都在，不裝、不連套件站')
    else:
        note(f'映像缺 {len(missing)} 支：{"、".join(missing)}；已裝的不升級')
        if not _from_cache(cache, missing, run_command, stream_command):
            _from_mirror(cache, archives, missing, before, run_command, stream_command)
    present = _present(_installed(run_command), native)
    absent = [package for package in PACKAGES if package not in present]
    if absent:
        raise ValueError(f'裝完仍缺：{"、".join(absent)}')
    # 清單永遠在：映像什麼都不缺時快取目錄也不是空的（官方快取不收空目錄），內容看得出這一跑補了什麼。
    manifest = {'packages': list(PACKAGES), 'missing': missing,
                'debs': sorted(path.name for path in cache.glob('*.deb'))}
    (cache / MANIFEST_FILENAME).write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    for package in PACKAGES:
        note(f'PACKAGE\t{package}\t{INSTALLED}')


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
