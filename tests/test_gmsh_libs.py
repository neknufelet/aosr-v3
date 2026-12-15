"""#1112 的 gmsh 系統函式庫快取契約；dpkg、apt 與套件站一律用替身，檔案只寫 pytest 暫存樹。"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from governance.exit_codes import CLEAN
from governance.status import gmsh_libs
from governance.status.gmsh_libs import CACHE_SUBDIR, INSTALLED, MANIFEST_FILENAME, PACKAGES, main

GLU = 'libglu1-mesa_9.0.2-1.1build1_amd64.deb'
OPENGL = 'libopengl0_1.7.0-1build1_amd64.deb'
DEBS = {GLU: b'glu', OPENGL: b'opengl'}


@pytest.fixture
def environment(tmp_path: Path) -> dict[str, str]:
    return {'ImageOS': 'ubuntu24', 'ImageVersion': '20261129.29.1',
            'GITHUB_OUTPUT': str(tmp_path / 'output'), 'RUNNER_TEMP': str(tmp_path / 'runner')}


def read_key(environment: dict[str, str]) -> str:
    return Path(environment['GITHUB_OUTPUT']).read_text(encoding='utf-8').splitlines()[-1].removeprefix('key=')


def key_for(environment: dict[str, str], architecture: str = 'x86_64') -> str:
    assert main(['key'], environ=environment, architecture=lambda: architecture,
                run_command=forbidden, stream_command=forbidden_stream) == CLEAN
    return read_key(environment)


def forbidden(argv: Sequence[str]) -> str:
    raise AssertionError(f'這條路不該叫外部命令：{argv}')


def forbidden_stream(argv: Sequence[str]) -> None:
    raise AssertionError(f'這條路不該叫安裝命令：{argv}')


def stanza(data: bytes) -> str:
    return f'Package: x\nSHA256: {hashlib.sha256(data).hexdigest()}\n'


class FakeSystem:
    """映像上 gmsh 清單除了 libglu1-mesa 都在；libgomp1 在套件站有新版（12-14 那種情形）。"""

    def __init__(self, archives: Path) -> None:
        self.archives = archives
        self.database = {(package, 'amd64'): ('1.0', INSTALLED) for package in PACKAGES if package != 'libglu1-mesa'}
        self.database[('libgomp1', 'amd64')] = ('14.2.0-4ubuntu2~24.04', INSTALLED)
        self.index = {'libglu1-mesa:amd64=9.0.2-1.1build1': stanza(DEBS[GLU]),
                      'libopengl0:amd64=1.7.0-1build1': stanza(DEBS[OPENGL])}
        self.queried: list[tuple[str, ...]] = []
        self.streamed: list[tuple[str, ...]] = []
        self.dpkg_fails = False
        self.apt_installs_nothing = False
        # 不帶套件名模擬 --fix-broken 的輸出與真的修時的效果；預設沒有破損。
        self.fix_plan = ''
        self.fixed: dict[tuple[str, str], tuple[str, str]] = {}

    def run(self, argv: Sequence[str]) -> str:
        self.queried.append(tuple(argv))
        if list(argv) == ['dpkg', '--print-architecture']:
            return 'amd64\n'
        if list(argv[:2]) == ['dpkg-query', '-W']:
            return ''.join(f'{package}\t{arch}\t{version}\t{status}\n'
                           for (package, arch), (version, status) in self.database.items())
        if list(argv[:2]) == ['apt-get', '-s']:
            assert '--fix-broken' in argv and '--no-remove' in argv and argv[-1] == 'install'
            return self.fix_plan
        if list(argv[:3]) == ['apt-cache', 'show', '--']:
            if argv[3] not in self.index:
                raise subprocess.CalledProcessError(100, list(argv), stderr='E: No packages found\n')
            return self.index[argv[3]]
        raise AssertionError(f'沒預期的查詢：{argv}')

    def stream(self, argv: Sequence[str]) -> None:
        self.streamed.append(tuple(argv))
        if list(argv) == ['sudo', 'apt-get', 'update', '-q']:
            return
        if '--fix-broken' in argv:
            assert argv[-1] == '--no-install-recommends' and '--no-remove' in argv
            self.database.update(self.fixed)
            return
        if list(argv[:5]) == ['sudo', 'apt-get', 'install', '-y', '-q']:
            if self.apt_installs_nothing:
                return
            # 套件站補 libglu1-mesa 時連帶拉它的相依 libopengl0，安裝包留在 archives。
            for name, data in DEBS.items():
                (self.archives / name).write_bytes(data)
                package, version, arch = name.removesuffix('.deb').split('_')
                self.database[(package, arch)] = (version, INSTALLED)
            return
        if list(argv[:4]) == ['sudo', 'dpkg', '-i', '--']:
            if self.dpkg_fails:
                raise subprocess.CalledProcessError(1, list(argv))
            for source in argv[4:]:
                package, version, arch = Path(source).name.removesuffix('.deb').split('_')
                self.database[(package, arch)] = (version, INSTALLED)
            return
        raise AssertionError(f'沒預期的安裝命令：{argv}')


@pytest.fixture
def system(tmp_path: Path) -> FakeSystem:
    archives = tmp_path / 'archives'
    archives.mkdir()
    return FakeSystem(archives)


def install(environment: dict[str, str], system: FakeSystem) -> int:
    return main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=system.stream)


def cache_dir(environment: dict[str, str]) -> Path:
    return Path(environment['RUNNER_TEMP']) / CACHE_SUBDIR


def staging_dir(environment: dict[str, str]) -> Path:
    """封存時先寫的同層暫存路徑。"""
    return cache_dir(environment).with_name(CACHE_SUBDIR + '.staging')


def fill_cache(environment: dict[str, str], debs: dict[str, bytes]) -> None:
    cache = cache_dir(environment)
    cache.mkdir(parents=True)
    for name, data in debs.items():
        (cache / name).write_bytes(data)


def test_package_list_is_the_one_gmsh_needs() -> None:
    """清單搬進模組後一支都沒少（原本九片與夜跑各寫一份的那串）。"""
    assert PACKAGES == ('libglu1-mesa', 'libgl1', 'libxrender1', 'libxcursor1', 'libxfixes3', 'libxext6',
                        'libxft2', 'libfontconfig1', 'libxinerama1', 'libx11-6', 'libgomp1')


def test_key_is_stable_and_separates_image_architecture_and_package_list(
    environment: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = key_for(environment)
    assert key.startswith('gmsh-apt-v1/') and key.endswith('/end')
    assert all(value in key for value in ('ubuntu24', '20261129.29.1', 'x86_64'))
    assert key_for(environment) == key
    others = [key_for({**environment, 'ImageVersion': '20261129.29.2'}), key_for(environment, 'aarch64')]
    monkeypatch.setattr(gmsh_libs, 'PACKAGES', (*PACKAGES, 'libextra'))
    others.append(key_for(environment))
    for other in others:
        assert other != key
        assert not other.startswith(key) and not key.startswith(other)


@pytest.mark.parametrize('field', ['ImageOS', 'ImageVersion', 'CPU 架構'])
def test_key_missing_field_fails_with_its_name(
    environment: dict[str, str], capsys: pytest.CaptureFixture[str], field: str,
) -> None:
    if field in environment:
        environment[field] = ' '
    result = main(['key'], environ=environment, architecture=lambda: '' if field == 'CPU 架構' else 'x86_64',
                  run_command=forbidden, stream_command=forbidden_stream)
    assert result != CLEAN
    assert field in capsys.readouterr().err
    assert not Path(environment['GITHUB_OUTPUT']).exists()


@pytest.mark.parametrize('command,field', [('key', 'GITHUB_OUTPUT'), ('install', 'RUNNER_TEMP')])
def test_required_paths_are_not_guessed(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str], command: str, field: str,
) -> None:
    del environment[field]
    assert main([command], environ=environment, architecture=lambda: 'x86_64', archives=system.archives,
                run_command=system.run, stream_command=system.stream) != CLEAN
    assert field in capsys.readouterr().err
    assert system.streamed == []


def test_miss_installs_only_missing_never_upgrades_installed_and_stashes_new_debs(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """12-14 的紅：整串交給 apt，已裝的 libgomp1 連帶升整套 gcc-14。只准把缺的那一支交給 apt。"""
    gomp = system.database[('libgomp1', 'amd64')]
    assert install(environment, system) == CLEAN
    assert system.streamed == [('sudo', 'apt-get', 'update', '-q'),
                               ('sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', 'libglu1-mesa')]
    assert system.database[('libgomp1', 'amd64')] == gomp
    cache = cache_dir(environment)
    assert {path.name: path.read_bytes() for path in cache.glob('*.deb')} == DEBS
    manifest = json.loads((cache / MANIFEST_FILENAME).read_text(encoding='utf-8'))
    assert manifest == {'packages': list(PACKAGES), 'missing': ['libglu1-mesa'], 'debs': sorted(DEBS)}
    err = capsys.readouterr().err
    assert 'MISS' in err and 'STASHED\t2 支' in err and 'HIT' not in err
    assert f'PACKAGE\tlibglu1-mesa\t9.0.2-1.1build1\t{INSTALLED}' in err


def test_hit_installs_with_dpkg_and_never_touches_apt(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    fill_cache(environment, DEBS)
    assert install(environment, system) == CLEAN
    cache = cache_dir(environment)
    assert system.streamed == [('sudo', 'dpkg', '-i', '--', str(cache / GLU), str(cache / OPENGL))]
    assert system.database[('libglu1-mesa', 'amd64')] == ('9.0.2-1.1build1', INSTALLED)
    assert {path.name: path.read_bytes() for path in cache.glob('*.deb')} == DEBS
    assert list(system.archives.iterdir()) == []
    err = capsys.readouterr().err
    assert 'HIT\t命中快取' in err and '沒連套件站' in err
    assert 'MISS' not in err


def test_hit_and_miss_end_in_the_same_installed_versions(environment: dict[str, str], tmp_path: Path) -> None:
    """命中與未命中兩條路裝出來的 dpkg 資料庫一樣，同一份程式不會在兩種函式庫上跑。"""
    first = FakeSystem(tmp_path / 'a')
    first.archives.mkdir()
    assert install(environment, first) == CLEAN
    second = FakeSystem(tmp_path / 'b')
    second.archives.mkdir()
    assert install(environment, second) == CLEAN
    assert second.streamed[0][:3] == ('sudo', 'dpkg', '-i')
    assert first.database == second.database


@pytest.mark.parametrize('case', ['hash-differs', 'not-in-index', 'version-not-in-index', 'missing-not-covered',
                                  'dpkg-fails'])
def test_untrusted_or_unusable_cache_falls_back_to_mirror_with_reason(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    debs = dict(DEBS)
    reason = {'hash-differs': '雜湊跟索引不同', 'not-in-index': '索引裡查不到',
              'version-not-in-index': '索引裡沒有這一版', 'missing-not-covered': '快取裡沒有 libglu1-mesa',
              'dpkg-fails': 'dpkg 裝快取的包失敗'}[case]
    if case == 'hash-differs':
        debs[GLU] = b'tampered'
    elif case == 'not-in-index':
        del system.index['libglu1-mesa:amd64=9.0.2-1.1build1']
    elif case == 'version-not-in-index':
        system.index['libglu1-mesa:amd64=9.0.2-1.1build1'] = ''
    elif case == 'missing-not-covered':
        del debs[GLU]
    else:
        system.dpkg_fails = True
    fill_cache(environment, debs)
    assert install(environment, system) == CLEAN
    assert system.streamed[-2:] == [('sudo', 'apt-get', 'update', '-q'),
                                    ('sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', 'libglu1-mesa')]
    assert not cache_dir(environment).exists()
    err = capsys.readouterr().err
    assert reason in err and 'FALLBACK\t丟掉快取' in err and 'HIT\t' not in err


def test_nothing_missing_installs_nothing_and_still_leaves_a_manifest(
    environment: dict[str, str], system: FakeSystem,
) -> None:
    system.database[('libglu1-mesa', 'amd64')] = ('9.0.2-1.1build1', INSTALLED)
    assert install(environment, system) == CLEAN
    assert system.streamed == []
    manifest = json.loads((cache_dir(environment) / MANIFEST_FILENAME).read_text(encoding='utf-8'))
    assert manifest['missing'] == [] and manifest['debs'] == []


def test_still_missing_after_install_fails(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    system.apt_installs_nothing = True
    assert install(environment, system) != CLEAN
    err = capsys.readouterr().err
    assert '裝完仍缺：libglu1-mesa' in err and 'NOT-STASHED' in err


def test_installed_package_without_archive_is_not_stashed_but_the_step_stays_green(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """封存不影響紅綠：存不齊就整個不存（刪掉快取目錄），不留一份不完整的快取給下一跑。"""
    original = system.stream

    def stream_then_drop_archives(argv: Sequence[str]) -> None:
        original(argv)
        for path in system.archives.glob('*.deb'):
            path.unlink()

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream_then_drop_archives) == CLEAN
    assert not cache_dir(environment).exists()
    assert f'NOT-STASHED\tarchives 沒有 {GLU}、{OPENGL}' in capsys.readouterr().err


def test_apt_failure_fails_the_step(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(argv: Sequence[str]) -> None:
        raise subprocess.CalledProcessError(100, list(argv), stderr='E: Failed to fetch')

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=broken) != CLEAN
    assert 'Failed to fetch' in capsys.readouterr().err


def test_dependency_upgraded_by_apt_is_cached_and_reported(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """套件站補缺的時候若連帶升了已裝的一支，那一支也進快取，命中那條路才裝得出同一版。"""
    original = system.stream
    upgraded = 'libx11-6_2.0_amd64.deb'

    def stream_with_upgrade(argv: Sequence[str]) -> None:
        original(argv)
        if 'install' in argv:
            (system.archives / upgraded).write_bytes(b'x11')
            system.database[('libx11-6', 'amd64')] = ('2.0', INSTALLED)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream_with_upgrade) == CLEAN
    assert (cache_dir(environment) / upgraded).read_bytes() == b'x11'
    assert 'UPGRADED\tlibx11-6:amd64\t1.0 → 2.0' in capsys.readouterr().err


@pytest.mark.parametrize('case', ['partial', 'malformed', 'wrong-arch', 'absent'])
def test_any_cache_problem_discards_the_cache_and_falls_back_green(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    """#1950 審查第 1 輪的探針：快取用不了或只裝一半時丟掉快取走套件站，回退成功就綠（修前四種都回 1）。"""
    debs = dict(DEBS)
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        if case == 'partial' and 'dpkg' in argv:
            # dpkg 裝到一半：相依那支裝上了、主角沒裝上；套件站那條路就不會再下載相依那支。
            system.database[('libopengl0', 'amd64')] = ('1.7.0-1build1', INSTALLED)
            raise subprocess.CalledProcessError(1, list(argv))
        original(argv)
        if case == 'partial' and 'install' in argv:
            (system.archives / OPENGL).unlink()
        if case == 'absent' and 'dpkg' in argv:
            del system.database[('libglu1-mesa', 'amd64')]

    if case == 'malformed':
        debs['bad.deb'] = b''
    if case == 'wrong-arch':
        debs[GLU.replace('amd64', 'i386')] = debs.pop(GLU)
        system.index['libglu1-mesa:i386=9.0.2-1.1build1'] = stanza(DEBS[GLU])
    fill_cache(environment, debs)
    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) == CLEAN
    assert system.database[('libglu1-mesa', 'amd64')] == ('9.0.2-1.1build1', INSTALLED)
    assert system.streamed[-1] == ('sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', 'libglu1-mesa')
    assert not cache_dir(environment).exists()
    err = capsys.readouterr().err
    reason = {'partial': 'dpkg 裝快取的包失敗', 'malformed': 'bad.deb\t檔名認不出',
              'wrong-arch': '架構 i386 不是本機的 amd64', 'absent': 'dpkg 裝完快取的包仍缺 libglu1-mesa'}[case]
    assert reason in err and 'FALLBACK\t丟掉快取' in err and 'HIT\t' not in err


def test_cache_from_an_older_mirror_version_is_used_and_its_version_is_printed(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """探針 drift：索引仍認得快取那一版時照用、不另承諾跟套件站最新版一致，裝了哪一版要印出來。"""
    old = 'libglu1-mesa_8_amd64.deb'
    system.index['libglu1-mesa:amd64=8'] = stanza(b'old')
    fill_cache(environment, {old: b'old', OPENGL: DEBS[OPENGL]})
    assert install(environment, system) == CLEAN
    err = capsys.readouterr().err
    assert f'RESTORED\t{old}' in err
    assert f'PACKAGE\tlibglu1-mesa\t8\t{INSTALLED}' in err


def test_blank_native_architecture_fails_before_touching_anything(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """探針 blank-arch：dpkg 講不出本機架構就判斷不了哪一支裝好了，什麼都不動、明確紅。"""
    fill_cache(environment, DEBS)

    def run(argv: Sequence[str]) -> str:
        return '' if argv[0] == 'dpkg' else system.run(argv)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=run, stream_command=system.stream) != CLEAN
    assert system.streamed == []
    assert sorted(path.name for path in cache_dir(environment).glob('*.deb')) == sorted(DEBS)
    assert '沒有傳回本機架構' in capsys.readouterr().err


def test_unreadable_cache_file_falls_back_green(
    environment: dict[str, str], system: FakeSystem, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """複審第 2 輪探針 dangling：檔名在、檔讀不到（斷掉的連結）算快取不能用，丟掉快取走套件站（修前直接紅 Errno 2）。"""
    fill_cache(environment, DEBS)
    (cache_dir(environment) / GLU).unlink()
    (cache_dir(environment) / GLU).symlink_to(tmp_path / 'gone')
    assert install(environment, system) == CLEAN
    assert system.streamed[-1] == ('sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', 'libglu1-mesa')
    err = capsys.readouterr().err
    assert f'SKIPPED\t{GLU}\t讀不到' in err and 'FALLBACK\t丟掉快取' in err


def test_stash_copy_failure_leaves_no_partial_cache_and_stays_green(
    environment: dict[str, str], system: FakeSystem, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """複審第 2 輪探針 copy：第二支複製失敗時不留第一支在快取目錄（修前紅、留下 libglu1-mesa）。"""
    original = shutil.copyfile

    def copy(source: Path, target: Path) -> object:
        if Path(source).name == OPENGL:
            raise OSError('copy failed')
        return original(source, target)

    monkeypatch.setattr(shutil, 'copyfile', copy)
    assert install(environment, system) == CLEAN
    cache = cache_dir(environment)
    assert not cache.exists() and not cache.with_name(cache.name + '.staging').exists()
    assert 'NOT-STASHED\t複製安裝包失敗' in capsys.readouterr().err


def test_stash_rename_failure_cleans_up_and_stays_green(
    environment: dict[str, str], system: FakeSystem, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#1956 A：複製都成功、最後換成正式目錄那一下改名失敗，套件已裝齊就要綠（修前紅、留下暫存目錄）。"""
    original = Path.rename
    refused: list[Path] = []

    def rename(self: Path, target: Path) -> Path:
        if Path(target) != cache_dir(environment):
            return original(self, target)
        refused.append(self)
        raise OSError('rename failed')

    monkeypatch.setattr(Path, 'rename', rename)
    assert install(environment, system) == CLEAN
    assert refused == [staging_dir(environment)]
    assert not cache_dir(environment).exists() and not staging_dir(environment).exists()
    err = capsys.readouterr().err
    assert 'NOT-STASHED\t' in err and 'rename failed' in err and 'NOTE: STASHED\t' not in err
    assert f'PACKAGE\tlibglu1-mesa\t9.0.2-1.1build1\t{INSTALLED}' in err


@pytest.mark.parametrize('kind', ['file', 'dangling-link', 'directory'])
def test_stale_staging_path_is_cleared_before_stashing(
    environment: dict[str, str], system: FakeSystem, tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str,
) -> None:
    """#1956 A／B：同名暫存路徑已經在（普通檔、斷掉的連結、上次留下的目錄）就先清掉再照常封存，舊東西不混進快取。"""
    staging = staging_dir(environment)
    staging.parent.mkdir()
    if kind == 'file':
        staging.write_text('舊的', encoding='utf-8')
    elif kind == 'dangling-link':
        staging.symlink_to(tmp_path / 'gone')
    else:
        staging.mkdir()
        (staging / 'stale_1_amd64.deb').write_bytes(b'stale')
    assert install(environment, system) == CLEAN
    assert not staging.exists() and not staging.is_symlink()
    assert sorted(path.name for path in cache_dir(environment).iterdir()) == sorted([*DEBS, MANIFEST_FILENAME])
    assert 'NOTE: STASHED\t2 支' in capsys.readouterr().err


def test_stale_staging_that_cannot_be_cleared_prints_why_and_stays_green(
    environment: dict[str, str], system: FakeSystem, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#1956 A：舊暫存目錄清不掉時不封存、印出清不掉的原因、照樣綠，也不說成已經刪掉。"""
    staging = staging_dir(environment)
    staging.mkdir(parents=True)

    def rmtree(path: Path, ignore_errors: bool = False) -> None:
        assert Path(path) == staging
        if not ignore_errors:
            raise PermissionError(13, 'Permission denied', str(path))

    monkeypatch.setattr(shutil, 'rmtree', rmtree)
    assert install(environment, system) == CLEAN
    assert not cache_dir(environment).exists()
    err = capsys.readouterr().err
    assert 'NOT-STASHED\t' in err and f'{staging.name} 清不掉：[Errno 13] Permission denied' in err
    assert '快取目錄已刪' not in err and 'NOTE: STASHED\t' not in err


def test_first_run_without_cache_never_simulates_a_repair(environment: dict[str, str], system: FakeSystem) -> None:
    """#1956 B：沒有快取就沒跑過 dpkg、沒有半套要修，不准先模擬修相依；映像自帶的破損計畫也不該擋這條路。"""
    system.fix_plan = 'Remv libfoo [1.0]\n'
    assert install(environment, system) == CLEAN
    assert ('dpkg', '--print-architecture') in system.queried
    assert [argv for argv in system.queried if argv[0] == 'apt-get'] == []
    assert not any('--fix-broken' in argv for argv in system.streamed)


def test_dpkg_error_with_everything_installed_does_not_touch_the_mirror(
    environment: dict[str, str], system: FakeSystem,
) -> None:
    """複審第 2 輪探針 all-installed-error：dpkg 回錯但清單 11 支都裝好了，就不連套件站，綠。"""
    fill_cache(environment, DEBS)
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        original(argv)
        if 'dpkg' in argv:
            raise subprocess.CalledProcessError(1, list(argv))

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) == CLEAN
    assert [argv[:3] for argv in system.streamed] == [('sudo', 'dpkg', '-i')]


@pytest.mark.parametrize('case', ['apt-fails', 'apt-installs-nothing'])
def test_fallback_failure_is_red(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    """複審第 2 輪探針 fallback-fail／fallback-absent：回退也失敗才紅。"""
    system.dpkg_fails = True
    system.apt_installs_nothing = case == 'apt-installs-nothing'
    fill_cache(environment, DEBS)
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        if case == 'apt-fails' and tuple(argv[:3]) == ('sudo', 'apt-get', 'install'):
            raise subprocess.CalledProcessError(100, list(argv))
        original(argv)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) != CLEAN
    err = capsys.readouterr().err
    assert ('returned non-zero exit status 100' if case == 'apt-fails' else '裝完仍缺：libglu1-mesa') in err


def test_fallback_recomputes_what_is_still_missing(environment: dict[str, str], system: FakeSystem) -> None:
    """複審第 2 輪探針 two-missing：原本缺兩支、dpkg 失敗前裝上一支，回退只補還缺的那一支（沿用舊缺項要紅）。"""
    del system.database[('libgl1', 'amd64')]
    debs = {**DEBS, 'libgl1_1_amd64.deb': b'gl'}
    system.index['libgl1:amd64=1'] = stanza(b'gl')
    fill_cache(environment, debs)
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        if 'dpkg' in argv:
            system.database[('libgl1', 'amd64')] = ('1', INSTALLED)
            raise subprocess.CalledProcessError(1, list(argv))
        original(argv)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) == CLEAN
    assert system.streamed[-1] == ('sudo', 'apt-get', 'install', '-y', '-q', '--no-install-recommends', 'libglu1-mesa')


def test_unpacked_main_package_with_missing_dependency_is_repaired_first(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """複審第 2 輪第 4 點：主套件已解開、缺清單外相依時，點名主套件的 install 會回 100；
    先不帶套件名修相依（只新裝與設定），修完清單齊了就不再點名安裝。模擬輸出照 apt 2.8.4 的格式。"""
    fill_cache(environment, DEBS)
    system.fix_plan = ('Inst libopengl0 (1.7.0-1build1 Ubuntu:24.04/noble [amd64])\n'
                       'Conf libopengl0 (1.7.0-1build1 Ubuntu:24.04/noble [amd64])\n'
                       'Conf libglu1-mesa (9.0.2-1.1build1 Ubuntu:24.04/noble [amd64])\n')
    system.fixed = {('libopengl0', 'amd64'): ('1.7.0-1build1', INSTALLED),
                    ('libglu1-mesa', 'amd64'): ('9.0.2-1.1build1', INSTALLED)}
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        if 'dpkg' in argv:
            system.database[('libglu1-mesa', 'amd64')] = ('9.0.2-1.1build1', 'install ok unpacked')
            raise subprocess.CalledProcessError(1, list(argv))
        if tuple(argv[:3]) == ('sudo', 'apt-get', 'install') and '--fix-broken' not in argv:
            raise subprocess.CalledProcessError(100, list(argv), stderr='E: Unmet dependencies.')
        original(argv)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) == CLEAN
    assert system.streamed[-2:] == [('sudo', 'apt-get', 'update', '-q'),
                                    ('sudo', 'apt-get', 'install', '-y', '-q', '--fix-broken', '--no-remove',
                                     '--no-install-recommends')]
    assert 'REPAIR\tInst libopengl0' in capsys.readouterr().err


def test_repair_plan_that_only_configures_is_carried_out(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str],
) -> None:
    """#1956 B：相依都在、主套件只差設定時，計畫裡只有 Conf；這也是破損，要照修，不准當成沒事略過。"""
    fill_cache(environment, DEBS)
    system.fix_plan = 'Conf libglu1-mesa (9.0.2-1.1build1 Ubuntu:24.04/noble [amd64])\n'
    system.fixed = {('libglu1-mesa', 'amd64'): ('9.0.2-1.1build1', INSTALLED)}
    original = system.stream

    def stream(argv: Sequence[str]) -> None:
        if 'dpkg' in argv:
            system.database[('libopengl0', 'amd64')] = ('1.7.0-1build1', INSTALLED)
            system.database[('libglu1-mesa', 'amd64')] = ('9.0.2-1.1build1', 'install ok unpacked')
            raise subprocess.CalledProcessError(1, list(argv))
        original(argv)

    assert main(['install'], environ=environment, archives=system.archives,
                run_command=system.run, stream_command=stream) == CLEAN
    assert system.streamed == [('sudo', 'apt-get', 'update', '-q'),
                               ('sudo', 'apt-get', 'install', '-y', '-q', '--fix-broken', '--no-remove',
                                '--no-install-recommends')]
    assert 'REPAIR\tConf libglu1-mesa' in capsys.readouterr().err


@pytest.mark.parametrize('line', ['Inst libstdc++6 [14.2.0-4ubuntu2~24.04] (14.2.0-4ubuntu2~24.04.2 Ubuntu [amd64])',
                                  'Remv libfoo [1.0]', 'Purg libfoo [1.0]'])
def test_repair_that_would_upgrade_or_remove_is_refused_red(
    environment: dict[str, str], system: FakeSystem, capsys: pytest.CaptureFixture[str], line: str,
) -> None:
    """修相依若要升級或移除（連設定檔清掉的 Purg 也算）已裝的套件就不修、這一步紅；不准把只補缺的變成連帶升級。"""
    system.dpkg_fails = True
    system.fix_plan = f'Inst libopengl0 (1.7.0-1build1 Ubuntu:24.04/noble [amd64])\n{line}\n'
    fill_cache(environment, DEBS)
    assert install(environment, system) != CLEAN
    assert not any('--fix-broken' in argv for argv in system.streamed)
    assert '修相依會升級或移除已裝的套件' in capsys.readouterr().err
