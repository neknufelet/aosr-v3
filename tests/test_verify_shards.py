"""分片登記簿的格式契約；壞輸入必須說出欄位與實際值。"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import re

import pytest

from governance.exit_codes import ToolBroken
from governance.verify_shards import load_registry

REGISTRY = '''schema = 2
shards = ["shard-a", "shard-b"]
collectors = ["collect-1", "collect-2"]
unregistered = "path-hash"
[evidence]
dir = "governance/receipts/shard"
expected = "expected.jsonl"
args = "pytest.args"
junit = "junit.xml"
manifest = "manifest.json"
[[group]]
name = "control"
shard = "shard-a"
why = "共用控制組"
files = ["tests/test_verify_shards.py"]
'''


def write_registry(tmp_path: Path, text: str = REGISTRY) -> Path:
    """每題只把登記簿寫在自己的暫存樹。"""
    path = tmp_path / "verify-shards.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_legal_registry_is_immutable(tmp_path: Path) -> None:
    registry = load_registry(write_registry(tmp_path))
    assert registry.schema == 2
    assert registry.shards == ("shard-a", "shard-b")
    assert registry.collectors == ("collect-1", "collect-2")
    assert registry.unregistered == "path-hash"
    assert registry.evidence.dir == "governance/receipts/shard"
    assert registry.evidence.expected == "expected.jsonl"
    assert registry.evidence.args == "pytest.args"
    assert registry.evidence.junit == "junit.xml"
    assert registry.evidence.manifest == "manifest.json"
    assert registry.groups[0].files == ("tests/test_verify_shards.py",)
    with pytest.raises(FrozenInstanceError):
        setattr(registry, "schema", 2)
    with pytest.raises(FrozenInstanceError):
        setattr(registry.evidence, "args", "other")
    with pytest.raises(FrozenInstanceError):
        setattr(registry.groups[0], "shard", "shard-b")


BAD_FIELDS = [
    ("top-extra", "schema = 2", "schema = 2\nextra = 7", "registry"),
    ("top-missing", "schema = 2\n", "", "registry"),
    ("schema-wrong", "schema = 2", "schema = 1", "schema"),
    ("schema-bool", "schema = 2", "schema = true", "schema"),
    ("schema-string", "schema = 2", 'schema = "1"', "schema"),
    ("shards-scalar", '["shard-a", "shard-b"]', '"shard-a"', "shards"),
    ("shards-empty", '["shard-a", "shard-b"]', "[]", "shards"),
    ("shards-duplicate", '["shard-a", "shard-b"]', '["shard-a", "shard-b", "shard-a"]', "shards"),
    ("shards-empty-item", '["shard-a", "shard-b"]', '["shard-a", ""]', "shards"),
    ("shards-blank-item", '["shard-a", "shard-b"]', '["shard-a", "  "]', "shards"),
    ("shards-nonstring", '["shard-a", "shard-b"]', '["shard-a", 7]', "shards"),
    ("collectors-missing", 'collectors = ["collect-1", "collect-2"]\n', '', "registry"),
    ("collectors-scalar", '["collect-1", "collect-2"]', '"collect-1"', "collectors"),
    ("collectors-single", '["collect-1", "collect-2"]', '["collect-1"]', "collectors"),
    ("collectors-duplicate", '["collect-1", "collect-2"]', '["collect-1", "collect-1"]', "collectors"),
    ("collectors-is-a-shard", '["collect-1", "collect-2"]', '["collect-1", "shard-a"]', "collectors"),
    ("unregistered-missing", 'unregistered = "path-hash"\n', '', "registry"),
    ("unregistered-unknown", 'unregistered = "path-hash"', 'unregistered = "missing"', "unregistered"),
    ("unregistered-nonstring", 'unregistered = "path-hash"', 'unregistered = 7', "unregistered"),
    ("evidence-extra", '[evidence]', '[evidence]\nextra = "x"', "evidence"),
    ("evidence-missing", 'args = "pytest.args"\n', '', "evidence"),
    ("evidence-not-table", '[evidence]', '[evidence]', "evidence"),
    ("dir-absolute", 'dir = "governance/receipts/shard"', 'dir = "/tmp/shard"', "evidence.dir"),
    ("dir-parent", 'dir = "governance/receipts/shard"', 'dir = "governance/../shard"', "evidence.dir"),
    ("group-name-duplicate", 'name = "control"', 'name = "control"', "group"),
    ("group-shard-unknown", 'shard = "shard-a"', 'shard = "missing"', "group"),
    ("group-extra", 'name = "control"', 'name = "control"\nextra = "x"', "group"),
    ("group-missing", 'why = "共用控制組"\n', '', "group"),
    ("group-name-empty", 'name = "control"', 'name = ""', "group"),
    ("group-why-empty", 'why = "共用控制組"', 'why = ""', "group"),
    ("files-empty", '["tests/test_verify_shards.py"]', '[]', "files"),
    ("files-scalar", '["tests/test_verify_shards.py"]', '"tests/test_verify_shards.py"', "files"),
    ("files-nonstring", '["tests/test_verify_shards.py"]', '[7]', "files"),
    ("files-duplicate", '["tests/test_verify_shards.py"]', '["tests/test_verify_shards.py", "tests/test_verify_shards.py"]', "files"),
    ("files-outside", '["tests/test_verify_shards.py"]', '["governance/exit_codes.py"]', "files"),
    ("files-helper", '["tests/test_verify_shards.py"]', '["tests/conftest.py"]', "files"),
    ("files-extension", '["tests/test_verify_shards.py"]', f'["{Path("tests") / "test_probe.txt"}"]', "files"),
    ("files-parent", '["tests/test_verify_shards.py"]', f'["{Path("tests") / ".." / "test_verify_shards.py"}"]', "files"),
    ("files-absolute", '["tests/test_verify_shards.py"]', f'["{Path("/") / "tests" / "test_verify_shards.py"}"]', "files"),
    ("files-two-groups", 'name = "control"', 'name = "control"', "files"),
    ("expected-nul", 'expected = "expected.jsonl"', 'expected = "expected\\u0000.txt"', "evidence.expected"),
    ("dir-double-slash", 'dir = "governance/receipts/shard"', 'dir = "governance//receipts/shard"', "evidence.dir"),
    ("dir-dot-prefix", 'dir = "governance/receipts/shard"', 'dir = "./governance/receipts/shard"', "evidence.dir"),
    ("files-double-slash", '["tests/test_verify_shards.py"]', '["tests//test_verify_shards.py"]', "files"),
    ("files-dot-prefix", '["tests/test_verify_shards.py"]', '["./tests/test_verify_shards.py"]', "files"),
    ("files-trailing-slash", '["tests/test_verify_shards.py"]', '["tests/test_verify_shards.py/"]', "files"),
    ("files-nul", '["tests/test_verify_shards.py"]', '["tests/test_verify_shards\\u0000.py"]', "files"),
]


@pytest.mark.parametrize("case,old,new,field", BAD_FIELDS, ids=[item[0] for item in BAD_FIELDS])
def test_bad_registry_field(tmp_path: Path, case: str, old: str, new: str, field: str) -> None:
    text = REGISTRY.replace(old, new)
    if case == "evidence-not-table":
        text = REGISTRY.split("[evidence]")[0] + 'evidence = "x"\n' + "[[group]]" + REGISTRY.split("[[group]]")[1]
    if case in {"group-name-duplicate", "files-two-groups"}:
        name, file = ("control", "tests/test_shard_seal.py") if case == "group-name-duplicate" else ("other", "tests/test_verify_shards.py")
        text += f'\n[[group]]\nname = "{name}"\nshard = "shard-b"\nwhy = "另一群"\nfiles = ["{file}"]\n'
    if field == "files":
        field = "group[1].files" if case == "files-two-groups" else "group[0].files"
    with pytest.raises(ToolBroken, match="^" + re.escape(field)) as error:
        load_registry(write_registry(tmp_path, text))
    assert ":" in str(error.value)


@pytest.mark.parametrize("field", ["dir", "expected", "args", "junit", "manifest"])
@pytest.mark.parametrize("value", ['""', '"  "', '7'])
def test_evidence_requires_nonempty_strings(tmp_path: Path, field: str, value: str) -> None:
    lines = [f"{field} = {value}" if line.startswith(f"{field} =") else line for line in REGISTRY.splitlines()]
    with pytest.raises(ToolBroken, match=f"evidence.{field}"):
        load_registry(write_registry(tmp_path, "\n".join(lines)))


@pytest.mark.parametrize("field", ["expected", "args", "junit", "manifest"])
def test_evidence_filename_cannot_have_directory(tmp_path: Path, field: str) -> None:
    lines = [f'{field} = "nested/file"' if line.startswith(f"{field} =") else line for line in REGISTRY.splitlines()]
    with pytest.raises(ToolBroken, match=f"evidence.{field}"):
        load_registry(write_registry(tmp_path, "\n".join(lines)))


def test_real_registry_paths_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    registry = load_registry(root / "governance" / "verify-shards.toml")
    for group in registry.groups:
        for file in group.files:
            assert (root / file).is_file(), file
    for spread in registry.spread:
        for file in spread.files:
            assert (root / file).is_file(), file


@pytest.mark.parametrize("text", [None, "not toml = ["])
def test_registry_unreadable(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "missing.toml" if text is None else write_registry(tmp_path, text)
    with pytest.raises(ToolBroken):
        load_registry(path)


def test_registry_path_with_nul_is_tool_broken(tmp_path: Path) -> None:
    with pytest.raises(ToolBroken, match="讀不開"):
        load_registry(tmp_path / "bad\x00registry.toml")


def test_group_must_be_list(tmp_path: Path) -> None:
    text = REGISTRY.split('[evidence]')[0] + 'group = "x"\n[evidence]' + REGISTRY.split('[evidence]')[1].split('[[group]]')[0]
    with pytest.raises(ToolBroken, match='^group:'):
        load_registry(write_registry(tmp_path, text))


@pytest.mark.parametrize('field', ['dir', 'expected', 'args', 'junit', 'manifest'])
def test_each_evidence_key_is_required(tmp_path: Path, field: str) -> None:
    text = '\n'.join(line for line in REGISTRY.splitlines() if not line.startswith(f'{field} ='))
    with pytest.raises(ToolBroken, match='^evidence:'):
        load_registry(write_registry(tmp_path, text))


def test_unregistered_hash_matches_independent_digest() -> None:
    """抓摘要截取、端序、片序或編碼植錯。"""
    import hashlib
    from governance import verify_shards

    shards = ('shard-a', 'shard-b', 'shard-c')
    for file in (str(Path('tests') / 'test_new.py'), str(Path('tests') / 'engine' / 'test_new.py'), str(Path('tests') / 'test_新.py')):
        expected = shards[int.from_bytes(hashlib.sha256(file.encode('utf-8')).digest()[:8], 'big') % len(shards)]
        assert verify_shards.unregistered_shard(file, shards) == expected


def test_unregistered_hash_partitions_and_group_overrides(tmp_path: Path) -> None:
    """抓新檔全落同片、群登記失效與改名沿用舊片。"""
    import hashlib
    from governance.verify_shards import shard_args

    files = [f'tests/test_probe_{index}.py' for index in range(64)]
    shards = ('shard-a', 'shard-b')
    expected = {file: shards[int.from_bytes(hashlib.sha256(file.encode()).digest()[:8], 'big') % len(shards)] for file in files}
    pinned = next(file for file in files if expected[file] == 'shard-b')
    registry = load_registry(write_registry(tmp_path, REGISTRY.replace('tests/test_verify_shards.py', pinned)))
    expected[pinned] = 'shard-a'
    for shard in shards:
        selected = set(shard_args(files, registry, shard).splitlines())
        assert selected == {file for file, assigned in expected.items() if assigned == shard}
        assert selected
    original = next(file for file in files if file != pinned and expected[file] == 'shard-a')
    renamed = next(file for file in files if file != pinned and expected[file] == 'shard-b')
    renamed_files = [file for file in files if file != original]
    assert original not in shard_args(renamed_files, registry, 'shard-a').splitlines()
    assert renamed in shard_args(renamed_files, registry, 'shard-b').splitlines()


def test_head_start_is_optional_and_read_as_seconds(tmp_path: Path) -> None:
    """沒寫 [head_start] 就是空的；寫了就依片名排好、秒數換成浮點。"""
    assert load_registry(write_registry(tmp_path)).head_start == ()
    text = REGISTRY + '[head_start]\nshard-b = 620\nshard-a = 1.5\n'
    assert load_registry(write_registry(tmp_path, text)).head_start == (("shard-a", 1.5), ("shard-b", 620.0))


@pytest.mark.parametrize("body", [
    "",
    "shard-z = 10",
    "shard-b = 0",
    "shard-b = -5",
    "shard-b = true",
    "shard-b = nan",
    "shard-b = inf",
    'shard-b = "620"',
    "shard-b = 1" + "0" * 400,
], ids=["empty", "unknown-shard", "zero", "negative", "bool", "nan", "inf", "string", "overflow"])
def test_bad_head_start_is_tool_broken(tmp_path: Path, body: str) -> None:
    """片名不在 shards、秒數不是有限正數、或寫了空表，都不准悄悄當成零。"""
    with pytest.raises(ToolBroken, match="head_start"):
        load_registry(write_registry(tmp_path, REGISTRY + f"[head_start]\n{body}\n"))


def test_head_start_must_be_a_table(tmp_path: Path) -> None:
    with pytest.raises(ToolBroken, match="head_start"):
        load_registry(write_registry(tmp_path, "head_start = 3\n" + REGISTRY))


CPU = 'AMD EPYC 7763 64-Core Processor'


def test_cpu_speed_is_optional_and_read_as_factors(tmp_path: Path) -> None:
    """#2252：沒寫 [cpu_speed] 就是空的（舊登記簿照讀）；寫了就依機型排好、係數換成浮點。"""
    assert load_registry(write_registry(tmp_path)).cpu_speed == ()
    text = REGISTRY + f'[cpu_speed]\n"{CPU}" = 1.25\n"A" = 1\n'
    assert load_registry(write_registry(tmp_path, text)).cpu_speed == (("A", 1.0), (CPU, 1.25))


@pytest.mark.parametrize("body", [
    "",
    f'"{CPU}" = 0',
    f'"{CPU}" = -1.25',
    f'"{CPU}" = true',
    f'"{CPU}" = nan',
    f'"{CPU}" = inf',
    f'"{CPU}" = "1.25"',
    f'"{CPU}" = 1' + "0" * 400,
    '" " = 1.25',
    f'" {CPU}" = 1.25',
], ids=["empty", "zero", "negative", "bool", "nan", "inf", "string", "overflow", "blank-name", "padded-name"])
def test_bad_cpu_speed_is_tool_broken(tmp_path: Path, body: str) -> None:
    """#2252：係數是除數，不是有限正數就會把秒數除壞；機型名空白或帶頭尾空白永遠比不中，也不准悄悄當成沒登記。"""
    with pytest.raises(ToolBroken, match="cpu_speed"):
        load_registry(write_registry(tmp_path, REGISTRY + f"[cpu_speed]\n{body}\n"))


def test_cpu_speed_must_be_a_table(tmp_path: Path) -> None:
    with pytest.raises(ToolBroken, match="cpu_speed"):
        load_registry(write_registry(tmp_path, "cpu_speed = 3\n" + REGISTRY))


def test_real_registry_cpu_speed_covers_the_measured_machines() -> None:
    """#2252：真登記簿收得到 12-31 量過的七種機型，慢機大於 1、快機小於 1；整張表被清空這一題要紅。"""
    speed = dict(load_registry(Path("governance/verify-shards.toml")).cpu_speed)
    assert len(speed) >= 7
    assert speed[CPU] > 1 > speed["AMD EPYC 9V45 96-Core Processor"]


TIERS_BLOCK = (
    '[tiers]\ndocs = ["docs/*.md"]\ngui = ["src/aosr/gui/*"]\nformats = ["src/aosr/gui/s*.py"]\nshared = ["tests/conftest.py"]\n'
    'always = "tests"\nshared_users = 20\n'
)


def test_tiers_are_optional_and_read_verbatim(tmp_path: Path) -> None:
    """沒寫 [tiers] 就沒有窄檔位（一律全套）；寫了就照抄。"""
    assert load_registry(write_registry(tmp_path)).tiers is None
    tiers = load_registry(write_registry(tmp_path, REGISTRY + TIERS_BLOCK)).tiers
    assert tiers is not None
    assert (tiers.docs, tiers.gui, tiers.shared) == (("docs/*.md",), ("src/aosr/gui/*",), ("tests/conftest.py",))
    assert tiers.formats == ("src/aosr/gui/s*.py",)
    assert (tiers.always, tiers.shared_users) == ("tests", 20)


@pytest.mark.parametrize(("old", "new"), [
    ('docs = ["docs/*.md"]', "docs = []"),
    ('gui = ["src/aosr/gui/*"]', 'gui = "src/aosr/gui/*"'),
    ('shared = ["tests/conftest.py"]\n', ""),
    ('formats = ["src/aosr/gui/s*.py"]\n', ""),
    ('always = "tests"', 'always = "/tests"'),
    ("shared_users = 20", "shared_users = 0"),
    ("shared_users = 20", "shared_users = true"),
    ("shared_users = 20", "shared_users = 20\nskip = 1"),
], ids=["empty", "not-a-list", "missing", "missing-formats", "absolute", "zero", "bool", "unknown-key"])
def test_bad_tiers_are_tool_broken(tmp_path: Path, old: str, new: str) -> None:
    """少一格、空的、形狀不對或多一格，都不准悄悄放窄。"""
    assert TIERS_BLOCK.count(old) == 1
    with pytest.raises(ToolBroken, match="tiers"):
        load_registry(write_registry(tmp_path, REGISTRY + TIERS_BLOCK.replace(old, new)))


SPREAD_BLOCK = (
    '\n[[spread]]\n'
    'name = "heavy-probes"\n'
    'why = "避免同片等鎖"\n'
    'files = ["tests/test_verify_shards.py", "tests/test_shard_timing.py"]\n'
)


def test_spread_is_optional_and_immutable(tmp_path: Path) -> None:
    """沒寫 [[spread]] 就是空的；寫了就是不可變的 Spread tuple。"""
    assert load_registry(write_registry(tmp_path)).spread == ()
    registry = load_registry(write_registry(tmp_path, REGISTRY + SPREAD_BLOCK))
    assert len(registry.spread) == 1
    spread = registry.spread[0]
    assert spread.name == "heavy-probes"
    assert spread.why == "避免同片等鎖"
    assert spread.files == ("tests/test_verify_shards.py", "tests/test_shard_timing.py")
    with pytest.raises(FrozenInstanceError):
        setattr(spread, "name", "other")
    with pytest.raises(FrozenInstanceError):
        setattr(registry, "spread", ())


BAD_SPREADS = [
    ("scalar", "spread = 3\n" + REGISTRY, "spread"),
    ("empty-list", "spread = []\n" + REGISTRY, "spread"),
    ("extra-key", REGISTRY + SPREAD_BLOCK + 'extra = "x"\n', "spread[0]"),
    ("missing-why", REGISTRY + SPREAD_BLOCK.replace('why = "避免同片等鎖"\n', ""), "spread[0]"),
    ("duplicate-name", REGISTRY + SPREAD_BLOCK + SPREAD_BLOCK, "spread[1].name"),
    ("one-file", REGISTRY + SPREAD_BLOCK.replace(
        '["tests/test_verify_shards.py", "tests/test_shard_timing.py"]',
        '["tests/test_verify_shards.py"]',
    ), "spread[0].files"),
    ("duplicate-file", REGISTRY + SPREAD_BLOCK.replace(
        '"tests/test_shard_timing.py"', '"tests/test_verify_shards.py"',
    ), "spread[0].files"),
    ("outside-tests", REGISTRY + SPREAD_BLOCK.replace(
        '"tests/test_shard_timing.py"', '"governance/exit_codes.py"',
    ), "spread[0].files"),
    ("non-test-file", REGISTRY + SPREAD_BLOCK.replace(
        '"tests/test_shard_timing.py"', '"tests/conftest.py"',
    ), "spread[0].files"),
    ("newline-in-name", REGISTRY + SPREAD_BLOCK.replace(
        'name = "heavy-probes"', 'name = "heavy\\nprobes"',
    ), "spread[0].name"),
    ("newline-in-why", REGISTRY + SPREAD_BLOCK.replace(
        'why = "避免同片等鎖"', 'why = "避免\\n等鎖"',
    ), "spread[0].why"),
]


@pytest.mark.parametrize("case,text,field", BAD_SPREADS, ids=[item[0] for item in BAD_SPREADS])
def test_bad_spread_is_tool_broken(tmp_path: Path, case: str, text: str, field: str) -> None:
    """[[spread]] 壞形狀（多鍵、缺鍵、非清單、空清單、重複名、少於 2 檔、重複檔、非 tests/test_*.py）一律丟 ToolBroken。"""
    with pytest.raises(ToolBroken, match="^" + re.escape(field)) as error:
        load_registry(write_registry(tmp_path, text))
    assert ":" in str(error.value), case


def _scan_default_heavy_probe_tests(root: Path) -> set[str]:
    """用 AST 掃描預設收集（非 slow_*.py）會呼叫 heavy_probe_slot() 的考卷檔，含經 _*.py 輔助模組呼叫者。"""
    import ast
    import warnings

    tests_dir = root / "tests"
    all_py = sorted(tests_dir.rglob("*.py"))
    by_mod = {".".join(path.relative_to(root).with_suffix("").parts): path for path in all_py}
    imports: dict[str, set[str]] = {}
    direct_callers: set[str] = set()
    for mod, path in by_mod.items():
        if path.name == "_heavy_probe.py":
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        deps: set[str] = set()
        calls_slot = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    candidate = f"{node.module}.{alias.name}"
                    if candidate in by_mod:
                        deps.add(candidate)
                    elif node.module in by_mod:
                        deps.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in by_mod:
                        deps.add(alias.name)
            elif isinstance(node, ast.Call):
                func = node.func
                if (isinstance(func, ast.Name) and func.id == "heavy_probe_slot") or (
                    isinstance(func, ast.Attribute) and func.attr == "heavy_probe_slot"
                ):
                    calls_slot = True
        imports[mod] = deps
        if calls_slot:
            direct_callers.add(mod)

    helpers = {mod for mod, path in by_mod.items() if path.name.startswith("_") and path.name != "_heavy_probe.py"}

    def reaches_heavy(mod: str, seen: set[str] | None = None) -> bool:
        visited = set() if seen is None else seen
        if mod in visited:
            return False
        visited.add(mod)
        if mod in direct_callers:
            return True
        return any(dep in helpers and reaches_heavy(dep, visited) for dep in imports.get(mod, ()))

    return {
        path.relative_to(root).as_posix()
        for mod, path in by_mod.items()
        if path.name.startswith("test_")
        and path.name != "test_heavy_probes_take_turns.py"
        and reaches_heavy(mod)
    }


def test_real_registry_heavy_probes_spread_is_complete() -> None:
    """#2039：所有預設收集（非 slow_*.py）呼叫 heavy_probe_slot() 的考卷檔都必須登記在 heavy-probes 分散清單，且不多不少。"""
    root = Path(__file__).resolve().parents[1]
    registry = load_registry(root / "governance" / "verify-shards.toml")
    heavy = [item for item in registry.spread if item.name == "heavy-probes"]
    assert len(heavy) == 1, f"預期恰好一份 heavy-probes 分散清單，實際 {[item.name for item in registry.spread]!r}"
    actual = set(heavy[0].files)
    expected = _scan_default_heavy_probe_tests(root)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    assert not missing and not extra, f"heavy-probes 清單不一致；漏登 {missing!r}；多登 {extra!r}"
