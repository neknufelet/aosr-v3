"""Materials 建好之後不准原地改兩張牆面表（#608 邊界核對）：constant_impedances 是快取，原地改了反射乘積會沿用舊阻抗。

正式流程不這樣用（三個建立點都當場新建字典、只在同一支函式裡用）；這裡掃全部產品程式，任何地方原地改
``walls``／``wall_grids`` 就紅，並考「要換材料就建新的」那條路拿到的是新的快取。真的改成唯讀映射會換物理身分，
跟下一次換物理身分的改動同批做。

後半另掃一件事：固定材料 ``ConstantImpedance`` 在材料層以外只有一個出生地，連同掃描本身的正反對照。
"""
import ast
import dataclasses
from pathlib import Path

import pytest

from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.amplitude import Materials

SRC = Path(__file__).resolve().parents[2] / "src" / "aosr"
GUARDED = {"walls", "wall_grids"}
MUTATORS = {"update", "pop", "popitem", "clear", "setdefault", "__setitem__", "__delitem__"}


def _guarded(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr in GUARDED


def _mutations(tree: ast.Module) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        lines.extend(target.lineno for target in targets
                     if isinstance(target, ast.Subscript) and _guarded(target.value))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS
                and _guarded(node.func.value)):
            lines.append(node.lineno)
    return lines


def test_no_product_code_mutates_material_tables_in_place() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert files
    found = {str(path.relative_to(SRC)): lines for path in files
             if (lines := _mutations(ast.parse(path.read_text(encoding="utf-8"))))}
    assert found == {}


def test_the_guard_sees_in_place_mutations() -> None:
    """掃描本身要咬得到：直接寫幾種原地改法，每一種都要被認出來。"""
    sample = ("m.walls['ceiling'] = (1j,)\nm.wall_grids['floor'] = g\ndel m.walls['x']\nm.walls.update(other)\n"
              "m.wall_grids.pop('x')\nm.walls['x'] += (1,)\n")
    assert sorted(_mutations(ast.parse(sample))) == [1, 2, 3, 4, 5, 6]


def test_a_new_materials_gets_a_fresh_cache() -> None:
    """要換材料就建新的：dataclasses.replace 的新物件重算 constant_impedances，不沿用舊快取。"""
    first = Materials(rho_c=400.0, frequencies_hz=(100.0, 200.0), walls={"ceiling": (1000 + 0j, 1000 + 0j)})
    assert first.constant_impedances == {"ceiling": 1000 + 0j}
    second = dataclasses.replace(first, walls={"ceiling": (2000 + 0j, 2000 + 0j)}, wall_grids=None)
    assert second.constant_impedances == {"ceiling": 2000 + 0j}
    assert first.constant_impedances == {"ceiling": 1000 + 0j}


# ---- 固定材料只有一個出生地（#2249 從材料流大檔搬來） ----


CONSTANT_FIELDS = frozenset(ConstantImpedance.model_fields) - {"kind"}


def _skipped_nodes(tree: ast.AST) -> set[int]:
    """型別註記、isinstance／issubclass 第二個引數、cast 第一個引數、型別比較與 type 陳述式只是在讀型別，不建材料。"""
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and len(node.args) == 2 and _called(node) in {"isinstance", "issubclass"}:
            roots.append(node.args[1])
        elif isinstance(node, ast.Call) and node.args and _called(node) == "cast":
            roots.append(node.args[0])
        elif isinstance(node, ast.Compare) and all(isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))
                                                   for op in node.ops):
            roots += [side for side in (node.left, *node.comparators) if isinstance(side, (ast.Name, ast.Attribute))]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            roots += [arg.annotation for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                                                 node.args.vararg, node.args.kwarg) if arg and arg.annotation]
            roots += [node.returns] if node.returns else []
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
        elif isinstance(node, ast.TypeAlias):
            roots.append(node.value)
    return set().union(*(_reads_without_calls(root) for root in roots))


def _reads_without_calls(root: ast.AST) -> set[int]:
    """只排除到呼叫為止：`ConstantImpedance(...).kind == m.kind`、`issubclass(t, type(ConstantImpedance(...)))` 裡的建構照掃。"""
    found: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if not isinstance(node, ast.Call):
            found.add(id(node))
            stack.extend(ast.iter_child_nodes(node))
    return found


def _called(node: ast.Call) -> str:
    return node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""


def _rebuilds_constant(node: ast.AST, names: set[str]) -> bool:
    """提到固定材料型別（直接呼叫、別名、模組屬性、partial、model_validate／model_construct），或寫出它的物理欄位名
    （關鍵字引數、字典鍵、model_copy 的 update，不論字典是當場寫、先存變數還是用 dict(...) 建）。"""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        return node.attr in names
    if isinstance(node, ast.keyword):
        return node.arg in CONSTANT_FIELDS
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in CONSTANT_FIELDS


def _birthplaces(source: str, label: str) -> set[tuple[str, str]]:
    tree = ast.parse(source)
    names = {"ConstantImpedance"} | {alias.asname or alias.name for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) for alias in node.names if alias.name == "ConstantImpedance"}
    owners = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    skipped = _skipped_nodes(tree)
    places = set()
    for node in ast.walk(tree):
        if id(node) in skipped or not _rebuilds_constant(node, names):
            continue
        owner: ast.AST = node
        scope = []
        while owner in owners:
            owner = owners[owner]
            if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.append(owner.name)
        places.add((label, ".".join(reversed(scope)) or "<module>"))
    return places


def test_constant_material_has_one_birthplace() -> None:
    """下游再建 ConstantImpedance 即紅；比較位置集合，不比較呼叫數量。"""
    root = Path(__file__).resolve().parents[2] / "src" / "aosr"
    actual = set().union(*(_birthplaces(path.read_text(encoding="utf-8"), path.relative_to(root.parent.parent).as_posix())
                          for path in root.rglob("*.py") if path.relative_to(root).parts[0] != "materials"))
    # #2000 起輸入那一半住 report_input（report_io 只轉出同名、不再自己建）。
    assert actual == {("src/aosr/physics/report_input.py", "solver_inputs")}


_IMPORT = "from aosr.materials.construction_models import ConstantImpedance\n"


@pytest.mark.parametrize("source", (
    _IMPORT + "def f():\n    return ConstantImpedance(impedance_pa_s_m=1.)\n",
    "from aosr.materials.construction_models import ConstantImpedance as C\ndef f():\n    return C(impedance_pa_s_m=1.)\n",
    "from aosr.materials import construction_models as m\ndef f():\n    return m.ConstantImpedance(impedance_pa_s_m=1.)\n",
    _IMPORT + "from functools import partial\ndef f():\n    return partial(ConstantImpedance, impedance_pa_s_m=1.)()\n",
    _IMPORT + "def f():\n    return ConstantImpedance.model_validate({'impedance_pa_s_m': 1.})\n",
    _IMPORT + "def f():\n    return ConstantImpedance.model_construct(impedance_pa_s_m=1.)\n",
    _IMPORT + "def f():\n    make = ConstantImpedance\n    return make(impedance_pa_s_m=1.)\n",
    "def f(material):\n    return material.model_copy(update={'impedance_pa_s_m': 2.})\n",
    "def f(material):\n    update = {'impedance_pa_s_m': 2.}\n    return material.model_copy(update=update)\n",
    "def f(material):\n    return material.model_copy(update=dict(impedance_pa_s_m=2.))\n",
    _IMPORT + "def f(m):\n    return m == ConstantImpedance.model_validate({'kind': 'constant'})\n",
    _IMPORT + "def f(m):\n    return ConstantImpedance(impedance_pa_s_m=2.).kind == m.kind\n",
    _IMPORT + "def f(m):\n    return issubclass(type(m), type(ConstantImpedance(impedance_pa_s_m=2.)))\n",
), ids=("call", "import-alias", "module-attribute", "partial", "model-validate", "model-construct", "local-alias",
        "copy-with-impedance", "copy-with-stored-dict", "copy-with-dict-call", "compare-with-new",
        "compare-attribute-of-new", "issubclass-of-new"))
def test_birthplace_scan_sees_every_rebuild(source: str) -> None:
    """常見的重建寫法都要落在所在函式；漏掉一種，下游就能繞過唯一出生地。"""
    assert _birthplaces(source, "x.py") == {("x.py", "f")}


@pytest.mark.parametrize("source", (
    _IMPORT + "def f(m):\n    return isinstance(m, ConstantImpedance)\n",
    _IMPORT + "def f(m):\n    return isinstance(m, (int, ConstantImpedance))\n",
    _IMPORT + "def f(m: ConstantImpedance) -> ConstantImpedance:\n    found: ConstantImpedance = m\n    return found\n",
    "def f(view):\n    return view.model_copy(update={'status': 'done'})\n",
    _IMPORT + "def f(m):\n    return type(m) is ConstantImpedance\n",
    _IMPORT + "def f(cls):\n    return issubclass(cls, ConstantImpedance)\n",
    _IMPORT + "from typing import cast\ndef f(m):\n    return cast(ConstantImpedance, m)\n",
    _IMPORT + "type Fixed = ConstantImpedance\ndef f(m):\n    return m.impedance_pa_s_m\n",
), ids=("isinstance", "isinstance-tuple", "annotations", "copy-other-field", "type-identity", "issubclass", "cast",
        "type-statement"))
def test_birthplace_scan_ignores_type_reads(source: str) -> None:
    """只讀型別或複製別的模型不算出生；這一組守住上面那一題不是靠全部都算。"""
    assert _birthplaces(source, "x.py") == set()
