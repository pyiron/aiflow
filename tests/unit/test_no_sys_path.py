"""aiflow never changes ``sys.path``.

Node libraries are named by module, never by folder: a process-wide path
change is missed by the subprocesses aiflow starts and lets names shadow each
other.  So no module under ``src/aiflow`` assigns to ``sys.path``, extends it,
calls ``site.addsitedir`` or sets ``PYTHONPATH`` for itself or a child process.
"""

import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "aiflow"

#: The list methods that change ``sys.path`` in place.
_PATH_CHANGES = ("insert", "append", "extend", "remove", "pop", "clear")


def _aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """The names *tree* binds to ``sys``, to ``sys.path`` and to ``site``."""
    sys_names, path_names, site_names = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "sys":
                    sys_names.add(bound)
                elif alias.name == "site":
                    site_names.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            path_names |= {a.asname or a.name for a in node.names if a.name == "path"}
    return sys_names, path_names, site_names


def violations(source: str) -> list[str]:
    """Each change to ``sys.path`` or ``PYTHONPATH`` in *source*, as
    ``"<line>: <what>"``."""
    tree = ast.parse(source)
    sys_names, path_names, site_names = _aliases(tree)

    def is_sys_path(node) -> bool:
        if isinstance(node, ast.Subscript):  # sys.path[:0] = [...]
            return is_sys_path(node.value)
        if isinstance(node, ast.Name):
            return node.id in path_names
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "path"
            and isinstance(node.value, ast.Name)
            and node.value.id in sys_names
        )

    def is_pythonpath(node) -> bool:
        return isinstance(node, ast.Constant) and node.value == "PYTHONPATH"

    found = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if is_sys_path(target):
                    found.append(f"{line}: assigns to sys.path")
                if isinstance(target, ast.Subscript) and is_pythonpath(target.slice):
                    found.append(f"{line}: sets PYTHONPATH")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if is_sys_path(func.value) and func.attr in _PATH_CHANGES:
                found.append(f"{line}: calls sys.path.{func.attr}")
            if (
                func.attr == "addsitedir"
                and isinstance(func.value, ast.Name)
                and func.value.id in site_names
            ):
                found.append(f"{line}: calls site.addsitedir")
            if func.attr in ("setdefault", "putenv", "update", "__setitem__") and any(
                is_pythonpath(arg) for arg in node.args[:1]
            ):
                found.append(f"{line}: sets PYTHONPATH")
        if isinstance(node, ast.Call) and any(
            k.arg == "PYTHONPATH" for k in node.keywords
        ):  # dict(os.environ, PYTHONPATH=...), env.update(PYTHONPATH=...)
            found.append(f"{line}: sets PYTHONPATH")
        if isinstance(node, ast.Dict) and any(is_pythonpath(k) for k in node.keys):
            found.append(f"{line}: sets PYTHONPATH")
    return found


def test_no_module_of_aiflow_changes_sys_path():
    modules = sorted(SRC.rglob("*.py"))
    assert modules, f"no modules found under {SRC}"
    found = [
        f"{path.relative_to(SRC.parent)}:{v}"
        for path in modules
        for v in violations(path.read_text(encoding="utf-8"))
    ]
    assert found == [], "aiflow names libraries by module, never by folder"


@pytest.mark.parametrize(
    "source",
    [
        "import sys\nsys.path = ['x'] + sys.path\n",
        "import sys\nsys.path[:0] = ['x']\n",
        "import sys\nsys.path += ['x']\n",
        "import sys\nsys.path.insert(0, 'x')\n",
        "import sys\nsys.path.append('x')\n",
        "import sys\nsys.path.extend(['x'])\n",
        "import sys\nsys.path.remove('x')\n",
        "import sys\nsys.path.pop(0)\n",
        "import sys\nsys.path.clear()\n",
        "import sys as s\ns.path.insert(0, 'x')\n",
        "from sys import path\npath.insert(0, 'x')\n",
        "import site\nsite.addsitedir('x')\n",
        "import os\nos.environ['PYTHONPATH'] = 'x'\n",
        "env = {}\nenv['PYTHONPATH'] = 'x'\n",
        "env = {'PYTHONPATH': 'x'}\n",
        "import os\nos.environ.setdefault('PYTHONPATH', 'x')\n",
        "import os\nos.putenv('PYTHONPATH', 'x')\n",
        "env = {}\nenv.update(PYTHONPATH='x')\n",
        "import os\nenv = dict(os.environ, PYTHONPATH='x')\n",
    ],
)
def test_every_way_of_changing_the_path_is_found(source):
    assert violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "import sys\nprint(sys.path)\n",
        "import sys\nfound = 'x' in sys.path\n",
        "import os\nvalue = os.environ.get('PYTHONPATH')\n",
        "import os\npath = os.path.join('a', 'b')\n",
    ],
)
def test_reading_the_path_is_not_a_change(source):
    assert violations(source) == []
