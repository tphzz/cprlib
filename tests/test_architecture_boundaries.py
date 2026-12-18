"""Architectural boundary, zero-dependency, layer, and function-size guard tests for ``cprlib``."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "cprlib"
TESTS_DIR = REPO_ROOT / "tests"
MAX_FUNCTION_LINES = 80
MAX_INTERNAL_FUNCTION_PARAMS = 9
MAX_TEST_FUNCTION_LINES = 120

LAYER_RANK: dict[str, int] = {
    # L0 (rank 0): Package metadata & pure domain models / exceptions
    "_version": 0,
    "_core.__init__": 0,
    "_core.models": 0,
    # L1 (rank 1): Safe I/O, big-endian codecs, format tables, ARCH/plugin codecs, units
    "_core.io": 1,
    "_core.codec": 1,
    "_core.format_tables": 1,
    "_core.plugin_codecs": 1,
    "_core.archive_codec": 1,
    "_core.automation": 1,
    "_core.units": 1,
    # L2R (rank 2): Read-only container, record AST, mixer, arrangement, queries, parser
    "_parsing.__init__": 2,
    "_parsing.container": 2,
    "_parsing.records": 2,
    "_parsing.mixer": 2,
    "_parsing.plugins": 2,
    "_parsing.arrangement": 2,
    "_parsing.archive": 2,
    "_parsing.archive_events": 2,
    "_parsing.archive_timeline": 2,
    "_parsing.graph_export": 2,
    "_parsing.queries": 2,
    "_parsing.settings": 2,
    "_parsing.window_view": 2,
    "_parsing.parser": 2,
    # L2W (rank 3): Binary record/container serializers & synthesis primitives
    "_writing.__init__": 3,
    "_writing.blueprint_helpers": 3,
    "_writing.records": 3,
    "_writing.media": 3,
    "_writing.plugins": 3,
    "_writing.container": 3,
    "_writing.archive": 3,
    "_writing.archive_delete": 3,
    "_writing.automation": 3,
    "_writing.mixer_blueprints": 3,
    "_writing.blueprints": 3,
    "_writing.skeleton": 3,
    # L3 (rank 4): Validated buffer & patchers
    "_patching.__init__": 4,
    "_patching.automation": 4,
    "_patching.document": 4,
    "_patching.events": 4,
    "_patching.mixer": 4,
    "_patching.plugins": 4,
    "_patching.prune": 4,
    "_patching.settings": 4,
    "_patching.tracks": 4,
    "_patching.window_view": 4,
    # L4 (rank 5): High-level orchestration & diagnostics
    "diagnostics": 5,
    "writer": 5,
    "builder": 5,
    "editor": 5,
    # L5 (rank 6): Curated public facades & CLI
    "session": 6,
    "constants": 6,
    "patches": 6,
    "lowlevel": 6,
    "cli": 6,
    "__init__": 6,
}


def _resolve_module_key(candidate: str) -> str | None:
    if candidate in LAYER_RANK:
        return candidate
    if f"{candidate}.__init__" in LAYER_RANK:
        return f"{candidate}.__init__"
    return None


def _resolve_import_targets(mod: str, node: ast.AST) -> list[str]:
    pkg_parts = mod.split(".")[:-1]
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "cprlib":
                targets.append("__init__")
            elif alias.name.startswith("cprlib."):
                resolved = _resolve_module_key(alias.name[len("cprlib.") :])
                if resolved is not None:
                    targets.append(resolved)
    elif isinstance(node, ast.ImportFrom) and node.level > 0:
        up = node.level - 1
        assert up <= len(pkg_parts), f"Relative import escapes cprlib in {mod} at line {node.lineno}"
        base_parts = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
        if node.module:
            cand = ".".join([*base_parts, *node.module.split(".")])
            resolved = _resolve_module_key(cand)
            if resolved is not None:
                targets.append(resolved)
            for alias in node.names:
                sub = _resolve_module_key(f"{cand}.{alias.name}")
                if sub is not None:
                    targets.append(sub)
        else:
            for alias in node.names:
                cand = ".".join([*base_parts, alias.name])
                resolved = _resolve_module_key(cand)
                if resolved is not None:
                    targets.append(resolved)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "cprlib":
        targets.append("__init__")
        for alias in node.names:
            sub = _resolve_module_key(alias.name)
            if sub is not None:
                targets.append(sub)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("cprlib."):
        cand = node.module[len("cprlib.") :]
        resolved = _resolve_module_key(cand)
        if resolved is not None:
            targets.append(resolved)
        for alias in node.names:
            sub = _resolve_module_key(f"{cand}.{alias.name}")
            if sub is not None:
                targets.append(sub)
    return targets


def test_cprlib_is_pure_stdlib_zero_dependencies() -> None:
    """Every module in src/cprlib must import only Python stdlib or cprlib itself."""
    stdlib = sys.stdlib_module_names
    violations: list[str] = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in stdlib and top != "cprlib":
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top not in stdlib and top != "cprlib":
                    violations.append(f"{rel}:{node.lineno} imports {node.module}")
    assert not violations, "Non-stdlib imports in cprlib:\n" + "\n".join(violations)


def test_cprlib_layer_boundaries_and_acyclic_imports() -> None:
    """Enforce 7-tier L0..L5 layering and strict acyclicity across all cprlib modules."""
    actual = {".".join(p.relative_to(PKG_DIR).with_suffix("").parts) for p in PKG_DIR.rglob("*.py")}
    unclassified = sorted(actual - set(LAYER_RANK))
    stale = sorted(set(LAYER_RANK) - actual)
    assert not unclassified, f"Unclassified cprlib modules: {unclassified}"
    assert not stale, f"Stale entries in LAYER_RANK: {stale}"

    adj: dict[str, set[str]] = defaultdict(set)
    violations: list[str] = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        mod = ".".join(path.relative_to(PKG_DIR).with_suffix("").parts)
        src_rank = LAYER_RANK[mod]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            for target in _resolve_import_targets(mod, node):
                if target != mod:
                    adj[mod].add(target)
                if LAYER_RANK[target] > src_rank:
                    violations.append(
                        f"{mod} (rank {src_rank}) -> {target} (rank {LAYER_RANK[target]}) at line {getattr(node, 'lineno', 0)}"
                    )
                if mod.startswith("_writing.") and target.startswith("_parsing."):
                    violations.append(f"L2W {mod} must not import L2R {target} at line {getattr(node, 'lineno', 0)}")
    assert not violations, "Layer boundary violations:\n" + "\n".join(violations)

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node_name: str, stack: list[str]) -> None:
        visiting.add(node_name)
        for nxt in sorted(adj.get(node_name, ())):
            if nxt in visiting:
                raise AssertionError("Import cycle detected: " + " -> ".join([*stack, nxt]))
            if nxt not in visited:
                _dfs(nxt, [*stack, nxt])
        visiting.remove(node_name)
        visited.add(node_name)

    for module in sorted(LAYER_RANK):
        if module not in visited:
            _dfs(module, [module])


def test_no_cross_module_private_imports() -> None:
    """No module in src/cprlib may import ``_``-prefixed symbols from another module."""
    violations: list[str] = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        mod = ".".join(path.relative_to(PKG_DIR).with_suffix("").parts)
        pkg_parts = mod.split(".")[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            is_internal = node.level > 0 or (node.module is not None and node.module.startswith("cprlib"))
            if not is_internal or node.module == "_version":
                continue
            up = max(0, node.level - 1)
            base_parts = (
                pkg_parts[: len(pkg_parts) - up]
                if (node.level > 0 and up)
                else (list(pkg_parts) if node.level > 0 else [])
            )
            for alias in node.names:
                if not alias.name.startswith("_") or alias.name == "__version__":
                    continue
                cand_parts = [*base_parts, *(node.module.split(".") if node.module else ()), alias.name]
                if not node.level and cand_parts and cand_parts[0] == "cprlib":
                    cand_parts = cand_parts[1:]
                if _resolve_module_key(".".join(cand_parts)) is not None:
                    continue
                violations.append(
                    f"{rel}:{node.lineno} imports private symbol {alias.name!r} from {node.module or '.'!r}"
                )
    assert not violations, "Cross-module private symbol imports:\n" + "\n".join(violations)


def test_all_exports_sorted_and_resolvable() -> None:
    """Verify __all__ is strictly sorted, unique, and resolvable on all four public facades."""
    import cprlib
    import cprlib.constants
    import cprlib.lowlevel
    import cprlib.patches

    for mod in (cprlib, cprlib.constants, cprlib.patches, cprlib.lowlevel):
        exports = mod.__all__
        assert exports == sorted(exports), f"{mod.__name__}.__all__ is not strictly sorted"
        assert len(exports) == len(set(exports)), f"{mod.__name__}.__all__ contains duplicates"
        for name in exports:
            assert hasattr(mod, name), f"Missing export in {mod.__name__}: {name}"

    assert cprlib.CprBuffer is cprlib.lowlevel.CprBuffer
    assert cprlib.verify_cpr_container is cprlib.lowlevel.verify_cpr_container
    assert cprlib.__version__ == "0.4.0"


def test_cprlib_function_size_and_parameter_limits() -> None:
    """Enforce <= 80 lines/function, <= 9 params for internal helpers, and <= 120 lines/test."""
    violations: list[str] = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                length = end_line - node.lineno + 1
                if length > MAX_FUNCTION_LINES:
                    violations.append(f"{rel}:{node.lineno} {node.name} is {length} lines (max {MAX_FUNCTION_LINES})")
                if node.name.startswith("_") and not (node.name.startswith("__") and node.name.endswith("__")):
                    pos_args = [*node.args.posonlyargs, *node.args.args]
                    if pos_args and pos_args[0].arg in ("self", "cls"):
                        pos_args = pos_args[1:]
                    total_params = (
                        len(pos_args)
                        + len(node.args.kwonlyargs)
                        + (1 if node.args.vararg else 0)
                        + (1 if node.args.kwarg else 0)
                    )
                    if total_params > MAX_INTERNAL_FUNCTION_PARAMS:
                        violations.append(
                            f"{rel}:{node.lineno} {node.name} has {total_params} params (max {MAX_INTERNAL_FUNCTION_PARAMS})"
                        )
    for path in sorted(TESTS_DIR.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                length = end_line - node.lineno + 1
                if length > MAX_TEST_FUNCTION_LINES:
                    violations.append(
                        f"{rel}:{node.lineno} {node.name} is {length} lines (max {MAX_TEST_FUNCTION_LINES})"
                    )
    assert not violations, "Function/test size or parameter limit violations:\n" + "\n".join(violations)


def test_tests_do_not_import_private_cprlib_internals() -> None:
    """Tests must import only curated public cprlib namespaces and public symbols (zero private _ imports)."""
    violations: list[str] = []
    for path in sorted(TESTS_DIR.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("cprlib.") and any(
                        part.startswith("_") for part in alias.name.split(".")[1:]
                    ):
                        violations.append(f"{rel}:{node.lineno} imports private module {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module == "cprlib" or node.module.startswith("cprlib."):
                    if any(part.startswith("_") for part in node.module.split(".")[1:]):
                        violations.append(f"{rel}:{node.lineno} imports from private module {node.module}")
                    for alias in node.names:
                        if alias.name.startswith("_") and alias.name != "__version__":
                            violations.append(f"{rel}:{node.lineno} imports private symbol {node.module}.{alias.name}")
    assert not violations, "Private cprlib imports in tests:\n" + "\n".join(violations)
