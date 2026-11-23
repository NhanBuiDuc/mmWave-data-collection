"""Static code-quality check of the source tree (standard library only).

Keeps the code base free of what accumulates when algorithms are tried and replaced: imports
nothing uses, functions nothing calls, and the same function body written twice. The test suite
fails on an open finding, so the rules hold for every later change.

Rules
    Q01  a module-level import that the module never uses
    Q02  a top-level function or class in the package that nothing references (dead code)
    Q03  two functions with the same body (at least MIN_DUPLICATE_STATEMENTS statements)
A finding is accepted in place with `# quality-ok: <reason>` on the line it points to
(`# noqa` on an import line also accepts Q01: a deliberate re-export).
"""
from __future__ import annotations

import ast
from pathlib import Path
import re

from radarpipe.regulatory.static_check import Finding

ACCEPT = re.compile(r"#\s*quality-ok:\s*(.+)")
NOQA = re.compile(r"#\s*noqa\b[^#]*?(?:\((.+)\))?\s*$")
MIN_DUPLICATE_STATEMENTS = 5


def _accepted(line: str, rule: str) -> str:
    m = ACCEPT.search(line)
    if m:
        return m.group(1).strip()
    m = NOQA.search(line) if rule == "Q01" else None
    return (m.group(1) or "re-export").strip() if m else ""


def _imports(tree: ast.Module) -> list[tuple[str, ast.stmt]]:
    """(bound name, statement) of every module-level import."""
    out = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*" and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
                    out.append(((alias.asname or alias.name).split(".")[0], node))
    return out


def _used_names(tree: ast.AST) -> set[str]:
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    for node in ast.walk(tree):                                    # names listed in __all__
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            names |= {e.value for e in getattr(node.value, "elts", []) if isinstance(e, ast.Constant)}
    return names


def _body_key(fn: ast.AST) -> str | None:
    """Canonical text of a function body without its docstring; None when it is too short."""
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    statements = sum(isinstance(n, ast.stmt) for stmt in body for n in ast.walk(stmt))
    return "\n".join(ast.dump(stmt) for stmt in body) if statements >= MIN_DUPLICATE_STATEMENTS else None


def check_tree(package: Path, also_used_by: tuple[Path, ...] = ()) -> list[Finding]:
    """Findings for the package under `package`. `also_used_by` are trees (scripts, tests) whose
    references count as use for Q02 but which are not themselves checked."""
    package = Path(package)
    sources = {p: p.read_text(encoding="utf-8-sig") for p in sorted(package.rglob("*.py"))}
    trees = {p: ast.parse(text, str(p)) for p, text in sources.items()}
    referenced: dict[str, int] = {}
    for tree in list(trees.values()) + [ast.parse(p.read_text(encoding="utf-8-sig"), str(p))
                                        for root in also_used_by for p in sorted(Path(root).rglob("*.py"))]:
        for node in ast.walk(tree):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else \
                node.name if isinstance(node, ast.alias) else None
            if name:
                referenced[name.split(".")[-1]] = referenced.get(name.split(".")[-1], 0) + 1
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isidentifier():
                referenced[node.value] = referenced.get(node.value, 0) + 1      # getattr / registry by name
    found, bodies = [], {}
    for path, tree in trees.items():
        rel, lines = path.relative_to(package).as_posix(), sources[path].splitlines()

        def add(rule: str, node: ast.AST, text: str) -> None:
            found.append(Finding(rule, rel, node.lineno, text, _accepted(lines[node.lineno - 1], rule)))

        if path.name != "__init__.py":                             # an __init__ imports to re-export
            used = _used_names(tree)
            for name, node in _imports(tree):
                if name not in used:
                    add("Q01", node, f"import `{name}` is not used")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.decorator_list \
                    and not referenced.get(node.name):
                add("Q02", node, f"`{node.name}` is not referenced anywhere")
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                key = _body_key(node)
                if key is None:
                    continue
                if key in bodies:
                    add("Q03", node, f"`{node.name}` has the same body as `{bodies[key]}`")
                else:
                    bodies[key] = f"{rel}:{node.name}"
    return sorted(found, key=lambda f: (f.path, f.line))


def report(findings: list[Finding], files: int) -> str:
    """Markdown section for the software development documentation."""
    open_ = [f for f in findings if not f.accepted]
    lines = [f"Static quality check (`radarpipe.regulatory.quality_check`, rules Q01 to Q03: unused imports, "
             f"unreferenced code, duplicated function bodies): {files} files, {len(open_)} open finding(s), "
             f"{len(findings) - len(open_)} accepted with a recorded reason.", ""]
    if findings:
        lines += ["| Rule | Location | Finding | Status |", "|---|---|---|---|"]
        lines += [f"| {f.rule} | `{f.path}:{f.line}` | {f.text} | {'accepted: ' + f.accepted if f.accepted else '**open**'} |"
                  for f in findings]
    return "\n".join(lines)
