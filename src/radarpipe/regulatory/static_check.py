"""Static security check of the source tree (standard library only, no third-party scanner).

Walks the syntax tree of every module and reports constructs that cybersecurity reviews of
medical-device software look for. It complements, and does not replace, a known-vulnerability
scan of the SBOM components and a penetration test (docs/tfda/15_gap_analysis.md, G-9).

Rules
    S01  eval / exec / compile of text                               code injection
    S02  pickle / marshal / shelve loading                           code execution from a file
    S03  torch.load without weights_only=True                        same, through a model file
    S04  subprocess / os.system with shell=True or os.system         command injection
    S05  socket bound to all interfaces ("" or 0.0.0.0)              unintended network exposure
    S06  yaml.load without a safe loader                             code execution from a file
    S07  bare `except:`                                              hides failures (safety)
    S08  a literal that looks like a credential                      secret in source
    S09  http:// URL fetched in code                                 unprotected transport
A finding can be accepted in place with a comment `# static-ok: <reason>` on the same line; it
is then listed as accepted with its reason instead of open.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re

SECRET_NAME = re.compile(r"(password|passwd|secret|api_?key|token)$", re.I)
ACCEPT = re.compile(r"#\s*static-ok:\s*(.+)")


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    text: str
    accepted: str = ""            # the reason given in the source, "" = open


def _name(node: ast.AST) -> str:
    """Dotted name of a call target, e.g. torch.load."""
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _keyword(call: ast.Call, name: str):
    for k in call.keywords:
        if k.arg == name:
            return k.value
    return None


def _is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _call_rule(call: ast.Call) -> tuple[str, str] | None:
    name = _name(call.func)
    last = name.rsplit(".", 1)[-1]
    if name in ("eval", "exec", "compile"):
        return "S01", f"{name}() of text"
    if name in ("pickle.load", "pickle.loads", "marshal.load", "marshal.loads", "shelve.open"):
        return "S02", f"{name}() can execute code from the file"
    if name == "torch.load" and not _is_true(_keyword(call, "weights_only")):
        return "S03", "torch.load without weights_only=True"
    if name == "os.system" or (name.startswith("subprocess.") and _is_true(_keyword(call, "shell"))):
        return "S04", f"{name} through a shell"
    if last == "bind" and call.args and isinstance(call.args[0], ast.Tuple) and call.args[0].elts:
        host = call.args[0].elts[0]
        if isinstance(host, ast.Constant) and host.value in ("", "0.0.0.0"):
            return "S05", "socket bound to all interfaces"
    if name == "yaml.load" and "Safe" not in ast.dump(call):
        return "S06", "yaml.load without a safe loader"
    if last in ("urlopen", "urlretrieve", "get", "post") and call.args:
        url = call.args[0]
        if isinstance(url, ast.Constant) and isinstance(url.value, str) and url.value.startswith("http://"):
            return "S09", "plain http URL"
    return None


def check_source(source: str, path: str = "<text>") -> list[Finding]:
    lines = source.splitlines()
    found = []

    def add(rule: str, node: ast.AST, text: str) -> None:
        m = ACCEPT.search(lines[node.lineno - 1]) if node.lineno <= len(lines) else None
        found.append(Finding(rule, path, node.lineno, text, m.group(1).strip() if m else ""))

    for node in ast.walk(ast.parse(source, path)):
        if isinstance(node, ast.Call):
            hit = _call_rule(node)
            if hit:
                add(hit[0], node, hit[1])
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            add("S07", node, "bare except")
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name) and SECRET_NAME.search(target.id) and len(node.value.value) >= 8:
                    add("S08", node, f"literal assigned to {target.id}")
    return sorted(found, key=lambda f: (f.path, f.line))


def check_tree(root: Path) -> list[Finding]:
    out = []
    for path in sorted(Path(root).rglob("*.py")):
        out += check_source(path.read_text(encoding="utf-8-sig"), path.relative_to(root).as_posix())
    return out


def report(findings: list[Finding], files: int) -> str:
    """Markdown section for the cybersecurity document."""
    open_ = [f for f in findings if not f.accepted]
    lines = [f"Static security check (`radarpipe.regulatory.static_check`, rules S01 to S09): {files} files, "
             f"{len(open_)} open finding(s), {len(findings) - len(open_)} accepted with a recorded reason.", ""]
    if findings:
        lines += ["| Rule | Location | Finding | Status |", "|---|---|---|---|"]
        lines += [f"| {f.rule} | `{f.path}:{f.line}` | {f.text} | {'accepted: ' + f.accepted if f.accepted else '**open**'} |"
                  for f in findings]
    return "\n".join(lines)
