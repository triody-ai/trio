"""Every number on cesium's decision path says where it comes from (plan/CONSTANTS.md).

The register lists each one: derived from what the model declares, measured on the machine, swept and shown
not to matter, or a promise to the client.  None is tuned to one model, one card or one load.  This test is the
door to the code: a named number in a module that decides (what runs, when, who is let in, how much memory)
that the register does not name fails it.  Pure CPU, no build needed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTER = (ROOT / "plan/CONSTANTS.md").read_text()

#: The modules that decide, as opposed to model architecture, kernels or metrics.
PYTHON = [
    "python/cesium/server.py",
    "python/cesium/calls.py",
    "python/cesium/engine.py",
    "python/cesium/graph.py",
    "python/cesium/stepper.py",
    "python/cesium/pipeline.py",
    "python/cesium/assembly.py",
    "python/cesium/arena.py",
    "python/cesium/worker.py",
    "python/cesium/front.py",
    "python/cesium/journal.py",
]
RUST = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "core/src/sched").glob("*.rs") if "tests" not in p.name) + [
    "core/src/cost.rs",
    "core/src/page.rs",
]


def numeric(node: ast.expr) -> bool:
    """A number, or numbers: what a decision can be tuned by (a string or a table of names is not)."""
    try:
        value = ast.literal_eval(node)
    except ValueError:
        # An expression of numbers (1 << 20, 2 * 8): numeric if every leaf is.
        leaves = [n for n in ast.walk(node) if isinstance(n, ast.Constant)]
        return bool(leaves) and all(isinstance(n.value, int | float) for n in leaves)
    flat = value if isinstance(value, tuple | list) else (value,)
    return bool(flat) and all(isinstance(v, int | float) and not isinstance(v, bool) for v in flat)


def python_constants(path: str) -> list[tuple[str, int]]:
    """UPPER_CASE names bound to numbers at module or class level."""
    tree = ast.parse((ROOT / path).read_text())
    out = []
    scopes = [tree.body] + [n.body for n in tree.body if isinstance(n, ast.ClassDef)]
    for body in scopes:
        for n in body:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
            value = getattr(n, "value", None)
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and value is not None and numeric(value):
                    out.append((t.id, n.lineno))
    return out


def rust_constants(path: str) -> list[tuple[str, int]]:
    pattern = re.compile(r"^\s*(?:pub(?:\([^)]*\))? )?const ([A-Z][A-Z0-9_]*): (?:u\d+|i\d+|usize|f64|f32)\b")
    return [(m[1], i + 1) for i, line in enumerate((ROOT / path).read_text().splitlines()) if (m := pattern.match(line))]


def test_every_number_on_the_decision_path_is_registered():
    missing = [
        f"{path}:{line} {name}"
        for path in PYTHON
        for name, line in python_constants(path)
        if f"`{name}" not in REGISTER and f"{name}`" not in REGISTER
    ] + [
        f"{path}:{line} {name}"
        for path in RUST
        for name, line in rust_constants(path)
        if f"`{name}" not in REGISTER and f"{name}`" not in REGISTER
    ]
    assert not missing, (
        "numbers on the decision path with no provenance in plan/CONSTANTS.md (derive it, measure it, sweep it, "
        "or say what it promises the client):\n" + "\n".join(missing)
    )


def test_the_scan_sees_what_it_is_meant_to():
    # Not vacuous: the scan finds the numbers it guards.
    assert ("RATIO", 25) in python_constants("python/cesium/graph.py") or any(
        n == "RATIO" for n, _ in python_constants("python/cesium/graph.py")
    )
    assert any(n == "MISSED" for n, _ in rust_constants("core/src/sched/mod.rs"))
    assert any(n == "JITTER" for n, _ in python_constants("python/cesium/calls.py"))
