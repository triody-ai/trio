"""Every number on trio's decision path says where it comes from (docs/CONSTANTS.md).

The register lists each one: derived from what the model declares, measured on the machine, a knob of a
model's recipe, swept and shown not to matter, or a promise to the client.  None is tuned to one model, one card
or one load, and the core holds no knob at all: a number in it is derived or it is not there.  This test is the
door to the code: a named number in a module that decides (what runs, when, who is let in, how much memory)
that the register does not name fails it, and so does a named number in the core the register does not call
derived.  Pure CPU, no build needed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTER = (ROOT / "docs/CONSTANTS.md").read_text()

#: The modules that decide, as opposed to model architecture, kernels or metrics.
PYTHON = [
    "python/trio_engine/server.py",
    "python/trio_engine/calls.py",
    "python/trio_engine/engine.py",
    "python/trio_engine/graph.py",
    "python/trio_engine/stepper.py",
    "python/trio_engine/pipeline.py",
    "python/trio_engine/assembly.py",
    "python/trio_engine/arena.py",
    "python/trio_engine/worker.py",
    "python/trio_engine/front.py",
    "python/trio_engine/journal.py",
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


def kind(name: str) -> str | None:
    """The class the register gives `name` (推, 量, 钮, 扫, 协, 调), from the row that names it first."""
    for line in REGISTER.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 2 and f"`{name}`" in cells[1]:
            return next((c for c in cells if c in ("推", "量", "钮", "扫", "协", "调")), None)
    return None


def rust_constants(path: str) -> list[tuple[str, int]]:
    pattern = re.compile(r"^\s*(?:pub(?:\([^)]*\))? )?const ([A-Z][A-Z0-9_]*): (?:u\d+|i\d+|usize|f64|f32)\b")
    return [
        (m[1], i + 1) for i, line in enumerate((ROOT / path).read_text().splitlines()) if (m := pattern.match(line))
    ]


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
        "numbers on the decision path with no provenance in docs/CONSTANTS.md (derive it, measure it, sweep it, "
        "or say what it promises the client):\n" + "\n".join(missing)
    )


def test_the_core_holds_no_knob():
    # A number in the core moves every model on every card: it is derived (a unit, a count, a definition) or
    # it is a knob, each stepper's own, said by its recipe (trio_engine/recipe.py).
    knobs = [
        f"{path}:{line} {name} ({kind(name)})"
        for path in RUST
        for name, line in rust_constants(path)
        if kind(name) != "推"
    ]
    assert not knobs, "numbers in the core that are not derived: make each a knob of `Knobs`\n" + "\n".join(knobs)


def test_the_scan_sees_what_it_is_meant_to():
    # Not vacuous: the scan finds the numbers it guards.
    assert ("RATIO", 25) in python_constants("python/trio_engine/graph.py") or any(
        n == "RATIO" for n, _ in python_constants("python/trio_engine/graph.py")
    )
    assert any(n == "MB" for n, _ in rust_constants("core/src/page.rs"))
    assert kind("MB") == "推" and kind("RATIO") == "扫"
    assert any(n == "JITTER" for n, _ in python_constants("python/trio_engine/calls.py"))
