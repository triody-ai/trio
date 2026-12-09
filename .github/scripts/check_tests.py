"""Where a test lives, and what it may import.

A directory of tests/ is a layer, with the oracle its tests are held to (CONTRIBUTING.md, "What a test is for"):

    core/       the binding: a call crosses pyo3 and comes back right          (the scheduler itself: cargo test)
    kernels/    a fast kernel, against its torch reference
    models/     a stepper, against transformers, diffusers or the vendor's loop, on tiny random models
    engine/     the engine and its workers, with steppers whose outputs are known; a captured graph, against eager
    serving/    a server, against what the engine gives for the same request, and the contract of its API
    bench/      the benchmark, against its own definitions
    programs/   the programs beside trio (the playground, the LiveKit plugin), through a server's API
    ci/         what CI and a release are decided by

What several tests share (the builders of tiny checkpoints, the oracles, a tiny server) is tests/support/, which
is not collected.  A test file imports from there and from trio_engine, and never from another test file: a test that
imports a test takes its oracle, and its skips, with it.

Run by pre-commit; says everything that is wrong and exits 1.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANES = ("core", "kernels", "models", "engine", "serving", "bench", "programs", "ci")
SUPPORT = "support"


def problems(root: Path = ROOT) -> list[str]:
    wrong, named = [], {}
    for path in sorted((root / "tests").rglob("*.py")):
        if path.name.startswith("test_"):  # pytest imports a test file by its name alone: two of one name collide
            if path.name in named:
                wrong.append(f"tests/{path.relative_to(root / 'tests')}: {named[path.name]} has this name already")
            named[path.name] = f"tests/{path.relative_to(root / 'tests')}"
        where = path.relative_to(root / "tests")
        name, top = path.name, where.parts[0]
        is_test = name.startswith("test_")
        if len(where.parts) == 1:
            if name != "conftest.py":
                wrong.append(f"tests/{where}: a test is in a layer's directory ({', '.join(LANES)})")
            continue
        if top == SUPPORT:
            if is_test or name == "conftest.py":
                wrong.append(f"tests/{where}: tests/{SUPPORT}/ is what tests share, and holds none")
        elif top not in LANES:
            wrong.append(f"tests/{where}: tests/{top}/ is not a layer ({', '.join(LANES)}) nor tests/{SUPPORT}/")
        elif not is_test and name != "conftest.py":
            wrong.append(f"tests/{where}: what is not a test goes in tests/{SUPPORT}/")
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            for module in modules:
                if any(part.startswith("test_") for part in module.split(".")):
                    wrong.append(
                        f"tests/{where}:{node.lineno}: imports {module}, a test file: "
                        f"what two tests share is in tests/{SUPPORT}/"
                    )
    return wrong


if __name__ == "__main__":
    found = problems()
    print("\n".join(found), file=sys.stderr)
    sys.exit(1 if found else 0)
