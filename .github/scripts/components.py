"""The components of trio, in the order they depend on one another.

A component is a part that can be changed, tested and measured alone: the scheduler, the kernels, the models,
the servers.  A row says where it lives, which earlier rows it may import (`needs`), and how it is tested on
a CPU and on a card.  The order of the rows is the design: a component imports only rows above it, so a change
reaches only the rows below it.

Three things are read from here, and from nowhere else:

    check     every import in python/trio_engine goes to a row its own row needs, and no module is in a cycle
    select    what a change has to run: the tests of the rows it touched, and of the rows that need them.
              A model is not a row.  A change to one runs the tests named for it; a change under the models
              runs a model of each way to advance, however many models there are
    table     the rows, as CONTRIBUTING.md prints them

    python .github/scripts/components.py                    # check; run by pre-commit
    python .github/scripts/components.py select --base main # what the working tree's change runs, as JSON
    python .github/scripts/components.py report --base main # how many components it is in, in a sentence
    python .github/scripts/components.py table

`scripts/check` runs what `select` says.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "python/trio_engine"


@dataclass(frozen=True)
class Component:
    name: str
    says: str
    paths: tuple[str, ...]
    needs: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    gpu: tuple[str, ...] = ()
    run: tuple[str, ...] = ()
    alone: bool = False
    """It imports nothing of trio, and reaches what it needs through an API."""


def modules(*names: str) -> tuple[str, ...]:
    return tuple(f"{PACKAGE}/{name}.py" for name in names)


WAYS = ("tests/models/test_llama.py", "tests/models/test_snac.py", "tests/models/test_dit.py")
"""A model of each way to advance (autoregressive, a window, denoising): what a change under every model runs.
The number of models does not change what a pull request costs; every model's tests run at night."""

CARGO = (
    "cargo clippy --all-targets --all-features --locked -- -D warnings",
    "cargo test --locked",
    "maturin develop --release",
)

COMPONENTS = (
    Component(
        "core",
        "the scheduler, streams, pages and pipelines, in Rust, and their binding",
        ("core/", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", f"{PACKAGE}/_core"),
        tests=("tests/core/", "tests/engine/"),
        run=CARGO,
    ),
    Component(
        "structures",
        "what a stepper is written against: pipeline, stepper, arena, batch, events",
        modules(
            "__init__",
            "pipeline",
            "events",
            "stepper",
            "group",
            "arena",
            "batch",
            "journal",
            "tokenizer",
            "audio",
            "png",
            "video",
        ),
        tests=("tests/core/", "tests/engine/"),
    ),
    Component(
        "kernels",
        "the kernels and their torch references, and captured graphs",
        (f"{PACKAGE}/kernels/", f"{PACKAGE}/graph.py"),
        ("structures",),
        ("tests/models/test_llama.py", "tests/kernels/"),
        ("tests/kernels/", "tests/engine/test_graph.py"),
    ),
    Component(
        "models",
        "every model, a file or a directory each, and what they share.  A model is not a row: its tests are found "
        "by its name",
        (f"{PACKAGE}/models/",),
        ("structures", "kernels"),
        WAYS,
    ),
    Component(
        "engine",
        "the loop and its workers, and the recipes it runs each model by",
        modules("engine", "worker", "recipe"),
        ("core", "structures"),
        ("tests/engine/",),
    ),
    Component(
        "catalog",
        "what is served: a row a pipeline, and what each row makes of a checkpoint",
        modules("catalog", "assembly", "moss"),
        ("structures", "models", "engine"),
        ("tests/serving/test_catalog.py",),
    ),
    Component(
        "readings",
        "what a benchmark reads of a run: the ruler, attribution, replay, the workloads, and the runs kept",
        (f"{PACKAGE}/bench/", "bench/journals/"),
        ("core", "structures", "engine"),  # a replay runs each stepper by its knobs (recipe)
        ("tests/bench/",),
    ),
    Component(
        "serving",
        "the servers: the front every one has, the API, calls and their wires.  It needs no model",
        modules(
            "front",
            "server",
            "api",
            "calls",
            "rtc",
            "amphionlive",
            "amphion_wire",
            "amphion_batch",
            "amphion_delta",
            "amphion_dit",
            "amphion_header",
        ),
        ("structures", "engine", "catalog", "readings"),
        ("tests/serving/",),
    ),
    Component(
        "haru",
        "Haru-4B frame graphs and the duplex server",
        modules("haru", "haru_batch", "haru_cuda", "haru_prefill"),
        ("structures", "kernels", "engine", "serving"),
        ("tests/serving/test_haru_server.py",),
    ),
    Component(
        "videos",
        "the video servers, MiniMax-H3's and Self-Forcing's, on the same front",
        modules("videos", "live"),
        ("structures", "models", "engine", "catalog", "serving"),
        ("tests/serving/test_videos.py", "tests/serving/test_live.py"),
    ),
    Component(
        "bench",
        "`trio bench`: a server started and measured from outside",
        modules("bench/local"),
        ("catalog", "readings", "serving"),
        ("tests/bench/",),
    ),
    Component(
        "cli",
        "the command line",
        modules("cli"),
        ("structures", "models", "engine", "catalog", "serving", "bench"),
        ("tests/serving/test_catalog.py",),
    ),
    Component(
        "playground",
        "the pages for a browser, a program of its own",
        ("playground/",),
        ("serving",),
        ("tests/programs/test_playground.py",),
        alone=True,
    ),
    Component(
        "livekit",
        "the LiveKit realtime model, a program of its own",
        ("integrations/livekit/",),
        ("serving",),
        ("tests/programs/test_livekit.py",),
        alone=True,
    ),
    Component(
        "docs",
        "what the outside reads",
        ("docs/", "README.md", "mkdocs.yml"),
        ("catalog",),
        ("tests/serving/test_catalog.py",),
        run=("mkdocs build --strict",),
        alone=True,
    ),
    Component(
        "ci",
        "what CI and a release are decided by",
        (".github/scripts/", "scripts/check", "CONTRIBUTING.md"),
        tests=("tests/ci/",),
        alone=True,
    ),
)

BY = {c.name: c for c in COMPONENTS}
ORDER = {c.name: i for i, c in enumerate(COMPONENTS)}

QUIET = (
    "plan/",
    "bench/results/",
    "scripts/",
    ".github/workflows/",
    ".claude/",
    "CHANGELOG.md",
    "CLAUDE.md",
    "LICENSE",
    ".gitignore",
    ".pre-commit-config.yaml",
)
"""A change here has nothing of its own to run."""


def owner(path: str, components: tuple[Component, ...] | None = None) -> Component | None:
    """The component `path` is of: the one with the longest path that holds it."""
    best, length = None, -1
    for component in COMPONENTS if components is None else components:
        for held in component.paths:
            whole = path == held or path.startswith(held if held.endswith("/") else held + ".")
            if whole and len(held) > length:
                best, length = component, len(held)
    return best


def imports(path: Path, module: str, package: bool) -> list[tuple[int, str]]:
    """Every module of trio `path` imports, wherever in the file, with its line: (line, "trio_engine.x.y")."""
    found = []

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and getattr(child.test, "id", "") == "TYPE_CHECKING":
                continue
            if isinstance(child, ast.ImportFrom):
                if child.level:
                    base = module.split(".")
                    base = base[: len(base) - (child.level - (1 if package else 0))]
                    stem = ".".join(base + ([child.module] if child.module else []))
                else:
                    stem = child.module or ""
                if stem.split(".")[0] == "trio_engine":
                    found.extend((child.lineno, f"{stem}.{alias.name}") for alias in child.names)
            elif isinstance(child, ast.Import):
                found.extend((child.lineno, a.name) for a in child.names if a.name.split(".")[0] == "trio_engine")
            walk(child)

    walk(ast.parse(path.read_text(), str(path)))
    return found


def file_of(name: str, root: Path) -> str | None:
    """The file a dotted name of trio is, or is in: `trio_engine.models.h3.Requests` is models/h3/__init__.py."""
    parts = name.split(".")[1:]
    while True:
        base = root.joinpath(PACKAGE, *parts)
        if parts and parts[0] == "_core":
            return f"{PACKAGE}/_core"
        if base.is_dir() and (base / "__init__.py").exists():
            return str((base / "__init__.py").relative_to(root))
        if base.with_suffix(".py").exists():
            return str(base.with_suffix(".py").relative_to(root))
        if not parts:
            return None
        parts = parts[:-1]


def graph(root: Path = ROOT) -> dict[str, list[tuple[int, str]]]:
    """For each file of the package: the files of the package it imports, each with the line that does."""
    edges = {}
    for path in sorted((root / PACKAGE).rglob("*.py")):
        relative = path.relative_to(root / PACKAGE).with_suffix("").parts
        package = path.name == "__init__.py"
        module = ".".join(("trio_engine", *relative[: -1 if package else None]))
        here = str(path.relative_to(root))
        seen = {}
        for line, name in imports(path, module, package):
            there = file_of(name, root)
            if there and there != here:
                seen.setdefault(there, line)
        edges[here] = [(line, there) for there, line in seen.items()]
    return edges


def cycles(edges: dict[str, list[tuple[int, str]]]) -> list[list[str]]:
    """The files that import each other, round in a ring: one list a ring."""
    index, low, stack, on, found = {}, {}, [], set(), []

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on.add(node)
        for _, there in edges.get(node, ()):
            if there not in index:
                visit(there)
                low[node] = min(low[node], low[there])
            elif there in on:
                low[node] = min(low[node], index[there])
        if low[node] == index[node]:
            ring = []
            while True:
                ring.append(stack.pop())
                on.discard(ring[-1])
                if ring[-1] == node:
                    break
            if len(ring) > 1:
                found.append(sorted(ring))

    for node in sorted(edges):
        if node not in index:
            visit(node)
    return found


def problems(root: Path = ROOT, components: tuple[Component, ...] = COMPONENTS) -> list[str]:
    """Everything the table says that the code does not keep, each with what to do about it."""
    wrong = []
    order = {c.name: i for i, c in enumerate(components)}
    for c in components:
        for need in c.needs:
            if need not in order:
                wrong.append(f"{c.name} needs {need}, which is no component")
            elif order[need] >= order[c.name]:
                wrong.append(
                    f"{c.name} needs {need}, a row below it: a component needs only rows above it.  "
                    f"Move what {c.name} wants of {need} up into a row both can need."
                )
    edges = graph(root)
    used: dict[str, set[str]] = {c.name: set() for c in components}

    for here, there_lines in edges.items():
        mine = owner(here, components)
        if mine is None:
            wrong.append(f"{here}: is in no component.  Add it to a row of .github/scripts/components.py.")
            continue
        for line, there in there_lines:
            theirs = owner(there, components)
            if theirs is None or theirs.name == mine.name:
                continue
            used[mine.name].add(theirs.name)
            if theirs.name in mine.needs:
                continue
            if order[theirs.name] > order[mine.name]:
                fix = (
                    f"{theirs.name} is below {mine.name}: this import points up.  Move what is imported into "
                    f"{mine.name} or a row above it, or have {theirs.name} hand it over."
                )
            else:
                fix = (
                    f"{mine.name} does not need {theirs.name}.  If it should, say so in its row "
                    f"(needs) and in the pull request: it is one more thing a change to {theirs.name} reaches."
                )
            wrong.append(f"{here}:{line}: imports {there}.  {fix}")
    for c in components:
        if not c.alone:
            for need in sorted(set(c.needs) - used[c.name]):
                wrong.append(f"{c.name} says it needs {need} and imports nothing of it: take it out of its row.")
    for c in components:
        if c.alone:
            for held in c.paths:
                base = root / held
                for path in sorted(base.rglob("*.py")) if base.is_dir() else []:
                    for node in ast.walk(ast.parse(path.read_text(), str(path))):
                        names = (
                            [node.module or ""]
                            if isinstance(node, ast.ImportFrom) and not node.level
                            else [a.name for a in node.names]
                            if isinstance(node, ast.Import)
                            else []
                        )
                        if any(name.split(".")[0] == "trio_engine" for name in names):
                            wrong.append(
                                f"{path.relative_to(root)}:{node.lineno}: imports trio_engine.  {c.name} is a program "
                                f"of its own and reaches a server through its API."
                            )
    for ring in cycles(edges):
        wrong.append("these import each other in a ring: " + ", ".join(ring) + ".  Take what they share out.")
    return wrong


def model_tests(path: str, root: Path = ROOT) -> list[str]:
    """The tests of the model `path` is of, found by its name: models/moshi.py and models/h3/x.py are tested by
    tests/models/test_moshi*.py and tests/models/test_h3*.py.  None for what models share."""
    inside = path.removeprefix(f"{PACKAGE}/models/")
    if inside == path:
        return []
    stem = inside.split("/")[0].removesuffix(".py")
    return sorted(glob.glob(f"tests/models/test_{stem}*.py", root_dir=root))


def reach(names: set[str], components: tuple[Component, ...] = COMPONENTS) -> set[str]:
    """`names`, and the components that need one of them: where a change shows first.  Not the rows that need
    those in turn: every model is in the catalog and every server reads it, so a model would reach them all,
    and what a change to one model can do to another's server is the whole suite's to say, at night."""
    return set(names) | {c.name for c in components if names.intersection(c.needs)}


@dataclass(frozen=True)
class Selection:
    touched: tuple[str, ...]
    reached: tuple[str, ...]
    run: tuple[str, ...]
    tests: tuple[str, ...]
    gpu: tuple[str, ...]
    """Where the tests that need a card are, for whoever has one: `pytest -m gpu` of these."""
    whole: bool

    def json(self) -> str:
        return json.dumps(self.__dict__)


def select(paths: list[str], dependents: bool = True, root: Path = ROOT) -> Selection:
    """What a change to `paths` has to run.  `dependents`: the rows that need the touched ones too."""
    touched, tests, whole = set(), set(), False
    own = set()
    for path in paths:
        component = owner(path)
        if component is not None:
            touched.add(component.name)
            own.update(model_tests(path, root))
        elif path.startswith("tests/"):
            if Path(path).name.startswith("test_"):
                if (root / path).exists():
                    tests.add(path)
            else:
                whole = True
        elif not path.startswith(QUIET):
            whole = True
    if whole:
        every = tuple(c.name for c in COMPONENTS)
        run = tuple(dict.fromkeys(command for c in COMPONENTS for command in c.run))
        return Selection(tuple(sorted(touched, key=ORDER.get)), every, run, ("tests",), ("tests",), True)
    reached = reach(touched) if dependents else set(touched)
    names = sorted(reached, key=ORDER.get)
    for name in names:
        if name == "models" and "models" in touched and own:
            tests.update(own)
        else:
            tests.update(BY[name].tests)
    folders = {t for t in tests if t.endswith("/")}
    kept = sorted(t for t in tests if t in folders or not any(t.startswith(f) for f in folders))
    run = tuple(dict.fromkeys(command for name in names for command in BY[name].run))
    gpu = tuple(sorted({g for name in touched for g in BY[name].gpu} | own))
    return Selection(tuple(sorted(touched, key=ORDER.get)), tuple(names), run, tuple(kept), gpu, False)


def changed(base: str, root: Path = ROOT) -> list[str]:
    """The paths that differ from where the checkout left `base`, committed or not."""

    def git(*args: str) -> list[str]:
        out = subprocess.run(("git", *args), cwd=root, capture_output=True, text=True, check=True).stdout
        return [line for line in out.splitlines() if line]

    fork = git("merge-base", "HEAD", base)[0]
    return sorted({*git("diff", "--name-only", fork), *git("ls-files", "--others", "--exclude-standard")})


def report(paths: list[str]) -> str:
    """How far a change reaches: the components it is in, and those that need them."""
    chosen = select(paths)
    if chosen.whole:
        return f"{len(paths)} files changed, among them what every component stands on: everything runs."
    inside = ", ".join(chosen.touched) or "no component"
    also = [name for name in chosen.reached if name not in chosen.touched]
    needed = f"  These need them, and run too: {', '.join(also)}." if also else ""
    return f"{len(paths)} files changed, in {len(chosen.touched)} components: {inside}.{needed}"


def table() -> str:
    """The rows, as Markdown: what CONTRIBUTING.md prints, and a test holds it to."""
    lines = ["| Component | What it is | Where | Imports | Tested by |", "|---|---|---|---|---|"]
    for c in COMPONENTS:
        where = ", ".join(f"`{held.removeprefix(PACKAGE + '/')}`" for held in c.paths if not held.endswith("_core"))
        commands = ["`cargo test`"] if c.run == CARGO else [f"`{command}`" for command in c.run]
        tests = ", ".join([*commands, *(f"`{t}`" for t in c.tests)])
        lines.append(f"| `{c.name}` | {c.says} | {where} | {', '.join(c.needs) or 'nothing'} | {tests} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    one = commands.add_parser("select", help="what a change runs, as JSON")
    one.add_argument("paths", nargs="*", help="the changed paths; without them, what differs from --base")
    one.add_argument("--base", default="main")
    one.add_argument("--touched-only", action="store_true", help="not the rows that need the touched ones")
    one.add_argument("--tests", action="store_true", help="only the tests, as pytest takes them")
    two = commands.add_parser("report", help="how far a change reaches, in a sentence")
    two.add_argument("--base", default="main")
    commands.add_parser("table", help="the rows, as Markdown")
    args = parser.parse_args(argv)
    if args.command == "select":
        chosen = select(args.paths or changed(args.base), dependents=not args.touched_only)
        print(" ".join(chosen.tests) if args.tests else chosen.json())
        return 0
    if args.command == "report":
        print(report(changed(args.base)))
        return 0
    if args.command == "table":
        print(table())
        return 0
    found = problems()
    print("\n".join(found), file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
