"""The table of components (.github/scripts/components.py): what it holds the imports to, and what a change runs."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / ".github" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


components = script("components")
Component = components.Component


def package(root: Path, **files: str) -> Path:
    for name, text in files.items():
        path = root / "python" / "trio_engine" / f"{name.replace('__', '/')}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def rows(**needs: tuple) -> tuple:
    return tuple(Component(name, name, (f"python/trio_engine/{name}.py",), needed) for name, needed in needs.items())


def test_the_code_keeps_what_the_table_says():
    assert components.problems() == []


def test_contributing_prints_the_table():
    assert components.table() in (ROOT / "CONTRIBUTING.md").read_text(), (
        "CONTRIBUTING.md: paste the output of `python .github/scripts/components.py table`"
    )


def test_every_test_file_is_some_components():
    """A test nothing selects runs only at night: a change that broke it would merge."""
    chosen = [components.select(list(c.paths[:1])) for c in components.COMPONENTS]
    named = {test for one in chosen for test in (*one.tests, *one.gpu)}
    for model in sorted((ROOT / components.PACKAGE / "models").iterdir()):
        named.update(components.model_tests(str(model.relative_to(ROOT))))
    folders = tuple(test for test in named if test.endswith("/"))
    unnamed = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if str(path.relative_to(ROOT)) not in named and not str(path.relative_to(ROOT)).startswith(folders)
    ]
    assert unnamed == []


def test_an_import_of_a_row_below_is_told_to_move_what_it_imports(tmp_path):
    root = package(tmp_path, low="from . import high\n", high="")
    (found,) = components.problems(root, rows(low=(), high=()))
    assert found.startswith("python/trio_engine/low.py:1: imports python/trio_engine/high.py") and "points up" in found


def test_an_import_of_a_row_above_that_the_table_does_not_name_is_told_to_say_so(tmp_path):
    root = package(tmp_path, low="", high="def f():\n    from . import low\n")
    (found,) = components.problems(root, rows(low=(), high=()))
    assert found.startswith("python/trio_engine/high.py:2:") and "say so in its row" in found
    assert components.problems(root, rows(low=(), high=("low",))) == []


def test_a_need_nothing_imports_is_told_to_go(tmp_path):
    root = package(tmp_path, low="", high="")
    (found,) = components.problems(root, rows(low=(), high=("low",)))
    assert "imports nothing of it" in found


def test_a_row_that_needs_a_row_below_it_is_refused(tmp_path):
    found = components.problems(package(tmp_path, low="", high=""), rows(low=("high",), high=()))
    assert any("a row below it" in problem for problem in found)


def test_modules_in_a_ring_are_named_even_inside_one_component(tmp_path):
    root = package(tmp_path, a__x="def f():\n    from . import y\n", a__y="from . import x\n", a____init__="")
    found = components.problems(root, (Component("a", "a", ("python/trio_engine/a/",)),))
    assert found == [
        "these import each other in a ring: python/trio_engine/a/x.py, python/trio_engine/a/y.py.  Take what they share out."
    ]


def test_a_program_of_its_own_that_imports_trio_is_told(tmp_path):
    (tmp_path / "playground").mkdir()
    (tmp_path / "playground" / "app.py").write_text("import json\nfrom trio_engine import engine\n")
    table = (Component("playground", "pages", ("playground/",), alone=True),)
    (found,) = components.problems(package(tmp_path), table)
    assert found.startswith("playground/app.py:2: imports trio_engine")


def test_a_change_to_a_model_runs_the_tests_named_for_it():
    chosen = components.select(["python/trio_engine/models/moshi.py"])
    assert chosen.touched == ("models",)
    assert [test for test in chosen.tests if test.startswith("tests/models/")] == ["tests/models/test_moshi.py"]
    assert not chosen.run and not chosen.whole
    inside = components.select(["python/trio_engine/models/h3/decoder.py"]).tests
    assert "tests/models/test_h3_split.py" in inside and "tests/models/test_moshi.py" not in inside


def test_a_change_under_every_model_runs_one_of_each_way_however_many_models_there_are():
    for path in (
        "python/trio_engine/kernels/paged.py",
        "python/trio_engine/stepper.py",
        "python/trio_engine/models/loader.py",
    ):
        models = {test for test in components.select([path]).tests if test.startswith("tests/models/")}
        assert models == set(components.WAYS), path


def test_a_change_to_the_scheduler_runs_cargo_and_what_stands_on_the_binding():
    chosen = components.select(["core/src/sched/door.rs"])
    assert chosen.reached == ("core", "engine", "readings")
    assert chosen.run[1] == "cargo test --locked" and chosen.run[-1] == "maturin develop --release"
    assert chosen.tests == ("tests/bench/", "tests/core/", "tests/engine/")


def test_the_touched_rows_alone_when_asked():
    assert components.select(["python/trio_engine/engine.py"], dependents=False).reached == ("engine",)


def test_a_changed_test_runs_itself_and_what_tests_share_runs_them_all():
    assert components.select(["tests/models/test_llama.py"]).tests == ("tests/models/test_llama.py",)
    assert components.select(["tests/support/moshi.py"]).whole
    assert components.select(["pyproject.toml"]).tests == ("tests",)


def test_notes_and_results_run_nothing():
    chosen = components.select(["plan/STREAMS.md", "CHANGELOG.md", "bench/results/x.json"])
    assert not chosen.tests and not chosen.run and not chosen.whole


def test_a_kernel_names_the_tests_that_need_a_card():
    assert components.select(["python/trio_engine/kernels/paged.py"]).gpu == (
        "tests/engine/test_graph.py",
        "tests/kernels/",
    )
    assert components.select(["python/trio_engine/models/qwen_omni.py"]).gpu == ("tests/models/test_qwen_omni.py",)
    assert components.select(["python/trio_engine/api.py"]).gpu == ()
