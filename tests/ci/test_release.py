"""What a release is read from (.github/scripts/release.py): the version in one place, its notes in the changelog."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release", ROOT / ".github" / "scripts" / "release.py")
release = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = release
spec.loader.exec_module(release)

CHANGELOG = """# Changelog

## Unreleased

Nothing yet.

## 1.2.0: a door

A session is let in, or told why not.

### And a heading of its own

## 1.1.0

Older.
"""


def test_a_versions_notes_are_its_section_and_its_title_the_heading_s():
    assert release.section(CHANGELOG, "1.2.0") == (
        "a door",
        "A session is let in, or told why not.\n\n### And a heading of its own\n",
    )
    assert release.section(CHANGELOG, "1.1.0") == ("", "Older.\n")
    with pytest.raises(LookupError, match="1.3.0"):
        release.section(CHANGELOG, "1.3.0")
    with pytest.raises(LookupError):  # 1.2 is not 1.2.0, nor 1.2.0 a prefix of another
        release.section(CHANGELOG, "1.2")


def tree(
    path: Path, version: str = "1.2.0", pyproject: str = 'name = "x"\ndynamic = ["version"]\n', shown: str = "1.2.0"
):
    (path / "core").mkdir()
    (path / "docs").mkdir()
    (path / "core" / "Cargo.toml").write_text(f'[package]\nname = "x"\nversion = "{version}"\n\n[dependencies]\n')
    (path / "pyproject.toml").write_text(f"[project]\n{pyproject}\n[tool.x]\nversion = 1\n")
    (path / "CHANGELOG.md").write_text(CHANGELOG)
    (path / "README.md").write_text(f"```\n  cesium {shown} · some/model\n```\n")
    return path


def test_a_tree_that_can_be_tagged_has_nothing_wrong(tmp_path):
    assert release.version(tree(tmp_path)) == "1.2.0"
    assert release.problems(tmp_path, tags=["v1.1.0"]) == []


@pytest.mark.parametrize(
    "wrong,says",
    [
        ({"version": "1.3.0", "shown": "1.3.0"}, "no section"),
        ({"version": "1.1.0", "shown": "1.1.0"}, "no title"),
        ({"pyproject": 'name = "x"\nversion = "1.2.0"\n'}, "pyproject.toml states a version"),
        ({"shown": "1.1.0"}, "README.md shows a server of 1.1.0"),
    ],
)
def test_what_a_tag_is_refused_for_is_said(tmp_path, wrong, says):
    (problem,) = release.problems(tree(tmp_path, **wrong), tags=[])
    assert says in problem


def test_a_release_is_tagged_once(tmp_path):
    (problem,) = release.problems(tree(tmp_path), tags=["v1.2.0"])
    assert "already a tag" in problem


def test_this_tree_states_its_version_once_and_shows_it_where_a_server_is_shown():
    """The version is core/Cargo.toml's; pyproject.toml takes it from there, and the pages that show what a
    server prints show that version.  (Whether it is tagged already is the release's to ask, not a test's.)"""
    assert release.problems(ROOT) == []


def test_cesium_says_its_version(capsys):
    from cesium import __version__, cli

    with pytest.raises(SystemExit) as left:
        cli.main(["--version"])
    assert left.value.code == 0 and capsys.readouterr().out.strip() == f"cesium {__version__}"
    assert __version__ == release.version()  # the package that is installed was built from this tree
