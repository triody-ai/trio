"""The island (island/), a program of its own and not a Python one: its tests are its package's, run by
`swift test` where there is a Mac to run them."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ISLAND = Path(__file__).resolve().parents[2] / "island"


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("swift") is None, reason="the island is a Mac's")
def test_the_islands_own_tests_pass():
    ran = subprocess.run(["swift", "test", "--package-path", str(ISLAND)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout[-4000:] + ran.stderr[-4000:]
