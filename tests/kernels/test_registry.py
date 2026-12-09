"""The registry of kernels: the order an op's implementations are preferred in."""

import subprocess
import sys

import pytest
import torch

from trio_engine import kernels


def test_a_reference_is_an_ops_last_and_nothing_registers_behind_it():
    """What registered behind a reference would never be selected: it is refused where it is written."""
    kernels.register("an op of this test", kernels.cuda)(lambda: "fast")
    kernels.register("an op of this test", kernels.always)(lambda: "reference")
    assert kernels.select("an op of this test", torch.device("cpu"))() == "reference"
    assert kernels.select("an op of this test", torch.device("cuda"))() == "fast"
    with pytest.raises(RuntimeError, match="after its reference"):
        kernels.register("an op of this test", kernels.cuda)(lambda: "never")


def test_the_gated_delta_rule_prefers_flas_kernels_where_they_are_installed(tmp_path):
    """With fla importable, a card gets its kernels and a CPU, or whoever asks for references, the torch ones.
    They were registered behind the references once, and were never selected."""
    ops = tmp_path / "fla" / "ops"
    ops.mkdir(parents=True)
    (ops / "gated_delta_rule.py").write_text("def chunk_gated_delta_rule(*a, **kw): ...\n")
    asked = (
        "import os, torch; from trio_engine import kernels\n"
        "for op in ('gdn_chunk', 'gdn_recurrent'):\n"
        "    print(kernels.select(op, torch.device('cuda')).__name__, kernels.select(op, torch.device('cpu')).__name__)\n"
        "os.environ['TRIO_REFERENCE_KERNELS'] = '1'\n"
        "print(kernels.select('gdn_chunk', torch.device('cuda')).__name__)\n"
    )
    said = subprocess.run(
        [sys.executable, "-c", asked], env={"PYTHONPATH": str(tmp_path)}, capture_output=True, text=True, check=True
    )
    assert said.stdout.split() == ["gdn_chunk_fla", "gdn_chunk", "gdn_recurrent_fla", "gdn_recurrent", "gdn_chunk"]
