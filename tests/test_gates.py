"""
Pytest harness wrapping all spinodal_pytopo3d self-test gates (13 legacy gates
+ Step 1, Step 2, Step 3 verification suites).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

LEGACY_MODULES = [
    "spinodal_pytopo3d.fea_element",
    "spinodal_pytopo3d.spinodal_material",
    "spinodal_pytopo3d._fd_check",
    "spinodal_pytopo3d._micro_check",
    "spinodal_pytopo3d._rot_check",
    "spinodal_pytopo3d._bar_check",
    "spinodal_pytopo3d._filter_check",
    "spinodal_pytopo3d._sym_check",
    "spinodal_pytopo3d._so3_check",
    "spinodal_pytopo3d._mma_check",
    "spinodal_pytopo3d._homo_check",
    "spinodal_pytopo3d._surrogate_check",
    "spinodal_pytopo3d._continuous_check",
]

UPGRADE_MODULES = [
    "spinodal_pytopo3d._step1_check",
    "spinodal_pytopo3d._step2_check",
    "spinodal_pytopo3d._step3_check",
    "spinodal_pytopo3d._surrogate7d_check",
]


@pytest.mark.parametrize("module_name", LEGACY_MODULES + UPGRADE_MODULES)
def test_gate_module(module_name: str):
    proc = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"{module_name} exited with {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    if "._" in module_name:
        assert ("PASS" in proc.stdout) or ("[OK]" in proc.stdout), (
            f"{module_name} did not report PASS/[OK]\nSTDOUT:\n{proc.stdout}"
        )
