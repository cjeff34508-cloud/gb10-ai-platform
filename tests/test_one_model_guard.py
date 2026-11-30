"""The box rule: one model on the GPU at a time. The guard runs as systemd ExecCondition before
every model launch. Exit 75 (1-254) makes systemd SKIP the unit instead of failing it, so
Restart= and health timers can't loop on a refusal.
"""
import os
import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parent.parent / "switcher" / "one-model-guard.sh"


@pytest.fixture()
def run(tmp_path):
    def _run(gpu_pids, **env):
        shim = tmp_path / "nvidia-smi"
        lines = "\\n".join(gpu_pids)
        shim.write_text(f'#!/bin/sh\nprintf "{lines}"\n')
        shim.chmod(0o755)
        e = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ONE_MODEL_GUARD_WAIT": "0", **env}
        return subprocess.run(["bash", str(GUARD), "test-model"], env=e, capture_output=True, text=True, timeout=30)
    return _run


def test_free_gpu_allows_launch(run):
    assert run([]).returncode == 0


def test_busy_gpu_refuses_with_skip_code(run):
    r = run(["4242"])
    assert r.returncode == 75
    assert "REFUSING to start 'test-model'" in r.stderr


def test_emergency_bypass(run):
    r = run(["4242"], ONE_MODEL_GUARD="off")
    assert r.returncode == 0 and "BYPASSED" in r.stderr
