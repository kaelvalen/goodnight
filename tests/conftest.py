import shutil
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent / "scripts"


@pytest.fixture
def script(tmp_path):
    """Copy a test script (with its directory, for nested ones) into tmp_path."""
    def copy(name: str) -> Path:
        src = SCRIPTS / name
        if src.parent != SCRIPTS:
            dst_dir = tmp_path / src.parent.name
            if not dst_dir.exists():
                shutil.copytree(src.parent, dst_dir)
            return dst_dir / src.name
        dst = tmp_path / name
        if not dst.exists():
            shutil.copy(src, dst)
        return dst
    return copy


def spec_for(script: Path, tmp_path: Path, steps: int = 50) -> dict:
    gn = tmp_path / "gn"
    return {
        "target": {"script": str(script), "module": None, "args": [], "cwd": str(script.parent)},
        "probe": "baseline",
        "steps": steps,
        "tmpdir": str(gn),
        "session_start_ns": time.time_ns(),
        "result": str(gn / "baseline.json"),
    }


FAKES = Path(__file__).parent / "fakes"


@pytest.fixture
def fakes_on_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(FAKES))


def run_goodnight(*args: str):
    """Run the CLI on a script (first argument) as a user would; return the process and the JSON report."""
    import json
    import os
    import subprocess
    import sys

    script = Path(args[0])
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", *args], cwd=script.parent, env=env,
                          capture_output=True, text=True, timeout=300)
    report = script.parent / "goodnight-report.json"
    return proc, (json.loads(report.read_text()) if report.exists() else None)


def pytest_collection_modifyitems(config, items):
    import torch
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
