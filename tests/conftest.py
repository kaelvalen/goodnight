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
